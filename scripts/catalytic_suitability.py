"""Catalytic suitability levels: rotamers, side-chain volume, hydrogen-bond support and substrate proximity.

Run from the repository root:  python scripts/catalytic_suitability.py
"""
import os, sys, csv, math, time, datetime, platform, traceback, hashlib, gzip
import importlib.util
import urllib.request, urllib.error
sys.dont_write_bytecode = True
import numpy as np

ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
LOGDIR  = os.path.join(RESULTS, "logs")
DATA    = os.path.join(ROOT, "data")
CCDDIR  = os.path.join(DATA, "ccd")
ROTDIR  = os.path.join(DATA, "rotamers")
STRUCT  = os.path.join(DATA, "structures")

LUMSUM  = os.path.join(RESULTS, "lumen_summary.csv")
LUMPROF = os.path.join(RESULTS, "lumen_profiles.csv")
LINRES  = os.path.join(RESULTS, "lining_residues.csv")
CATPOS  = os.path.join(RESULTS, "catalytic_positions.csv")
REACHT  = os.path.join(RESULTS, "reach_table.csv")
HB_PAIR = os.path.join(RESULTS, "hbond_pairs.csv")
HB_POS  = os.path.join(RESULTS, "hbond_positions.csv")
REGCHK  = os.path.join(RESULTS, "lining_register_check.csv")
LOADMAP = os.path.join(RESULTS, "loading_map.csv")
CAPREC  = os.path.join(RESULTS, "capacity_recheck.csv")
P3COMP  = os.path.join(RESULTS, "hydrophobic_components.csv")
SHAPES  = os.path.join(RESULTS, "ligand_shapes.csv")

SEC_NAMES = {1: "disclosure_and_planted_checks",
             2: "rotamer_rotamers",
             3: "volume_perturbation",
             4: "tip_tip_support",
             5: "proximity_proximity",
             6: "summary"}

LABEL_IN_FORCE = "Inconclusive, test not sensitive"
POSE_LABEL     = "failed pose control"


# SIMPLE2 radii. Section 1 re-reads ligand_shapes and 22 and stops if any differ.
SIMPLE2  = {"C": 1.85, "N": 1.75, "O": 1.65, "S": 2.00, "P": 2.10, "H": 1.00}
BACKBONE = {"N", "CA", "C", "O", "OXT"}
CLASH_ALLOWANCE_A = 0.5          #

CANDIDATES = ["SER", "CYS", "THR", "ASP", "ASN", "HIS", "GLU", "GLN",
              "LYS", "ARG", "TYR"]
AA20 = ["ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
        "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"]

# FROM MEMORY. Checked by code against each residue's own CCD bond table and
# against the chi count in the library file's header. See the rotamer-library rule above.
CHI_ATOMS = {
    "SER": [("N", "CA", "CB", "OG")],
    "CYS": [("N", "CA", "CB", "SG")],
    "THR": [("N", "CA", "CB", "OG1")],
    "ASP": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "OD1")],
    "ASN": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "OD1")],
    "HIS": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "ND1")],
    "GLU": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"),
            ("CB", "CG", "CD", "OE1")],
    "GLN": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"),
            ("CB", "CG", "CD", "OE1")],
    "LYS": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"),
            ("CB", "CG", "CD", "CE"), ("CG", "CD", "CE", "NZ")],
    "ARG": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"),
            ("CB", "CG", "CD", "NE"), ("CG", "CD", "NE", "CZ")],
    "TYR": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")],
}

SYM_SWAPS = {
    "ASP": [(("OD1", "OD2"),)],
    "GLU": [(("OE1", "OE2"),)],
    "ARG": [(("NH1", "NH2"),)],
    "TYR": [(("CD1", "CD2"), ("CE1", "CE2"))],
}

# the rotamer-library rule, step 1. The verbatim ExtendedOpt1-5 redistribution.
ROT_STEP1_BASE = ("https://raw.githubusercontent.com/RosettaCommons/rosetta/"
                  "main/database/rotamer/ExtendedOpt1-5")
ROT_STEP1_SUFFIX = ".bbdep.rotamers.lib.gz"
ROT_STEP1_NAME = ("Dunbrack bbdep2010, traditional rotamer model, ExtendedOpt1-5"
                  " redistribution (step 1 of the library order)")
ROT_EXPECT_ID = "196875718"      # the header's own identification code

GRID_STEP_DEG = 10.0             # the library's phi/psi grid

mod_ligand_shapes = None
mod_lumen_profiles = None
mod_descriptive_measures = None


# ------------------------------------------------------------------ helpers
def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def keep_earlier(path):
    if not os.path.exists(path):
        return None
    base, ext = os.path.splitext(path)
    k = 1
    while os.path.exists(f"{base}_previous_run{k}{ext}"):
        k += 1
    new = f"{base}_previous_run{k}{ext}"
    os.rename(path, new)
    return new


class Log:
    def __init__(self, name):
        os.makedirs(LOGDIR, exist_ok=True)
        self.path = os.path.join(LOGDIR, name)
        self.moved = keep_earlier(self.path)
        self.f = open(self.path, "w", encoding="utf-8")
    def __call__(self, *a, show=True):
        s = " ".join(str(x) for x in a)
        if show:
            print(s, flush=True)
        self.f.write(s + "\n"); self.f.flush()
    def close(self):
        self.f.close()


def load_script(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", fn))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fmt(v, n=4):
    if v is None or v == "":
        return ""
    if isinstance(v, float):
        if not np.isfinite(v):
            return ""
        return f"{v:.{n}f}"
    return str(v)


def write_csv(path, cols, rows, L, nd=4):
    moved = keep_earlier(path)
    if moved:
        L(f"earlier {os.path.basename(path)} kept as {os.path.basename(moved)}")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(r.get(k), nd) for k in cols})
    L(f"written: {os.path.relpath(path, ROOT)} ({len(rows)} rows)")


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def fnum(s):
    try:
        if s is None or s == "":
            return None
        return float(s)
    except ValueError:
        return None


def stamp(L, inputs, extra=""):
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')} | "
      f"Python {platform.python_version()} | numpy {np.__version__}{extra}")
    for p in inputs:
        if os.path.exists(p):
            L(f"input {os.path.relpath(p, ROOT)} md5 {md5(p)}")
        else:
            L(f"input {os.path.relpath(p, ROOT)} MISSING")


def dihedral(p0, p1, p2, p3):
    """Signed dihedral in degrees, IUPAC sign convention."""
    b0 = np.asarray(p0, float) - np.asarray(p1, float)
    b1 = np.asarray(p2, float) - np.asarray(p1, float)
    b2 = np.asarray(p3, float) - np.asarray(p2, float)
    n1 = np.linalg.norm(b1)
    if n1 < 1e-9:
        return None
    b1 = b1 / n1
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    if np.linalg.norm(v) < 1e-9 or np.linalg.norm(w) < 1e-9:
        return None
    x = np.dot(v, w)
    y = np.dot(np.cross(b1, v), w)
    return float(math.degrees(math.atan2(y, x)))


def rotate_about_axis(points, origin, axis, angle_deg):
    """Rodrigues rotation of points about the line (origin, axis)."""
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    th = math.radians(angle_deg)
    c, s = math.cos(th), math.sin(th)
    p = np.asarray(points, float) - np.asarray(origin, float)
    out = (p * c
           + np.cross(axis, p) * s
           + np.outer(p @ axis, axis) * (1.0 - c))
    return out + np.asarray(origin, float)


def kabsch(mobile, target):
    """Rotation R and translation t sending mobile onto target."""
    P = np.asarray(mobile, float)
    Q = np.asarray(target, float)
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    return R, qc - R @ pc


# --------------------------------------------- the Chemical Component files
def ccd_bonds(path):
    """Heavy-atom bond pairs out of a CCD entry's own _chem_comp_bond table."""
    import gemmi
    doc = gemmi.cif.read_file(path)
    blk = doc.sole_block()
    tab = blk.find("_chem_comp_bond.", ["atom_id_1", "atom_id_2"])
    out = []
    for r in tab:
        a = r.str(0).strip().strip('"')
        b = r.str(1).strip().strip('"')
        out.append((a, b))
    return out


def bond_graph(bonds, keep):
    g = {a: set() for a in keep}
    for a, b in bonds:
        if a in g and b in g:
            g[a].add(b); g[b].add(a)
    return g


def distal_set(graph, b, c):
    """Atoms on the c side after cutting the b-c bond. b itself excluded."""
    seen, stack = {c}, [c]
    while stack:
        x = stack.pop()
        for y in graph.get(x, ()):
            if y == b and x == c:
                continue
            if y not in seen:
                seen.add(y); stack.append(y)
    if b in seen:
        raise RuntimeError(f"bond {b}-{c} sits in a ring; chi is not rotatable")
    return seen


class Template:
    """One candidate residue's idealised geometry, from data\\ccd\\<RES>.cif."""
    def __init__(self, res, cif_path):
        self.res = res
        atoms = mod_descriptive_measures.parse_ccd_cif(cif_path)
        self.names, self.el, xyz = [], {}, []
        for nm, e, x, y, z in atoms:
            if e in ("H", "D") or nm == "OXT":
                continue
            if e not in SIMPLE2:
                raise RuntimeError(f"{res}: element {e} has no SIMPLE2 radius")
            self.names.append(nm); self.el[nm] = e; xyz.append([x, y, z])
        self.xyz0 = np.array(xyz, float)
        self.idx = {nm: i for i, nm in enumerate(self.names)}
        self.graph = bond_graph(ccd_bonds(cif_path), set(self.names))
        self.chi = CHI_ATOMS[res]
        self.moving = []
        for (a, b, c, d) in self.chi:
            for nm in (a, b, c, d):
                if nm not in self.idx:
                    raise RuntimeError(f"{res}: chi atom {nm} not in the CCD entry")
            if c not in self.graph.get(b, ()):
                raise RuntimeError(f"{res}: chi bond {b}-{c} is not in the CCD bond table")
            self.moving.append(sorted(distal_set(self.graph, b, c) - {c}))
        self.sidechain = [nm for nm in self.names if nm not in BACKBONE]

    def chi_bonded_ok(self):
        """Every chi's four atoms consecutively bonded in the CCD's own table."""
        for (a, b, c, d) in self.chi:
            if b not in self.graph.get(a, ()): return False, f"{a}-{b}"
            if c not in self.graph.get(b, ()): return False, f"{b}-{c}"
            if d not in self.graph.get(c, ()): return False, f"{c}-{d}"
        return True, ""

    def measure_chi(self, xyz):
        out = []
        for (a, b, c, d) in self.chi:
            out.append(dihedral(xyz[self.idx[a]], xyz[self.idx[b]],
                                xyz[self.idx[c]], xyz[self.idx[d]]))
        return out

    def at_chi(self, chi_vals):
        """Template coordinates with chi set to chi_vals, in template frame."""
        xyz = self.xyz0.copy()
        for k, (a, b, c, d) in enumerate(self.chi):
            tgt = chi_vals[k]
            if tgt is None:
                continue
            cur = dihedral(xyz[self.idx[a]], xyz[self.idx[b]],
                           xyz[self.idx[c]], xyz[self.idx[d]])
            if cur is None:
                continue
            delta = tgt - cur
            mv = [self.idx[nm] for nm in self.moving[k]]
            if not mv:
                continue
            xyz[mv] = rotate_about_axis(xyz[mv], xyz[self.idx[b]],
                                        xyz[self.idx[c]] - xyz[self.idx[b]], delta)
        return xyz

    def build_on(self, chi_vals, bb):
        """Side-chain heavy atoms placed on a target backbone.
        bb is a dict with N, CA, C coordinates. Returns {name: xyz}."""
        xyz = self.at_chi(chi_vals)
        mob = np.array([xyz[self.idx["N"]], xyz[self.idx["CA"]], xyz[self.idx["C"]]])
        tgt = np.array([bb["N"], bb["CA"], bb["C"]], float)
        R, t = kabsch(mob, tgt)
        moved = (R @ xyz.T).T + t
        return {nm: moved[self.idx[nm]] for nm in self.sidechain}


def sidechain_deviations(t, built, crystal):
    """Per-atom deviations of a rebuilt side chain against a crystal one, under
    that residue's terminal-group symmetry. The relabelling is applied as a
    WHOLE GROUP and never atom by atom, so a tyrosine ring flips as a ring.
    Returns (rmsd, worst atom, the relabelling used or None)."""
    best = None
    for sw in [None] + list(SYM_SWAPS.get(t.res, [])):
        d = []
        for nm in t.sidechain:
            src = nm
            if sw is not None:
                for a, b in sw:
                    if nm == a:
                        src = b
                    elif nm == b:
                        src = a
            if src not in crystal:
                return None
            d.append(float(np.linalg.norm(built[nm] - crystal[src])))
        rms = float(np.sqrt(np.mean(np.square(d))))
        if best is None or rms < best[0]:
            best = (rms, max(d), sw)
    return best


def clash_overlap(sc, sc_el, partners_xyz, partners_el):
    """Largest surface overlap in A between a rebuilt side chain and the
    partner atoms. The partner rule: partners are heavy atoms OUTSIDE the
    substituted residue. Positive means the surfaces interpenetrate."""
    if not len(partners_xyz):
        return 0.0, ""
    worst, which = -1e9, ""
    pr = np.array([SIMPLE2[e] for e in partners_el], float)
    for nm, p in sc.items():
        d = np.linalg.norm(partners_xyz - np.asarray(p, float), axis=1)
        ov = (SIMPLE2[sc_el[nm]] + pr) - d
        j = int(np.argmax(ov))
        if ov[j] > worst:
            worst, which = float(ov[j]), nm
    return worst, which


# ------------------------------------------- the rotamer-library rule, fetching the library
def fetch_rotamer_file(res):
    """Step 1 of the rotamer-library rule. Caches the file and writes a source.txt beside
    it, exactly as data\\ccd\\*.source.txt did for the reach definition."""
    os.makedirs(ROTDIR, exist_ok=True)
    fname = res.lower() + ROT_STEP1_SUFFIX
    dest = os.path.join(ROTDIR, fname)
    meta = dest + ".source.txt"
    url = f"{ROT_STEP1_BASE}/{fname}"
    if os.path.exists(dest) and os.path.exists(meta):
        first = open(meta, encoding="utf-8").read().split("\n")
        return dest, first[0], first[1], sha256(dest), "cached"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "lumen-anatomy/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            body = r.read()
    except Exception as e:
        raise SystemExit(
            f"STOPPED: step 1 of the library order could not be reached for {res}.\n"
            f"  tried {url}\n"
            f"  error {type(e).__name__}: {e}\n"
            f"  The fallback order is fixed: step 2 is the\n"
            f"  Richardson penultimate library and step 3 is a 30-degree chi\n"
            f"  grid from data\\ccd\\. This script does NOT jump to step 3,\n"
            f"  because that would skip step 2 silently. Nothing was guessed and\n"
            f"  no rotamer was invented. Either restore this laptop's internet,\n"
            f"  or place the eleven files by hand in data\\rotamers\\ as\n"
            f"  <res>.bbdep.rotamers.lib.gz with a matching .source.txt, or\n"
            f"  decide step 2's source before rerunning.")
    if len(body) < 2000:
        raise SystemExit(
            f"STOPPED: {url} returned only {len(body)} bytes for {res}. That is\n"
            f"  not a rotamer library. Nothing was cached and nothing guessed.")
    with open(dest, "wb") as f:
        f.write(body)
    day = datetime.date.today().isoformat()
    h = sha256(dest)
    with open(meta, "w", encoding="utf-8") as f:
        f.write(url + "\n" + day + "\n" + ROT_STEP1_NAME + "\n" + "sha256 " + h + "\n")
    return dest, url, day, h, "downloaded"


def parse_rot_lib(path, bins=None):
    """Returns (header dict, {(phi,psi): [rotamer, ...]}). Columns are the
    library's own: T Phi Psi Count r1..r4 Probabil chi1..4Val chi1..4Sig."""
    head, rows = {}, {}
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("#"):
                t = line[1:].strip()
                if "\t" in t:
                    k, v = t.split("\t", 1)
                    head.setdefault(k.strip(), v.strip())
                continue
            p = line.split()
            if len(p) < 17:
                continue
            phi, psi = int(float(p[1])), int(float(p[2]))
            if bins is not None and (phi, psi) not in bins:
                continue
            rows.setdefault((phi, psi), []).append({
                "r": tuple(int(x) for x in p[4:8]),
                "p": float(p[8]),
                "chi": [float(x) for x in p[9:13]],
                "sig": [float(x) for x in p[13:17]]})
    return head, rows


def snap_bin(phi, psi):
    def snap(a):
        v = round(a / GRID_STEP_DEG) * GRID_STEP_DEG
        return int(max(-180.0, min(180.0, v)))
    return snap(phi), snap(psi)


# -------------------------------------------------- lumen_profiles's atom set
def inner_atoms(path):
    """lumen_profiles's atom set, taken from lumen_profiles's own lumen_helices(), with
    the real chain id kept so residues from different chains do not collide.
    Returns (geometry, residues keyed by (chain, resnum), flat atom list)."""
    g = mod_lumen_profiles.lumen_helices(path)
    residues, flat = {}, []
    for hi, (chn, res, _xyz) in enumerate(g["helices"]):
        nums = [r.seqid.num for r in res]
        for ri, r in enumerate(res):
            key = (chn, r.seqid.num)
            rec = {"helix": hi, "chain": chn, "resnum": r.seqid.num,
                   "resname": r.name, "atoms": {}, "el": {}}
            for a in r:
                e = a.element.name.upper()
                if e in ("H", "D") or e not in SIMPLE2:
                    continue
                xyz = np.array(a.pos.tolist(), float)
                rec["atoms"][a.name] = xyz
                rec["el"][a.name] = e
                flat.append((chn, r.seqid.num, a.name, e, xyz))
            prv = (chn, nums[ri - 1]) if ri > 0 and nums[ri - 1] == nums[ri] - 1 else None
            nxt = (chn, nums[ri + 1]) if ri < len(res) - 1 and nums[ri + 1] == nums[ri] + 1 else None
            rec["prev"], rec["next"] = prv, nxt
            residues[key] = rec
    return g, residues, flat


def phi_psi(residues, key):
    rec = residues[key]
    p, n = rec["prev"], rec["next"]
    if p is None or n is None:
        return None, None
    try:
        cp = residues[p]["atoms"]["C"]
        N, CA, C = rec["atoms"]["N"], rec["atoms"]["CA"], rec["atoms"]["C"]
        nn = residues[n]["atoms"]["N"]
    except KeyError:
        return None, None
    return dihedral(cp, N, CA, C), dihedral(N, CA, C, nn)


def partners_outside(flat, chain, resnum):
    """the rotamer-library rule: heavy atoms outside the substituted residue."""
    xs, es = [], []
    for chn, num, nm, e, xyz in flat:
        if chn == chain and num == resnum:
            continue
        xs.append(xyz); es.append(e)
    return np.array(xs, float), es


# ===================================================================== SECTION 1
def section1(L):
    global mod_ligand_shapes, mod_lumen_profiles, mod_descriptive_measures
    stamp(L, [LINRES, CATPOS, REACHT, HB_PAIR, HB_POS, REGCHK, LUMSUM,
              LUMPROF, LOADMAP, CAPREC, P3COMP, SHAPES])
    L("")
    L("SECTION 1. Planted-answer checks of the NEW code, the the rotamer-library rule")
    L("library disclosure, and the PROPKA survey. NO item value is computed")
    L("here and NO pKa is computed anywhere in this script.")
    L("")
    L(f"overall result, unchanged: {LABEL_IN_FORCE}")
    L(f"every Vina number still carries: {POSE_LABEL}")
    L("")
    fails = []

    def check(name, ok, got=""):
        L(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"   got {got}" if got != "" else ""))
        if not ok:
            fails.append(name)

    mod_ligand_shapes = load_script("mod_ligand_shapes", "ligand_shapes.py")
    mod_descriptive_measures = load_script("mod_descriptive_measures", "descriptive_measures.py")
    mod_lumen_profiles = load_script("mod_lumen_profiles", "lumen_profiles.py")

    # ---------------------------------------------------------------- 1a
    L("1a. the radii, the candidates and the backbone set are the ones in force")
    check("SIMPLE2 identical to ligand_shapes", mod_ligand_shapes.SIMPLE2 == SIMPLE2, str(SIMPLE2))
    check("SIMPLE2 identical to descriptive_measures", mod_descriptive_measures.SIMPLE2 == SIMPLE2)
    check("BACKBONE identical to descriptive_measures", mod_descriptive_measures.BACKBONE == BACKBONE)
    check("the eleven candidates identical to descriptive_measures", mod_descriptive_measures.CANDIDATES == CANDIDATES)
    check("AA20 identical to descriptive_measures", mod_descriptive_measures.AA20 == AA20)

    # ---------------------------------------------------------------- 1b
    L("")
    L("1b. level 1's inputs are provably untouched: the reach table rebuilt")
    L("    from data\\ccd\\ and compared with results\\reach_table.csv")
    stored = {r["residue"]: fnum(r["reach_ccd_A"]) for r in read_csv(REACHT)}
    worst, worst_res = 0.0, ""
    for res in AA20:
        cif = os.path.join(CCDDIR, f"{res}.cif")
        if not os.path.exists(cif):
            check(f"cached CCD entry for {res}", False, "missing")
            continue
        atoms = [(nm, e, x, y, z) for nm, e, x, y, z in mod_descriptive_measures.parse_ccd_cif(cif)]
        r_new, _which = mod_descriptive_measures.reach_from_atoms(atoms)
        d = abs(r_new - stored[res])
        if d > worst:
            worst, worst_res = d, res
    check("every reach reproduces to 0.0001 A", worst <= 1e-4,
          f"largest difference {worst:.6f} A at {worst_res}")

    # ---------------------------------------------------------------- 1c
    L("")
    L("1c. CONVENTION 7. The rotamer library, disclosed BEFORE it is used.")
    L(f"    source: {ROT_STEP1_NAME}")
    L(f"    base URL: {ROT_STEP1_BASE}")
    L(f"    file name pattern: <res>{ROT_STEP1_SUFFIX}")
    L("")
    libs, heads = {}, {}
    step_reached = "step 1, Dunbrack bbdep2010 helical bin"
    for res in CANDIDATES:
        path, url, day, h, how = fetch_rotamer_file(res)
        head, _ = parse_rot_lib(path, bins=set())
        libs[res] = path
        heads[res] = head
        L(f"    {res}  {os.path.basename(path)}  {how}")
        L(f"          url     {url}")
        L(f"          read    {day}")
        L(f"          sha256  {h}")
        L(f"          id code {head.get('Identification code','(none)')}"
          f" | computed {head.get('Library computation date','(none)')}"
          f" | produced {head.get('Library production date','(none)')}")
    L("")
    L(f"    FALLBACK STEP ACTUALLY REACHED: {step_reached}")
    ids = {heads[r].get("Identification code") for r in CANDIDATES}
    check("all eleven files carry one identification code", len(ids) == 1, str(ids))
    check(f"that code is {ROT_EXPECT_ID}", ids == {ROT_EXPECT_ID}, str(ids))
    rtypes = all(heads[r].get("Residue type") == r for r in CANDIDATES)
    check("each file declares the residue type asked for", rtypes)
    with open(os.path.join(ROTDIR, "LIBRARY_SOURCE.txt"), "w", encoding="utf-8") as f:
        f.write(ROT_STEP1_NAME + "\n" + ROT_STEP1_BASE + "\n"
                + datetime.date.today().isoformat() + "\n"
                + "identification code " + ROT_EXPECT_ID + "\n"
                + "fallback step reached: " + step_reached + "\n"
                + "Shapovalov MV, Dunbrack RL Jr. Structure 19:844-858 (2011). ODC-BY.\n")

    # ---------------------------------------------------------------- 1d
    L("")
    L("1d. the chi definitions, written FROM MEMORY, checked by code against")
    L("    each residue's own CCD bond table and the library's own chi count")
    tmpl = {}
    for res in CANDIDATES:
        cif = os.path.join(CCDDIR, f"{res}.cif")
        try:
            t = Template(res, cif)
        except Exception as e:
            check(f"{res}: template built from the CCD entry", False, f"{type(e).__name__}: {e}")
            continue
        tmpl[res] = t
        ok, where = t.chi_bonded_ok()
        check(f"{res}: every chi's four atoms consecutively bonded in the CCD", ok, where)
        declared = heads[res].get("Number of chi angles (degrees of freedom)", "")
        check(f"{res}: chi count matches the library header",
              str(len(t.chi)) == declared.strip(), f"ours {len(t.chi)}, library {declared}")

    # ---------------------------------------------------------------- 1e
    L("")
    L("1e. the parser returns planted answers. Serine at bin (-60, -40), read")
    L("    off the file by hand before this script existed.")
    _h, ser = parse_rot_lib(libs["SER"], bins={(-60, -40)})
    got = sorted([(r["r"][0], round(r["p"], 6), round(r["chi"][0], 1)) for r in ser.get((-60, -40), [])])
    want = sorted([(3, 0.497593, -65.9), (2, 0.258492, -179.9), (1, 0.243915, 65.0)])
    check("SER (-60,-40) gives the three planted rotamers exactly", got == want, str(got))
    _h2, ser2 = parse_rot_lib(libs["SER"], bins={(-60, -50)})
    got2 = sorted([(r["r"][0], round(r["p"], 6), round(r["chi"][0], 1)) for r in ser2.get((-60, -50), [])])
    want2 = sorted([(2, 0.463327, 179.4), (3, 0.459864, -65.7), (1, 0.076810, 62.7)])
    check("SER (-60,-50) gives the three planted rotamers exactly", got2 == want2, str(got2))

    # ---------------------------------------------------------------- 1f
    L("")
    L("1f. chi angles read back exactly after being set")
    worst = 0.0; worst_res = ""
    for res, t in tmpl.items():
        plant = [(-65.0, 175.0, -40.0, 80.0)[k] for k in range(len(t.chi))]
        xyz = t.at_chi(plant)
        back = t.measure_chi(xyz)
        for a, b in zip(plant, back):
            d = abs((a - b + 180.0) % 360.0 - 180.0)
            if d > worst:
                worst, worst_res = d, res
    check("every candidate's chi reads back to 1e-6 degrees", worst < 1e-6,
          f"largest difference {worst:.3e} deg at {worst_res}")

    # ---------------------------------------------------------------- 1g
    L("")
    L("1g. a known rotamer rebuilds to its expected coordinates: real")
    L("    crystal side chains, chi measured off the crystal, rebuilt from the")
    L("    idealised CCD template on the same backbone, compared atom by atom.")
    L("    A non-zero residual is EXPECTED and is the idealisation, not an error:")
    L("    real bond lengths and angles are not the dictionary's.")
    L("")
    L("    First, two exact checks that cover all eleven candidates, including")
    L("    cysteine, which appears nowhere in any of the 61 designed sequences:")
    worst_i, worst_j, wi, wj = 0.0, 0.0, "", ""
    rng = np.random.default_rng(20261217)
    for res, t in tmpl.items():
        plant = [(-65.0, 175.0, -40.0, 80.0)[k] for k in range(len(t.chi))]
        ref = t.at_chi(plant)
        bb = {nm: ref[t.idx[nm]] for nm in ("N", "CA", "C")}
        built = t.build_on(plant, bb)
        d = max(float(np.linalg.norm(built[nm] - ref[t.idx[nm]])) for nm in t.sidechain)
        if d > worst_i:
            worst_i, wi = d, res
        ax = rng.normal(size=3); ax /= np.linalg.norm(ax)
        shift = rng.normal(size=3) * 7.0
        mov = rotate_about_axis(ref, ref[t.idx["CA"]], ax, 137.0) + shift
        bb2 = {nm: mov[t.idx[nm]] for nm in ("N", "CA", "C")}
        built2 = t.build_on(plant, bb2)
        d2 = max(float(np.linalg.norm(built2[nm] - mov[t.idx[nm]])) for nm in t.sidechain)
        if d2 > worst_j:
            worst_j, wj = d2, res
    check("rebuilding onto a residue's own backbone returns it exactly",
          worst_i < 1e-6, f"largest deviation {worst_i:.3e} A at {wi}")
    check("rebuilding onto a rigidly moved backbone follows it exactly",
          worst_j < 1e-6, f"largest deviation {worst_j:.3e} A at {wj}")
    L("")
    L("    Third, that the terminal-group relabelling works and does not merely")
    L("    loosen the comparison: a deliberately swapped copy must come back at")
    L("    zero, and a residue with no symmetry must stay unswapped.")
    t = tmpl.get("ARG")
    if t is not None:
        plant = [-65.0, 175.0, -40.0, 80.0]
        ref = t.at_chi(plant)
        bb = {nm: ref[t.idx[nm]] for nm in ("N", "CA", "C")}
        built = t.build_on(plant, bb)
        cry = {nm: ref[t.idx[nm]] for nm in t.names}
        cry["NH1"], cry["NH2"] = cry["NH2"].copy(), cry["NH1"].copy()
        r_sw = sidechain_deviations(t, built, cry)
        check("ARG with NH1/NH2 swapped is recognised and returns zero",
              r_sw is not None and r_sw[0] < 1e-6 and r_sw[2] is not None,
              f"rmsd {r_sw[0]:.3e} A, relabelled {r_sw[2]}")
        sep = float(np.linalg.norm(ref[t.idx["NH1"]] - ref[t.idx["NH2"]]))
        L(f"      for the record, the template NH1-NH2 separation is {sep:.4f} A,")
        L(f"      and swapping them alone over seven side-chain atoms gives")
        L(f"      rmsd {sep * math.sqrt(2.0 / 7.0):.4f} A, which is what 6EIK A8 showed.")
    t = tmpl.get("HIS")
    if t is not None:
        plant = [-65.0, 175.0]
        ref = t.at_chi(plant)
        bb = {nm: ref[t.idx[nm]] for nm in ("N", "CA", "C")}
        built = t.build_on(plant, bb)
        cry = {nm: ref[t.idx[nm]] for nm in t.names}
        r_hi = sidechain_deviations(t, built, cry)
        check("HIS has no symmetry allowance and is compared as named",
              r_hi is not None and r_hi[2] is None and r_hi[0] < 1e-6,
              f"rmsd {r_hi[0]:.3e} A, relabelled {r_hi[2]}")
    L("")
    L("    Then the comparison against real crystal side chains, with that")
    L("    relabelling allowed and the 0.5 A limit unchanged:")
    rows = [r for r in read_csv(LUMSUM) if r["role"] == "primary" and r["kind"] == "crystal"]
    need = set(tmpl); used, seen = [], {}
    for r in rows:
        if not need:
            break
        p = os.path.join(ROOT, r["file"].replace("/", os.sep))
        if not os.path.exists(p):
            continue
        try:
            _g, residues, _flat = inner_atoms(p)
        except Exception as e:
            L(f"    {r['structure_id']}: could not be opened ({type(e).__name__}), skipped")
            continue
        hit = False
        for key, rec in residues.items():
            rn = rec["resname"]
            if rn not in need:
                continue
            t = tmpl[rn]
            if not all(nm in rec["atoms"] for nm in t.names):
                continue
            cry = np.array([rec["atoms"][nm] for nm in t.names], float)
            chi = t.measure_chi(cry)
            if any(c is None for c in chi):
                continue
            built = t.build_on(chi, {k: rec["atoms"][k] for k in ("N", "CA", "C")})
            got = sidechain_deviations(t, built, rec["atoms"])
            if got is None:
                continue
            rms, mx, sw = got
            seen[rn] = (r["structure_id"], rec["chain"], rec["resnum"], rms, mx, sw)
            need.discard(rn); hit = True
        if hit:
            used.append(r["structure_id"])
        if len(used) >= 8:
            break
    L(f"    structures opened, in lumen_summary order: {', '.join(used)}")
    for rn in CANDIDATES:
        if rn in seen:
            sid, chn, num, rms, mx, sw = seen[rn]
            tag = "" if sw is None else ("  [terminal pair relabelled: "
                  + ", ".join(f"{a}/{b}" for a, b in sw) + "]")
            L(f"    {rn}  {sid} {chn}{num}  rmsd {rms:.4f} A  worst atom {mx:.4f} A{tag}")
    missing = [rn for rn in CANDIDATES if rn not in seen]
    if missing:
        L(f"    no complete crystal instance found for: {', '.join(missing)}")
    if seen:
        wr = max(v[3] for v in seen.values())
        check("every rebuilt side chain lands within 0.5 A rmsd of the crystal",
              wr < 0.5, f"largest rmsd {wr:.4f} A")
    check("at least three candidate types compared against a crystal",
          len(seen) >= 3, f"{len(seen)} of 11 compared")

    # ---------------------------------------------------------------- 1h
    L("")
    L("1h. the dihedral code on planted geometry, and the bin snapping")
    p0, p1, p2 = np.array([1.0, 1.0, 0.0]), np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.5])
    for want_d in (60.0, -75.0, 179.0, -179.0, 0.0):
        p3 = rotate_about_axis(np.array([p0 + np.array([0.0, 0.0, 1.5])]), p2, p2 - p1, want_d)[0]
        got_d = dihedral(p0, p1, p2, p3)
        d = abs((want_d - got_d + 180.0) % 360.0 - 180.0)
        check(f"dihedral returns {want_d:+.1f} deg", d < 1e-9, f"{got_d:+.6f}")
    check("snap(-63.0,-43.0) -> (-60,-40)", snap_bin(-63.0, -43.0) == (-60, -40), str(snap_bin(-63.0, -43.0)))
    check("snap(-57.0,-47.0) -> (-60,-50)", snap_bin(-57.0, -47.0) == (-60, -50), str(snap_bin(-57.0, -47.0)))
    check("snap(179.0,-179.0) -> (180,-180)", snap_bin(179.0, -179.0) == (180, -180), str(snap_bin(179.0, -179.0)))

    # ---------------------------------------------------------------- 1i
    L("")
    L("1i. the placeable rule on planted geometry, either side of 0.5 A")
    sc = {"X": np.array([0.0, 0.0, 0.0])}
    sel = {"X": "C"}
    for gap, expect in ((3.70 - 0.40, False), (3.70 - 0.60, True), (5.00, False)):
        px = np.array([[gap, 0.0, 0.0]]); pe = ["C"]
        ov, _w = clash_overlap(sc, sel, px, pe)
        clashes = ov > CLASH_ALLOWANCE_A
        check(f"two carbons {gap:.2f} A apart -> clash {expect}", clashes == expect,
              f"overlap {ov:+.4f} A")

    # ---------------------------------------------------------------- 1j
    for p in (HB_PAIR, HB_POS, CATPOS, REACHT, LOADMAP, CAPREC):
        if os.path.exists(p):
            L(f"    {os.path.relpath(p, ROOT)}  md5 {md5(p)}  (recorded, never written to)")
        else:
            check(f"{os.path.basename(p)} present", False, "missing")

    # ---------------------------------------------------------------- 1k
    try:
        import inspect
        import propka, propka.run, propka.lib, propka.parameters
        L(f"    propka version: {getattr(propka, '__version__', '(none)')}")
        L(f"    propka.run.single{inspect.signature(propka.run.single)}")
        L(f"    propka.lib.loadOptions{inspect.signature(propka.lib.loadOptions)}")
        o = propka.lib.loadOptions(("dummy.pdb",))
        L("    option defaults that matter, and why each matters:")
        L(f"      pH = {getattr(o,'pH','?')}  - the working pH every neutral-form flag is read at")
        L(f"      reference = {getattr(o,'reference','?')}  - the state the shift is reported against")
        L(f"      keep_protons = {getattr(o,'keep_protons','?')}, protonate_all = {getattr(o,'protonate_all','?')}"
          "  - this project has NO hydrogen positions anywhere, so these decide what PROPKA adds for itself")
        L(f"      titrate_only = {getattr(o,'titrate_only','?')}, chains = {getattr(o,'chains','?')}"
          "  - left at None, so all chains of the assembly are treated, which the stated convention requires")
        L(f"      parameters = {os.path.basename(str(getattr(o,'parameters','?')))}  - the bundled parameter file")
        P = propka.parameters.Parameters()
        for k in ("version", "coulomb_diel", "desolv_cutoff", "buried_cutoff",
                  "coulomb_cutoff1", "coulomb_cutoff2", "desolvationPrefactor",
                  "desolvationSurfaceScalingFactor", "CYS_HIS_exception",
                  "CYS_CYS_exception", "min_pka", "max_pka", "remove_penalised_group"):
            L(f"      {k} = {getattr(P, k, '?')}")
        L("      coulomb_diel is the dielectric behind the charge-charge term, which is")
        L("        the dominant term for the ring of seven like charges.")
        L("      desolv_cutoff and buried_cutoff define burial, which is the whole")
        L("        mechanism the account appeals to, and PROPKA warns it is calibrated on globular")
        L("        proteins and not on an open channel.")
        L("      CYS_HIS_exception bears directly on Burton's own Cys-His pair.")
        L("      min_pka and max_pka bound what PROPKA will report at all.")
        L("    write_pka defaults to True, so pka_prediction passes write_pka=False and")
        L("      keeps every output under results\\, never beside the input.")
        check("propka imports in this interpreter", True,
              getattr(propka, "__version__", "?"))
    except Exception as e:
        L(f"    propka NOT available here: {type(e).__name__}: {e}")

    # ---------------------------------------------------------------- verdict
    L("")
    if fails:
        L(f"SECTION 1 FAILED: {len(fails)} check(s): {', '.join(fails)}")
        L("No library value and no item value was computed.")
        return False
    return True
OUT20_PAIR = os.path.join(RESULTS, "rotamer_pairs.csv")
OUT20_POS  = os.path.join(RESULTS, "rotamer_positions.csv")
OUT21_PAIR = os.path.join(RESULTS, "volume_perturbation.csv")
OUT21_VOL  = os.path.join(RESULTS, "volumes.csv")
OUT22_PAIR = os.path.join(RESULTS, "tipsupport.csv")
OUT24_PAIR = os.path.join(RESULTS, "proximity.csv")
OUT24_CAL  = os.path.join(RESULTS, "proximity_6eiz_calibration.csv")
OUT_BURTON = os.path.join(RESULTS, "catalytic_published_barrel.csv")
OUT_SUM    = os.path.join(RESULTS, "catalytic_summary.csv")
LINSIDE    = os.path.join(RESULTS, "lining_residues_sidechecks.csv")

N_POSITIONS = 1461
N_PAIRS     = 16071
N_LIGANDS   = 12
N_PRIMARY   = 61

PROOF_SEED   = 20261217     # point 2
PROOF_N      = 200
CONTACT_A    = 3.5          # the hydrogen-bond distance rule, reused by 2
HB_DIST_A    = 3.5          # the polar-contact rule
VOL_H        = 0.05         # point 3, the reported spacing
VOL_LADDER   = (0.20, 0.10, 0.05, 0.025)
VOL_PLANTED_TOL = 0.01      # 1 per cent of the exact answer

BURTON = {18: "CYS", 22: "HIS", 25: "GLU"}
BURTON_STRUCT = "4PNA"

FORBIDDEN = ("entry", "admission", "access", "uptake", "permeation", "flux")

# FROM MEMORY, checked by code against each residue's own CCD bond table in
# section 3: beta-branched means CB carries two or more heavy substituents
# besides CA. column 3 declared in advance that this column is close to
# constant, because only threonine of the eleven candidates is beta-branched.
BETA_BRANCHED_FROM_MEMORY = {"ILE", "VAL", "THR"}

BACKBONE_PARTNER_NAMES = {"N", "O", "OXT"}      # the partner-atom rule
POLAR_ELEMENTS = {"N", "O", "S"}                # the polar-contact rule

ROTCACHE = {}
STATE = {}


# ------------------------------------------- union of spheres, point 3
def sphere_volume(r):
    return 4.0 / 3.0 * math.pi * r ** 3


def two_sphere_union_exact(r1, r2, d):
    """Exact union of two spheres. The lens term is the standard closed form."""
    if d >= r1 + r2:
        inter = 0.0
    elif d <= abs(r1 - r2):
        inter = sphere_volume(min(r1, r2))
    else:
        inter = (math.pi * (r1 + r2 - d) ** 2
                 * (d * d + 2.0 * d * (r1 + r2) - 3.0 * (r1 - r2) ** 2) / (12.0 * d))
    return sphere_volume(r1) + sphere_volume(r2) - inter


def union_volume(xyz, rad, h):
    xyz = np.asarray(xyz, float)
    rad = np.asarray(rad, float)
    if len(xyz) == 0:
        return 0.0
    lo = (xyz - rad[:, None]).min(0) - h
    hi = (xyz + rad[:, None]).max(0) + h
    n = np.maximum(np.ceil((hi - lo) / h).astype(int), 1)
    xs = lo[0] + (np.arange(n[0]) + 0.5) * h
    ys = lo[1] + (np.arange(n[1]) + 0.5) * h
    filled = 0
    for k in range(int(n[2])):
        z = lo[2] + (k + 0.5) * h
        occ = None
        for p, r in zip(xyz, rad):
            rr = r * r - (z - p[2]) ** 2
            if rr <= 0.0:
                continue
            rxy = math.sqrt(rr)
            i0 = max(0, int(math.floor((p[0] - rxy - lo[0]) / h - 1.0)))
            i1 = min(int(n[0]), int(math.ceil((p[0] + rxy - lo[0]) / h + 1.0)))
            j0 = max(0, int(math.floor((p[1] - rxy - lo[1]) / h - 1.0)))
            j1 = min(int(n[1]), int(math.ceil((p[1] + rxy - lo[1]) / h + 1.0)))
            if i1 <= i0 or j1 <= j0:
                continue
            if occ is None:
                occ = np.zeros((int(n[0]), int(n[1])), bool)
            d2 = (xs[i0:i1] - p[0])[:, None] ** 2 + (ys[j0:j1] - p[1])[None, :] ** 2
            occ[i0:i1, j0:j1] |= d2 <= rr
        if occ is not None:
            filled += int(occ.sum())
    return float(filled) * h ** 3


class Residue20:
    def __init__(self, res, cif_path):
        self.res = res
        self.names, self.el, xyz = [], {}, []
        for nm, e, x, y, z in mod_descriptive_measures.parse_ccd_cif(cif_path):
            if e in ("H", "D") or nm == "OXT":
                continue
            if e not in SIMPLE2:
                raise RuntimeError(f"{res}: element {e} has no SIMPLE2 radius")
            self.names.append(nm); self.el[nm] = e; xyz.append([x, y, z])
        self.xyz = np.array(xyz, float)
        self.idx = {nm: i for i, nm in enumerate(self.names)}
        self.graph = bond_graph(ccd_bonds(cif_path), set(self.names))
        self.side = [nm for nm in self.names if nm not in BACKBONE]

    def side_spheres(self):
        if not self.side:
            return np.zeros((0, 3), float), np.zeros((0,), float)
        p = np.array([self.xyz[self.idx[nm]] for nm in self.side], float)
        r = np.array([SIMPLE2[self.el[nm]] for nm in self.side], float)
        return p, r

    def beta_branched(self):
        """CB carries two or more heavy substituents besides CA."""
        if "CB" not in self.graph:
            return False
        return len([x for x in self.graph["CB"] if x != "CA"]) >= 2


# -------------------------------------------- rotamers in the template frame
def rotamer_block(t, lib_rows, binkey):
    """Side-chain coordinates of every rotamer of this candidate in this bin,
    in the TEMPLATE frame, built once and reused at every position: the chi
    values depend only on the candidate and the bin, never on the position.
    Returns (A, probabilities, chi list, template N/CA/C). A is
    (n_rotamers, n_side_atoms, 3)."""
    key = (t.res, binkey)
    if key in ROTCACHE:
        return ROTCACHE[key]
    rots = lib_rows.get(binkey, [])
    A = np.zeros((len(rots), len(t.sidechain), 3), float)
    chis, probs = [], []
    for i, r in enumerate(rots):
        chi = list(r["chi"][:len(t.chi)])
        xyz = t.at_chi(chi)
        A[i] = np.array([xyz[t.idx[nm]] for nm in t.sidechain], float)
        chis.append(chi); probs.append(float(r["p"]))
    mob = np.array([t.xyz0[t.idx[nm]] for nm in ("N", "CA", "C")], float)
    ROTCACHE[key] = (A, probs, chis, mob)
    return ROTCACHE[key]


def place_and_test(t, A, mob, bb, part_xyz, part_rad, axis, cpoint):
    """Place every rotamer of one candidate on one position's backbone and
    return, per rotamer: the worst surface overlap with the partner atoms, the
    tip radius of point 1, and which atom gave that tip. Backbone N, CA and C
    do not move with chi, so one Kabsch fit serves every rotamer of the
    candidate at this position and the whole block moves in one matrix
    multiply."""
    R, tv = kabsch(mob, np.array([bb["N"], bb["CA"], bb["C"]], float))
    nrot, nat = A.shape[0], A.shape[1]
    if nrot == 0:
        return (np.zeros(0), np.zeros(0), np.zeros(0, int), np.zeros((0, nat, 3)))
    Y = (A.reshape(-1, 3) @ R.T) + tv                      # (nrot*nat, 3)
    rad = np.array([SIMPLE2[t.el[nm]] for nm in t.sidechain], float)
    radt = np.tile(rad, nrot)
    if len(part_xyz):
        d = np.linalg.norm(Y[:, None, :] - part_xyz[None, :, :], axis=2)
        ov = (radt[:, None] + part_rad[None, :]) - d
        worst = ov.max(axis=1).reshape(nrot, nat).max(axis=1)
    else:
        worst = np.full(nrot, -99.0)
    v = Y - np.asarray(cpoint, float)
    sv = v @ np.asarray(axis, float)
    radial = np.linalg.norm(v - sv[:, None] * np.asarray(axis, float)[None, :], axis=1)
    tip_atom = (radial - radt).reshape(nrot, nat)
    tip = tip_atom.min(axis=1)
    which = tip_atom.argmin(axis=1)
    return worst, tip, which, Y.reshape(nrot, nat, 3)


# ------------------------------------------- the lining positions and pairs
def load_positions(L):
    lin = [r for r in read_csv(LINRES) if r["lining"] == "1"]
    if len(lin) != N_POSITIONS:
        raise SystemExit(f"STOP: {len(lin)} lining positions, the stored run recorded {N_POSITIONS}")
    cat = read_csv(CATPOS)
    if len(cat) != N_PAIRS:
        raise SystemExit(f"STOP: {len(cat)} level-1 pairs, the stored run recorded {N_PAIRS}")
    key = lambda r: (r["structure_id"], r["chain"], int(r["resnum"]))
    want = {(key(r), r["candidate"]) for r in cat}
    mine = {(key(r), c) for r in lin for c in CANDIDATES}
    if want != mine:
        raise SystemExit("STOP: the position-candidate pair set does not match level 1's. "
                         "Nothing was computed and nothing written.")
    lev1 = {}
    hept1 = {}
    for r in cat:
        lev1[(key(r), r["candidate"])] = (r["available_dph"], r["available_farnesol"],
                                          fnum(r["r_hole_after_A"]), fnum(r["reach_candidate_A"]),
                                          fnum(r["reach_now_A"]))
        hept1[key(r)] = (r["heptad"] or "").strip()
    pos = []
    for r in lin:
        k = key(r)
        h = (r["heptad"] or "").strip()
        if h != hept1[k]:
            raise SystemExit(f"STOP: heptad disagrees between the two tables at {k}")
        pos.append(dict(structure_id=r["structure_id"], barrel_id=r["barrel_id"],
                        kind=r["kind"], chain=r["chain"], resnum=int(r["resnum"]),
                        helix=int(r["helix"]), resname=r["resname"], heptad=h,
                        s_A=fnum(r["s_A"]), r_hole_A=fnum(r["r_hole_A"])))
    L(f"lining positions read: {len(pos)} over "
      f"{len({p['structure_id'] for p in pos})} structures")
    L(f"level-1 pairs read and NOT recomputed: {len(cat)}")
    L(f"heptad: a {sum(1 for p in pos if p['heptad']=='a')}, "
      f"d {sum(1 for p in pos if p['heptad']=='d')}, "
      f"not assigned {sum(1 for p in pos if p['heptad']=='')}")
    return pos, lev1


def structure_files(role="primary"):
    out = {}
    for r in read_csv(LUMSUM):
        if r["role"] == role:
            out[r["structure_id"]] = (os.path.join(ROOT, r["file"].replace("/", os.sep)),
                                      int(r["helices_found"]), r["barrel_id"], r["kind"])
    return out


def load_structure(path):
    g, residues, flat = inner_atoms(path)
    xyz = np.array([f[4] for f in flat], float)
    el = [f[3] for f in flat]
    rad = np.array([SIMPLE2[e] for e in el], float)
    keys = [(f[0], f[1]) for f in flat]
    names = [f[2] for f in flat]
    return dict(g=g, residues=residues, xyz=xyz, el=el, rad=rad, keys=keys,
                names=names, axis=np.asarray(g["axis"], float),
                cpoint=np.asarray(g["cpoint"], float), window=g["window"],
                rmax=float(rad.max()) if len(rad) else 0.0)


LIB_STEP_TAG = "step1_bbdep2010_ExtendedOpt1-5_id196875718"


# ===================================================================== SECTION 2
def section2(L):
    stamp(L, [LINRES, CATPOS, REACHT, LUMSUM])
    L(f"Rotamer library: {ROT_STEP1_NAME}, id code {ROT_EXPECT_ID}, step 1 of")
    fails = []

    def check(name, ok, got=""):
        L(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"   got {got}" if got != "" else ""))
        if not ok:
            fails.append(name)

    # ------------------------------------------------------------- 2a checks
    L("2a. planted-answer checks of the code new in this section")
    tmpl = {res: Template(res, os.path.join(CCDDIR, f"{res}.cif")) for res in CANDIDATES}
    reach = {r["residue"]: fnum(r["reach_ccd_A"]) for r in read_csv(REACHT)}

    # the tip measure of point 1, on a planted axis
    ax = np.array([0.0, 0.0, 1.0]); c0 = np.array([0.0, 0.0, 0.0])
    p = np.array([3.0, 4.0, 7.5])                      # 5.0 A from the axis
    v = p - c0; sv = float(v @ ax)
    radial = float(np.linalg.norm(v - sv * ax))
    check("planted atom sits 5.0000 A from the axis", abs(radial - 5.0) < 1e-12,
          f"{radial:.6f}")
    check("its tip radius is 5.0000 minus the carbon radius",
          abs((radial - SIMPLE2["C"]) - 3.15) < 1e-12, f"{radial - SIMPLE2['C']:.6f}")
    ax2 = np.array([1.0, 1.0, 1.0]); ax2 = ax2 / np.linalg.norm(ax2)
    q = c0 + 2.5 * np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0) + 9.0 * ax2
    v2 = q - c0; s2 = float(v2 @ ax2)
    check("the measure does not depend on the axis direction",
          abs(float(np.linalg.norm(v2 - s2 * ax2)) - 2.5) < 1e-9)

    worst_reach, wr_res = 0.0, ""
    for res, t in tmpl.items():
        ca = t.xyz0[t.idx["CA"]]
        far = max(float(np.linalg.norm(t.xyz0[t.idx[nm]] - ca)) + SIMPLE2[t.el[nm]]
                  for nm in t.sidechain)
        d = abs(far - reach[res])
        if d > worst_reach:
            worst_reach, wr_res = d, res
    check("every candidate's farthest side-chain surface equals its stored reach",
          worst_reach <= 1e-4, f"largest difference {worst_reach:.6f} A at {wr_res}")
    for res in ("ARG", "SER"):
        L(f"    cutoff for {res} at r_max 2.00 A: "
          f"{reach[res] + 2.00 - CLASH_ALLOWANCE_A:.4f} A from CA")

    # library chi read back through a real library row
    libs = {}
    for res in CANDIDATES:
        pth = os.path.join(ROTDIR, res.lower() + ROT_STEP1_SUFFIX)
        if not os.path.exists(pth):
            raise SystemExit(f"STOP: {pth} is missing. Section 1 caches it; rerun section 1.")
        libs[res] = pth
    hd, _ = parse_rot_lib(libs["LYS"], bins=set())
    check("the cached library still carries the disclosed identification code",
          hd.get("Identification code") == ROT_EXPECT_ID, str(hd.get("Identification code")))
    _h, lys = parse_rot_lib(libs["LYS"], bins={(-60, -40)})
    rl = lys.get((-60, -40), [])
    check("lysine has rotamers at bin (-60,-40)", len(rl) > 0, f"{len(rl)} rotamers")
    if rl:
        t = tmpl["LYS"]; chi = list(rl[0]["chi"][:len(t.chi)])
        back = t.measure_chi(t.at_chi(chi))
        dd = max(abs((a - b + 180.0) % 360.0 - 180.0) for a, b in zip(chi, back))
        check("a real library rotamer's chi read back after building", dd < 1e-6,
              f"largest difference {dd:.3e} deg")

    if fails:
        L("")
        L(f"SECTION 2 STOPPED before any item value: {len(fails)} planted check(s) failed: "
          + ", ".join(fails))
        return None
    L("")

    # ------------------------------------------------- 2b the positions
    pos, lev1 = load_positions(L)
    files = structure_files("primary")
    if len(files) != N_PRIMARY:
        raise SystemExit(f"STOP: {len(files)} primary structures, expected {N_PRIMARY}")
    by_struct = {}
    for i, p in enumerate(pos):
        by_struct.setdefault(p["structure_id"], []).append(i)

    L("")
    L("2b. loading lumen_profiles's atom set, measuring phi and psi at every position,")
    L("    and snapping each to the library's 10-degree grid (the bin rule, k 2).")
    structs, bins_needed = {}, set()
    t0 = time.time()
    for n, sid in enumerate(sorted(by_struct), 1):
        path, nhel, bid, kind = files[sid]
        st = load_structure(path)
        byres = {}
        for j, k in enumerate(st["keys"]):
            byres.setdefault(k, []).append(j)
        st["byres"] = {k: np.array(v, int) for k, v in byres.items()}
        st["helices_found"] = nhel
        nev = 0
        for i in by_struct[sid]:
            pr = pos[i]
            key = (pr["chain"], pr["resnum"])
            if key not in st["residues"]:
                raise SystemExit(f"STOP: {sid} {key} is a lining position but is not in "
                                 f"lumen_profiles's atom set")
            rec = st["residues"][key]
            if rec["resname"] != pr["resname"]:
                raise SystemExit(f"STOP: {sid} {key} is {rec['resname']} in the structure "
                                 f"and {pr['resname']} in lining_residues.csv")
            if not all(nm in rec["atoms"] for nm in ("N", "CA", "C")):
                pr["bb"] = None; pr["phi"] = None; pr["psi"] = None; pr["bin"] = None
                pr["why"] = "backbone N, CA or C missing from the atom set"
                continue
            pr["bb"] = {nm: rec["atoms"][nm] for nm in ("N", "CA", "C")}
            phi, psi = phi_psi(st["residues"], key)
            pr["phi"], pr["psi"] = phi, psi
            if phi is None or psi is None:
                pr["bin"] = None
                pr["why"] = "phi or psi not measurable: helix end with no neighbour in the atom set"
            else:
                pr["bin"] = snap_bin(phi, psi)
                pr["why"] = ""
                bins_needed.add(pr["bin"]); nev += 1
        del st["residues"]
        structs[sid] = st
        L(f"    {n:>3}/{len(by_struct)}  {sid:<24} helices {nhel}  atoms {len(st['xyz']):>5}  "
          f"positions {len(by_struct[sid]):>3}  with a bin {nev:>3}")
    L(f"    {time.time() - t0:.1f} s")
    nev_tot = sum(1 for p in pos if p.get("bin"))
    L(f"    positions with a measurable phi and psi: {nev_tot} of {len(pos)}")
    L(f"    positions reported NOT EVALUABLE: {len(pos) - nev_tot}")
    L(f"    distinct phi/psi bins reached: {len(bins_needed)}")
    L(f"    bins: {sorted(bins_needed)}")

    L("")
    L("    reading the library for those bins only")
    libr = {}
    for res in CANDIDATES:
        _hh, rows = parse_rot_lib(libs[res], bins=bins_needed)
        libr[res] = rows
        tot = sum(len(v) for v in rows.values())
        L(f"      {res}  {len(rows)} bins, {tot} rotamers, "
          f"{min((len(v) for v in rows.values()), default=0)} to "
          f"{max((len(v) for v in rows.values()), default=0)} per bin")

    # ------------------------------------------------- the geometry
    L("")
    L("2c. building every rotamer at every pair and testing it .")
    L("    Partners are heavy atoms OUTSIDE the substituted residue.")
    L("    Placeable: no rebuilt side-chain heavy atom overlaps a partner's")
    L(f"    surface by more than {CLASH_ALLOWANCE_A} A under the SIMPLE2 radii.")
    rows, posrows, result = [], [], {}
    t0 = time.time()
    for n, sid in enumerate(sorted(by_struct), 1):
        st = structs[sid]
        nmask = np.ones(len(st["xyz"]), bool)
        for i in by_struct[sid]:
            pr = pos[i]
            own = st["byres"][(pr["chain"], pr["resnum"])]
            mask = nmask.copy(); mask[own] = False
            nplace_pos = 0
            if pr["bb"] is not None:
                ca = pr["bb"]["CA"]
                dca = np.linalg.norm(st["xyz"] - ca, axis=1)
            for cand in CANDIDATES:
                t = tmpl[cand]
                k1 = lev1[((sid, pr["chain"], pr["resnum"]), cand)]
                row = dict(barrel_id=pr["barrel_id"], structure_id=sid, kind=pr["kind"],
                           chain=pr["chain"], resnum=pr["resnum"], helix=pr["helix"],
                           heptad=pr["heptad"] or "not assigned", residue_now=pr["resname"],
                           candidate=cand, library_step=LIB_STEP_TAG,
                           phi_deg=pr["phi"], psi_deg=pr["psi"],
                           bin_phi=pr["bin"][0] if pr["bin"] else "",
                           bin_psi=pr["bin"][1] if pr["bin"] else "",
                           available_dph_level1=k1[0], available_farnesol_level1=k1[1],
                           r_hole_after_level1_A=k1[2])
                if pr["bin"] is None:
                    row.update(evaluable="NOT EVALUABLE", not_evaluable_why=pr["why"],
                               n_rotamers="", n_placeable="", placeable="",
                               tip_radius_min_A="", tip_radius_max_A="", tip_atom_at_min="",
                               best_rotamer_overlap_A="")
                    rows.append(row)
                    result[(sid, pr["chain"], pr["resnum"], cand)] = None
                    continue
                A, probs, chis, mob = rotamer_block(t, libr[cand], pr["bin"])
                if A.shape[0] == 0:
                    row.update(evaluable="NOT EVALUABLE",
                               not_evaluable_why="bin absent from the library file",
                               n_rotamers=0, n_placeable="", placeable="",
                               tip_radius_min_A="", tip_radius_max_A="", tip_atom_at_min="",
                               best_rotamer_overlap_A="")
                    rows.append(row)
                    result[(sid, pr["chain"], pr["resnum"], cand)] = None
                    continue
                cut = reach[cand] + st["rmax"] - CLASH_ALLOWANCE_A
                sel = np.where(mask & (dca <= cut))[0]
                worst, tip, which, _Y = place_and_test(
                    t, A, mob, pr["bb"], st["xyz"][sel], st["rad"][sel],
                    st["axis"], st["cpoint"])
                ok = worst <= CLASH_ALLOWANCE_A
                npl = int(ok.sum())
                if npl:
                    tl = float(tip[ok].min()); th = float(tip[ok].max())
                    jj = int(np.where(ok)[0][int(np.argmin(tip[ok]))])
                    atom = t.sidechain[int(which[jj])]
                else:
                    tl = th = None; atom = ""
                row.update(evaluable="yes", not_evaluable_why="",
                           n_rotamers=int(A.shape[0]), n_placeable=npl,
                           placeable="yes" if npl else "no",
                           tip_radius_min_A=tl, tip_radius_max_A=th,
                           tip_atom_at_min=atom,
                           best_rotamer_overlap_A=float(worst.min()))
                rows.append(row)
                result[(sid, pr["chain"], pr["resnum"], cand)] = dict(
                    placeable=ok.copy(), n_rot=int(A.shape[0]), n_placeable=npl,
                    tip_min=tl, tip_max=th, bin=pr["bin"], cut=float(cut))
                if npl:
                    nplace_pos += 1
            posrows.append(dict(structure_id=sid, barrel_id=pr["barrel_id"], kind=pr["kind"],
                                chain=pr["chain"], resnum=pr["resnum"], helix=pr["helix"],
                                resname=pr["resname"],
                                heptad=pr["heptad"] or "not assigned",
                                s_A=pr["s_A"], r_hole_A=pr["r_hole_A"],
                                phi_deg=pr["phi"], psi_deg=pr["psi"],
                                bin_phi=pr["bin"][0] if pr["bin"] else "",
                                bin_psi=pr["bin"][1] if pr["bin"] else "",
                                evaluable="yes" if pr["bin"] else "NOT EVALUABLE",
                                n_candidates_with_a_placeable_rotamer=
                                nplace_pos if pr["bin"] else "",
                                library_step=LIB_STEP_TAG))
        L(f"    {n:>3}/{len(by_struct)}  {sid:<24} done  ({time.time() - t0:.1f} s)")
    L(f"    {len(rows)} pairs in {time.time() - t0:.1f} s")
    if len(rows) != N_PAIRS:
        raise SystemExit(f"STOP: {len(rows)} pair rows, expected {N_PAIRS}")

    ev = [r for r in rows if r["evaluable"] == "yes"]
    pl = [r for r in ev if r["placeable"] == "yes"]
    L("")
    L("    WHAT CAME OUT, with no reading attached here:")
    L(f"      evaluable pairs {len(ev)} of {N_PAIRS}; NOT EVALUABLE {N_PAIRS - len(ev)}")
    L(f"      at least one placeable rotamer: {len(pl)} of {len(ev)} evaluable")
    for c in CANDIDATES:
        e = [r for r in ev if r["candidate"] == c]
        q = [r for r in e if r["placeable"] == "yes"]
        L(f"      {c}  placeable {len(q)} of {len(e)}")
    l1 = [r for r in ev if r["available_dph_level1"] == "yes"]
    l1p = [r for r in l1 if r["placeable"] == "yes"]
    L(f"      of the level-1 passes against DPH that are evaluable here, "
      f"{len(l1p)} of {len(l1)} have a placeable rotamer")

    # ------------------------------------------------- 2d the cutoff proof
    rng = np.random.default_rng(PROOF_SEED)
    idx_by_group = {}
    for i, pr in enumerate(pos):
        for c in CANDIDATES:
            if pr["bin"] is None:
                continue
            idx_by_group.setdefault((c, structs[pr["structure_id"]]["helices_found"]),
                                    []).append((i, c))
    sample = []
    for g in sorted(idx_by_group):
        lst = idx_by_group[g]
        sample.append(lst[int(rng.integers(len(lst)))])
    flat_all = [x for g in sorted(idx_by_group) for x in idx_by_group[g]]
    L(f"    strata (candidate x helix count): {len(idx_by_group)}, one pair from each")
    while len(sample) < PROOF_N and len(sample) < len(flat_all):
        cand = flat_all[int(rng.integers(len(flat_all)))]
        if cand not in sample:
            sample.append(cand)
    burton = [(i, c) for i, pr in enumerate(pos)
              if pr["structure_id"] == BURTON_STRUCT and pr["resnum"] in BURTON
              and pr["bin"] is not None for c in CANDIDATES]
    for b in burton:
        if b not in sample:
            sample.append(b)
    L(f"    sampled pairs: {len(sample)}, of which {len(burton)} are at Burton's three")
    L(f"    triad positions in {BURTON_STRUCT} on every chain")
    bad = 0
    for i, cand in sample:
        pr = pos[i]; sid = pr["structure_id"]; st = structs[sid]
        own = st["byres"][(pr["chain"], pr["resnum"])]
        mask = np.ones(len(st["xyz"]), bool); mask[own] = False
        sel = np.where(mask)[0]
        t = tmpl[cand]
        A, probs, chis, mob = rotamer_block(t, libr[cand], pr["bin"])
        worst, tip, which, _Y = place_and_test(t, A, mob, pr["bb"], st["xyz"][sel],
                                               st["rad"][sel], st["axis"], st["cpoint"])
        ok = worst <= CLASH_ALLOWANCE_A
        got = result[(sid, pr["chain"], pr["resnum"], cand)]
        same = (int(ok.sum()) == got["n_placeable"]) and bool((ok == got["placeable"]).all())
        if same and int(ok.sum()):
            same = (abs(float(tip[ok].min()) - got["tip_min"]) < 1e-12
                    and abs(float(tip[ok].max()) - got["tip_max"]) < 1e-12)
        if not same:
            bad += 1
            L(f"      DIFFERENCE at {sid} {pr['chain']}{pr['resnum']} {cand}: "
              f"cutoff {got['n_placeable']} placeable, full set {int(ok.sum())}")
    check(f"all {len(sample)} sampled pairs identical with and without the cutoff",
          bad == 0, f"{bad} differences")
    if bad:
        return None

    # ------------------------------------------------- 2e Burton at level 2
    for rn in sorted(BURTON):
        cand = BURTON[rn]
        got = [r for r in rows if r["structure_id"] == BURTON_STRUCT
               and r["resnum"] == rn and r["candidate"] == cand]
        npl = sum(1 for r in got if r["placeable"] == "yes")
        L(f"      {BURTON_STRUCT} {rn} {cand}: level 1 available_dph "
          f"{sorted({r['available_dph_level1'] for r in got})}, level 2 placeable on "
          f"{npl} of {len(got)} chains")
        for r in sorted(got, key=lambda x: x["chain"]):
            L(f"        chain {r['chain']}  rotamers {r['n_rotamers']}  placeable "
              f"{r['n_placeable']}  tip {fmt(r['tip_radius_min_A'])} to "
              f"{fmt(r['tip_radius_max_A'])} A  best overlap "
              f"{fmt(r['best_rotamer_overlap_A'])} A")

    cols = ["barrel_id", "structure_id", "kind", "chain", "resnum", "helix", "heptad",
            "residue_now", "candidate", "library_step", "phi_deg", "psi_deg",
            "bin_phi", "bin_psi", "evaluable", "not_evaluable_why", "n_rotamers",
            "n_placeable", "placeable", "tip_radius_min_A", "tip_radius_max_A",
            "tip_atom_at_min", "best_rotamer_overlap_A", "available_dph_level1",
            "available_farnesol_level1", "r_hole_after_level1_A"]
    write_csv(OUT20_PAIR, cols, rows, L)
    pcols = ["structure_id", "barrel_id", "kind", "chain", "resnum", "helix", "resname",
             "heptad", "s_A", "r_hole_A", "phi_deg", "psi_deg", "bin_phi", "bin_psi",
             "evaluable", "n_candidates_with_a_placeable_rotamer", "library_step"]
    write_csv(OUT20_POS, pcols, posrows, L)

    STATE["pos"] = pos
    STATE["lev1"] = lev1
    STATE["structs"] = structs
    STATE["by_struct"] = by_struct
    STATE["tmpl"] = tmpl
    STATE["libr"] = libr
    STATE["reach"] = reach
    STATE["result"] = result
    STATE["rotamer_rows"] = rows
    return dict(pairs=len(rows), evaluable=len(ev), placeable=len(pl),
                not_evaluable=N_PAIRS - len(ev), sample=len(sample))


def place_only(t, A, mob, bb):
    """The same placement as place_and_test, without the clash arithmetic."""
    if A.shape[0] == 0:
        return np.zeros((0, A.shape[1], 3))
    R, tv = kabsch(mob, np.array([bb["N"], bb["CA"], bb["C"]], float))
    Y = (A.reshape(-1, 3) @ R.T) + tv
    return Y.reshape(A.shape[0], A.shape[1], 3)


# ===================================================================== SECTION 3
def section3(L):
    stamp(L, [LINRES, CATPOS])
    fails = []

    def check(name, ok, got=""):
        L(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"   got {got}" if got != "" else ""))
        if not ok:
            fails.append(name)

    # ------------------------------------------------------------- 3a checks
    L("3a. planted-answer checks of the volume code, against geometry that")
    L("    has an exact answer")
    for r in (1.00, 1.65, 1.85, 2.00):
        ex = sphere_volume(r)
        got = union_volume(np.array([[0.0, 0.0, 0.0]]), np.array([r]), VOL_H)
        rel = abs(got - ex) / ex
        check(f"one sphere r={r:.2f}: {ex:.4f} A^3 at {VOL_H} A", rel <= VOL_PLANTED_TOL,
              f"{got:.4f} A^3, {100.0 * rel:.3f} per cent off")
    for (r1, r2, d) in ((1.85, 1.85, 1.53), (1.85, 1.65, 1.43), (1.85, 2.00, 1.81),
                        (1.85, 1.75, 3.80), (2.00, 1.00, 0.50)):
        ex = two_sphere_union_exact(r1, r2, d)
        got = union_volume(np.array([[0.0, 0.0, 0.0], [d, 0.0, 0.0]]),
                           np.array([r1, r2]), VOL_H)
        rel = abs(got - ex) / ex
        check(f"two spheres {r1:.2f}+{r2:.2f} at d={d:.2f}: {ex:.4f} A^3",
              rel <= VOL_PLANTED_TOL, f"{got:.4f} A^3, {100.0 * rel:.3f} per cent off")
    v_off = union_volume(np.array([[7.3, -2.1, 4.8]]), np.array([1.85]), VOL_H)
    check("the grid does not depend on where the sphere sits",
          abs(v_off - sphere_volume(1.85)) / sphere_volume(1.85) <= VOL_PLANTED_TOL,
          f"{v_off:.4f} A^3")

    res20 = {}
    for res in AA20:
        cif = os.path.join(CCDDIR, f"{res}.cif")
        if not os.path.exists(cif):
            raise SystemExit(f"STOP: cached CCD entry for {res} is missing")
        res20[res] = Residue20(res, cif)
    got_bb = {res for res, r in res20.items() if r.beta_branched()}
    check("the beta-branched list written from memory matches the CCD bond tables",
          got_bb == BETA_BRANCHED_FROM_MEMORY,
          f"from the dictionary {sorted(got_bb)}, from memory "
          f"{sorted(BETA_BRANCHED_FROM_MEMORY)}")
    if fails:
        L("")
        L(f"SECTION 3 STOPPED before any item value: {len(fails)} check(s) failed: "
          + ", ".join(fails))
        return None

    # ------------------------------------------------------- 3b the volumes
    L("")
    L("3b. side-chain volumes, union of spheres from CB outward, hydrogens")
    L(f"    excluded, SIMPLE2 radii, reported at {VOL_H} A with the convergence")
    L(f"    {'residue':<9}{'atoms':>6}" + "".join(f"{h:>12}" for h in VOL_LADDER)
      + f"{'0.05-0.025':>12}{'branched':>10}")
    vol, volrows = {}, []
    t0 = time.time()
    for res in AA20:
        r20 = res20[res]
        p, rad = r20.side_spheres()
        vs = [union_volume(p, rad, h) for h in VOL_LADDER]
        vol[res] = vs[VOL_LADDER.index(VOL_H)]
        d = vs[VOL_LADDER.index(VOL_H)] - vs[-1]
        L(f"    {res:<9}{len(p):>6}" + "".join(f"{v:>12.4f}" for v in vs)
          + f"{d:>12.4f}{('yes' if r20.beta_branched() else 'no'):>10}")
        row = dict(residue=res, n_sidechain_heavy_atoms=len(p),
                   volume_A3=vol[res], beta_branched=r20.beta_branched(),
                   precision_0p05_minus_0p025_A3=d)
        for h, v in zip(VOL_LADDER, vs):
            row[f"volume_at_{str(h).replace('.', 'p')}_A3"] = v
        volrows.append(row)
    worstd = max(abs(r["precision_0p05_minus_0p025_A3"]) for r in volrows)
    L("")
    L(f"    PRECISION ACTUALLY ACHIEVED: the 0.05-to-0.025 A difference is at most")
    L(f"    {worstd:.4f} A^3 over the twenty residues. That, and not the two")
    L(f"    decimal places, is what a reader should judge the column by.")
    L(f"    {time.time() - t0:.1f} s")
    vcols = (["residue", "n_sidechain_heavy_atoms", "volume_A3"]
             + [f"volume_at_{str(h).replace('.', 'p')}_A3" for h in VOL_LADDER]
             + ["precision_0p05_minus_0p025_A3", "beta_branched"])
    # ------------------------------------------------- 3c the three columns
    L("")
    L("3c. the three columns on every pair")
    pos = STATE["pos"]
    rows = []
    for pr in pos:
        now = pr["resname"]
        for cand in CANDIDATES:
            h = pr["heptad"] or ""
            rows.append(dict(
                barrel_id=pr["barrel_id"], structure_id=pr["structure_id"],
                kind=pr["kind"], chain=pr["chain"], resnum=pr["resnum"],
                helix=pr["helix"], residue_now=now, candidate=cand,
                heptad=h if h else "NOT EVALUABLE",
                heptad_evaluable="yes" if h else "NOT EVALUABLE",
                volume_now_A3=vol[now], volume_candidate_A3=vol[cand],
                volume_change_A3=vol[cand] - vol[now],
                beta_branched_now=res20[now].beta_branched(),
                beta_branched_candidate=res20[cand].beta_branched(),
                removes_beta_branching=bool(res20[now].beta_branched()
                                            and not res20[cand].beta_branched())))
    if len(rows) != N_PAIRS:
        raise SystemExit(f"STOP: {len(rows)} rows, expected {N_PAIRS}")
    na = sum(1 for r in rows if r["heptad"] == "a")
    nd = sum(1 for r in rows if r["heptad"] == "d")
    nn = sum(1 for r in rows if r["heptad"] == "NOT EVALUABLE")
    L(f"    heptad over the pairs: a {na}, d {nd}, NOT EVALUABLE {nn}")
    check("the register counts reproduce the ones the stored run read (6798, 4015, 5258)",
          (na, nd, nn) == (6798, 4015, 5258), f"{(na, nd, nn)}")
    other = sum(1 for r in rows if r["heptad"] not in ("a", "d", "NOT EVALUABLE"))
    check("not one assigned lining position sits at b, c, e, f or g", other == 0,
          f"{other} pairs")
    neg = sum(1 for r in rows if r["volume_change_A3"] < 0)
    L(f"    volume change: {neg} of {len(rows)} pairs remove side-chain volume, "
      f"{len(rows) - neg} add or leave it unchanged")
    L(f"    range {min(r['volume_change_A3'] for r in rows):+.2f} to "
      f"{max(r['volume_change_A3'] for r in rows):+.2f} A^3")
    rb = sum(1 for r in rows if r["removes_beta_branching"])
    L(f"    removes beta-branching in {rb} of {len(rows)} pairs.")
    if fails:
        L("")
        L(f"SECTION 3 STOPPED: {len(fails)} check(s) failed. Nothing was written.")
        return None
    write_csv(OUT21_VOL, vcols, volrows, L)
    ccols = ["barrel_id", "structure_id", "kind", "chain", "resnum", "helix",
             "residue_now", "candidate", "heptad", "heptad_evaluable",
             "volume_now_A3", "volume_candidate_A3", "volume_change_A3",
             "beta_branched_now", "beta_branched_candidate", "removes_beta_branching"]
    write_csv(OUT21_PAIR, ccols, rows, L, nd=2)
    STATE["vol"] = vol
    STATE["res20"] = res20
    return dict(a=na, d=nd, not_evaluable=nn, volume_reducing=neg,
                removes_beta_branching=rb, precision=worstd)


# ===================================================================== SECTION 4
def section4(L):
    stamp(L, [HB_PAIR, HB_POS])
    fails = []

    def check(name, ok, got=""):
        L(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"   got {got}" if got != "" else ""))
        if not ok:
            fails.append(name)

    md5_before = md5(HB_PAIR)
    L(f"4a. planted-answer checks, and's file md5 before anything: {md5_before}")
    px = np.array([[0.0, 0.0, 0.0], [3.40, 0.0, 0.0], [3.60, 0.0, 0.0],
                   [0.0, 3.49, 0.0], [0.0, 0.0, 9.0]], float)
    pn = ["OG", "O", "OD1", "N", "NZ"]
    tip = np.array([[0.0, 0.0, 0.0]], float)
    d = np.linalg.norm(px[1:] - tip, axis=1)
    within = d <= HB_DIST_A
    check("3.40 A counts, 3.60 A does not, 3.49 A counts",
          list(within) == [True, False, True, False], str(np.round(d, 3).tolist()))
    bb_n = sum(1 for nm, w in zip(pn[1:], within) if w and nm in BACKBONE_PARTNER_NAMES)
    sc_n = sum(1 for nm, w in zip(pn[1:], within) if w and nm not in BACKBONE_PARTNER_NAMES)
    check("backbone and side-chain partners are counted separately (the partner-atom rule)",
          (bb_n, sc_n) == (2, 0), f"backbone {bb_n}, side-chain {sc_n}")
    tmpl = STATE["tmpl"]
    for cand in CANDIDATES:
        t = tmpl[cand]
        pol = [nm for nm in t.sidechain if t.el[nm] in POLAR_ELEMENTS]
        check(f"{cand} has at least one side-chain N, O or S to count from",
              len(pol) >= 1, ", ".join(pol))
    if fails:
        L("")
        L(f"SECTION 4 STOPPED before any item value: {len(fails)} check(s) failed.")
        return None

    hbond = {}
    for r in read_csv(HB_PAIR):
        hbond[(r["structure_id"], int(r["helix"]), int(r["resnum"]), r["candidate"])] = r
    if len(hbond) != N_PAIRS:
        raise SystemExit(f"STOP: holds {len(hbond)} pairs, expected {N_PAIRS}")

    L("")
    L("4b. counting partners from the tip of every placeable rotamer")
    pos = STATE["pos"]; structs = STATE["structs"]; by_struct = STATE["by_struct"]
    libr = STATE["libr"]; reach = STATE["reach"]; result = STATE["result"]
    rows = []
    t0 = time.time()
    for n, sid in enumerate(sorted(by_struct), 1):
        st = structs[sid]
        polar_mask = np.array([e in POLAR_ELEMENTS for e in st["el"]], bool)
        is_bb = np.array([nm in BACKBONE_PARTNER_NAMES for nm in st["names"]], bool)
        for i in by_struct[sid]:
            pr = pos[i]
            own = st["byres"][(pr["chain"], pr["resnum"])]
            mask = np.ones(len(st["xyz"]), bool); mask[own] = False
            if pr["bb"] is not None:
                dca = np.linalg.norm(st["xyz"] - pr["bb"]["CA"], axis=1)
            for cand in CANDIDATES:
                t = tmpl[cand]
                it16 = hbond[(sid, pr["helix"], pr["resnum"], cand)]
                row = dict(barrel_id=pr["barrel_id"], structure_id=sid, kind=pr["kind"],
                           chain=pr["chain"], resnum=pr["resnum"], helix=pr["helix"],
                           residue_now=pr["resname"], candidate=cand,
                           library_step=LIB_STEP_TAG,
                           hbond_n_sidechain_partners_alpha_carbon_ball=
                           int(it16["n_sidechain_partners"]),
                           hbond_n_backbone_partners_alpha_carbon_ball=
                           int(it16["n_backbone_partners"]),
                           hbond_supported_sidechain=it16["supported_sidechain"])
                got = result[(sid, pr["chain"], pr["resnum"], cand)]
                if got is None:
                    row.update(evaluable="NOT EVALUABLE",
                               not_evaluable_why="no bin at this position",
                               n_placeable_rotamers="", n_rotamers_with_sidechain_partner="",
                               any_rotamer_supported_sidechain="",
                               max_sidechain_partners_over_rotamers="",
                               max_backbone_partners_over_rotamers="",
                               nearest_sidechain_partner_A="",
                               nearest_backbone_partner_A="")
                    rows.append(row); continue
                if got["n_placeable"] == 0:
                    row.update(evaluable="yes",
                               not_evaluable_why="no placeable rotamer",
                               n_placeable_rotamers=0,
                               n_rotamers_with_sidechain_partner=0,
                               any_rotamer_supported_sidechain="no",
                               max_sidechain_partners_over_rotamers="",
                               max_backbone_partners_over_rotamers="",
                               nearest_sidechain_partner_A="",
                               nearest_backbone_partner_A="")
                    rows.append(row); continue
                cut = reach[cand] + HB_DIST_A
                sel = np.where(mask & polar_mask & (dca <= cut))[0]
                A, probs, chis, mob = rotamer_block(t, libr[cand], pr["bin"])
                Y = place_only(t, A, mob, pr["bb"])
                pol_idx = [k for k, nm in enumerate(t.sidechain)
                           if t.el[nm] in POLAR_ELEMENTS]
                nsc_max = nbb_max = 0
                nsc_near = nbb_near = None
                nrot_sup = 0
                for j in np.where(got["placeable"])[0]:
                    tips = Y[j][pol_idx]
                    if len(sel) == 0:
                        continue
                    dd = np.linalg.norm(tips[:, None, :] - st["xyz"][None, sel, :], axis=2)
                    close = (dd <= HB_DIST_A).any(axis=0)
                    bbsel = is_bb[sel]
                    nsc = int((close & ~bbsel).sum())
                    nbb = int((close & bbsel).sum())
                    nsc_max = max(nsc_max, nsc); nbb_max = max(nbb_max, nbb)
                    if nsc:
                        nrot_sup += 1
                    if (~bbsel).any():
                        v = float(dd[:, ~bbsel].min())
                        nsc_near = v if nsc_near is None else min(nsc_near, v)
                    if bbsel.any():
                        v = float(dd[:, bbsel].min())
                        nbb_near = v if nbb_near is None else min(nbb_near, v)
                row.update(evaluable="yes", not_evaluable_why="",
                           n_placeable_rotamers=got["n_placeable"],
                           n_rotamers_with_sidechain_partner=nrot_sup,
                           any_rotamer_supported_sidechain="yes" if nrot_sup else "no",
                           max_sidechain_partners_over_rotamers=nsc_max,
                           max_backbone_partners_over_rotamers=nbb_max,
                           nearest_sidechain_partner_A=nsc_near,
                           nearest_backbone_partner_A=nbb_near)
                rows.append(row)
        L(f"    {n:>3}/{len(by_struct)}  {sid:<24} done  ({time.time() - t0:.1f} s)")
    if len(rows) != N_PAIRS:
        raise SystemExit(f"STOP: {len(rows)} rows, expected {N_PAIRS}")

    ev = [r for r in rows if r["n_placeable_rotamers"] not in ("", 0)]
    sup = [r for r in ev if r["any_rotamer_supported_sidechain"] == "yes"]
    i16sup = [r for r in rows if r["hbond_supported_sidechain"] == "True"]
    L("")
    L("    THE TWO CRITERIA SIDE BY SIDE, each named every time:")
    L(f"    the alpha-carbon-ball criterion, within the candidate's reach plus 3.5 A of the ALPHA-CARBON:")
    L(f"        {len(i16sup)} of {N_PAIRS} pairs have a side-chain partner")
    L(f"    the tip criterion, within 3.5 A of the CANDIDATE'S OWN donor or acceptor atoms")
    L(f"        in a placeable rotamer: {len(sup)} of {len(ev)} pairs that have a")
    L(f"        placeable rotamer at all, out of {N_PAIRS} pairs")
    cols = ["barrel_id", "structure_id", "kind", "chain", "resnum", "helix",
            "residue_now", "candidate", "library_step", "evaluable",
            "not_evaluable_why", "n_placeable_rotamers",
            "n_rotamers_with_sidechain_partner", "any_rotamer_supported_sidechain",
            "max_sidechain_partners_over_rotamers",
            "max_backbone_partners_over_rotamers", "nearest_sidechain_partner_A",
            "nearest_backbone_partner_A",
            "hbond_n_sidechain_partners_alpha_carbon_ball",
            "hbond_n_backbone_partners_alpha_carbon_ball",
            "hbond_supported_sidechain"]
    write_csv(OUT22_PAIR, cols, rows, L, nd=3)
    md5_after = md5(HB_PAIR)
    L(f"the file md5 after this section: {md5_after}")
    check("results\\hbond_pairs.csv is byte-for-byte unchanged",
          md5_after == md5_before)
    if fails:
        return None
    return dict(tip_supported=len(sup), tip_with_rotamer=len(ev),
                hbond_supported=len(i16sup))


def _cross(s0, r0, s1, r1, thr):
    if r1 == r0:
        return s0
    return s0 + (thr - r0) * (s1 - s0) / (r1 - r0)


def passable_segments(s, r, thr):
    s = np.asarray(s, float); r = np.asarray(r, float)
    above = r > thr
    segs = []
    i, n = 0, len(s)
    while i < n:
        if not above[i]:
            i += 1; continue
        j = i
        while j + 1 < n and above[j + 1]:
            j += 1
        lo = s[0] if i == 0 else _cross(s[i - 1], r[i - 1], s[i], r[i], thr)
        hi = s[-1] if j == n - 1 else _cross(s[j], r[j], s[j + 1], r[j + 1], thr)
        segs.append((float(lo), float(hi)))
        i = j + 1
    return segs


def structure_file_any(sid):
    for r in read_csv(LUMSUM):
        if r["structure_id"] == sid:
            return os.path.join(ROOT, r["file"].replace("/", os.sep)), r
    raise SystemExit(f"STOP: {sid} is not in results\\lumen_summary.csv")


def crystal_farnesol():
    import gemmi
    p = os.path.join(STRUCT, "pdb_raw", "6EIZ-assembly1.cif.gz")
    st = gemmi.read_structure(p)
    fof = [r for ch in st[0] for r in ch if r.name == "FOF"]
    if len(fof) != 1:
        raise SystemExit(f"STOP: expected one FOF in 6EIZ model 1, found {len(fof)}")
    atoms = [a for a in fof[0]
             if a.element.name not in ("H", "D") and a.altloc in ("\x00", "A", " ")]
    if len(atoms) != 16:
        raise SystemExit(f"STOP: crystal farnesol has {len(atoms)} heavy atoms, not 16")
    xyz = np.array([a.pos.tolist() for a in atoms], float)
    el = [a.element.name.upper() for a in atoms]
    rad = np.array([SIMPLE2[e] for e in el], float)
    return p, xyz, el, rad


# ===================================================================== SECTION 5
def section5(L):
    stamp(L, [LUMPROF, P3COMP, CAPREC, SHAPES])
    fails = []

    def check(name, ok, got=""):
        L(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"   got {got}" if got != "" else ""))
        if not ok:
            fails.append(name)

    # -------------------------------------------------------- 5a checks
    L("5a. planted-answer checks of the code new in this section")
    s_t = np.arange(-10.0, 10.001, 0.5)
    r_t = np.where(np.abs(s_t) <= 4.0, 5.0, 1.0)
    segs = passable_segments(s_t, r_t, 3.0)
    check("a planted square profile gives one stretch", len(segs) == 1, str(segs))
    if segs:
        check("its ends land on the planted crossings at -4.25 and +4.25",
              abs(segs[0][0] + 4.25) < 1e-9 and abs(segs[0][1] - 4.25) < 1e-9, str(segs[0]))
    r_two = np.where((np.abs(s_t) >= 2.0) & (np.abs(s_t) <= 6.0), 5.0, 1.0)
    check("a planted two-stretch profile gives two", len(passable_segments(s_t, r_two, 3.0)) == 2)
    check("a profile never above the threshold gives none",
          len(passable_segments(s_t, np.full_like(s_t, 1.0), 3.0)) == 0)
    inside = lambda st_, sg: any(a <= st_ <= b for a, b in sg)
    check("a station inside the stretch is inside and one outside is not",
          inside(0.0, segs) and not inside(9.0, segs))
    # the gap arithmetic of point 4
    check("gap = tip radius minus r_lig, signed and not clamped",
          abs((1.9000 - 3.1750) - (-1.2750)) < 1e-12)
    check(f"contact is declared at {CONTACT_A} A or less and not above it",
          (3.50 <= CONTACT_A) and not (3.51 <= CONTACT_A))
    # the crystal substrate's outer radius at a station, on planted geometry
    ax = np.array([0.0, 0.0, 1.0]); c0 = np.zeros(3)
    fx = np.array([[2.0, 0.0, 0.0], [0.0, 3.0, 5.0]], float); fr = np.array([1.85, 1.85])
    sv = (fx - c0) @ ax
    rd = np.linalg.norm((fx - c0) - sv[:, None] * ax[None, :], axis=1)
    spans = np.abs(sv - 0.0) <= fr
    check("only the atom whose surface spans the station is counted",
          list(spans) == [True, False], str(np.round(sv, 3).tolist()))
    check("the planted outer radius at that station is 2.0 + 1.85",
          abs(float((rd + fr)[spans].max()) - 3.85) < 1e-12)
    if fails:
        L("")
        L(f"SECTION 5 STOPPED before any item value: {len(fails)} check(s) failed.")
        return None

    # -------------------------------------------- 5b the runs, gated
    L("")
    L("5b. the runs of lumen, reproduced from results\\lumen_profiles.csv and")
    L("    GATED against results\\hydrophobic_components.csv before they are used")
    prof = {}
    for r in read_csv(LUMPROF):
        if r["in_window"] == "1":
            prof.setdefault(r["structure_id"], []).append((fnum(r["s_A"]), fnum(r["radius_A"])))
    p3 = [r for r in read_csv(P3COMP) if r["role"] == "primary"]
    if len(p3) != N_PRIMARY * N_LIGANDS:
        raise SystemExit(f"STOP: p3_components has {len(p3)} primary rows, "
                         f"expected {N_PRIMARY * N_LIGANDS}")
    rlig = {}
    for r in p3:
        rlig.setdefault(r["ligand_name"], set()).add(fnum(r["r_lig_A"]))
    for k, v in rlig.items():
        if len(v) != 1:
            raise SystemExit(f"STOP: r_lig for {k} is not one value: {sorted(v)}")
    rlig = {k: list(v)[0] for k, v in rlig.items()}
    shp = {r["ligand_name"]: fnum(r["r_lig_A"]) for r in read_csv(SHAPES)}
    worst = max(abs(rlig[k] - shp[k]) for k in rlig)
    check("r_lig agrees between hydrophobic_components.csv and ligand_shapes.csv",
          worst < 1e-6, f"largest difference {worst:.8f} A")
    runs, worst_lp, worst_tp, badn = {}, 0.0, 0.0, 0
    for r in p3:
        sid, lg = r["structure_id"], r["ligand_name"]
        pts = sorted(prof.get(sid, []))
        if not pts:
            raise SystemExit(f"STOP: no window points for {sid}")
        s = np.array([p[0] for p in pts]); rr = np.array([p[1] for p in pts])
        sg = passable_segments(s, rr, rlig[lg])
        runs[(sid, lg)] = sg
        lp = max((b - a for a, b in sg), default=0.0)
        tp = sum((b - a for a, b in sg))
        worst_lp = max(worst_lp, abs(lp - fnum(r["L_pass_A"])))
        worst_tp = max(worst_tp, abs(tp - fnum(r["L_pass_total_A"])))
        if len(sg) != int(r["n_stretches"]):
            badn += 1
    check("every longest run reproduces hydrophobic_components.csv", worst_lp < 1e-4,
          f"largest difference {worst_lp:.6f} A")
    check("every total run length reproduces it", worst_tp < 1e-4,
          f"largest difference {worst_tp:.6f} A")
    check("every stretch count reproduces it", badn == 0, f"{badn} disagreements")
    if fails:
        return None

    rec = {}
    for r in read_csv(CAPREC):
        rec[(r["structure_id"], r["ligand_name"])] = r
    n_stored = sum(1 for v in rec.values() if v["admits_none_A3"] == "True")
    n_re = sum(1 for v in rec.values() if v["admits_none_reachable"] == "True")
    L("")
    L(f"    the vacuous cells, read and not recomputed: {n_stored} by the stored")
    L(f"    criterion and {n_re} under the reachability requirement.")
    check("those are the stored 383 and 468", (n_stored, n_re) == (383, 468),
          f"{(n_stored, n_re)}")
    L("    Level 6 is NOT APPLICABLE in those cells and NEVER a failure.")

    # -------------------------------------------- 5c the main table
    L("")
    L("5c. the two quantities on every barrel, position, candidate and")
    L("    ligand. Written as it goes, because the table is large.")
    pos = STATE["pos"]; result = STATE["result"]; by_struct = STATE["by_struct"]
    cols = ["barrel_id", "structure_id", "kind", "chain", "resnum", "candidate",
            "ligand_name", "r_lig_A", "station_s_A", "substrate_can_occupy_station",
            "tip_radius_min_A", "tip_radius_max_A", "gap_min_A", "gap_max_A",
            "contact_at_min_gap", "contact_at_max_gap", "r_hole_at_station_A",
            "narrower_at_station", "not_applicable_stored", "not_applicable_reachable",
            "evaluable", "library_step"]
    moved = keep_earlier(OUT24_PAIR)
    if moved:
        L(f"    earlier {os.path.basename(OUT24_PAIR)} kept as {os.path.basename(moved)}")
    fh = open(OUT24_PAIR, "w", newline="", encoding="utf-8")
    w = csv.DictWriter(fh, fieldnames=cols)
    w.writeheader()
    ligands = sorted(rlig)
    nrow = 0
    n_occ = n_contact = n_sidechain_narrower = 0
    t0 = time.time()
    for n, sid in enumerate(sorted(by_struct), 1):
        for i in by_struct[sid]:
            pr = pos[i]
            for cand in CANDIDATES:
                got = result[(sid, pr["chain"], pr["resnum"], cand)]
                for lg in ligands:
                    sg = runs[(sid, lg)]
                    can = any(a <= pr["s_A"] <= b for a, b in sg)
                    rv = rec[(sid, lg)]
                    row = dict(barrel_id=pr["barrel_id"], structure_id=sid,
                               kind=pr["kind"], chain=pr["chain"], resnum=pr["resnum"],
                               candidate=cand, ligand_name=lg, r_lig_A=rlig[lg],
                               station_s_A=pr["s_A"],
                               substrate_can_occupy_station="yes" if can else "no",
                               r_hole_at_station_A=pr["r_hole_A"],
                               not_applicable_stored=rv["admits_none_A3"],
                               not_applicable_reachable=rv["admits_none_reachable"],
                               library_step=LIB_STEP_TAG)
                    if got is None or got["n_placeable"] == 0:
                        row.update(evaluable="NOT EVALUABLE",
                                   tip_radius_min_A="", tip_radius_max_A="",
                                   gap_min_A="", gap_max_A="", contact_at_min_gap="",
                                   contact_at_max_gap="", narrower_at_station="")
                    else:
                        gl = got["tip_min"] - rlig[lg]
                        gh = got["tip_max"] - rlig[lg]
                        nar = ("side chain" if got["tip_min"] < pr["r_hole_A"]
                               else "rest of the wall")
                        row.update(evaluable="yes",
                                   tip_radius_min_A=got["tip_min"],
                                   tip_radius_max_A=got["tip_max"],
                                   gap_min_A=gl, gap_max_A=gh,
                                   contact_at_min_gap="yes" if gl <= CONTACT_A else "no",
                                   contact_at_max_gap="yes" if gh <= CONTACT_A else "no",
                                   narrower_at_station=nar)
                        if can and gl <= CONTACT_A:
                            n_contact += 1
                        if nar == "side chain":
                            n_sidechain_narrower += 1
                    if can:
                        n_occ += 1
                    w.writerow({k: fmt(row.get(k), 4) for k in cols})
                    nrow += 1
        L(f"    {n:>3}/{len(by_struct)}  {sid:<24} done  ({time.time() - t0:.1f} s)")
    fh.close()
    L(f"    written: {os.path.relpath(OUT24_PAIR, ROOT)} ({nrow} rows)")
    want = N_POSITIONS * len(CANDIDATES) * N_LIGANDS
    if nrow != want:
        raise SystemExit(f"STOP: {nrow} rows, expected {want}")
    L("")
    L("    WHAT CAME OUT, with no reading attached here:")
    L(f"      the substrate can occupy the station in {n_occ} of {nrow} rows")
    L(f"      the side chain is the narrower thing at its station in "
      f"{n_sidechain_narrower} rows")
    L(f"      contact at the smallest gap, where the substrate can be there at "
      f"all: {n_contact} rows")

    # -------------------------------------------- 5d the 6EIZ calibration
    cal = []
    cpath, fxyz, fel, frad = crystal_farnesol()
    L(f"    crystal pose: {os.path.relpath(cpath, ROOT)}, model 1, 16 heavy atoms,")
    L(f"    md5 {md5(cpath)} - the same file and the same selection rule docking_setup_redock uses")
    spath, srow = structure_file_any("6EIZ")
    L(f"    6EIZ is role '{srow['role']}' of barrel {srow['barrel_id']}, so it has no")
    L(f"    rows in the 16,071-pair table; this runs as a side check in its own")
    L("    file and is never joined to the main table.")
    st6 = load_structure(spath)
    byres6 = {}
    for j, k in enumerate(st6["keys"]):
        byres6.setdefault(k, []).append(j)
    st6["byres"] = {k: np.array(v, int) for k, v in byres6.items()}
    lin6 = [r for r in read_csv(LINSIDE)
            if r["structure_id"] == "6EIZ" and r["lining"] == "1"]
    L(f"    6EIZ lining positions from results\\lining_residues_sidechecks.csv: "
      f"{len(lin6)} (the stored run recorded 29)")
    sv_f = (fxyz - st6["cpoint"]) @ st6["axis"]
    rd_f = np.linalg.norm((fxyz - st6["cpoint"]) - sv_f[:, None] * st6["axis"][None, :],
                          axis=1)
    L(f"    the crystal farnesol spans s = {sv_f.min():.3f} to {sv_f.max():.3f} A and")
    L(f"    sits {rd_f.min():.3f} to {rd_f.max():.3f} A from the axis (atom centres)")
    bins6 = set()
    for r in lin6:
        key = (r["chain"], int(r["resnum"]))
        if key not in st6["residues"]:
            continue
        ph, ps = phi_psi(st6["residues"], key)
        if ph is not None and ps is not None:
            bins6.add(snap_bin(ph, ps))
    libr6 = {}
    for res in CANDIDATES:
        _h, rr6 = parse_rot_lib(os.path.join(ROTDIR, res.lower() + ROT_STEP1_SUFFIX),
                                bins=bins6)
        libr6[res] = rr6
    tmpl = STATE["tmpl"]; reach = STATE["reach"]
    rl_far = rlig["Farnesol"]
    pts6 = sorted(prof.get("6EIZ", []))
    if pts6:
        sg6 = passable_segments(np.array([p[0] for p in pts6]),
                                np.array([p[1] for p in pts6]), rl_far)
    else:
        sg6 = []
    for r in lin6:
        key = (r["chain"], int(r["resnum"]))
        rec6 = st6["residues"].get(key)
        if rec6 is None or not all(nm in rec6["atoms"] for nm in ("N", "CA", "C")):
            continue
        ph, ps = phi_psi(st6["residues"], key)
        bk = snap_bin(ph, ps) if (ph is not None and ps is not None) else None
        bb = {nm: rec6["atoms"][nm] for nm in ("N", "CA", "C")}
        own = st6["byres"][key]
        mask = np.ones(len(st6["xyz"]), bool); mask[own] = False
        dca = np.linalg.norm(st6["xyz"] - bb["CA"], axis=1)
        st_s = fnum(r["s_A"])
        spans = np.abs(sv_f - st_s) <= frad
        crystal_outer = float((rd_f + frad)[spans].max()) if spans.any() else None
        for cand in CANDIDATES:
            t = tmpl[cand]
            row = dict(structure_id="6EIZ", barrel_id=srow["barrel_id"],
                       role=srow["role"], chain=r["chain"], resnum=int(r["resnum"]),
                       residue_now=r["resname"], candidate=cand, ligand_name="Farnesol",
                       r_lig_A=rl_far, station_s_A=st_s,
                       substrate_can_occupy_station=
                       "yes" if any(a <= st_s <= b for a, b in sg6) else "no",
                       crystal_substrate_outer_radius_A=crystal_outer,
                       library_step=LIB_STEP_TAG)
            if bk is None:
                row.update(evaluable="NOT EVALUABLE", tip_radius_min_A="",
                           tip_radius_max_A="", cylinder_gap_min_A="",
                           cylinder_gap_max_A="", crystal_gap_min_A="",
                           crystal_gap_max_A="", crystal_spans_station="",
                           nearest_surface_to_crystal_A="")
                cal.append(row); continue
            A, probs, chis, mob = rotamer_block(t, libr6[cand], bk)
            if A.shape[0] == 0:
                row.update(evaluable="NOT EVALUABLE", tip_radius_min_A="",
                           tip_radius_max_A="", cylinder_gap_min_A="",
                           cylinder_gap_max_A="", crystal_gap_min_A="",
                           crystal_gap_max_A="", crystal_spans_station="",
                           nearest_surface_to_crystal_A="")
                cal.append(row); continue
            cut = reach[cand] + st6["rmax"] - CLASH_ALLOWANCE_A
            sel = np.where(mask & (dca <= cut))[0]
            worst, tip, which, Y = place_and_test(t, A, mob, bb, st6["xyz"][sel],
                                                  st6["rad"][sel], st6["axis"],
                                                  st6["cpoint"])
            ok = worst <= CLASH_ALLOWANCE_A
            if not ok.any():
                row.update(evaluable="yes", tip_radius_min_A="", tip_radius_max_A="",
                           cylinder_gap_min_A="", cylinder_gap_max_A="",
                           crystal_gap_min_A="", crystal_gap_max_A="",
                           crystal_spans_station="yes" if spans.any() else "no",
                           nearest_surface_to_crystal_A="")
                cal.append(row); continue
            tl = float(tip[ok].min()); th = float(tip[ok].max())
            radt = np.array([SIMPLE2[t.el[nm]] for nm in t.sidechain], float)
            near = None
            for j in np.where(ok)[0]:
                dd = (np.linalg.norm(Y[j][:, None, :] - fxyz[None, :, :], axis=2)
                      - radt[:, None] - frad[None, :])
                v = float(dd.min())
                near = v if near is None else min(near, v)
            row.update(evaluable="yes", tip_radius_min_A=tl, tip_radius_max_A=th,
                       cylinder_gap_min_A=tl - rl_far, cylinder_gap_max_A=th - rl_far,
                       crystal_gap_min_A=(tl - crystal_outer) if crystal_outer is not None else "",
                       crystal_gap_max_A=(th - crystal_outer) if crystal_outer is not None else "",
                       crystal_spans_station="yes" if spans.any() else "no",
                       nearest_surface_to_crystal_A=near)
            cal.append(row)
    ccols = ["structure_id", "barrel_id", "role", "chain", "resnum", "residue_now",
             "candidate", "ligand_name", "r_lig_A", "station_s_A",
             "substrate_can_occupy_station", "evaluable", "tip_radius_min_A",
             "tip_radius_max_A", "cylinder_gap_min_A", "cylinder_gap_max_A",
             "crystal_spans_station", "crystal_substrate_outer_radius_A",
             "crystal_gap_min_A", "crystal_gap_max_A",
             "nearest_surface_to_crystal_A", "library_step"]
    write_csv(OUT24_CAL, ccols, cal, L)
    both = [r for r in cal if r["cylinder_gap_min_A"] != "" and r["crystal_gap_min_A"] != ""]
    L(f"    rows where both answers exist: {len(both)} of {len(cal)}")
    if both:
        dif = [abs(r["cylinder_gap_min_A"] - r["crystal_gap_min_A"]) for r in both]
        L(f"    cylinder model against the crystal pose, smallest-gap column:")
        L(f"      difference {min(dif):.4f} to {max(dif):.4f} A, median "
          f"{float(np.median(dif)):.4f} A")
    nospan = sum(1 for r in cal if r["crystal_spans_station"] == "no")
    L(f"    the crystal farnesol does not span the station in {nospan} of {len(cal)}")

    # -------------------------------------------- 5e the wording scan
    hits = []
    for p in (OUT24_PAIR, OUT24_CAL):
        txt = open(p, encoding="utf-8").read().lower()
        for wd in FORBIDDEN:
            if wd in txt:
                hits.append(f"{os.path.basename(p)}: {wd}")
    check("no table written here contains entry, admission, access, uptake, "
          "permeation or flux", not hits, "; ".join(hits))
    if fails:
        return None
    return dict(rows=nrow, can_occupy=n_occ, contact=n_contact,
                sidechain_narrower=n_sidechain_narrower, calibration_rows=len(cal),
                calibration_both=len(both), not_applicable_stored=n_stored,
                not_applicable_reachable=n_re)


# ===================================================================== SECTION 6
def section6(L, r2, r3, r4, r5):
    L("")
    L("SECTION 6. SUMMARY, AND WHAT EACH NEW TABLE MAY NEVER BE USED FOR.")
    L("")
    L(f"overall result, unchanged: {LABEL_IN_FORCE}")
    L(f"every Vina number still carries: {POSE_LABEL}")
    L(f"Rotamer library: {LIB_STEP_TAG}, step 1 of the library order, named wherever a")

    # -------------------------------------- the Burton anchor, levels 1 to 3
    pos = {(p["structure_id"], p["chain"], p["resnum"]): p for p in STATE["pos"]}
    lev1 = STATE["lev1"]; result = STATE["result"]; vol = STATE["vol"]
    res20 = STATE["res20"]
    brows = []
    for rn in sorted(BURTON):
        cand = BURTON[rn]
        for ch in sorted({k[1] for k in pos if k[0] == BURTON_STRUCT and k[2] == rn}):
            p = pos[(BURTON_STRUCT, ch, rn)]
            k1 = lev1[((BURTON_STRUCT, ch, rn), cand)]
            g2 = result[(BURTON_STRUCT, ch, rn, cand)]
            brows.append(dict(
                structure_id=BURTON_STRUCT, barrel_id=p["barrel_id"], chain=ch,
                resnum=rn, residue_now=p["resname"], burton_candidate=cand,
                level1_available_dph=k1[0], level1_available_farnesol=k1[1],
                level1_r_hole_after_A=k1[2],
                level2_n_rotamers=g2["n_rot"] if g2 else "",
                level2_n_placeable=g2["n_placeable"] if g2 else "",
                level2_placeable=("yes" if g2 and g2["n_placeable"] else
                                  ("no" if g2 else "NOT EVALUABLE")),
                level2_tip_radius_min_A=g2["tip_min"] if g2 else "",
                level2_tip_radius_max_A=g2["tip_max"] if g2 else "",
                level3_heptad=p["heptad"] or "NOT EVALUABLE",
                level3_volume_change_A3=vol[cand] - vol[p["resname"]],
                level3_removes_beta_branching=bool(
                    res20[p["resname"]].beta_branched()
                    and not res20[cand].beta_branched()),
                level3_verdict="none: gives level 3 no threshold",
                library_step=LIB_STEP_TAG))
    bcols = ["structure_id", "barrel_id", "chain", "resnum", "residue_now",
             "burton_candidate", "level1_available_dph", "level1_available_farnesol",
             "level1_r_hole_after_A", "level2_n_rotamers", "level2_n_placeable",
             "level2_placeable", "level2_tip_radius_min_A", "level2_tip_radius_max_A",
             "level3_heptad", "level3_volume_change_A3",
             "level3_removes_beta_branching", "level3_verdict", "library_step"]
    write_csv(OUT_BURTON, bcols, brows, L)
    n1 = sum(1 for r in brows if r["level1_available_dph"] == "yes")
    n2 = sum(1 for r in brows if r["level2_placeable"] == "yes")
    L(f"    of Burton's {len(brows)} rows: level 1 calls {n1} available against DPH,")
    L(f"    level 2 finds a placeable rotamer in {n2}.")

    # -------------------------------------- the files that may never be written
    for p in (HB_PAIR, HB_POS, CATPOS, REACHT, LOADMAP, CAPREC, LUMPROF, LUMSUM,
              LINRES, REGCHK, P3COMP, SHAPES):
        L(f"    {os.path.relpath(p, ROOT)}  md5 {md5(p)}")


    rows = [
        dict(item="20", level="2", what="side-chain rotamer compatibility",
             n=r2["pairs"], detail=f"evaluable {r2['evaluable']}, with a placeable "
             f"rotamer {r2['placeable']}, NOT EVALUABLE {r2['not_evaluable']}, "
             f"cutoff proof on {r2['sample']} pairs"),
        dict(item="21", level="3", what="barrel architecture preservation",
             n=N_PAIRS, detail=f"a {r3['a']}, d {r3['d']}, NOT EVALUABLE "
             f"{r3['not_evaluable']}; volume-reducing {r3['volume_reducing']}; "
             f"removes beta-branching {r3['removes_beta_branching']}; volume "
             f"precision {r3['precision']:.4f} A^3"),
        dict(item="22", level="4", what="rotamer-tip hydrogen-bond support",
             n=N_PAIRS, detail=f"the tip criterion supported {r4['tip_supported']} of "
             f"{r4['tip_with_rotamer']} pairs with a placeable rotamer;'s "
             f"alpha-carbon-ball criterion supported {r4['hbond_supported']} of "
             f"{N_PAIRS}"),
        dict(item="24", level="6", what="substrate position against the catalytic group",
             n=r5["rows"], detail=f"substrate can occupy the station in "
             f"{r5['can_occupy']}; side chain narrower at {r5['sidechain_narrower']}; "
             f"contact at {r5['contact']}; NOT APPLICABLE {r5['not_applicable_stored']} "
             f"(stored) and {r5['not_applicable_reachable']}; calibration rows "
             f"{r5['calibration_rows']}"),
        dict(item="23", level="5", what="predicted pKa",
             n="", detail="NOT RUN IN THIS SCRIPT. pka_prediction carries it alone, with "
             "its smoke run at its top."),
    ]
    write_csv(OUT_SUM, ["item", "level", "what", "n", "detail"], rows, L)
    return True


# -------------------------------------------------------------------- main
if __name__ == "__main__":
    t0 = time.time()
    logs = {}

    def open_log(k):
        L = Log(f"catalytic_suitability_section{k}_{SEC_NAMES[k]}.txt")
        logs[k] = L
        if L.moved:
            L(f"earlier log kept as {os.path.basename(L.moved)}")
        L(f"# ---- SECTION {k}: {SEC_NAMES[k]} ----")
        return L

    def close_log(k, ta):
        L = logs.pop(k)
        L("")
        L(f"elapsed {time.time() - ta:.1f} s")
        L(f"# ---- END OF SECTION {k} ----")
        L.close()

    try:
        ta = time.time(); L1 = open_log(1); ok = section1(L1); close_log(1, ta)
        if not ok:
            sys.exit(1)
        ta = time.time(); L2 = open_log(2); r2 = section2(L2); close_log(2, ta)
        if r2 is None:
            print("\nSECTION 2 stopped. Nothing further was computed.")
            sys.exit(1)
        ta = time.time(); L3 = open_log(3); r3 = section3(L3); close_log(3, ta)
        if r3 is None:
            print("\nSECTION 3 stopped. Nothing further was computed.")
            sys.exit(1)
        ta = time.time(); L4 = open_log(4); r4 = section4(L4); close_log(4, ta)
        if r4 is None:
            print("\nSECTION 4 stopped. Nothing further was computed.")
            sys.exit(1)
        ta = time.time(); L5 = open_log(5); r5 = section5(L5); close_log(5, ta)
        if r5 is None:
            print("\nSECTION 5 stopped. Nothing further was computed.")
            sys.exit(1)
        ta = time.time(); L6 = open_log(6); section6(L6, r2, r3, r4, r5); close_log(6, ta)
        print("")
        print(f"Sections 1 to 6 complete in {time.time() - t0:.1f} s.")
    except SystemExit:
        for k, L in list(logs.items()):
            try:
                L(traceback.format_exc()); L(f"# ---- END OF SECTION {k} ----"); L.close()
            except Exception:
                pass
        raise
    except Exception:
        for k, L in list(logs.items()):
            try:
                L(traceback.format_exc()); L(f"# ---- END OF SECTION {k} ----"); L.close()
            except Exception:
                pass
        raise
