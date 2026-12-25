"""Descriptive measures: score terms, barrel by ligand map, two-molecule capacity and catalytic position map.

Run from the repository root:  python scripts/descriptive_measures.py
"""
import os, sys, csv, math, time, datetime, platform, traceback, hashlib
import importlib.util
import urllib.request, urllib.error
sys.dont_write_bytecode = True
import numpy as np

ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
LOGDIR  = os.path.join(RESULTS, "logs")
DATA    = os.path.join(ROOT, "data")
CCDDIR  = os.path.join(DATA, "ccd")

AXISCSV = os.path.join(RESULTS, "mechanism_axis_profile.csv")
AXISDIR = os.path.join(RESULTS, "mechanism_work", "axis_profile", "6EIZ")
RECEPT  = os.path.join(DATA, "docking_inputs", "receptors", "6EIZ.pdbqt")
LUMSUM  = os.path.join(RESULTS, "lumen_summary.csv")
LUMPROF = os.path.join(RESULTS, "lumen_profiles.csv")
P3COMP  = os.path.join(RESULTS, "hydrophobic_components.csv")
P3TERMS = os.path.join(RESULTS, "hydrophobic_ligand_terms.csv")
P3PRED  = os.path.join(RESULTS, "hydrophobic_predictor.csv")
GEOPRED = os.path.join(RESULTS, "geometry_predictors.csv")
LINRES  = os.path.join(RESULTS, "lining_residues.csv")
SHAPES  = os.path.join(RESULTS, "ligand_shapes.csv")

OUT_TERMS = os.path.join(RESULTS, "vina_score_terms.csv")
OUT_LOAD  = os.path.join(RESULTS, "loading_map.csv")
OUT_CAP   = os.path.join(RESULTS, "capacity.csv")
OUT_CAT   = os.path.join(RESULTS, "catalytic_positions.csv")
OUT_REACH = os.path.join(RESULTS, "reach_table.csv")
OUT_SUMM  = os.path.join(RESULTS, "descriptive_summary.csv")

SEC_NAMES = {1: "planted_checks", 2: "score_terms", 3: "loading_map",
             4: "capacity", 5: "catalytic_positions", 6: "summary"}

LABEL_IN_FORCE = "Inconclusive, test not sensitive"
POSE_LABEL     = "failed pose control"

# SIMPLE2 radii, the set ligand_shapes measured the twelve ligands with.
# Section 1 re-reads ligand_shapes and stops if any value differs.
SIMPLE2 = {"C": 1.85, "N": 1.75, "O": 1.65, "S": 2.00, "P": 2.10, "H": 1.00}
BACKBONE = {"N", "CA", "C", "O", "OXT"}

CANDIDATES = ["SER", "CYS", "THR", "ASP", "ASN", "HIS", "GLU", "GLN",
              "LYS", "ARG", "TYR"]
AA20 = ["ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
        "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"]

REF_PRIMARY = "DPH"
REF_BESIDE  = "Farnesol"

# The published Vina weights, as YOUR build prints them
# (results\logs\docking_setup_redock_section1_install_check.txt, lines 122-131). Section 1
# re-reads them from --help_advanced and stops if any value differs.
VINA_W = {"gauss1": -0.035579, "gauss2": -0.005156, "repulsion": 0.840245,
          "hydrophobic": -0.035069, "hydrogen": -0.587439}
VINA_TERMS = ["gauss1", "gauss2", "repulsion", "hydrophobic", "hydrogen"]
IDENTITY_TOL = 0.005        # kcal/mol, on the weighted-sum identity check

# Levitt M (1976) J Mol Biol 104:59-107, Table 1, page 65: b_AR, the distance
# from the alpha-carbon to the side-chain centroid, and the average radius of
# gyration of that centroid's sphere. Levitt's reach is read as their sum.
# Every value below was read off the printed page, not off the scan's text
# layer, which is damaged: the text layer gives Asn 1.46 and Gln 1.76 where
# the page prints 1.45 and 1.75. Glycine has no side chain and Levitt prints
# b_AR 0.0 with a dash for the radius; it is taken as 0.00 here.
# (b_AR, radius_of_gyration) in angstrom.
LEVITT = {
    "ALA": (0.77, 0.77), "VAL": (1.49, 1.29), "LEU": (2.08, 1.54),
    "ILE": (1.83, 1.56), "CYS": (1.38, 1.22), "MET": (2.34, 1.80),
    "PRO": (1.42, 1.25), "PHE": (2.97, 1.90), "TYR": (3.36, 2.13),
    "TRP": (3.58, 2.21), "ASP": (1.99, 1.43), "ASN": (1.98, 1.45),
    "GLU": (2.63, 1.77), "GLN": (2.58, 1.75), "HIS": (2.76, 1.78),
    "SER": (1.28, 1.08), "THR": (1.43, 1.24), "ARG": (3.72, 2.38),
    "LYS": (2.94, 2.08), "GLY": (0.00, 0.00),
}

CCD_URLS = ["https://files.rcsb.org/ligands/download/{R}.cif",
            "https://files.rcsb.org/ligands/view/{R}.cif",
            "https://www.ebi.ac.uk/pdbe/static/files/pdbechem_v2/{R}.cif"]

mod_ligand_shapes = None
mod_hydrophobic_predictor = None
mod_docking_setup_redock = None


# ------------------------------------------------------------------ helpers
def md5(path):
    h = hashlib.md5()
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


# ---------------------------------------------- the new code, item (g) reach
def reach_from_atoms(atoms):
    """atoms: list of (atom_name, element, x, y, z) for ONE residue.
    the reach definition: alpha-carbon to the farthest side-chain heavy atom's
    surface, SIMPLE2 radii, backbone and hydrogens excluded, glycine 0.0."""
    ca = None
    for nm, el, x, y, z in atoms:
        if nm == "CA":
            ca = np.array([x, y, z], float)
    if ca is None:
        return None, None
    best, which = 0.0, ""
    for nm, el, x, y, z in atoms:
        if nm in BACKBONE or el == "H" or el == "D":
            continue
        if el not in SIMPLE2:
            continue
        d = float(np.linalg.norm(np.array([x, y, z], float) - ca)) + SIMPLE2[el]
        if d > best:
            best, which = d, nm
    return best, which


def parse_ccd_cif(path):
    """Idealised coordinates out of a Chemical Component Dictionary entry."""
    import gemmi
    doc = gemmi.cif.read_file(path)
    blk = doc.sole_block()
    tab = blk.find("_chem_comp_atom.",
                   ["atom_id", "type_symbol",
                    "pdbx_model_Cartn_x_ideal", "pdbx_model_Cartn_y_ideal",
                    "pdbx_model_Cartn_z_ideal"])
    out = []
    for r in tab:
        try:
            out.append((r.str(0).strip().strip('"'), r.str(1).strip().upper(),
                        float(r[2]), float(r[3]), float(r[4])))
        except (ValueError, IndexError):
            continue
    return out


def parse_pdb_template(path):
    out = []
    for line in open(path):
        if not line.startswith(("ATOM", "HETATM")):
            continue
        nm = line[12:16].strip()
        el = (line[76:78].strip() or nm[0]).upper()
        out.append((nm, el, float(line[30:38]), float(line[38:46]), float(line[46:54])))
    return out


def fetch_ccd(res, L):
    """Fetch one residue entry, cache it, return (path, url, date)."""
    os.makedirs(CCDDIR, exist_ok=True)
    dest = os.path.join(CCDDIR, f"{res}.cif")
    meta = os.path.join(CCDDIR, f"{res}.source.txt")
    if os.path.exists(dest) and os.path.exists(meta):
        url, day = open(meta, encoding="utf-8").read().split("\n")[:2]
        return dest, url, day
    last = ""
    for tpl in CCD_URLS:
        url = tpl.format(R=res)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "lumen-anatomy/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                body = r.read()
            if len(body) < 200:
                last = f"{url} returned only {len(body)} bytes"
                continue
            with open(dest, "wb") as f:
                f.write(body)
            day = datetime.date.today().isoformat()
            with open(meta, "w", encoding="utf-8") as f:
                f.write(url + "\n" + day + "\n")
            return dest, url, day
        except Exception as e:
            last = f"{url} -> {type(e).__name__}: {e}"
            continue
    raise SystemExit(
        f"STOPPED: could not fetch the Chemical Component Dictionary entry for {res}.\n"
        f"  last attempt: {last}\n"
        f"  All three published addresses were tried. Nothing was guessed and no\n"
        f"  reach value was invented. Check this laptop's internet, or download the\n"
        f"  twenty residue entries by hand into data\\ccd\\ as <RES>.cif and rerun.")


def pdbfixer_templates_dir():
    try:
        import pdbfixer
    except ImportError:
        return None
    d = os.path.join(os.path.dirname(os.path.abspath(pdbfixer.__file__)), "templates")
    return d if os.path.isdir(d) else None


def build_reach_table(L):
    """the reach definition. Returns (reach dict, rows for the CSV, tolerance band)."""
    L("source: wwPDB Chemical Component Dictionary, idealised coordinates")
    ccd, rows = {}, []
    for res in AA20:
        path, url, day = fetch_ccd(res, L)
        r, which = reach_from_atoms(parse_ccd_cif(path))
        if r is None:
            raise SystemExit(f"STOPPED: no alpha-carbon in the dictionary entry for {res}")
        ccd[res] = r
        rows.append({"residue": res, "reach_ccd_A": r, "farthest_atom_ccd": which or "-",
                     "reach_levitt_A": sum(LEVITT[res]),
                     "source_url": url, "date_read": day})

    tdir = pdbfixer_templates_dir()
    if tdir is None:
        for r in rows:
            r["reach_pdbfixer_A"] = ""
            r["difference_A"] = ""
        levitt_check(L, rows)
        return ccd, rows, None

    L(f"cross-check source: PDBFixer standard residue geometry, {tdir}")
    worst, worst_res = 0.0, ""
    for r in rows:
        p = os.path.join(tdir, r["residue"] + ".pdb")
        if not os.path.exists(p):
            r["reach_pdbfixer_A"] = ""
            r["difference_A"] = ""
            continue
        v, _ = reach_from_atoms(parse_pdb_template(p))
        r["reach_pdbfixer_A"] = v
        d = abs(v - r["reach_ccd_A"])
        r["difference_A"] = d
        if d > worst:
            worst, worst_res = d, r["residue"]
    L(f"largest disagreement between the two sources: {worst:.4f} A at {worst_res}")
    L("That difference is the declared tolerance band on every position below.")
    L("It is not an error bar on the physics. It is how much the reach number")
    L("itself moves between two independent idealisations of the same residue.")
    levitt_check(L, rows)
    return ccd, rows, worst


def levitt_check(L, rows):
    """Rank-order cross-check against Levitt 1976 Table 1. Levitt locates an
    average side-chain sphere and we measure to the farthest atom's surface,
    so only the ORDER of the twenty residues is comparable. No Levitt value
    enters the map."""
    L("")
    L("second cross-check: Levitt M (1976) J Mol Biol 104:59-107, Table 1,")
    L("page 65. Reach read as b_AR plus the radius of gyration.")
    a = [r["reach_ccd_A"] for r in rows]
    b = [r["reach_levitt_A"] for r in rows]
    rho = mod_hydrophobic_predictor.spearman(a, b)
    L(f"Spearman of our reach against Levitt's over {len(rows)} residues: {rho:.4f}")
    L("This is an ORDER check and not an agreement test: the two measure")
    L("different lengths, so the angstrom values are not expected to match.")
    ours = [r["residue"] for r in sorted(rows, key=lambda r: r["reach_ccd_A"])]
    theirs = [r["residue"] for r in sorted(rows, key=lambda r: r["reach_levitt_A"])]
    moved = [(res, abs(ours.index(res) - theirs.index(res))) for res in ours]
    moved.sort(key=lambda t: -t[1])
    L("residues whose rank moves most between the two: "
      + ", ".join(f"{r} by {d}" for r, d in moved[:5] if d > 0))
    cand = [(r["residue"], r["reach_ccd_A"], r["reach_levitt_A"])
            for r in rows if r["residue"] in CANDIDATES]
    L("the eleven candidates, ours against Levitt's:")
    for res, u, v in sorted(cand, key=lambda t: t[1]):
        L(f"  {res}  ours {u:6.4f}   Levitt {v:6.4f}")


# --------------------------------------------------------------- SECTION 1
def section1(L):
    global mod_ligand_shapes, mod_hydrophobic_predictor, mod_docking_setup_redock
    stamp(L, [GEOPRED, P3PRED, P3COMP, P3TERMS, LINRES, LUMSUM, AXISCSV])
    L("")
    L("Planted-answer checks of the NEW code only. Everything reused from")
    L("ligand_shapes, docking_setup_redock and hydrophobic_predictor was already checked where it was written.")
    L("")
    fails = []

    def check(name, ok, got=""):
        L(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"   got {got}" if got != "" else ""))
        if not ok:
            fails.append(name)

    mod_ligand_shapes = load_script("mod_ligand_shapes", "ligand_shapes.py")
    mod_hydrophobic_predictor = load_script("mod_hydrophobic_predictor", "hydrophobic_predictor.py")
    mod_docking_setup_redock = load_script("mod_docking_setup_redock", "docking_setup_redock.py")

    L("1a. the radii and the weights are the ones already in force")
    check("SIMPLE2 identical to ligand_shapes", mod_ligand_shapes.SIMPLE2 == SIMPLE2, str(SIMPLE2))
    ok = os.path.exists(mod_docking_setup_redock.VINA_EXE)
    check("Vina executable present", ok, mod_docking_setup_redock.VINA_EXE)
    if ok:
        m = md5(mod_docking_setup_redock.VINA_EXE)
        check("Vina md5 matches the file the stored run read", m == mod_docking_setup_redock.VINA_MD5, m)
        rc, adv = run_vina(["--help_advanced"])
        seen = {}
        for line in adv.splitlines():
            t = line.strip()
            for k in VINA_TERMS:
                if t.startswith(f"--weight_{k} arg (="):
                    try:
                        seen[k] = float(t.split("(=")[1].split(")")[0])
                    except (IndexError, ValueError):
                        pass
        for k in VINA_TERMS:
            check(f"--weight_{k} printed by this build", k in seen)
            if k in seen:
                check(f"  its default equals the weight written in this script",
                      abs(seen[k] - VINA_W[k]) < 1e-9, f"{seen[k]!r}")
        check("--weight_rot printed by this build", "--weight_rot arg" in adv)

    L("")
    L("1b. the reach definition, on planted residues")
    # CA at the origin, one side-chain carbon 3.0 A out: 3.0 + 1.85 = 4.85
    a = [("N", "N", -1.0, 0.0, 0.0), ("CA", "C", 0.0, 0.0, 0.0),
         ("C", "C", 1.0, 0.0, 0.0), ("O", "O", 1.0, 1.0, 0.0),
         ("CB", "C", 3.0, 0.0, 0.0)]
    r, w = reach_from_atoms(a)
    check("one side-chain carbon 3.0 A from CA gives 4.8500", abs(r - 4.85) < 1e-9, f"{r:.4f}")
    check("  and names that atom", w == "CB", w)
    # the farthest wins, and backbone O at 5 A must be ignored
    b = a + [("CG", "C", 4.0, 0.0, 0.0), ("OXT", "O", 9.0, 0.0, 0.0)]
    r2, w2 = reach_from_atoms(b)
    check("the farthest side-chain atom wins, backbone ignored",
          abs(r2 - 5.85) < 1e-9 and w2 == "CG", f"{r2:.4f} {w2}")
    # hydrogens ignored
    c = a + [("HB1", "H", 8.0, 0.0, 0.0)]
    r3, _ = reach_from_atoms(c)
    check("hydrogens are ignored", abs(r3 - 4.85) < 1e-9, f"{r3:.4f}")
    # element radius is used, not one fixed number
    d = [("CA", "C", 0.0, 0.0, 0.0), ("SG", "S", 2.0, 0.0, 0.0)]
    r4, _ = reach_from_atoms(d)
    check("a sulfur uses the sulfur radius (2.0 + 2.00)", abs(r4 - 4.0) < 1e-9, f"{r4:.4f}")
    # glycine: no side-chain heavy atom
    g = [("N", "N", -1.0, 0, 0), ("CA", "C", 0, 0, 0), ("C", "C", 1.0, 0, 0),
         ("O", "O", 1.0, 1.0, 0)]
    r5, _ = reach_from_atoms(g)
    check("a residue with no side-chain heavy atom gives 0.0000", r5 == 0.0, f"{r5:.4f}")

    L("")
    L("1c. the substitution arithmetic of the catalytic-position map")
    # hole 3.60, current reach 3.93 (Leu-like), new reach 6.70 (Arg-like)
    newr = substitute(3.60, 3.93, 6.70)
    check("a longer residue narrows the hole by the difference",
          abs(newr - 0.83) < 1e-9, f"{newr:.4f}")
    newr2 = substitute(3.60, 6.70, 3.93)
    check("a shorter residue widens it by the same difference",
          abs(newr2 - 6.37) < 1e-9, f"{newr2:.4f}")
    check("available when the channel still clears the reference",
          available(3.60, 3.93, 2.45, 3.1750) is True)
    check("not available when it does not", available(3.60, 2.45, 6.70, 3.1750) is False)
    check("exactly at the reference counts as available",
          available(3.1750 + 1.0, 1.0, 1.0, 3.1750) is True)

    L("")
    L("1d. the capacity arithmetic of the two-molecule capacity")
    check("a 36 A run and an 18 A ligand gives 2.0000",
          abs(capacity(36.0, 18.0) - 2.0) < 1e-9)
    check("a longer ligand lowers the capacity",
          capacity(36.0, 19.0) < capacity(36.0, 18.0))
    check("a zero-length run gives 0.0000", capacity(0.0, 18.0) == 0.0)
    check("a zero-length ligand gives nothing, not infinity",
          capacity(36.0, 0.0) is None)
    # side by side: two circles of radius r fit where the channel reaches 2r
    s = np.arange(-10, 10.5, 0.5)
    prof = np.where(np.abs(s) <= 4.0, 7.0, 1.0)
    lon, tot, n = mod_hydrophobic_predictor.passable(s, prof, 2 * 3.0)
    check("side-by-side run found where the radius reaches twice the ligand",
          n == 1 and abs(lon - 8.0) < 0.26, f"longest {lon:.4f} in {n} run(s)")
    lon0, _, n0 = mod_hydrophobic_predictor.passable(s, prof, 2 * 3.6)
    check("and not found where it does not", n0 == 0 and lon0 == 0.0, f"{lon0:.4f}")

    geo = {(r["barrel_id"], r["ligand_name"]): r for r in read_csv(GEOPRED)}
    p3p = {(r["barrel_id"], r["ligand_name"]): r for r in read_csv(P3PRED)}
    comp = {(r["barrel_id"], r["ligand_name"]): r for r in read_csv(P3COMP)}
    mwof = {r["ligand_name"]: fnum(r["MW_P0L"]) for r in read_csv(SHAPES)}
    bad = []
    for key, g in geo.items():
        c = comp.get(key)
        if c is None:
            bad.append((key, "no component row"))
            continue
        for nm, mine, theirs in (
                ("P0_L", mwof.get(key[1]), fnum(g["P0_L_MW"])),
                ("P0_B", -fnum(c["r_lum_A"]), fnum(g["P0_B"])),
                ("GEOM", fnum(c["r_lig_A"]) - fnum(c["r_lum_A"]), fnum(g["P2_A"])),
                ("HYDRO", -fnum(c["B_A2"]), fnum(p3p[key]["HYDRO"]))):
            if mine is None or theirs is None or abs(mine - theirs) > 0.011:
                bad.append((key, f"{nm} {mine} vs {theirs}"))
    check(f"all four predictors reproduced on all {len(geo)} case rows",
          not bad, "" if not bad else f"{len(bad)} disagreements, first {bad[0]}")

    L("")
    if fails:
        L(f"{len(fails)} CHECK(S) FAILED: " + "; ".join(fails))
        return False
    L("ALL SECTION 1 CHECKS PASSED")
    return True


def substitute(r_hole, reach_now, reach_new):
    """the reach definition. The alpha-carbon does not move, so only the difference
    in reach changes the free radius."""
    return r_hole + reach_now - reach_new


def available(r_hole, reach_now, reach_new, r_ref):
    return bool(substitute(r_hole, reach_now, reach_new) >= r_ref)


def capacity(run_len, l_lig):
    if l_lig is None or l_lig <= 0:
        return None
    return float(run_len) / float(l_lig)


# --------------------------------------------------------------- SECTION 2
def run_vina(args):
    import subprocess
    p = subprocess.run([mod_docking_setup_redock.VINA_EXE] + [str(a) for a in args],
                       capture_output=True, text=True, errors="replace")
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def grab(text, label):
    for line in text.splitlines():
        if label in line and ":" in line:
            try:
                return float(line.split(":")[1].split("(")[0].strip())
            except ValueError:
                continue
    return None


def box_from_stored_stdout(path):
    cen, siz = None, None
    for line in open(path, encoding="utf-8", errors="replace"):
        t = line.strip()
        if t.startswith("Grid center"):
            p = t.replace("Grid center", "").replace(":", "").split()
            cen = [float(p[i]) for i in (1, 3, 5)]
        elif t.startswith("Grid size"):
            p = t.replace("Grid size", "").replace(":", "").split()
            siz = [float(p[i]) for i in (1, 3, 5)]
    return cen, siz


def section2(L):
    stamp(L, [AXISCSV, RECEPT, mod_docking_setup_redock.VINA_EXE],
          extra=f" | Vina md5 {md5(mod_docking_setup_redock.VINA_EXE)} | threads {mod_docking_setup_redock.THREADS}")

    rows_in = [r for r in read_csv(AXISCSV) if r["structure"] == "6EIZ"]
    scored = [r for r in rows_in if fnum(r["vina_score_only"]) is not None]
    L(f"6EIZ offsets on the stored grid: {len(rows_in)}, scored by the stored run: {len(scored)}")
    L("The unscored offsets are the ones where the ligand leaves the primary")
    L("box; they are carried through with a blank, not dropped silently.")

    win_lo = win_hi = None
    win_role = ""
    for r in read_csv(LUMSUM):
        if r["structure_id"] == "6EIZ":
            win_lo, win_hi = fnum(r["window_lo_A"]), fnum(r["window_hi_A"])
            win_role = r["role"]
    if win_lo is None or win_hi is None:
        raise SystemExit(
            "STOPPED: no lumen window for 6EIZ in results\\lumen_summary.csv, so\n"
            "  burial depth has no definition. Nothing was guessed.")
    L(f"6EIZ lumen window from the stored run: {win_lo} to {win_hi} A (role: {win_role})")

    out, worst, worst_at = [], 0.0, ""
    t0 = time.time()
    for i, r in enumerate(scored, 1):
        off = fnum(r["offset_A"])
        tag = f"{off:+05.1f}"
        lig = os.path.join(AXISDIR, f"lig_{tag}.pdbqt")
        ref = os.path.join(AXISDIR, f"vina_score_only_{tag}_stdout.txt")
        if not os.path.exists(lig) or not os.path.exists(ref):
            raise SystemExit(f"STOPPED: the stored run files missing for offset {tag}\n  {lig}\n  {ref}")
        cen, siz = box_from_stored_stdout(ref)
        if cen is None or siz is None:
            raise SystemExit(f"STOPPED: could not read the grid box out of {ref}")
        stored_inter = grab(open(ref, encoding="utf-8", errors="replace").read(),
                            "Final Intermolecular Energy")

        terms = {}
        for k in VINA_TERMS:
            args = ["--receptor", RECEPT, "--ligand", lig, "--scoring", "vina",
                    "--center_x", cen[0], "--center_y", cen[1], "--center_z", cen[2],
                    "--size_x", siz[0], "--size_y", siz[1], "--size_z", siz[2],
                    "--score_only", "--cpu", mod_docking_setup_redock.THREADS, "--verbosity", 1,
                    "--weight_rot", 0]
            for j in VINA_TERMS:
                args += [f"--weight_{j}", 1.0 if j == k else 0.0]
            rc, txt = run_vina(args)
            v = grab(txt, "Final Intermolecular Energy")
            if rc != 0 or v is None:
                raise SystemExit(f"STOPPED: Vina gave no intermolecular energy for "
                                 f"term {k} at offset {tag} (rc {rc})")
            terms[k] = v

        wsum = sum(VINA_W[k] * terms[k] for k in VINA_TERMS)
        dev = abs(wsum - stored_inter) if stored_inter is not None else None
        if dev is not None and dev > worst:
            worst, worst_at = dev, tag

        zs = []
        for line in open(lig, encoding="utf-8", errors="replace"):
            if line.startswith(("ATOM", "HETATM")):
                zs.append(float(line[46:54]))
        inside = sum(1 for z in zs if win_lo <= z <= win_hi) / max(len(zs), 1)

        row = {"structure": "6EIZ", "offset_A": off,
               "vina_total_stored": fnum(r["vina_score_only"]),
               "vina_inter_stored": stored_inter,
               "weighted_sum_of_terms": wsum,
               "identity_deviation": dev,
               "burial_fraction_in_window": inside}
        for k in VINA_TERMS:
            row[f"raw_{k}"] = terms[k]
            row[f"weighted_{k}"] = VINA_W[k] * terms[k]
        out.append(row)
        if i % 10 == 0 or i == len(scored):
            L(f"  {i} of {len(scored)} offsets done ({time.time()-t0:.0f} s)")

    L("")
    L(f"IDENTITY CHECK. The five raw terms times the published weights must")
    L(f"reproduce the intermolecular energy the stored run recorded with the default")
    L(f"weights, at every offset. Largest deviation {worst:.6f} kcal/mol"
      + (f" at {worst_at}." if worst_at else "."))
    if worst > IDENTITY_TOL:
        L(f"That is above the {IDENTITY_TOL} kcal/mol tolerance, so the per-term")
        return None, "route not verified"

    for k in VINA_TERMS:
        vals = [r[f"weighted_{k}"] for r in out]
        bur = [r["burial_fraction_in_window"] for r in out]
        rng = max(vals) - min(vals)
        rho = mod_hydrophobic_predictor.spearman(vals, bur) if len(set(bur)) > 1 else float("nan")
        L(f"  {k:<12}  {rng:>8.4f} kcal/mol                      {rho:>8.4f}")
    tot = [r["vina_total_stored"] for r in out]
    L(f"  (total)       {max(tot)-min(tot):>8.4f} kcal/mol")
    L(f"still carries the label \"{POSE_LABEL}\".")

    cols = (["structure", "offset_A", "vina_total_stored", "vina_inter_stored",
             "weighted_sum_of_terms", "identity_deviation",
             "burial_fraction_in_window"]
            + [f"raw_{k}" for k in VINA_TERMS]
            + [f"weighted_{k}" for k in VINA_TERMS])
    write_csv(OUT_TERMS, cols, out, L)
    return out, "verified"


# --------------------------------------------------------------- SECTION 3
def section3(L):
    stamp(L, [P3COMP, SHAPES, GEOPRED])

    mwof = {r["ligand_name"]: fnum(r["MW_P0L"]) for r in read_csv(SHAPES)}
    measured = {(r["barrel_id"], r["ligand_name"]) for r in read_csv(GEOPRED)}
    rows = []
    for c in read_csv(P3COMP):
        key = (c["barrel_id"], c["ligand_name"])
        r_lig, r_lum = fnum(c["r_lig_A"]), fnum(c["r_lum_A"])
        rows.append({
            "barrel_id": c["barrel_id"], "structure_id": c["structure_id"],
            "kind": c["kind"], "ligand_name": c["ligand_name"],
            "r_lig_A": r_lig, "r_lum_A": r_lum,
            "P0_L_MW": mwof.get(c["ligand_name"]),
            "P0_B": None if r_lum is None else -r_lum,
            "P2_A": None if None in (r_lig, r_lum) else r_lig - r_lum,
            "HYDRO": -fnum(c["B_A2"]),
            "cell_status": "measured" if key in measured else "prediction, untested"})
    nm = sum(1 for r in rows if r["cell_status"] == "measured")
    L(f"cells: {len(rows)} total, {nm} marked measured, {len(rows)-nm} labelled")
    L("\"prediction, untested\".")
    L(f"barrels {len({r['barrel_id'] for r in rows})}, "
      f"ligands {len({r['ligand_name'] for r in rows})}")
    if len(rows) != 732:
        L(f"WARNING: expected 732 cells, got {len(rows)}. asks")
    write_csv(OUT_LOAD, ["barrel_id", "structure_id", "kind", "ligand_name",
                         "r_lig_A", "r_lum_A", "P0_L_MW", "P0_B", "P2_A", "HYDRO",
                         "cell_status"], rows, L)
    return rows


# --------------------------------------------------------------- SECTION 4
def section4(L):
    stamp(L, [P3COMP, P3TERMS, LUMPROF, LUMSUM])

    sd = {r["ligand_name"]: fnum(r["L_lig_sd_A"]) for r in read_csv(P3TERMS)}
    widest = {}
    for r in read_csv(LUMSUM):
        if r["role"] == "primary":
            widest[r["barrel_id"]] = fnum(r["widest_radius_in_window_A"])

    prof = {}
    for r in read_csv(LUMPROF):
        if r["role"] != "primary" or r["in_window"] != "1":
            continue
        prof.setdefault(r["barrel_id"], []).append((fnum(r["s_A"]), fnum(r["radius_A"])))
    for k in prof:
        prof[k].sort()
    L(f"radius profiles read for {len(prof)} barrels, in-window samples only")

    rows = []
    for c in read_csv(P3COMP):
        bid, lig = c["barrel_id"], c["ligand_name"]
        r_lig = fnum(c["r_lig_A"])
        L_pass, L_lig = fnum(c["L_pass_A"]), fnum(c["L_lig_A"])
        s_sd = sd.get(lig)
        p = prof.get(bid)
        if p:
            s = np.array([x[0] for x in p]); rr = np.array([x[1] for x in p])
            lon2, tot2, n2 = mod_hydrophobic_predictor.passable(s, rr, 2.0 * r_lig)
        else:
            lon2, tot2, n2 = None, None, None
        rows.append({
            "barrel_id": bid, "structure_id": c["structure_id"], "kind": c["kind"],
            "ligand_name": lig, "r_lig_A": r_lig, "r_lum_A": fnum(c["r_lum_A"]),
            "L_pass_A": L_pass, "L_pass_total_A": fnum(c["L_pass_total_A"]),
            "n_stretches": c["n_stretches"],
            "L_lig_A": L_lig, "L_lig_sd_A": s_sd,
            "capacity_stacked": capacity(L_pass, L_lig),
            "capacity_stacked_at_L_minus_sd": capacity(L_pass, None if s_sd is None else L_lig - s_sd),
            "capacity_stacked_at_L_plus_sd": capacity(L_pass, None if s_sd is None else L_lig + s_sd),
            "two_r_lig_A": 2.0 * r_lig,
            "widest_radius_in_window_A": widest.get(bid),
            "side_by_side_fits": "" if widest.get(bid) is None else
                                 ("yes" if widest[bid] >= 2.0 * r_lig else "no"),
            "side_by_side_longest_run_A": lon2,
            "side_by_side_total_run_A": tot2,
            "side_by_side_n_stretches": n2})

    got2 = [r["capacity_stacked"] for r in rows
            if r["capacity_stacked"] is not None and r["capacity_stacked"] >= 2.0]
    sbs = [r for r in rows if r["side_by_side_fits"] == "yes"]
    zero = [r for r in rows if r["capacity_stacked"] == 0.0]
    L(f"cells {len(rows)}")
    L(f"  stacked capacity at or above 2.0 (two molecules end to end): {len(got2)}")
    L(f"  stacked capacity exactly 0 (no run of lumen admits the ligand): {len(zero)}")
    L(f"  side by side fits anywhere in the window: {len(sbs)}")
    L("")
    L("The plus-and-minus columns are CONVENTION 1's stated cost made visible.")
    flex = sorted(rows, key=lambda r: -(r["L_lig_sd_A"] or 0))[:1]
    if flex and flex[0]["L_lig_sd_A"]:
        f0 = flex[0]
        L(f"  worst case, {f0['ligand_name']}: length {f0['L_lig_A']:.4f} +/- "
          f"{f0['L_lig_sd_A']:.4f} A moves its capacity in "
          f"{f0['barrel_id']} from {f0['capacity_stacked_at_L_plus_sd']:.4f} "
          f"to {f0['capacity_stacked_at_L_minus_sd']:.4f}")
    write_csv(OUT_CAP, ["barrel_id", "structure_id", "kind", "ligand_name",
                        "r_lig_A", "r_lum_A", "L_pass_A", "L_pass_total_A",
                        "n_stretches", "L_lig_A", "L_lig_sd_A",
                        "capacity_stacked", "capacity_stacked_at_L_minus_sd",
                        "capacity_stacked_at_L_plus_sd", "two_r_lig_A",
                        "widest_radius_in_window_A", "side_by_side_fits",
                        "side_by_side_longest_run_A", "side_by_side_total_run_A",
                        "side_by_side_n_stretches"], rows, L)
    return rows


# --------------------------------------------------------------- SECTION 5
def section5(L):
    stamp(L, [LINRES, SHAPES])

    rlig = {r["ligand_name"]: fnum(r["r_lig_A"]) for r in read_csv(SHAPES)}
    refs = [(REF_PRIMARY, rlig[REF_PRIMARY], "primary"),
            (REF_BESIDE, rlig[REF_BESIDE], "reported beside")]
    for nm, v, role in refs:
        L(f"reference ligand: {nm} cross-section {v:.4f} A ({role})")
    L("")

    reach, reach_rows, band = build_reach_table(L)
    write_csv(OUT_REACH, ["residue", "reach_ccd_A", "farthest_atom_ccd",
                          "reach_pdbfixer_A", "difference_A", "reach_levitt_A",
                          "source_url", "date_read"], reach_rows, L)
    L("")
    L("reach, angstrom from the alpha-carbon to the farthest side-chain atom's")
    L("surface, shortest first:")
    for res, v in sorted(reach.items(), key=lambda kv: kv[1]):
        L(f"  {res}  {v:7.4f}" + ("   <- candidate" if res in CANDIDATES else ""))
    L("")

    lining = [r for r in read_csv(LINRES) if r["lining"] == "1" and r["role"] == "primary"]
    L(f"lining positions in the 61 primary barrels: {len(lining)}")
    unknown = sorted({r["resname"] for r in lining if r["resname"] not in reach})
    if unknown:
        L(f"residue names with no dictionary entry, skipped and reported: {unknown}")

    rows, skipped = [], 0
    for r in lining:
        now = r["resname"]
        if now not in reach:
            skipped += 1
            continue
        r_hole = fnum(r["r_hole_A"])
        if r_hole is None:
            skipped += 1
            continue
        for cand in CANDIDATES:
            newr = substitute(r_hole, reach[now], reach[cand])
            row = {"barrel_id": r["barrel_id"], "structure_id": r["structure_id"],
                   "kind": r["kind"], "chain": r["chain"], "resnum": r["resnum"],
                   "layer": r["layer"], "heptad": r["heptad"],
                   "residue_now": now, "reach_now_A": reach[now],
                   "candidate": cand, "reach_candidate_A": reach[cand],
                   "s_A": fnum(r["s_A"]), "d_axis_A": fnum(r["d_axis_A"]),
                   "r_hole_now_A": r_hole, "r_hole_after_A": newr,
                   "tolerance_band_A": band}
            for nm, v, _ in refs:
                tag = nm.lower().replace(" ", "_")
                row[f"available_{tag}"] = "yes" if newr >= v else "no"
                if band is None:
                    row[f"available_{tag}_within_band"] = ""
                else:
                    hi, lo = newr + band, newr - band
                    row[f"available_{tag}_within_band"] = (
                        "yes" if lo >= v else ("no" if hi < v else "borderline"))
            rows.append(row)
    if skipped:
        L(f"positions skipped: {skipped}")

    L("")
    for nm, v, role in refs:
        tag = nm.lower().replace(" ", "_")
        yes = sum(1 for r in rows if r[f"available_{tag}"] == "yes")
        bord = sum(1 for r in rows if r[f"available_{tag}_within_band"] == "borderline")
        barrels = len({r["barrel_id"] for r in rows if r[f"available_{tag}"] == "yes"})
        L(f"{nm} ({role}): {yes} of {len(rows)} position-and-candidate pairs stay")
        L(f"  at or above {v:.4f} A, across {barrels} barrels; {bord} are")
        L(f"  borderline inside the tolerance band and are not worth bench time.")
    L("")
    L("The two reference ligands differ by 0.0600 A in cross-section, so the")
    L("two maps were expected to differ very little; the counts above say by")
    L("how much they actually do.")

    cols = ["barrel_id", "structure_id", "kind", "chain", "resnum", "layer",
            "heptad", "residue_now", "reach_now_A", "candidate",
            "reach_candidate_A", "s_A", "d_axis_A", "r_hole_now_A",
            "r_hole_after_A", "tolerance_band_A"]
    for nm, _, _ in refs:
        tag = nm.lower().replace(" ", "_")
        cols += [f"available_{tag}", f"available_{tag}_within_band"]
    write_csv(OUT_CAT, cols, rows, L)
    return rows, reach_rows, band


# --------------------------------------------------------------- SECTION 6
def section6(L, terms, route, load, cap, cat, band):
    rows = [
        {"item": "score-term dissection",
         "output": os.path.relpath(OUT_TERMS, ROOT),
         "n": 0 if not terms else len(terms),
         "note": f"route: {route}; description only, no pass-or-fail rule"},
        {"item": "loading map",
         "output": os.path.relpath(OUT_LOAD, ROOT), "n": len(load),
         "note": "PREDICTION ONLY. No statistic may ever be computed on it"},
        {"item": "two-molecule capacity",
         "output": os.path.relpath(OUT_CAP, ROOT), "n": len(cap),
         "note": "stacked and side-by-side both reported; neither is primary"},
        {"item": "catalytic-position map",
         "output": os.path.relpath(OUT_CAT, ROOT), "n": len(cat),
         "note": f"conditional on {REF_PRIMARY} primary and the named bulk "
                 f"model; tolerance band {band}"},
        {"item": "bulk model reach table",
         "output": os.path.relpath(OUT_REACH, ROOT), "n": len(AA20),
         "note": "wwPDB Chemical Component Dictionary, cross-checked against "
                 "PDBFixer in angstrom and against Levitt 1976 in rank order"},
    ]
    for r in rows:
        L(f"  {r['item']:<30} {r['n']:>6} rows  -> {r['output']}")
        L(f"       {r['note']}")
    L("")
    L(f"The overall result is unchanged: \"{LABEL_IN_FORCE}\".")
    L(f"Every Vina number in this script carries the label \"{POSE_LABEL}\".")
    write_csv(OUT_SUMM, ["item", "output", "n", "note"], rows, L, nd=0)


# -------------------------------------------------------------------- main
if __name__ == "__main__":
    t0 = time.time()
    logs = {}

    def open_log(k):
        L = Log(f"descriptive_measures_section{k}_{SEC_NAMES[k]}.txt")
        logs[k] = L
        if L.moved:
            L(f"earlier log kept as {os.path.basename(L.moved)}")
        L(f"# ---- SECTION {k}: {SEC_NAMES[k]} ----")
        return L

    try:
        L1 = open_log(1)
        if not section1(L1):
            L1("")
            L1("Section 1 failed, so no descriptive value was computed.")
            L1("# ---- END OF SECTION 1 ----")
            L1.close()
            sys.exit(1)
        L1("# ---- END OF SECTION 1 ----")
        L1.close()

        L2 = open_log(2)
        terms, route = section2(L2)
        L2("# ---- END OF SECTION 2 ----")
        L2.close()

        L3 = open_log(3)
        load = section3(L3)
        L3("# ---- END OF SECTION 3 ----")
        L3.close()

        L4 = open_log(4)
        cap = section4(L4)
        L4("# ---- END OF SECTION 4 ----")
        L4.close()

        L5 = open_log(5)
        cat, reach_rows, band = section5(L5)
        L5("# ---- END OF SECTION 5 ----")
        L5.close()

        L6 = open_log(6)
        section6(L6, terms, route, load, cap, cat, band)
        L6("# ---- END OF SECTION 6 ----")
        L6.close()
    except SystemExit as e:
        for k, L in logs.items():
            try:
                L(str(e)); L(f"# ---- END OF SECTION {k} ----"); L.close()
            except Exception:
                pass
        raise
    except Exception:
        for k, L in logs.items():
            try:
                L("ERROR: " + traceback.format_exc())
                L(f"# ---- END OF SECTION {k} ----"); L.close()
            except Exception:
                pass
        raise

    print()
    print("SCRIPT 22 FINISHED in %.1f s" % (time.time() - t0))
