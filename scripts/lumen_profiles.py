"""Measure the lumen radius profile of every barrel structure with HOLE.

Run from the repository root:  python scripts/lumen_profiles.py
"""
import os, sys, glob, hashlib, datetime, csv, re, shutil, subprocess, tempfile, traceback
import numpy as np

ROOT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW    = os.path.join(ROOT, "data", "structures", "pdb_raw")
MODELS = os.path.join(ROOT, "data", "structures", "models")
STRUCT = os.path.join(ROOT, "data", "structures")
RESULTS = os.path.join(ROOT, "results")
LOGDIR = os.path.join(ROOT, "results", "logs")
os.makedirs(LOGDIR, exist_ok=True)

HOLE_BUILD = "hole2-2.3.1-h3b12eaf_1 (conda-forge, sha256 3d0664b43e85c195b523167e2e6aa3babd617888df5ef0b80684f7b6b9b2afcb)"
SAMPLE = 0.25
ENDRAD = 22.0          # mdahole2 0.5.0 default end_radius; checked in the
SEED   = 20261031
SEED2  = 1

# SIMPLE2_RAD copied verbatim from mdahole2 0.5.0, mdahole2/analysis/templates.py
# (the default radius set when HOLE is run through MDAnalysis, as in Thomas 2018).
SIMPLE2_RAD = r"""
remark: Time-stamp: <2005-11-21 13:57:55 oliver> [OB]
remark: van der Waals radii: AMBER united atom
remark: from Weiner et al. (1984), JACS, vol 106 pp765-768
remark: Simple - Only use one value for each element C O H etc.
remark: van der Waals radii
remark: general last
VDWR C??? ??? 1.85
VDWR O??? ??? 1.65
VDWR S??? ??? 2.00
VDWR N??? ??? 1.75
VDWR H??? ??? 1.00
VDWR H?   ??? 1.00
VDWR P??? ??? 2.10
remark: ASN, GLN polar H (odd names for these atoms in xplor)
VDWR E2?  GLN 1.00
VDWR ?  ASN 1.00
remark: amber lone pairs on sulphurs
VDWR LP?? ??? 0.00
remark: for some funny reason it wants radius for K even though
remark: it is on the exclude list
remark: Use Pauling hydration radius (Hille 2001) [OB]
VDWR K?   ??? 1.33
VDWR NA?  ??? 0.95
VDWR CL?  ??? 1.81
remark: funny hydrogens in gA structure [OB]
VDWR 1H?  ??? 1.00
VDWR 2H?  ??? 1.00
VDWR 3H?  ??? 1.00
remark: need bond rad for molqpt option
BOND C??? 0.85
BOND N??? 0.75
BOND O??? 0.7
BOND S??? 1.1
BOND H??? 0.5
BOND P??? 1.0
BOND ???? 0.85
"""
IODINE_LINE = ("remark: added: iodine, largest value in set\nVDWR I??? ??? 2.00\n"
               "remark: added: bromine, treated as iodine\nVDWR BR?? ??? 2.00\n")

class Log:
    def __init__(self, name):
        self.path = os.path.join(LOGDIR, name)
        self.f = open(self.path, "a", encoding="utf-8")
    def say(self, *a):
        s = " ".join(str(x) for x in a)
        print(s); self.f.write(s + "\n"); self.f.flush()
    def close(self):
        self.f.close()

def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def find_hole():
    exe = os.environ.get("HOLE_EXE") or shutil.which("hole")
    if not exe:
        guess = os.path.expanduser("~/tools/cf/env/bin/hole")
        exe = guess if os.path.exists(guess) else None
    if not exe:
        raise RuntimeError("HOLE not found: set HOLE_EXE or put hole on PATH")
    return exe

def rad_text():
    return SIMPLE2_RAD.lstrip("\n").replace("remark: need bond rad", IODINE_LINE + "remark: need bond rad")

def write_pdb(path, atoms):
    """atoms: list of (atom_name, res_name, chain, res_num, element, xyz)."""
    with open(path, "w") as f:
        for i, (an, rn, ch, rnum, el, p) in enumerate(atoms, 1):
            name = (" " + an) if len(an) < 4 else an
            f.write("ATOM  %5d %-4s %3s %1s%4d    %8.3f%8.3f%8.3f  1.00  0.00          %2s\n"
                    % (i % 100000, name[:4], rn, ch, rnum % 10000, p[0], p[1], p[2], el))
        f.write("END\n")

HOLE_INPUT = """! lumen radius profile
COORD {coord}
RADIUS {rad}
SPHPDB {sph}
SAMPLE {sample:f}
ENDRAD {endrad:f}
CPOINT {cp[0]:.6f} {cp[1]:.6f} {cp[2]:.6f}
CVECT {cv[0]:.6f} {cv[1]:.6f} {cv[2]:.6f}
RASEED {seed:d}
SHORTO 0
"""

def run_hole(atoms, cpoint, cvect, exe, keep_text=False, seed=None):
    """Run HOLE on a list of atoms. Returns (s, r): s = coordinate along cvect
    measured from cpoint (A), r = pore radius (A), sampled points only."""
    cv = np.asarray(cvect, float); cv = cv / np.linalg.norm(cv)
    cp = np.asarray(cpoint, float)
    d = tempfile.mkdtemp(prefix="h07_")
    try:
        write_pdb(os.path.join(d, "in.pdb"), atoms)
        with open(os.path.join(d, "r.rad"), "w") as f:
            f.write(rad_text())
        inp = HOLE_INPUT.format(coord="in.pdb", rad="r.rad", sph="out.sph", sample=SAMPLE,
                                endrad=ENDRAD, cp=cp, cv=cv, seed=SEED if seed is None else seed)
        p = subprocess.run([exe], input=inp, cwd=d, capture_output=True, text=True, timeout=600)
        out = p.stdout
        rows = []
        for line in out.splitlines():
            if line.rstrip().endswith("(sampled)"):
                parts = line.split()
                rows.append((float(parts[0]), float(parts[1])))
        if not rows:
            raise RuntimeError("HOLE gave no profile (return code %d). Last lines:\n%s"
                               % (p.returncode, "\n".join(out.splitlines()[-15:])))
        rows.sort()
        s = np.array([a for a, _ in rows]) - float(np.dot(cp, cv))
        r = np.array([b for _, b in rows])
        return (s, r, inp, out) if keep_text else (s, r)
    finally:
        shutil.rmtree(d, ignore_errors=True)

# --------------------------------------------------------------------------
# Section 1: install check and made-up ring tests
# --------------------------------------------------------------------------

def ring_atoms(R, z, spacing, phase=0.0):
    k = int(np.ceil(2 * np.pi * R / spacing))
    t = 2 * np.pi * (np.arange(k) + phase) / k
    return [np.array([R * np.cos(a), R * np.sin(a), z]) for a in t]

def cylinder(R, zmin=-15.0, zmax=15.0, dz=0.7, spacing=0.7):
    pts = []
    for j, z in enumerate(np.arange(zmin, zmax + 1e-6, dz)):
        pts += ring_atoms(R, z, spacing, phase=0.5 * (j % 2))
    return pts

def as_atoms(pts):
    return [("CA", "ALA", "A", i + 1, "C", p) for i, p in enumerate(pts)]

def section1():
    log = Log("lumen_profiles_section1_hole_checks.txt")
    try:
        log.say("# ---- SECTION 1: HOLE install check and made-up ring tests ----")
        log.say("run at", datetime.datetime.now().isoformat(timespec="seconds"),
                "| python", sys.version.split()[0], "| numpy", np.__version__)
        exe = find_hole()
        log.say("HOLE binary:", exe, "| md5", md5(exe))
        log.say("HOLE build (fetched by hand from conda-forge):", HOLE_BUILD)
        log.say("settings: SAMPLE %.2f | ENDRAD %.1f | RASEED %d" % (SAMPLE, ENDRAD, SEED))
        log.say("")
        log.say("radius file used (SIMPLE2_RAD from mdahole2 0.5.0, plus the iodine line):")
        for line in rad_text().splitlines():
            log.say("   " + line)
        log.say("")
        # check that the carbon value we test against is the one in the file
        rC = float(re.search(r"^VDWR C\?\?\? \?\?\? ([0-9.]+)", rad_text(), re.M).group(1))
        log.say("carbon radius read from the file: %.2f A" % rC)
        results = []

        # T1: straight cylinders of carbon atoms, known open radius R - rC
        log.say("")
        log.say("T1 straight walls of carbon atoms (0.7 A spacing), axis z, measured over |s| <= 8 A")
        for R in (4.0, 6.0, 9.0):
            s, r, inp, out = run_hole(as_atoms(cylinder(R)), (0, 0, 0), (0, 0, 1), exe, keep_text=True)
            if R == 4.0:
                log.say("   HOLE input used (first test, printed once):")
                for line in inp.splitlines():
                    log.say("      " + line)
            m = np.abs(s) <= 8.0
            exp = R - rC
            got, med = r[m].min(), np.median(r[m])
            ok = abs(got - exp) <= 0.1 and abs(med - exp) <= 0.1
            log.say("   wall R %.1f | expected %.3f | narrowest %.3f | median %.3f | max %.3f | %s"
                    % (R, exp, got, med, r[m].max(), "PASS" if ok else "FAIL"))
            results.append(ok)

        # T2: planted constriction, one ring of R 4.0 at z = 0 inside a wall of R 7.0
        log.say("")
        log.say("T2 planted constriction: wall R 7.0, one ring R 4.0 at z = 0")
        pts = cylinder(7.0) + ring_atoms(4.0, 0.0, 0.7)
        s, r = run_hole(as_atoms(pts), (0, 0, 0.3), (0, 0, 1), exe)
        m = np.abs(s) <= 8.0
        i = int(np.argmin(np.where(m, r, np.inf)))
        exp = 4.0 - rC
        # CPOINT is at z 0.3, so s is measured from z 0.3: the ring sits at s = -0.3
        ok = abs(r[i] - exp) <= 0.1 and abs((s[i] + 0.3)) <= 0.5
        log.say("   expected %.3f at z 0.0 | narrowest %.3f at z %.2f | %s"
                % (exp, r[i], s[i] + 0.3, "PASS" if ok else "FAIL"))
        results.append(ok)
        base = (s.copy(), r.copy())

        # T3: the same object turned and moved; CVECT and CPOINT given in the new frame
        log.say("")
        log.say("T3 the T2 object turned by a random rotation and moved by (11, -7, 23) A")
        rng = np.random.default_rng(SEED)
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
        t = np.array([11.0, -7.0, 23.0])
        pts2 = [q @ p + t for p in pts]
        s2, r2 = run_hole(as_atoms(pts2), q @ np.array([0, 0, 0.3]) + t, q @ np.array([0, 0, 1.0]), exe)
        m2 = np.abs(s2) <= 8.0
        i2 = int(np.argmin(np.where(m2, r2, np.inf)))
        ok = abs(r2[i2] - r[i]) <= 0.02 and abs(s2[i2] - s[i]) <= 0.3
        log.say("   narrowest %.3f at s %.2f (T2 gave %.3f at s %.2f) | %s"
                % (r2[i2], s2[i2], r[i], s[i], "PASS" if ok else "FAIL"))
        results.append(ok)

        # T4: same input, same seed, run again: identical profile
        log.say("")
        log.say("T4 T2 run a second time with the same seed")
        s3, r3 = run_hole(as_atoms(pts), (0, 0, 0.3), (0, 0, 1), exe)
        same = len(s3) == len(base[0]) and np.array_equal(s3, base[0]) and np.array_equal(r3, base[1])
        log.say("   profile points %d and %d | identical: %s | %s"
                % (len(base[0]), len(s3), same, "PASS" if same else "FAIL"))
        results.append(same)

        log.say("")
        log.say("SUMMARY: %d of %d tests passed -> %s"
                % (sum(results), len(results), "HOLE ACCEPTED" if all(results) else "STOP: HOLE NOT ACCEPTED"))
    except Exception:
        log.say("ERROR in section 1:"); log.say(traceback.format_exc())
    finally:
        log.say("# ---- END OF SECTION 1 ----"); log.close()


# --------------------------------------------------------------------------
# Structure preparation, shared by sections 2 onwards
# --------------------------------------------------------------------------
import gemmi

def helix_ranges(xyz):
    """Same rule as helices_of_chain() in build_barrel_table (copied, not imported, so
    build_barrel_table stays untouched), but returns index ranges (a, b) with b
    exclusive. Section 2 checks the helix counts against crystal_inventory.csv."""
    n = len(xyz)
    if n < 10:
        return []
    brk = np.r_[np.linalg.norm(xyz[1:] - xyz[:-1], axis=1) > 4.2, True]
    d = lambda i, j: np.linalg.norm(xyz[j] - xyz[i])
    hel = np.zeros(n, bool)
    for k in range(2, n - 2):
        if brk[k-2:k+2].any():
            continue
        hel[k] = d(k-1, k+2) < 6.0 and d(k-2, k+1) < 6.0 and d(k-2, k+2) < 7.0
    runs, i = [], 0
    while i < n:
        if hel[i]:
            j = i
            while j + 1 < n and hel[j+1] and not brk[j]:
                j += 1
            runs.append((i, j)); i = j + 1
        else:
            i += 1
    out = []
    for i, j in runs:
        cuts, prev = [i], None
        for k in range(i + 4, j - 2):
            v = xyz[k:k+4].mean(0) - xyz[k-4:k].mean(0)
            v /= np.linalg.norm(v)
            if prev is not None and np.dot(v, prev) < 0.5:
                cuts.append(k); prev = None
                continue
            prev = v
        cuts.append(j + 1)
        for a, b in zip(cuts[:-1], cuts[1:]):
            if b - a >= 10:
                out.append((a, b))
    return out

def load_clean(path):
    st = gemmi.read_structure(path)
    st.setup_entities()
    st.remove_alternative_conformations()      # keeps the first altloc
    st.remove_hydrogens()
    st.remove_ligands_and_waters()
    return st

def lumen_helices(path):
    """Returns a dict: helices (list of (chain, residues, CA xyz)), axis, cpoint,
    window (smin, smax), counts. Ring and inner-helix rules as build_barrel_table
    section 1: axis = main eigenvector of the helix-direction tensor; rings
    split at gaps > 20 A along the axis, the ring holding the first chain is
    kept; inner vs outer split at the largest gap (> 3 A) in helix distance
    from the axis, only if the outer set all point one way; two passes."""
    st = load_clean(path)
    model = st[0]
    helices = []
    first_chain = None
    for ch in model:
        res = [r for r in ch if r.entity_type == gemmi.EntityType.Polymer and r.find_atom("CA", "*") is not None]
        if not res:
            continue
        if first_chain is None:
            first_chain = ch.name
        xyz = np.array([r.find_atom("CA", "*").pos.tolist() for r in res])
        for a, b in helix_ranges(xyz):
            helices.append((ch.name, res[a:b], xyz[a:b]))
    if not helices:
        raise RuntimeError("no helices found in " + path)
    T = np.zeros((3, 3))
    for _, _, h in helices:
        dv = h[-4:].mean(0) - h[:4].mean(0); dv /= np.linalg.norm(dv)
        T += np.outer(dv, dv)
    axis = np.linalg.eigh(T)[1][:, -1]
    cen = np.vstack([h for _, _, h in helices]).mean(0)
    cosv, proj = [], []
    for _, _, h in helices:
        dv = h[-4:].mean(0) - h[:4].mean(0)
        cosv.append(float(np.dot(dv / np.linalg.norm(dv), axis)))
        proj.append(float(np.dot(h.mean(0) - cen, axis)))
    order = np.argsort(proj)
    rings, cur = [], [order[0]]
    for a, b in zip(order[:-1], order[1:]):
        if proj[b] - proj[a] > 20.0:
            rings.append(cur); cur = []
        cur.append(b)
    rings.append(cur)
    kept = [rg for rg in rings if any(helices[i][0] == first_chain for i in rg)][0]
    c0 = np.vstack([helices[i][2] for i in kept]).mean(0)
    inner = list(kept)
    for _pass in range(2):
        rad = []
        for i in kept:
            c = helices[i][2].mean(0) - c0
            rad.append(float(np.linalg.norm(c - np.dot(c, axis) * axis)))
        rs = sorted(rad); gaps = [b - a for a, b in zip(rs[:-1], rs[1:])]
        inner = list(kept)
        if gaps and max(gaps) > 3.0:
            cut = rs[int(np.argmax(gaps))]
            cand = [i for i, r in zip(kept, rad) if r <= cut]
            outer = [i for i in kept if i not in cand]
            if len({cosv[i] > 0 for i in outer}) == 1:
                inner = cand
        c0 = np.vstack([helices[i][2] for i in inner]).mean(0)
    inner = sorted(inner)
    # axis recomputed on the lumen-lining helices only; sign set so the axis
    # runs N to C along the first lumen-lining helix (C-terminus is +s in a
    # parallel barrel, as in Thomas Supp Fig 10)
    T = np.zeros((3, 3))
    for i in inner:
        h = helices[i][2]; dv = h[-4:].mean(0) - h[:4].mean(0); dv /= np.linalg.norm(dv)
        T += np.outer(dv, dv)
    w, v = np.linalg.eigh(T)
    ax = v[:, -1]
    h0 = helices[inner[0]][2]
    if np.dot(h0[-4:].mean(0) - h0[:4].mean(0), ax) < 0:
        ax = -ax
    cpoint = np.vstack([helices[i][2] for i in inner]).mean(0)
    lo, hi = [], []
    for i in inner:
        s = (helices[i][2] - cpoint) @ ax
        lo.append(s.min()); hi.append(s.max())
    up = sum(1 for i in inner if np.dot(helices[i][2][-4:].mean(0) - helices[i][2][:4].mean(0), ax) > 0)
    atoms = []
    for i in inner:
        chn, res, _ = helices[i]
        for r in res:
            for a in r:
                atoms.append((a.name, r.name, "A", r.seqid.num, a.element.name.upper(), a.pos.tolist()))
    return {"helices": [helices[i] for i in inner], "n_ring": len(kept), "n_inner": len(inner),
            "n_up": up, "n_rings": len(rings), "axis": ax, "eig": w, "cpoint": cpoint,
            "window": (max(lo), min(hi)), "atoms": atoms,
            "chains": sorted({helices[i][0] for i in inner})}

def measure(path, exe, drop_elements=(), seed=None):
    g = lumen_helices(path)
    atoms = [a for a in g["atoms"] if a[4] not in drop_elements]
    s, r = run_hole(atoms, g["cpoint"], g["axis"], exe, seed=seed)
    w0, w1 = g["window"]
    m = (s >= w0) & (s <= w1)
    if not m.any():
        raise RuntimeError("no HOLE points inside the window")
    i = int(np.argmin(np.where(m, r, np.inf)))
    j = int(np.argmax(np.where(m, r, -np.inf)))
    g.update({"s": s, "r": r, "in_window": m, "rmin": float(r[i]), "s_rmin": float(s[i]),
              "rmax": float(r[j]), "s_rmax": float(s[j]), "n_atoms": len(atoms)})
    return g

def local_minima(s, r, m, sep=3.0):
    idx = [k for k in range(1, len(r) - 1) if m[k] and r[k] <= r[k-1] and r[k] <= r[k+1]]
    idx.sort(key=lambda k: r[k])
    keep = []
    for k in idx:
        if all(abs(s[k] - s[q]) >= sep for q in keep):
            keep.append(k)
    return sorted(keep, key=lambda k: s[k])

def inventory():
    with open(os.path.join(STRUCT, "crystal_inventory.csv"), encoding="utf-8") as f:
        return {r["pdb_code"]: r for r in csv.DictReader(f)}

PW = {"4PN8": ("CC-Pent", [7.07, 3.68, 7.44, 5.33, 6.71, 3.00, 5.97, 4.87, 3.34, 6.06, 5.58, 7.31, 7.80]),
      "4PN9": ("CC-Hex2", [6.94, 5.14, 7.23, 6.47, 6.04, 5.01, 6.28, 5.36, 4.69, 7.66, 6.55, 5.46, 8.43]),
      "4PNA": ("CC-Hept", [8.09, 5.76, 10.11, 7.16, 7.64, 5.41, 7.29, 7.29, 9.93, 9.65, 7.22, 7.06, 5.73])}
FIG10 = {"4PN8": 1.3, "4PN9": 2.2, "4PNA": 2.6}
STOP_DIAM = 1.0

def section2():
    log = Log("lumen_profiles_section2_published_check.txt")
    try:
        log.say("run at", datetime.datetime.now().isoformat(timespec="seconds"),
                "| python", sys.version.split()[0], "| numpy", np.__version__, "| gemmi", gemmi.__version__)
        exe = find_hole()
        log.say("HOLE binary:", exe, "| md5", md5(exe))
        inv = inventory()
        out = {}
        for code in ("4PN8", "4PN9", "4PNA"):
            name, pw = PW[code]
            path = os.path.join(RAW, "%s-assembly1.cif.gz" % code)
            log.say("")
            log.say("== %s %s | %s | md5 %s" % (code, name, os.path.basename(path), md5(path)))
            if md5(path) != inv[code]["md5"]:
                raise RuntimeError("md5 differs from crystal_inventory.csv for " + code)
            g = measure(path, exe)
            ok_count = g["n_inner"] == int(inv[code]["inner_helices"])
            log.say("   lumen-lining helices %d (inventory says %s: %s) | %d up | chains %s"
                    % (g["n_inner"], inv[code]["inner_helices"], "same" if ok_count else "DIFFERENT",
                       g["n_up"], " ".join(g["chains"])))
            if not ok_count:
                raise RuntimeError("helix count disagrees with build_barrel_table for " + code)
            log.say("   helix lengths (residues):", " ".join(str(len(h[1])) for h in g["helices"]),
                    "| atoms given to HOLE:", g["n_atoms"])
            log.say("   axis tensor eigenvalues:", " ".join("%.2f" % x for x in g["eig"]))
            w0, w1 = g["window"]
            log.say("   window along the axis: %.2f to %.2f A (%.1f A long)" % (w0, w1, w1 - w0))
            mins = local_minima(g["s"], g["r"], g["in_window"])
            log.say("   local minima in window (s A: radius A):",
                    "  ".join("%.1f: %.2f" % (g["s"][k], g["r"][k]) for k in mins))
            log.say("   profile every 1 A inside the window (s: r):")
            m = g["in_window"]; ss, rr = g["s"][m], g["r"][m]
            line = []
            for k in range(len(ss)):
                if abs(ss[k] - round(ss[k])) < 0.126:
                    line.append("%.0f:%.2f" % (ss[k], rr[k]))
            for k in range(0, len(line), 8):
                log.say("      " + "  ".join(line[k:k+8]))
            dmin = 2 * g["rmin"]
            pwmin = min(pw)
            diff = dmin - pwmin
            log.say("   NARROWEST: radius %.2f A at s %.2f | diameter %.2f A | PoreWalker min %.2f A "
                    "| difference %+.2f A | Fig 10 HOLE radius by eye %.1f A (ours %+.2f)"
                    % (g["rmin"], g["s_rmin"], dmin, pwmin, diff, FIG10[code], g["rmin"] - FIG10[code]))
            log.say("   widest inside window: radius %.2f A (diameter %.2f) | PoreWalker max: 12 positions "
                    "%.2f, 13 positions %.2f (reported only)" % (g["rmax"], 2 * g["rmax"], max(pw[:12]), max(pw)))
            out[code] = (name, dmin, pwmin, diff)
        log.say("")
        log.say("STOP CHECK: |our narrowest diameter - PoreWalker min| <= %.1f A, "
                "and order CC-Pent < CC-Hex2 < CC-Hept" % STOP_DIAM)
        within = True
        for code, (name, dmin, pwmin, diff) in out.items():
            ok = abs(diff) <= STOP_DIAM
            within &= ok
            log.say("   %-8s ours %.2f | PoreWalker %.2f | difference %+.2f | %s"
                    % (name, dmin, pwmin, diff, "within" if ok else "OUTSIDE"))
        order = out["4PN8"][1] < out["4PN9"][1] < out["4PNA"][1]
        log.say("   order CC-Pent < CC-Hex2 < CC-Hept: %s" % ("kept" if order else "BROKEN"))
        log.say("RESULT: %s" % ("PASS" if (within and order) else "STOP"))
    except Exception:
        log.say("ERROR in section 2:"); log.say(traceback.format_exc())
    finally:
        log.say("# ---- END OF SECTION 2 ----"); log.close()


HALOGEN = ("I", "BR")

def structure_list():
    """(structure_id, barrel_id, role, kind, path, expected lumen-lining helices)"""
    inv = inventory()
    with open(os.path.join(ROOT, "data", "barrels.csv"), encoding="utf-8") as f:
        barrels = list(csv.DictReader(f))
    with open(os.path.join(STRUCT, "model_report.csv"), encoding="utf-8") as f:
        rep = {r["barrel_id"]: r for r in csv.DictReader(f)}
    tmpl_inner = lambda code: int(inv[code]["inner_helices"])
    out = []
    for b in barrels:
        bid = b["barrel_id"]
        if b["crystals"]:
            code = b["primary_structure"]
            out.append((code, bid, "primary", "crystal",
                        os.path.join(RAW, "%s-assembly1.cif.gz" % code), tmpl_inner(code)))
            for other in [c.strip() for c in b["crystals"].split(",") if c.strip() and c.strip() != code]:
                out.append((other, bid, "side_check", "crystal",
                            os.path.join(RAW, "%s-assembly1.cif.gz" % other), tmpl_inner(other)))
        else:
            r = rep[bid]
            out.append((bid, bid, "primary", "model", os.path.join(MODELS, r["file"]),
                        tmpl_inner(r["template"])))
    for bid, r in rep.items():
        if bid.startswith("control_"):
            target = bid.split("_")[1]
            out.append((bid, target, "control", "model", os.path.join(MODELS, r["file"]),
                        tmpl_inner(r["template"])))
    return out

SUMMARY_COLS = ["structure_id", "barrel_id", "role", "kind", "file", "md5",
                "helices_expected", "helices_found", "helices_up", "rings_found",
                "window_lo_A", "window_hi_A", "window_len_A",
                "lumen_radius_A", "s_at_narrowest_A", "lumen_diameter_A",
                "widest_radius_in_window_A", "halogen_atoms", "lumen_radius_no_halogen_A",
                "lumen_radius_seed2_A", "flags", "error"]

def section3():
    log = Log("lumen_profiles_section3_all_structures.txt")
    try:
        log.say("# ---- SECTION 3: lumen radius of every structure ----")
        log.say("run at", datetime.datetime.now().isoformat(timespec="seconds"),
                "| python", sys.version.split()[0], "| numpy", np.__version__, "| gemmi", gemmi.__version__)
        exe = find_hole()
        log.say("HOLE binary:", exe, "| md5", md5(exe), "| seed", SEED, "| second seed", SEED2)
        with open(os.path.join(ROOT, "data", "barrels.csv"), encoding="utf-8") as f:
            flags = {r["barrel_id"]: r["flags"] for r in csv.DictReader(f)}
        items = structure_list()
        log.say("structures:", len(items), "|",
                " ".join("%s %d" % (k, sum(1 for x in items if x[2] == k)) for k in ("primary", "side_check", "control")))
        rows, prof = [], []
        for sid, bid, role, kind, path, nexp in items:
            row = dict.fromkeys(SUMMARY_COLS, "")
            row.update({"structure_id": sid, "barrel_id": bid, "role": role, "kind": kind,
                        "file": os.path.relpath(path, ROOT).replace(os.sep, "/"),
                        "helices_expected": nexp, "flags": flags.get(bid, "")})
            try:
                row["md5"] = md5(path)
                g = measure(path, exe)
                w0, w1 = g["window"]
                nh = sum(1 for a in g["atoms"] if a[4] in HALOGEN)
                row.update({"helices_found": g["n_inner"], "helices_up": g["n_up"], "rings_found": g["n_rings"],
                            "window_lo_A": "%.2f" % w0, "window_hi_A": "%.2f" % w1, "window_len_A": "%.2f" % (w1 - w0),
                            "lumen_radius_A": "%.3f" % g["rmin"], "s_at_narrowest_A": "%.2f" % g["s_rmin"],
                            "lumen_diameter_A": "%.3f" % (2 * g["rmin"]),
                            "widest_radius_in_window_A": "%.3f" % g["rmax"], "halogen_atoms": nh})
                if nh:
                    g2 = measure(path, exe, drop_elements=HALOGEN)
                    row["lumen_radius_no_halogen_A"] = "%.3f" % g2["rmin"]
                g3 = measure(path, exe, seed=SEED2)
                row["lumen_radius_seed2_A"] = "%.3f" % g3["rmin"]
                for s_, r_, m_ in zip(g["s"], g["r"], g["in_window"]):
                    prof.append({"structure_id": sid, "barrel_id": bid, "role": role,
                                 "s_A": "%.3f" % s_, "radius_A": "%.4f" % r_, "in_window": int(bool(m_))})
                warn = []
                if g["n_inner"] != nexp:
                    warn.append("HELIX COUNT %d, expected %d" % (g["n_inner"], nexp))
                if w1 - w0 < 15:
                    warn.append("SHORT WINDOW")
                log.say("%-48s %-10s %-7s hx %d/%d up %d | window %6.1f..%5.1f (%4.1f) | r_min %6.3f at %6.1f "
                        "| r_max %5.2f | seed2 %s%s%s"
                        % (sid[:48], role, kind, g["n_inner"], nexp, g["n_up"], w0, w1, w1 - w0, g["rmin"],
                           g["s_rmin"], g["rmax"], row["lumen_radius_seed2_A"],
                           (" | no halogen %s (%d atoms)" % (row["lumen_radius_no_halogen_A"], nh)) if nh else "",
                           (" | " + "; ".join(warn)) if warn else ""))
            except Exception as e:
                row["error"] = str(e).splitlines()[0][:200]
                log.say("%-48s ERROR: %s" % (sid[:48], row["error"]))
                log.say(traceback.format_exc())
            rows.append(row)
        with open(os.path.join(RESULTS, "lumen_summary.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=SUMMARY_COLS); w.writeheader(); w.writerows(rows)
        with open(os.path.join(RESULTS, "lumen_profiles.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["structure_id", "barrel_id", "role", "s_A", "radius_A", "in_window"])
            w.writeheader(); w.writerows(prof)
        log.say("")
        log.say("written: results/lumen_summary.csv (%d rows), results/lumen_profiles.csv (%d rows)"
                % (len(rows), len(prof)))
        log.say("errors: %d | helix-count mismatches: %d"
                % (sum(1 for r in rows if r["error"]),
                   sum(1 for r in rows if r["helices_found"] != "" and int(r["helices_found"]) != int(r["helices_expected"]))))
    except Exception:
        log.say("ERROR in section 3:"); log.say(traceback.format_exc())
    finally:
        log.say("# ---- END OF SECTION 3 ----"); log.close()

# --------------------------------------------------------------------------
# Section 4: controls, side checks, halogens and seed (read from section 3 output)
# --------------------------------------------------------------------------
def section4():
    log = Log("lumen_profiles_section4_checks.txt")
    try:
        log.say("# ---- SECTION 4: model controls, side-check crystals, halogens, seed ----")
        log.say("run at", datetime.datetime.now().isoformat(timespec="seconds"))
        with open(os.path.join(RESULTS, "lumen_summary.csv"), encoding="utf-8") as f:
            S = list(csv.DictReader(f))
        with open(os.path.join(RESULTS, "lumen_profiles.csv"), encoding="utf-8") as f:
            P = {}
            for r in csv.DictReader(f):
                P.setdefault(r["structure_id"], []).append((float(r["s_A"]), float(r["radius_A"]), r["in_window"] == "1"))
        by = {r["structure_id"]: r for r in S}
        def prof_rmsd(a, b):
            pa, pb = np.array(P[a]), np.array(P[b])
            lo = max(pa[pa[:, 2] == 1, 0].min(), pb[pb[:, 2] == 1, 0].min())
            hi = min(pa[pa[:, 2] == 1, 0].max(), pb[pb[:, 2] == 1, 0].max())
            grid = np.arange(lo, hi, 0.25)
            ra = np.interp(grid, pa[:, 0], pa[:, 1]); rb = np.interp(grid, pb[:, 0], pb[:, 1])
            return float(np.sqrt(np.mean((ra - rb) ** 2))), hi - lo
        log.say("")
        log.say("A. Model-building controls: same barrel, built from another barrel's crystal, against its own crystal")
        dd = []
        for r in S:
            if r["role"] != "control" or r["error"]:
                continue
            c = by[r["barrel_id"]]
            d = float(r["lumen_radius_A"]) - float(c["lumen_radius_A"])
            rm, span = prof_rmsd(r["structure_id"], c["structure_id"])
            dd.append(abs(d))
            log.say("   %-24s model r_min %.3f | crystal %s r_min %.3f | difference %+.3f A | "
                    "profile RMSD %.3f A over %.1f A" % (r["structure_id"], float(r["lumen_radius_A"]),
                    c["structure_id"], float(c["lumen_radius_A"]), d, rm, span))
        if dd:
            log.say("   largest |difference| in narrowest radius from model building: %.3f A" % max(dd))
        for r in S:
            if r["role"] != "side_check" or r["error"]:
                continue
            p = next(x for x in S if x["barrel_id"] == r["barrel_id"] and x["role"] == "primary")
            log.say("   %s: side %s r_min %.3f (%s helices) | primary %s r_min %.3f (%s helices) | difference %+.3f A"
                    % (r["barrel_id"], r["structure_id"], float(r["lumen_radius_A"]), r["helices_found"],
                       p["structure_id"], float(p["lumen_radius_A"]), p["helices_found"],
                       float(r["lumen_radius_A"]) - float(p["lumen_radius_A"])))
        for r in S:
            if r["halogen_atoms"] not in ("", "0"):
                log.say("   %s: %s atoms | with %.3f | without %.3f | difference %+.3f A"
                        % (r["structure_id"], r["halogen_atoms"], float(r["lumen_radius_A"]),
                           float(r["lumen_radius_no_halogen_A"]),
                           float(r["lumen_radius_no_halogen_A"]) - float(r["lumen_radius_A"])))
        log.say("")
        log.say("D. HOLE seed: narrowest radius with seed %d and seed %d" % (SEED, SEED2))
        diffs = [abs(float(r["lumen_radius_seed2_A"]) - float(r["lumen_radius_A"])) for r in S if not r["error"]]
        log.say("   largest |difference| over %d structures: %.4f A | median %.4f A"
                % (len(diffs), max(diffs), float(np.median(diffs))))
        log.say("")
        log.say("E. Barrels flagged in barrels.csv")
        for r in S:
            if r["flags"] and r["role"] == "primary":
                log.say("   %-48s r_min %s | %s" % (r["structure_id"][:48], r["lumen_radius_A"], r["flags"][:110]))
    except Exception:
        log.say("ERROR in section 4:"); log.say(traceback.format_exc())
    finally:
        log.say("# ---- END OF SECTION 4 ----"); log.close()

def section5():
    log = Log("lumen_profiles_section5_barrels_csv.txt")
    try:
        log.say("# ---- SECTION 5: primary_structure for the model rows of data/barrels.csv ----")
        log.say("run at", datetime.datetime.now().isoformat(timespec="seconds"))
        p = os.path.join(ROOT, "data", "barrels.csv")
        with open(p, encoding="utf-8", newline="") as f:
            rd = csv.DictReader(f); cols = rd.fieldnames; rows = list(rd)
        with open(os.path.join(STRUCT, "model_report.csv"), encoding="utf-8") as f:
            rep = {r["barrel_id"]: r for r in csv.DictReader(f)}
        bak = os.path.join(ROOT, "data", "barrels_backup_preB2_%s.csv" % datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
        shutil.copy2(p, bak)
        log.say("backup:", os.path.relpath(bak, ROOT), "| md5", md5(bak))
        n = 0
        for r in rows:
            if r["primary_structure"] == "(to be built)":
                f_ = rep[r["barrel_id"]]["file"]
                if not os.path.exists(os.path.join(MODELS, f_)):
                    raise RuntimeError("model file missing: " + f_)
                r["primary_structure"] = "models/" + f_
                n += 1
                log.say("   %-60s -> %s" % (r["barrel_id"][:60], r["primary_structure"]))
        with open(p, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
        log.say("rows changed: %d | other columns untouched | rows %d" % (n, len(rows)))
    except Exception:
        log.say("ERROR in section 5:"); log.say(traceback.format_exc())
    finally:
        log.say("# ---- END OF SECTION 5 ----"); log.close()


TURN = 5.4

def section6():
    log = Log("lumen_profiles_section6_D5_D6.txt")
    try:
        log.say("run at", datetime.datetime.now().isoformat(timespec="seconds"))
        p = os.path.join(ROOT, "data", "barrels.csv")
        with open(p, encoding="utf-8", newline="") as f:
            rd = csv.DictReader(f); cols = rd.fieldnames; rows = list(rd)
        bak = os.path.join(ROOT, "data", "barrels_backup_preB2s6_%s.csv" % datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
        shutil.copy2(p, bak)
        log.say("backup:", os.path.relpath(bak, ROOT), "| md5", md5(bak))
        FLAG = "collapsed crystal"
        for r in rows:
            if r["barrel_id"] == "7A1T" and "collapsed crystal" not in r["flags"]:
                r["flags"] = (r["flags"] + "; " if r["flags"] else "") + FLAG
                log.say("   7A1T flags now:", r["flags"])
        with open(p, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
        log.say("")
        log.say("post hoc: narrowest radius with %.1f A trimmed from each end of the window" % TURN)
        with open(os.path.join(RESULTS, "lumen_summary.csv"), encoding="utf-8") as f:
            S = list(csv.DictReader(f))
        P = {}
        with open(os.path.join(RESULTS, "lumen_profiles.csv"), encoding="utf-8") as f:
            for r in csv.DictReader(f):
                P.setdefault(r["structure_id"], []).append((float(r["s_A"]), float(r["radius_A"])))
        out = []
        for r in S:
            lo, hi = float(r["window_lo_A"]) + TURN, float(r["window_hi_A"]) - TURN
            pts = [(s, x) for s, x in P[r["structure_id"]] if lo <= s <= hi]
            s_, x_ = min(pts, key=lambda t: t[1])
            d = x_ - float(r["lumen_radius_A"])
            out.append({"structure_id": r["structure_id"], "barrel_id": r["barrel_id"], "role": r["role"],
                        "posthoc_window_lo_A": "%.2f" % lo, "posthoc_window_hi_A": "%.2f" % hi,
                        "posthoc_lumen_radius_trimmed_A": "%.3f" % x_, "posthoc_s_at_narrowest_A": "%.2f" % s_,
                        "primary_lumen_radius_A": r["lumen_radius_A"], "difference_A": "%.3f" % d})
            if abs(d) > 0.005:
                log.say("   %-48s primary %s | trimmed %.3f at %.1f | %+.3f A"
                        % (r["structure_id"][:48], r["lumen_radius_A"], x_, s_, d))
        log.say("   structures changed by trimming: %d of %d" % (sum(1 for o in out if abs(float(o["difference_A"])) > 0.005), len(out)))
        fn = os.path.join(RESULTS, "lumen_trimmed.csv")
        with open(fn, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
        log.say("written:", os.path.relpath(fn, ROOT), "(post hoc, the stored run sensitivity only)")
    except Exception:
        log.say("ERROR in section 6:"); log.say(traceback.format_exc())
    finally:
        log.say("# ---- END OF SECTION 6 ----"); log.close()


if __name__ == "__main__":
    # usage: 07_lumen_profiles.py [1] [2] [3] [4] [5] [6]
    which = sys.argv[1:] or ["1"]
    if "1" in which:
        section1()
    if "2" in which:
        section2()
    if "3" in which:
        section3()
    if "4" in which:
        section4()
    if "5" in which:
        section5()
    if "6" in which:
        section6()
