"""Parameter-free hydrophobic partitioning predictor: non-polar ligand area times lumen hydrophobic fraction.

Run from the repository root:  python scripts/hydrophobic_predictor.py
"""
import os, sys, csv, json, math, time, hashlib, datetime, platform, traceback
import importlib.util, urllib.request, urllib.error
sys.dont_write_bytecode = True
import numpy as np

ROOT     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS  = os.path.join(ROOT, "results")
LOGDIR   = os.path.join(RESULTS, "logs")
WORKDIR  = os.path.join(RESULTS, "p3_work")
SHAPES   = os.path.join(RESULTS, "ligand_shapes.csv")
SUMMARY  = os.path.join(RESULTS, "lumen_summary.csv")
PROFILES = os.path.join(RESULTS, "lumen_profiles.csv")
PRED     = os.path.join(RESULTS, "geometry_predictors.csv")
LIGWORK  = os.path.join(RESULTS, "ligand_work", "seed20261031")
OUT_TERMS = os.path.join(RESULTS, "hydrophobic_ligand_terms.csv")
OUT_COMP  = os.path.join(RESULTS, "hydrophobic_components.csv")
OUT_SIDE  = os.path.join(RESULTS, "hydrophobic_components_sidechecks.csv")
OUT_HYDRO    = os.path.join(RESULTS, "hydrophobic_predictor.csv")
OUT_LOGP  = os.path.join(RESULTS, "hydrophobic_ligand_logp.csv")

SEED1   = 20261031
NCONF   = 300
WIN     = 10.0
SAMPLE  = 0.25
PROBE   = 1.4
NPTS    = 960
N_PRIMARY = 61
N_CASES   = 117
N_LIGANDS = 12

BONDI = {"H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80}
# SIMPLE2 radii are read from ligand_shapes at run time and checked against this.
SIMPLE2 = {"C": 1.85, "N": 1.75, "O": 1.65, "S": 2.00, "P": 2.10, "H": 1.00}

SEC_NAMES = {1: "planted_checks", 2: "shapes_rebuild", 3: "ligand_terms",
             4: "components", 5: "p3_table", 6: "logp"}

CIDS = {
    "DPH": (15590, None),
    "Prodan": (107729, None),
    "TMA-DPH": (5706757, 5706758),
    "Palmitic acid": (985, None),
    "Retinol": (445354, None),
    "Farnesol": (445070, None),
    "beta-Carotene": (5280489, None),
    "Farnesyl diphosphate (FPP)": (445713, None),
    "Nile red": (65182, None),
    "Coumarin-7": (94381, None),
    "Methyl orange": (23673835, 11037),
    "Anthracene": (8418, None),
}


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


def slug(name):
    import re
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def stamp(L, inputs, extra=""):
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')} | Python {platform.python_version()} | "
      f"numpy {np.__version__}{extra}")
    for p in inputs:
        if os.path.exists(p):
            L(f"input {os.path.relpath(p, ROOT)} md5 {md5(p)}")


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


# ------------------------------------------------- the three pieces of code
def sphere_points(n):
    """n points spread over the unit sphere, Fibonacci spiral. Deterministic."""
    i = np.arange(n) + 0.5
    z = 1.0 - 2.0 * i / n
    r = np.sqrt(np.clip(1.0 - z * z, 0.0, None))
    phi = i * math.pi * (3.0 - math.sqrt(5.0))
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)


SPH = sphere_points(NPTS)


def sasa_atoms(X, rad, probe=PROBE, pts=SPH):
    """Shrake-Rupley solvent-accessible surface per atom, in A^2."""
    X = np.asarray(X, float)
    rad = np.asarray(rad, float)
    R = rad + probe
    n = len(X)
    D = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
    out = np.zeros(n)
    for i in range(n):
        nb = np.where((np.arange(n) != i) & (D[i] < R[i] + R))[0]
        P = X[i] + R[i] * pts
        if len(nb):
            dd = np.linalg.norm(P[:, None, :] - X[nb][None, :, :], axis=2)
            acc = ~(dd < R[nb][None, :]).any(1)
        else:
            acc = np.ones(len(pts), bool)
        out[i] = 4.0 * math.pi * R[i] * R[i] * acc.mean()
    return out


def longest_extent(X, rad):
    """Largest distance between two atoms with their radii added at each end."""
    X = np.asarray(X, float)
    rad = np.asarray(rad, float)
    D = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
    return float((D + rad[:, None] + rad[None, :]).max())


def _cross(s0, r0, s1, r1, thr):
    if r1 == r0:
        return s0
    return s0 + (thr - r0) * (s1 - s0) / (r1 - r0)


def passable(s, r, thr):
    s = np.asarray(s, float)
    r = np.asarray(r, float)
    above = r > thr
    segs = []
    i, n = 0, len(s)
    while i < n:
        if not above[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and above[j + 1]:
            j += 1
        lo = s[0] if i == 0 else _cross(s[i - 1], r[i - 1], s[i], r[i], thr)
        hi = s[-1] if j == n - 1 else _cross(s[j], r[j], s[j + 1], r[j + 1], thr)
        segs.append(float(hi - lo))
        i = j + 1
    if not segs:
        return 0.0, 0.0, 0
    return max(segs), float(sum(segs)), len(segs)


def classify(mh):
    els, nonpolar = [], []
    for a in mh.GetAtoms():
        e = a.GetSymbol()
        q = a.GetFormalCharge()
        if e not in BONDI:
            raise RuntimeError(f"no Bondi radius declared for element {e}")
        els.append(e)
        if q != 0:
            ok = False
        elif e in ("C", "S"):
            ok = True
        elif e == "H":
            nb = [x.GetSymbol() for x in a.GetNeighbors()]
            ok = len(nb) == 1 and nb[0] in ("C", "S")
        else:
            ok = False
        nonpolar.append(ok)
    els = np.array(els)
    return (els, np.array(nonpolar, bool), np.array([BONDI[e] for e in els], float),
            els != "H")


def rankdata(a):
    a = np.asarray(a, float)
    order = a.argsort(kind="mergesort")
    sa = a[order]
    r = np.empty(len(a), float)
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = rankdata(x), rankdata(y)
    rx = rx - rx.mean(); ry = ry - ry.mean()
    d = math.sqrt(float((rx * rx).sum()) * float((ry * ry).sum()))
    return float((rx * ry).sum() / d) if d > 0 else float("nan")


# --------------------------------------------------------------- section 1
def section1(L):
    stamp(L, [os.path.join(ROOT, "scripts", "ligand_shapes.py")])
    L(f"settings: probe {PROBE} A | {NPTS} points per atom | Bondi radii {BONDI}")
    L("")
    fails = []

    def check(name, got, want, tol):
        ok = abs(got - want) <= tol
        L(f"  {'PASS' if ok else 'FAIL'}  {name}: got {got:.4f}, planted {want:.4f}, tolerance {tol}")
        if not ok:
            fails.append(name)

    # --- surface, one sphere
    L("Shrake-Rupley surface")
    R = BONDI["C"] + PROBE
    check("one carbon alone", float(sasa_atoms([[0, 0, 0]], [BONDI["C"]]).sum()),
          4 * math.pi * R * R, 0.5)
    # --- two spheres far apart
    check("two carbons 20 A apart", float(sasa_atoms([[0, 0, 0], [20, 0, 0]], [BONDI["C"]] * 2).sum()),
          2 * 4 * math.pi * R * R, 1.0)
    # --- two spheres overlapping, analytic: each loses a cap of height R - d/2
    d = 3.0
    cap = 2 * math.pi * R * (R - d / 2)
    check(f"two carbons {d} A apart", float(sasa_atoms([[0, 0, 0], [d, 0, 0]], [BONDI["C"]] * 2).sum()),
          2 * (4 * math.pi * R * R - cap), 2.5)   # sampling tolerance, about 1.5 per cent
    # --- one sphere swallowed by its neighbours
    ring = [[0.0, 0.0, 0.0]] + [[1.0 * math.cos(t), 1.0 * math.sin(t), 0.0]
                                for t in np.linspace(0, 2 * math.pi, 13)[:-1]] + \
           [[0, 0, 1.0], [0, 0, -1.0]]
    a = sasa_atoms(ring, [BONDI["C"]] * len(ring))
    L(f"  {'PASS' if a[0] < 1.0 else 'FAIL'}  buried carbon: {a[0]:.4f} A^2 (planted: under 1.0)")
    if a[0] >= 1.0:
        fails.append("buried carbon")

    # --- the nonpolar split adds up
    tot = float(a.sum())
    half = float(a[:len(a) // 2].sum()) + float(a[len(a) // 2:].sum())
    check("split adds up to the total", half, tot, 1e-9)

    # --- L_pass
    s = np.arange(-20.0, 20.0 + SAMPLE / 2, SAMPLE)
    tri = 5.0 - 0.2 * np.abs(s)                       # crosses 3.0 at s = -10 and +10
    lp, tp, nr = passable(s, tri, 3.0)
    check("triangular profile, longest", lp, 20.0, 1e-6)
    check("triangular profile, total", tp, 20.0, 1e-6)
    L(f"  {'PASS' if nr == 1 else 'FAIL'}  triangular profile, stretches: {nr} (planted 1)")
    if nr != 1:
        fails.append("triangular stretches")
    two = np.minimum(tri, 1.0 + 1.2 * np.abs(s))      # a V-shaped narrow point at the middle,
    lp2, tp2, nr2 = passable(s, two, 3.0)             # straight between samples, crosses 3.0 at |s| = 2/1.2
    check("split profile, longest", lp2, 10.0 - 2.0 / 1.2, 1e-6)
    check("split profile, total", tp2, 2 * (10.0 - 2.0 / 1.2), 1e-6)
    L(f"  {'PASS' if nr2 == 2 else 'FAIL'}  split profile, stretches: {nr2} (planted 2)")
    if nr2 != 2:
        fails.append("split stretches")
    lp3, tp3, nr3 = passable(s, np.full_like(s, 1.0), 3.0)
    check("profile never above the threshold", lp3, 0.0, 1e-12)

    # --- L_lig
    rc = SIMPLE2["C"]
    pair = np.array([[0.0, 0, 0], [10.0, 0, 0]])
    check("two carbons 10 A apart", longest_extent(pair, [rc, rc]), 10 + 2 * rc, 1e-9)
    ang = 0.7
    rot = np.array([[math.cos(ang), -math.sin(ang), 0], [math.sin(ang), math.cos(ang), 0], [0, 0, 1]])
    check("same pair turned and moved", longest_extent(pair @ rot.T + np.array([3.0, -4.0, 5.0]), [rc, rc]),
          10 + 2 * rc, 1e-9)
    L("")

    # --- SIMPLE2 radii are the ones ligand_shapes used
    mod_ligand_shapes = load_script("mod_ligand_shapes", "ligand_shapes.py")
    same = mod_ligand_shapes.SIMPLE2 == SIMPLE2
    L(f"{'PASS' if same else 'FAIL'}  SIMPLE2 radii match ligand_shapes: {mod_ligand_shapes.SIMPLE2}")
    if not same:
        fails.append("SIMPLE2 radii")

    L("")
    L("SECTION 1 " + ("ALL CHECKS PASSED" if not fails else "FAILED: " + "; ".join(fails)))
    if fails:
        raise SystemExit("STOP: a planted-answer check failed. Nothing further was run.")


# --------------------------------------------------------------- section 2
def section2(L):
    stamp(L, [SHAPES, os.path.join(ROOT, "scripts", "ligand_shapes.py")])
    mod_ligand_shapes = load_script("mod_ligand_shapes", "ligand_shapes.py")
    if mod_ligand_shapes.SIMPLE2 != SIMPLE2:
        raise SystemExit("STOP: SIMPLE2 radii differ from ligand_shapes")
    if (mod_ligand_shapes.SEED1, mod_ligand_shapes.NCONF, mod_ligand_shapes.WIN) != (SEED1, NCONF, WIN):
        raise SystemExit(f"STOP: ligand_shapes uses seed/nconf/window {(mod_ligand_shapes.SEED1, mod_ligand_shapes.NCONF, mod_ligand_shapes.WIN)}")
    os.makedirs(WORKDIR, exist_ok=True)

    with open(SHAPES, encoding="utf-8") as f:
        shp = {r["ligand_name"]: r for r in csv.DictReader(f)}
    if len(shp) != N_LIGANDS:
        raise SystemExit(f"STOP: {len(shp)} ligands in ligand_shapes.csv, expected {N_LIGANDS}")

    L("")
    forms, order = mod_ligand_shapes.ligand_forms()
    L(f"ligand forms rebuilt from data/barrel_ligand_cases.csv: {len(order)} ligands")
    problems = []
    for name in order:
        t0 = time.time()
        L("")
        L(f"{name}")
        mh, shapes, md5_300 = mod_ligand_shapes.build(forms[name]["mol"], SEED1, NCONF, None)
        stored = json.load(open(os.path.join(LIGWORK, slug(name) + ".json"), encoding="utf-8"))
        ok_md5 = md5_300 == stored["md5_300"]
        L(f"  coordinates md5 {md5_300} | the stored run wrote {stored['md5_300']} | {'match' if ok_md5 else 'DIFFERENT'}")
        if not ok_md5:
            problems.append(f"{name}: md5 of the rebuilt shapes differs from the stored run")
            continue
        E = np.array([s["energy"] for s in shapes], float)
        ok = np.array([s["ez_ok"] for s in shapes], bool)
        kept = ok & (E <= E[ok].min() + WIN + 1e-12)
        n_kept = int(kept.sum())
        want = int(shp[name]["kept_10kcal"])
        L(f"  kept within {WIN} kcal/mol: {n_kept} | ligand_shapes.csv says {want} | "
          f"{'match' if n_kept == want else 'DIFFERENT'}")
        if n_kept != want:
            problems.append(f"{name}: kept count {n_kept} against {want}")
            continue
        els, nonpolar, bondi, heavy = classify(mh)
        cids = [s["cid"] for s, k in zip(shapes, kept) if k]
        coords = np.stack([mh.GetConformer(c).GetPositions() for c in cids])
        simple2 = np.array([SIMPLE2[e] for e in els[heavy]], float)
        np.savez_compressed(os.path.join(WORKDIR, slug(name) + ".npz"),
                            coords=coords, elements=els, nonpolar=nonpolar, bondi=bondi,
                            heavy=heavy, simple2_heavy=simple2,
                            cids=np.array(cids), energies=E[kept], md5_300=np.array(md5_300))
        L(f"  atoms {len(els)} ({int(heavy.sum())} heavy) | nonpolar atoms {int(nonpolar.sum())} | "
          f"saved {n_kept} shapes to results/p3_work/{slug(name)}.npz | {round(time.time() - t0, 1)} s")

    L("")
    L("SECTION 2 RAN " + ("WITHOUT ERRORS" if not problems else
                          f"WITH {len(problems)} problem(s): " + "; ".join(problems)))
    if problems:
        raise SystemExit("STOP: the rebuilt shapes do not match the stored shapes.")


# --------------------------------------------------------------- section 3
def section3(L):
    stamp(L, [SHAPES])
    with open(SHAPES, encoding="utf-8") as f:
        shp = {r["ligand_name"]: r for r in csv.DictReader(f)}
    L(f"settings: probe {PROBE} A | {NPTS} points per atom | Bondi radii, hydrogens present | "
      f"L_lig with SIMPLE2 radii | mean over the kept shapes")
    L("")
    rows = []
    for name in sorted(shp, key=lambda n: list(CIDS).index(n) if n in CIDS else 99):
        p = os.path.join(WORKDIR, slug(name) + ".npz")
        if not os.path.exists(p):
            raise SystemExit(f"STOP: {os.path.relpath(p, ROOT)} is missing. Run section 2 first.")
        z = np.load(p, allow_pickle=False)
        coords, nonpolar, bondi = z["coords"], z["nonpolar"], z["bondi"]
        heavy, simple2 = z["heavy"], z["simple2_heavy"]
        t0 = time.time()
        anp, apol, atot, ll = [], [], [], []
        for X in coords:
            a = sasa_atoms(X, bondi)
            anp.append(float(a[nonpolar].sum()))
            apol.append(float(a[~nonpolar].sum()))
            atot.append(float(a.sum()))
            ll.append(longest_extent(X[heavy], simple2))
        anp, apol, atot, ll = map(np.array, (anp, apol, atot, ll))
        r = dict(ligand_name=name, n_kept_shapes=len(coords),
                 A_np_mean_A2=float(anp.mean()), A_np_sd_A2=float(anp.std(ddof=1)) if len(anp) > 1 else 0.0,
                 A_np_min_A2=float(anp.min()), A_np_max_A2=float(anp.max()),
                 A_polar_mean_A2=float(apol.mean()), A_total_mean_A2=float(atot.mean()),
                 nonpolar_fraction=float(anp.mean() / atot.mean()),
                 L_lig_mean_A=float(ll.mean()), L_lig_sd_A=float(ll.std(ddof=1)) if len(ll) > 1 else 0.0,
                 L_lig_min_A=float(ll.min()), L_lig_max_A=float(ll.max()),
                 r_lig_A=float(shp[name]["r_lig_A"]),
                 length_along_r_lig_axis_A=float(shp[name]["length_along_axis_A"]),
                 heavy_atoms=int(shp[name]["heavy_atoms"]), MW=float(shp[name]["MW_P0L"]))
        rows.append(r)
        L(f"{name:28s} A_np {r['A_np_mean_A2']:7.2f} +/- {r['A_np_sd_A2']:5.2f} A^2 | "
          f"polar {r['A_polar_mean_A2']:6.2f} | nonpolar fraction {r['nonpolar_fraction']:.3f} | "
          f"L_lig {r['L_lig_mean_A']:6.2f} +/- {r['L_lig_sd_A']:4.2f} A | {round(time.time() - t0, 1)} s")
    L("")
    write_csv(OUT_TERMS, ["ligand_name", "n_kept_shapes", "A_np_mean_A2", "A_np_sd_A2", "A_np_min_A2",
                          "A_np_max_A2", "A_polar_mean_A2", "A_total_mean_A2", "nonpolar_fraction",
                          "L_lig_mean_A", "L_lig_sd_A", "L_lig_min_A", "L_lig_max_A", "r_lig_A",
                          "length_along_r_lig_axis_A", "heavy_atoms", "MW"], rows, L)
    L("")
    L("SECTION 3 RAN WITHOUT ERRORS")


# --------------------------------------------------------------- section 4
def section4(L):
    stamp(L, [SUMMARY, PROFILES, OUT_TERMS])
    with open(OUT_TERMS, encoding="utf-8") as f:
        terms = {r["ligand_name"]: r for r in csv.DictReader(f)}
    with open(SUMMARY, encoding="utf-8") as f:
        summ = list(csv.DictReader(f))
    prof = {}
    with open(PROFILES, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["in_window"] == "1":
                prof.setdefault(r["structure_id"], []).append((float(r["s_A"]), float(r["radius_A"])))
    L(f"structures in lumen_summary.csv: {len(summ)} | with window points: {len(prof)}")
    L(f"ligands: {len(terms)}")
    L("")

    worst = 0.0
    rows_p, rows_s = [], []
    for st in summ:
        sid = st["structure_id"]
        pts = sorted(prof.get(sid, []))
        if not pts:
            raise SystemExit(f"STOP: no window points for {sid}")
        s = np.array([p[0] for p in pts]); r = np.array([p[1] for p in pts])
        rmin = float(r.min())
        d = abs(rmin - float(st["lumen_radius_A"]))
        worst = max(worst, d)
        for name, t in terms.items():
            rlig = float(t["r_lig_A"])
            llig = float(t["L_lig_mean_A"])
            anp = float(t["A_np_mean_A2"])
            lp, tp, nr = passable(s, r, rlig)
            f_ = min(1.0, lp / llig)
            row = dict(structure_id=sid, barrel_id=st["barrel_id"], role=st["role"], kind=st["kind"],
                       ligand_name=name, r_lig_A=rlig, r_lum_A=float(st["lumen_radius_A"]),
                       window_lo_A=float(st["window_lo_A"]), window_hi_A=float(st["window_hi_A"]),
                       window_len_A=float(st["window_len_A"]), L_pass_A=lp, L_pass_total_A=tp,
                       n_stretches=nr, L_lig_A=llig, f=f_, A_np_A2=anp, B_A2=anp * f_)
            (rows_p if st["role"] == "primary" else rows_s).append(row)

    L(f"narrowest window radius recomputed against lumen_summary.csv: largest difference {worst:.4f} A")
    L("")
    cols = ["structure_id", "barrel_id", "role", "kind", "ligand_name", "r_lig_A", "r_lum_A",
            "window_lo_A", "window_hi_A", "window_len_A", "L_pass_A", "L_pass_total_A",
            "n_stretches", "L_lig_A", "f", "A_np_A2", "B_A2"]
    write_csv(OUT_COMP, cols, rows_p, L)
    write_csv(OUT_SIDE, cols, rows_s, L)

    fs = np.array([r["f"] for r in rows_p])
    L("")
    L(f"f over the {len(rows_p)} primary structure-ligand pairs: min {fs.min():.3f} | "
      f"median {np.median(fs):.3f} | max {fs.max():.3f} | at 0: {int((fs == 0).sum())} | "
      f"at 1: {int((fs == 1).sum())} | strictly between: {int(((fs > 0) & (fs < 1)).sum())}")
    nst = np.array([r["n_stretches"] for r in rows_p])
    L(f"stretches above r_lig per pair: 0 in {int((nst == 0).sum())}, 1 in {int((nst == 1).sum())}, "
      f"more than 1 in {int((nst > 1).sum())}")
    L("")
    L("SECTION 4 RAN WITHOUT ERRORS")


# --------------------------------------------------------------- section 5
def section5(L):
    stamp(L, [PRED, OUT_COMP])
    with open(PRED, encoding="utf-8") as f:
        cases = list(csv.DictReader(f))
    if len(cases) != N_CASES:
        raise SystemExit(f"STOP: {len(cases)} rows in geometry_predictors.csv, expected {N_CASES}")
    comp = {}
    with open(OUT_COMP, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            comp[(r["barrel_id"], r["ligand_name"])] = r
    L(f"case rows {len(cases)} | primary pairs available {len(comp)}")
    L("Columns read from geometry_predictors.csv: case_row, barrel_id, ligand_name, r_lig_A, r_lum_A, "
      "P2_A. No outcome, no measured value, no docking score.")
    L("")

    rows = []
    for c in cases:
        k = (c["barrel_id"], c["ligand_name"])
        if k not in comp:
            raise SystemExit(f"STOP: no primary pair for {k}")
        m = comp[k]
        if abs(float(m["r_lig_A"]) - float(c["r_lig_A"])) > 1e-6 or \
           abs(float(m["r_lum_A"]) - float(c["r_lum_A"])) > 1e-6:
            raise SystemExit(f"STOP: r_lig or r_lum disagree for {k}")
        p2 = float(c["P2_A"])
        B = float(m["B_A2"])
        rows.append(dict(case_row=c["case_row"], barrel_id=c["barrel_id"], ligand_name=c["ligand_name"],
                         r_lig_A=float(c["r_lig_A"]), r_lum_A=float(c["r_lum_A"]), P2_A=p2,
                         A_np_A2=float(m["A_np_A2"]), L_lig_A=float(m["L_lig_A"]),
                         L_pass_A=float(m["L_pass_A"]), f=float(m["f"]), B_A2=B,
                         HYDRO=-B,
                         HYDRO_gated=(-float(m["A_np_A2"]) * float(m["f"])) if p2 <= 0 else 0.0))
    write_csv(OUT_HYDRO, ["case_row", "barrel_id", "ligand_name", "r_lig_A", "r_lum_A", "P2_A", "A_np_A2",
                       "L_lig_A", "L_pass_A", "f", "B_A2", "HYDRO", "P3_gated"], rows, L)

    L("")
    p3 = np.array([r["HYDRO"] for r in rows])
    pg = np.array([r["P3_gated"] for r in rows])
    L(f"HYDRO over {len(rows)} case rows: min {p3.min():.3f} | median {np.median(p3):.3f} | max {p3.max():.3f} | "
      f"distinct values {len(set(np.round(p3, 6)))}")
    L(f"HYDRO_gated: distinct values {len(set(np.round(pg, 6)))} | "
      f"rows with GEOM <= 0: {int((np.array([r['P2_A'] for r in rows]) <= 0).sum())} | "
      f"rows where P3_gated is not 0: {int((pg != 0).sum())}")
    dph = [r for r in rows if r["ligand_name"] == "DPH"]
    v = np.array([r["HYDRO"] for r in dph])
    L(f"DPH slice ({len(dph)} rows), the largest slice: HYDRO min {v.min():.3f} | max {v.max():.3f} | "
      f"distinct values {len(set(np.round(v, 6)))} | f min {min(r['f'] for r in dph):.3f} "
      f"max {max(r['f'] for r in dph):.3f}")
    L(f"Spearman of HYDRO with GEOM over all rows: {spearman(p3, [r['P2_A'] for r in rows]):.4f} "
      f"(a check on how much the two overlap; no measured value is involved)")
    L(f"Spearman of HYDRO with GEOM inside the DPH slice: "
      f"{spearman(v, [r['P2_A'] for r in dph]):.4f}")
    L("")
    L("SECTION 5 RAN WITHOUT ERRORS")


# --------------------------------------------------------------- section 6
def pug(url, L):
    req = urllib.request.Request(url, headers={"User-Agent": "lumen-anatomy, academic use"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def walk_strings(o, out):
    if isinstance(o, dict):
        v = o.get("String")
        if isinstance(v, str):
            out.append(v)
        for x in o.values():
            walk_strings(x, out)
    elif isinstance(o, list):
        for x in o:
            walk_strings(x, out)


def section6(L):
    stamp(L, [OUT_TERMS])
    with open(OUT_TERMS, encoding="utf-8") as f:
        terms = {r["ligand_name"]: r for r in csv.DictReader(f)}
    today = datetime.date.today().isoformat()
    rows = []
    for name, (cid, parent) in CIDS.items():
        if name not in terms:
            raise SystemExit(f"STOP: {name} is not in hydrophobic_ligand_terms.csv")
        r = dict(ligand_name=name, cid_record=cid, cid_parent=parent or "",
                 A_np_mean_A2=float(terms[name]["A_np_mean_A2"]), read_on=today)
        for tag, c in (("record", cid), ("parent", parent)):
            if c is None:
                continue
            u1 = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{c}/property/XLogP/JSON"
            try:
                d = pug(u1, L)
                v = d["PropertyTable"]["Properties"][0].get("XLogP")
                r[f"xlogp3_{tag}"] = float(v) if v is not None else ""
            except Exception as e:
                r[f"xlogp3_{tag}"] = ""
                L(f"  {name} ({tag} CID {c}): XLogP call failed: {e}")
            time.sleep(0.35)
            u2 = (f"https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/{c}/JSON?heading=LogP")
            try:
                d = pug(u2, L)
                out = []
                walk_strings(d, out)
                seen, keep = set(), []
                for s in out:
                    s = s.strip()
                    if s and s not in seen and len(s) < 200:
                        seen.add(s); keep.append(s)
                r[f"experimental_logp_{tag}"] = " | ".join(keep[:6])
            except Exception as e:
                r[f"experimental_logp_{tag}"] = ""
                L(f"  {name} ({tag} CID {c}): LogP annotation call failed: {e} (XLogP3 only, flagged)")
            time.sleep(0.35)
            r[f"url_{tag}"] = u1
        rows.append(r)
        L(f"{name:28s} CID {cid} | XLogP3 {r.get('xlogp3_record', '')} | "
          f"experimental: {(r.get('experimental_logp_record') or '(none returned)')[:90]}")

    cols = ["ligand_name", "cid_record", "cid_parent", "A_np_mean_A2", "xlogp3_record",
            "experimental_logp_record", "url_record", "xlogp3_parent", "experimental_logp_parent",
            "url_parent", "read_on"]
    write_csv(OUT_LOGP, cols, rows, L, nd=2)

    have = [(r["A_np_mean_A2"], r["xlogp3_record"]) for r in rows
            if isinstance(r.get("xlogp3_record"), float)]
    L("")
    if len(have) >= 3:
        rho = spearman([h[0] for h in have], [h[1] for h in have])
        L(f"Spearman of A_np with XLogP3 over {len(have)} ligands: {rho:.4f}")
    else:
        L(f"only {len(have)} XLogP3 values came back; the check is not reported")
    L("")
    L("SECTION 6 RAN WITHOUT ERRORS")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in [str(i) for i in range(1, 7)]:
        raise SystemExit("usage: python scripts/hydrophobic_predictor.py <section 1-6>")
    k = int(sys.argv[1])
    L = Log(f"hydrophobic_predictor_section{k}_{SEC_NAMES[k]}.txt")
    if L.moved:
        L(f"earlier log kept as {os.path.basename(L.moved)}")
    L(f"# ---- SECTION {k}: {SEC_NAMES[k]} ----")
    try:
        {1: section1, 2: section2, 3: section3, 4: section4, 5: section5, 6: section6}[k](L)
    except SystemExit as e:
        L(str(e))
        L(f"full log: {os.path.relpath(L.path, ROOT)}")
        L(f"# ---- END OF SECTION {k} ----")
        L.close()
        raise
    except Exception as e:
        L("ERROR: " + str(e))
        L(traceback.format_exc())
        L(f"full log: {os.path.relpath(L.path, ROOT)}")
        L(f"# ---- END OF SECTION {k} ----")
        L.close()
        raise
    L(f"full log: {os.path.relpath(L.path, ROOT)}")
    L(f"# ---- END OF SECTION {k} ----")
    L.close()
