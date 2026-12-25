"""Synthetic-wall and label-shuffle controls for the statistical comparison.

Run from the repository root:  python scripts/comparison_controls.py
"""
import os, sys, csv, re, math, time, datetime, platform, traceback
import importlib.util
sys.dont_write_bytecode = True
import numpy as np

ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
LOGDIR  = os.path.join(RESULTS, "logs")
CASES   = os.path.join(ROOT, "data", "barrel_ligand_cases.csv")
BARRELS = os.path.join(ROOT, "data", "barrels.csv")
SHAPES  = os.path.join(RESULTS, "ligand_shapes.csv")
LUMSUM  = os.path.join(RESULTS, "lumen_summary.csv")
GEOPRED = os.path.join(RESULTS, "geometry_predictors.csv")
P3PRED  = os.path.join(RESULTS, "hydrophobic_predictor.csv")
P3COMP  = os.path.join(RESULTS, "hydrophobic_components.csv")
DOCKP   = os.path.join(RESULTS, "docking_all_pairs.csv")
HOLELOG = os.path.join(LOGDIR, "lumen_profiles_section1_hole_checks.txt")

OUT_WALLCTRL     = os.path.join(RESULTS, "synthetic_wall_control.csv")
OUT_TABLE  = os.path.join(RESULTS, "comparison_analysis_table.csv")
OUT_SHUFFLECTRL     = os.path.join(RESULTS, "shuffle_null.csv")
OUT_C3CL   = os.path.join(RESULTS, "shuffle_cluster_schemes.csv")
OUT_VERD   = os.path.join(RESULTS, "comparison_controls_verdict.csv")

SEED      = 20261031
NBOOT     = 10000
NPERM     = 1000
WALL_R    = (4.0, 5.0, 6.0, 7.0, 9.0)
N_SYN_LIG = 12
PLANT_A   = -5.0
PLANT_B   = 1.0
TARGET_STRONG = 0.80
TARGET_WEAK   = 0.30
WALLCTRL_PASS_RHO   = 0.60
INCONCL_WIDTH = 0.20
SHUFFLECTRL_MEAN_TOL   = 0.05
WALL_TOL      = 0.01

N_ROWS = 117
N_OUTCOME = {"quantitative": 75, "binds": 29, "no_binding": 13}
DUP_ROWS = (57, 59, 66)
N_PRIMARY = 73
N_CONTROL_ROWS = 7
FLAGGED = ("8QAA", "8QAC",
           "model_CC-Type2-EEKK-SgLaIdAe-4-SLIA", "model_sc-CC-7-80")
BORDERLINE = (("4PN8", "Prodan"), ("4PN8", "Farnesol"), ("4PN9", "beta-Carotene"))

# From memory, and checked by code before use, as section 7 requires:
#   the SIMPLE2 carbon radius is 1.85 A  -> read from lumen_profiles's radius text
#   lumen_profiles's wall spacing is 0.7 A    -> read from lumen_profiles's signature
MEM_RC      = 1.85
MEM_SPACING = 0.7

PREDICTORS = ["DOCK", "P1_V", "GEOM", "HYDRO", "P0_L", "P0_B"]
SEC_NAMES = {1: "planted_checks", 2: "wallctrl_size_exclusion", 3: "analysis_table",
             4: "shuffle_null", 5: "verdict"}


# ------------------------------------------------------------------ plumbing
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


def write_csv(path, cols, rows, L):
    keep_earlier(path)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
    L(f"wrote {os.path.relpath(path, ROOT)} | {len(rows)} rows")


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------ statistics
def ranks(a):
    """Average ranks, ties shared. Own code; checked against scipy in S1."""
    a = np.asarray(a, dtype=float)
    n = len(a)
    order = np.argsort(a, kind="mergesort")
    r = np.empty(n, dtype=float)
    r[order] = np.arange(1, n + 1, dtype=float)
    s = a[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and s[j + 1] == s[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = 0.5 * ((i + 1) + (j + 1))
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = ranks(x), ranks(y)
    rx = rx - rx.mean(); ry = ry - ry.mean()
    d = math.sqrt(float((rx * rx).sum()) * float((ry * ry).sum()))
    if d == 0.0:
        return float("nan")
    return float((rx * ry).sum() / d)


def cluster_boot(x, y, clusters, ndraw, seed):
    """Resample WHOLE clusters with replacement (the stated resampling rule)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    cl = np.asarray(clusters, dtype=object)
    uniq = np.array(sorted(set(cl.tolist())), dtype=object)
    where = {c: np.flatnonzero(cl == c) for c in uniq}
    rng = np.random.default_rng(seed)
    out = np.full(ndraw, np.nan, dtype=float)
    k = len(uniq)
    for b in range(ndraw):
        pick = uniq[rng.integers(0, k, size=k)]
        rows = np.concatenate([where[c] for c in pick])
        out[b] = spearman(x[rows], y[rows])
    return out


def interval(vals):
    v = np.asarray(vals, float)
    good = v[~np.isnan(v)]
    if len(good) == 0:
        return float("nan"), float("nan"), 0
    lo, hi = np.percentile(good, [2.5, 97.5])
    return float(lo), float(hi), int(len(v) - len(good))


def wider(a, b):
    """a, b are (lo, hi, ndrop). Return the wider of the two intervals."""
    return a if (a[1] - a[0]) >= (b[1] - b[0]) else b


def wallctrl_label(lo, hi):
    if lo > 0.0 or hi < 0.0:
        return "detected"
    if (hi - lo) >= INCONCL_WIDTH:
        return "Inconclusive"
    return "Equivalent"


def derangement(n, rng, tries=10000):
    for _ in range(tries):
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p
    raise SystemExit("STOP: could not draw a permutation with no fixed point")


# ================================================================== SECTION 1
def section1():
    L = Log("comparison_controls_section1_planted_checks.txt")
    if L.moved:
        L(f"earlier log kept as {os.path.basename(L.moved)}")
    L("# ---- SECTION 1: planted-answer checks of the new code ----")
    ok = []
    try:
        L("run at", datetime.datetime.now().isoformat(timespec="seconds"),
          "| python", sys.version.split()[0], "| numpy", np.__version__,
          "|", platform.platform())
        import scipy
        from scipy import stats as sps
        L("scipy", scipy.__version__)
        L("")

        # T1 Spearman against scipy, no ties
        L("T1 Spearman against scipy.stats.spearmanr, no ties")
        rng = np.random.default_rng(1)
        worst = 0.0
        for _ in range(200):
            n = int(rng.integers(6, 80))
            x = rng.normal(size=n); y = 0.6 * x + rng.normal(size=n)
            worst = max(worst, abs(spearman(x, y) - sps.spearmanr(x, y).statistic))
        good = worst < 1e-12
        L(f"   200 random sets | largest difference {worst:.3e} | {'PASS' if good else 'FAIL'}")
        ok.append(good)

        # T2 Spearman against scipy, heavy ties (P3 is 0 in 42 of 117 rows)
        L("")
        L("T2 Spearman against scipy, heavy ties (P3 is tied at 0 in 42 of 117 rows)")
        worst = 0.0
        for _ in range(200):
            n = int(rng.integers(10, 90))
            x = np.round(rng.normal(size=n), 0)
            x[rng.random(n) < 0.4] = 0.0
            y = np.round(0.5 * x + rng.normal(size=n), 0)
            worst = max(worst, abs(spearman(x, y) - sps.spearmanr(x, y).statistic))
        good = worst < 1e-12
        L(f"   200 tied sets | largest difference {worst:.3e} | {'PASS' if good else 'FAIL'}")
        ok.append(good)

        # T3 a planted perfect and a planted zero
        L("")
        L("T3 planted answers")
        a = np.arange(20.0)
        t1 = abs(spearman(a, a) - 1.0) < 1e-12
        t2 = abs(spearman(a, -a) + 1.0) < 1e-12
        t3 = math.isnan(spearman(a, np.zeros(20)))
        L(f"   rho(x,x) = {spearman(a, a):.6f} | rho(x,-x) = {spearman(a, -a):.6f} | "
          f"rho(x, constant) is nan: {math.isnan(spearman(a, np.zeros(20)))} | "
          f"{'PASS' if (t1 and t2 and t3) else 'FAIL'}")
        ok.append(t1 and t2 and t3)

        # T4 whole-cluster bootstrap: same seed twice, and it brackets the planted value
        L("")
        L("T4 whole-cluster bootstrap on a planted dataset")
        rng2 = np.random.default_rng(7)
        cl = np.repeat(np.arange(12), 6)
        x = rng2.normal(size=72)
        y = 1.0 * x + rng2.normal(scale=0.6, size=72)
        rho = spearman(x, y)
        b1 = cluster_boot(x, y, cl, 2000, SEED)
        b2 = cluster_boot(x, y, cl, 2000, SEED)
        same = bool(np.array_equal(b1, b2, equal_nan=True))
        lo, hi, nd = interval(b1)
        brackets = lo <= rho <= hi
        L(f"   planted-set rho {rho:.4f} | bootstrap 95% {lo:.4f} to {hi:.4f} | "
          f"brackets it: {brackets} | same seed twice identical: {same} | "
          f"{'PASS' if (brackets and same) else 'FAIL'}")
        b3 = cluster_boot(x, y, cl, 2000, SEED + 1)
        L(f"   a different seed moves the interval: "
          f"{interval(b3)[0]:.4f} to {interval(b3)[1]:.4f}")
        ok.append(brackets and same)

        # T5 the bootstrap really resamples whole clusters
        L("")
        L("T5 the bootstrap resamples whole clusters, not rows")
        cl5 = np.repeat(np.arange(4), 5)
        rngc = np.random.default_rng(SEED)
        uniq = np.array(sorted(set(cl5.tolist())), dtype=object)
        pick = uniq[rngc.integers(0, 4, size=4)]
        counts = [int(np.sum(cl5 == c)) for c in pick]
        good = all(c == 5 for c in counts)
        L(f"   one draw took clusters {list(pick)} with row counts {counts} | "
          f"every cluster whole: {good} | {'PASS' if good else 'FAIL'}")
        ok.append(good)

        # T6 free permutation kills a planted correlation
        L("")
        L("T6 a free permutation kills a planted correlation")
        rng3 = np.random.default_rng(11)
        x = rng3.normal(size=73); y = 1.2 * x + rng3.normal(scale=0.4, size=73)
        real = spearman(x, y)
        rngp = np.random.default_rng(SEED)
        vals = np.array([spearman(x, y[rngp.permutation(73)]) for _ in range(NPERM)])
        lo, hi, _ = interval(vals)
        good = abs(vals.mean()) <= SHUFFLECTRL_MEAN_TOL and lo <= 0.0 <= hi and real > 0.8
        L(f"   planted rho {real:.4f} | permuted mean {vals.mean():+.4f} | "
          f"95% range {lo:+.4f} to {hi:+.4f} | {'PASS' if good else 'FAIL'}")
        ok.append(good)

        # T7 the no-fixed-point generator
        L("")
        L("T7 the no-fixed-point permutation generator")
        rngd = np.random.default_rng(SEED)
        bad = 0
        for _ in range(2000):
            p = derangement(12, rngd)
            if np.any(p == np.arange(12)):
                bad += 1
        L(f"   2000 draws on 12 items | draws with a fixed point: {bad} | "
          f"{'PASS' if bad == 0 else 'FAIL'}")
        ok.append(bad == 0)

        # T8 lumen_profiles's wall builder, and the carbon radius read from its file
        mod_lumen_profiles = load_script("mod_lumen_profiles", "lumen_profiles.py")
        rc_txt = re.search(r"^VDWR C\?\?\? \?\?\? ([0-9.]+)", mod_lumen_profiles.rad_text(), re.M)
        if not rc_txt:
            raise SystemExit("STOP: no carbon radius line in lumen_profiles's radius text")
        rc = float(rc_txt.group(1))
        L(f"   carbon radius read from lumen_profiles's radius text: {rc:.2f} A "
          f"(from memory {MEM_RC:.2f}) | {'PASS' if abs(rc - MEM_RC) < 1e-9 else 'FAIL'}")
        ok.append(abs(rc - MEM_RC) < 1e-9)
        import inspect
        sig = inspect.signature(mod_lumen_profiles.cylinder)
        dz = sig.parameters["dz"].default
        spacing = sig.parameters["spacing"].default
        good = abs(dz - MEM_SPACING) < 1e-12 and abs(spacing - MEM_SPACING) < 1e-12
        L(f"   lumen_profiles cylinder() defaults: dz {dz} | spacing {spacing} "
          f"(from memory {MEM_SPACING}) | {'PASS' if good else 'FAIL'}")
        ok.append(good)
        worst_r = 0.0; worst_z = 0.0
        for R in WALL_R:
            pts = np.array(mod_lumen_profiles.cylinder(R))
            worst_r = max(worst_r, float(np.max(np.abs(np.hypot(pts[:, 0], pts[:, 1]) - R))))
            zs = np.unique(np.round(pts[:, 2], 9))
            worst_z = max(worst_z, float(np.max(np.abs(np.diff(zs) - MEM_SPACING))))
        good = worst_r < 1e-9 and worst_z < 1e-9
        L(f"   5 walls built | largest |distance from axis - R| {worst_r:.2e} A | "
          f"largest |z step - {MEM_SPACING}| {worst_z:.2e} A | {'PASS' if good else 'FAIL'}")
        ok.append(good)

    except SystemExit as e:
        L(str(e)); ok.append(False)
    except Exception as e:
        L("ERROR: " + str(e)); L(traceback.format_exc()); ok.append(False)
    passed = all(ok)
    L("")
    L(f"SECTION 1 {'PASS' if passed else 'FAIL'} | {sum(ok)} of {len(ok)} checks passed")
    L(f"full log: {os.path.relpath(L.path, ROOT)}")
    L("# ---- END OF SECTION 1 ----")
    L.close()
    return passed


# ================================================================== SECTION 2
def hole_values_stored(L):
    if not os.path.exists(HOLELOG):
        raise SystemExit(f"STOP: {os.path.relpath(HOLELOG, ROOT)} is missing")
    vals = {}
    pat = re.compile(r"wall R ([0-9.]+) \| expected ([0-9.]+) \| narrowest ([0-9.]+)")
    for line in open(HOLELOG, encoding="utf-8"):
        m = pat.search(line)
        if m:
            vals[float(m.group(1))] = (float(m.group(2)), float(m.group(3)))
    L(f"   the stored HOLE wall values read from {os.path.relpath(HOLELOG, ROOT)}: "
      + ", ".join(f"R {r:.1f} narrowest {v[1]:.3f} A" for r, v in sorted(vals.items())))
    return vals


def expected_rho(sigma, p2, nsim, seed):
    rng = np.random.default_rng(seed)
    out = np.empty(nsim)
    for i in range(nsim):
        y = PLANT_A + PLANT_B * p2 + rng.normal(scale=sigma, size=len(p2))
        out[i] = spearman(p2, y)
    return float(np.mean(out))


def find_sigma(target, p2, L, nsim=400, seed=SEED):
    lo, hi = 0.01, 200.0
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        r = expected_rho(mid, p2, nsim, seed)
        if abs(r - target) <= 0.001:
            return mid, r
        if r > target:
            lo = mid
        else:
            hi = mid
    r = expected_rho(mid, p2, nsim, seed)
    return mid, r


def section2():
    L = Log("comparison_controls_section2_wallctrl_size_exclusion.txt")
    if L.moved:
        L(f"earlier log kept as {os.path.basename(L.moved)}")
    rows_out = []
    passed = False
    try:
        L("run at", datetime.datetime.now().isoformat(timespec="seconds"))
        mod_lumen_profiles = load_script("s07b", "lumen_profiles.py")
        rc = float(re.search(r"^VDWR C\?\?\? \?\?\? ([0-9.]+)", mod_lumen_profiles.rad_text(), re.M).group(1))
        L("")
        L("(1) the five synthetic walls")
        b2 = hole_values_stored(L)
        walls = []
        for R in WALL_R:
            pts = np.array(mod_lumen_profiles.cylinder(R))
            r_geom = R - rc
            if R in b2:
                exp_stored, got_stored = b2[R]
                diff = abs(r_geom - got_stored)
                mark = "PASS" if diff <= WALL_TOL else "FAIL"
                L(f"   wall R {R:.1f} | geometric {r_geom:.3f} A | the stored HOLE {got_stored:.3f} A "
                  f"| difference {diff:.4f} A | {mark}")
                if diff > WALL_TOL:
                    raise SystemExit(f"STOP: wall R {R} differs from the stored HOLE value "
                                     f"by {diff:.4f} A, over the {WALL_TOL} A limit of "
                                     f". WALLCTRL stops.")
                checked = f"the stored HOLE {got_stored:.3f}"
            else:
                L(f"   wall R {R:.1f} | geometric {r_geom:.3f} A | no stored HOLE value "
                  f", nothing to check against")
                checked = "no stored HOLE value"
            walls.append((R, r_geom, len(pts), checked))
        L(f"   {len(walls)} walls, lumen radius {min(w[1] for w in walls):.3f} to "
          f"{max(w[1] for w in walls):.3f} A")

        L("")
        L("(2) the twelve synthetic cross-sections")
        shp = read_csv(SHAPES)
        rl = [float(r["r_lig_A"]) for r in shp]
        lo_rl, hi_rl = min(rl), max(rl)
        syn_rlig = np.linspace(lo_rl, hi_rl, N_SYN_LIG)
        L(f"   measured r_lig range in {os.path.relpath(SHAPES, ROOT)}: "
          f"{lo_rl:.3f} to {hi_rl:.3f} A over {len(rl)} ligands")
        L("   12 evenly spaced: " + ", ".join(f"{v:.3f}" for v in syn_rlig))

        # the 60 synthetic cases
        lig_idx, bar_idx, p2 = [], [], []
        for i, rlig in enumerate(syn_rlig):
            for j, (R, rlum, _, _) in enumerate(walls):
                lig_idx.append(f"synlig{i+1:02d}"); bar_idx.append(f"synwall{R:.0f}")
                p2.append(rlig - rlum)
        p2 = np.asarray(p2, float)
        L(f"   {len(p2)} synthetic cases | GEOM = r_lig - r_lum from "
          f"{p2.min():+.3f} to {p2.max():+.3f} A")
        if len(p2) != N_SYN_LIG * len(WALL_R):
            raise SystemExit("STOP: the synthetic set is not 12 x 5 = 60 cases")

        L(f"   log10(value) = {PLANT_A} + {PLANT_B} x (r_lig - r_lum) + N(0, sigma)")
        L("   sigma found by bisection on simulated sets at seed %d, 400 sets each,"
          % SEED)
        L("   to the nearest 0.001 in expected Spearman. No real value is read.")
        sig_s, got_s = find_sigma(TARGET_STRONG, p2, L)
        sig_w, got_w = find_sigma(TARGET_WEAK, p2, L)
        L(f"   strong level: sigma {sig_s:.4f} log10 units | expected Spearman {got_s:.4f} "
          f"(target {TARGET_STRONG})")
        L(f"   weak level:   sigma {sig_w:.4f} log10 units | expected Spearman {got_w:.4f} "
          f"(target {TARGET_WEAK})")

        L(f"   seed {SEED} | {NBOOT} draws | clusters resampled whole, "
          f"{N_SYN_LIG} synthetic ligands and {len(WALL_R)} synthetic walls")
        verdicts = {}
        for level, sigma in (("strong", sig_s), ("weak", sig_w)):
            rng = np.random.default_rng(SEED)
            y = PLANT_A + PLANT_B * p2 + rng.normal(scale=sigma, size=len(p2))
            rho = spearman(p2, y)
            bl = interval(cluster_boot(p2, y, lig_idx, NBOOT, SEED))
            bb = interval(cluster_boot(p2, y, bar_idx, NBOOT, SEED))
            use = wider(bl, bb)
            which = "whole-ligand" if use is bl else "whole-barrel"
            lab = wallctrl_label(use[0], use[1])
            L("")
            L(f"   {level} level, sigma {sigma:.4f}")
            L(f"      GEOM Spearman {rho:+.4f}")
            L(f"      whole-ligand bootstrap 95% {bl[0]:+.4f} to {bl[1]:+.4f} "
              f"(width {bl[1]-bl[0]:.4f}, {bl[2]} undefined draws)")
            L(f"      whole-barrel bootstrap 95% {bb[0]:+.4f} to {bb[1]:+.4f} "
              f"(width {bb[1]-bb[0]:.4f}, {bb[2]} undefined draws)")
            L(f"      wider interval used: {which} | label {lab}")
            verdicts[level] = (rho, use, lab, sigma, bl, bb, which)
            rows_out.append(dict(
                level=level, sigma_log10=f"{sigma:.6f}",
                expected_rho=f"{(got_s if level=='strong' else got_w):.4f}",
                n_cases=len(p2), rho=f"{rho:.6f}",
                lig_lo=f"{bl[0]:.6f}", lig_hi=f"{bl[1]:.6f}",
                bar_lo=f"{bb[0]:.6f}", bar_hi=f"{bb[1]:.6f}",
                wider_interval=which, label=lab))

        rho_s, use_s, lab_s = verdicts["strong"][0], verdicts["strong"][1], verdicts["strong"][2]
        strong_ok = (rho_s >= WALLCTRL_PASS_RHO) and (use_s[0] > 0.0 or use_s[1] < 0.0)
        L(f"   strong level: Spearman {rho_s:+.4f} >= {WALLCTRL_PASS_RHO} is {rho_s >= WALLCTRL_PASS_RHO} "
          f"AND interval excludes zero is {use_s[0] > 0.0 or use_s[1] < 0.0} "
          f"-> {'PASS' if strong_ok else 'FAIL'}")
        use_w, lab_w = verdicts["weak"][1], verdicts["weak"][2]
        weak_ok = (use_w[0] > 0.0 or use_w[1] < 0.0) or (lab_w == "Inconclusive")
        L(f"   weak level: interval excludes zero is {use_w[0] > 0.0 or use_w[1] < 0.0} "
          f"OR label is Inconclusive is {lab_w == 'Inconclusive'} "
          f"-> {'PASS' if weak_ok else 'FAIL'}")
        passed = bool(strong_ok and weak_ok)
        for r in rows_out:
            r["wallctrl_verdict"] = "PASS" if passed else "FAIL"
        write_csv(OUT_WALLCTRL,
                  ["level", "sigma_log10", "expected_rho", "n_cases", "rho",
                   "lig_lo", "lig_hi", "bar_lo", "bar_hi", "wider_interval",
                   "label", "wallctrl_verdict"], rows_out, L)
    except SystemExit as e:
        L(str(e)); passed = False
    except Exception as e:
        L("ERROR: " + str(e)); L(traceback.format_exc()); passed = False
    L("")
    L(f"WALLCTRL {'PASS' if passed else 'FAIL'}")
    L(f"full log: {os.path.relpath(L.path, ROOT)}")
    L("# ---- END OF SECTION 2 ----")
    L.close()
    return passed


# ================================================================== SECTION 3
def section3():
    L = Log("comparison_controls_section3_analysis_table.txt")
    if L.moved:
        L(f"earlier log kept as {os.path.basename(L.moved)}")
    passed = False
    try:
        L("run at", datetime.datetime.now().isoformat(timespec="seconds"))
        cases = read_csv(CASES)
        L("")
        L("(1) the case table")
        L(f"   {os.path.relpath(CASES, ROOT)} | {len(cases)} rows")
        if len(cases) != N_ROWS:
            raise SystemExit(f"STOP: {len(cases)} rows says {N_ROWS}")
        from collections import Counter
        oc = Counter(r["outcome"] for r in cases)
        L("   outcome: " + ", ".join(f"{k} {v}" for k, v in sorted(oc.items())))
        for k, v in N_OUTCOME.items():
            if oc.get(k, 0) != v:
                raise SystemExit(f"STOP: outcome {k} is {oc.get(k,0)}, "
                                 f" says {v}")
        dup = tuple(i for i, r in enumerate(cases, 1) if "DUPLICATE" in r["notes"])
        L(f"   rows carrying DUPLICATE: {list(dup)}")
        if dup != DUP_ROWS:
            raise SystemExit(f"STOP: DUPLICATE rows are {list(dup)}, "
                             f" says {list(DUP_ROWS)}")
        ctrl = [i for i, r in enumerate(cases, 1)
                if "non-barrel control" in r["notes"].lower() and i not in dup]
        L(f"   non-barrel control rows, DUPLICATE aside: {len(ctrl)} {ctrl}")
        if len(ctrl) != N_CONTROL_ROWS:
            raise SystemExit(f"STOP: {len(ctrl)} non-barrel control rows, "
                             f" says {N_CONTROL_ROWS}")

        prim = [(i, r) for i, r in enumerate(cases, 1)
                if r["outcome"] == "quantitative" and i not in dup]
        L(f"   quantitative rows that are not DUPLICATE: {len(prim)}")
        if len(prim) != N_PRIMARY:
            raise SystemExit(f"STOP: primary set is {len(prim)} rows, "
                             f" says {N_PRIMARY}")
        bad = [i for i, r in prim if r["units"].strip() != "uM"]
        if bad:
            raise SystemExit(f"STOP: primary rows not in uM: {bad}")
        L("   every primary row is in uM")

        L("")
        L("(3) log10 of the molar binding value")
        tbl = []
        for i, r in prim:
            raw = r["Kd_or_value"].strip()
            if "±" not in raw:
                raise SystemExit(f"STOP: row {i} value '{raw}' is not 'value +/- error'")
            val = float(raw.split("±")[0].strip())
            err = float(raw.split("±")[1].strip())
            if val <= 0:
                raise SystemExit(f"STOP: row {i} value is not positive")
            tbl.append(dict(case_row=i, barrel_id=r["barrel_id"],
                            ligand_name=r["ligand_name"],
                            value_uM=f"{val:.6g}", error_uM=f"{err:.6g}",
                            log10_M=f"{math.log10(val * 1e-6):.6f}",
                            method=r["method"],
                            assay="Ki" if "Ki" in r["method"] else "Kd"))
        lg = np.array([float(t["log10_M"]) for t in tbl])
        L(f"   {len(tbl)} values parsed | log10 molar from {lg.min():.3f} to {lg.max():.3f}, "
          f"median {np.median(lg):.3f}")
        L(f"   that is {10**lg.min()*1e6:.3g} to {10**lg.max()*1e6:.3g} uM, as expected for uM data")
        nki = sum(1 for t in tbl if t["assay"] == "Ki")
        L(f"   assay split: Kd {len(tbl)-nki} | Ki {nki} (the plan expects 14 Ki "
          f"in the primary set)")

        L("")
        L("(4) joining the six predictors")
        geo = {int(r["case_row"]): r for r in read_csv(GEOPRED)}
        p3 = {int(r["case_row"]): r for r in read_csv(P3PRED)}
        dock = {(r["barrel_id"], r["ligand_name"]): r for r in read_csv(DOCKP)}
        L(f"   geometry_predictors.csv {len(geo)} rows | hydrophobic_predictor.csv {len(p3)} rows "
          f"| docking_all_pairs.csv {len(dock)} pairs")
        for t in tbl:
            i = t["case_row"]
            g, q = geo.get(i), p3.get(i)
            if g is None or q is None:
                raise SystemExit(f"STOP: case row {i} missing from a predictor table")
            for col, nm in ((g["barrel_id"], "barrel_id"), (g["ligand_name"], "ligand_name")):
                if col != t[nm]:
                    raise SystemExit(f"STOP: case row {i} {nm} disagrees between the "
                                     f"case table and geometry_predictors.csv")
            d = dock.get((t["barrel_id"], t["ligand_name"]))
            if d is None:
                raise SystemExit(f"STOP: case row {i} has no docked pair "
                                 f"({t['barrel_id']}, {t['ligand_name']})")
            t["GEOM"] = g["P2_A"]; t["P0_L"] = g["P0_L_MW"]; t["P0_B"] = g["P0_B"]
            t["r_lig_A"] = g["r_lig_A"]; t["r_lum_A"] = g["r_lum_A"]
            t["HYDRO"] = q["HYDRO"]; t["P3_gated"] = q["P3_gated"]
            t["DOCK"] = d["P1_vina_kcal_mol"]; t["P1_V"] = d["P1_V_vinardo_kcal_mol"]
            t["ad4"] = d["ad4_kcal_mol"]; t["pose_control"] = d["pose_control"]
            t["flagged_barrel"] = "yes" if t["barrel_id"] in FLAGGED else ""
            t["borderline"] = "yes" if (t["barrel_id"], t["ligand_name"]) in BORDERLINE else ""
            t["repeat_measurement"] = "yes" if "REPEAT_MEASUREMENT" in cases[i-1]["notes"] else ""
        lab = set(t["pose_control"] for t in tbl)
        L(f"   docking label on every row: {sorted(lab)}")
        if lab != {"failed pose control"}:
            raise SystemExit("STOP: not every docking score carries the failed pose control label")

        L("")
        L("(5) the named rows")
        nfl = sum(1 for t in tbl if t["flagged_barrel"])
        nbo = sum(1 for t in tbl if t["borderline"])
        nre = sum(1 for t in tbl if t["repeat_measurement"])
        L(f"   rows of the 4 flagged barrels: {nfl}")
        for t in tbl:
            if t["flagged_barrel"]:
                L(f"      row {t['case_row']} {t['barrel_id']} + {t['ligand_name']}")
        L(f"   borderline rows found in the primary set: {nbo} of 3")
        for t in tbl:
            if t["borderline"]:
                L(f"      row {t['case_row']} {t['barrel_id']} + {t['ligand_name']}")
        if nbo != len(BORDERLINE):
            raise SystemExit(f"STOP: {nbo} of the {len(BORDERLINE)} borderline rows "
                             f"are in the primary set")
        L(f"   REPEAT_MEASUREMENT rows in the primary set: {nre}")
        ndph = sum(1 for t in tbl if t["ligand_name"] == "DPH")
        L(f"   DPH rows in the primary set: {ndph}")

        cols = ["case_row", "barrel_id", "ligand_name", "value_uM", "error_uM",
                "log10_M", "method", "assay", "r_lig_A", "r_lum_A",
                "DOCK", "P1_V", "GEOM", "HYDRO", "P0_L", "P0_B", "P3_gated", "ad4",
                "pose_control", "flagged_barrel", "borderline", "repeat_measurement"]
        write_csv(OUT_TABLE, cols, tbl, L)
        passed = True
    except SystemExit as e:
        L(str(e)); passed = False
    except Exception as e:
        L("ERROR: " + str(e)); L(traceback.format_exc()); passed = False
    L("")
    L(f"SECTION 3 {'PASS' if passed else 'FAIL'}")
    L(f"full log: {os.path.relpath(L.path, ROOT)}")
    L("# ---- END OF SECTION 3 ----")
    L.close()
    return passed


# ================================================================== SECTION 4
def pair_lookups(L):
    """Predictor values for ANY barrel-ligand pair, for the cluster schemes."""
    comp = [r for r in read_csv(P3COMP) if r["role"] == "primary"]
    geo2 = {}
    for r in comp:
        geo2[(r["barrel_id"], r["ligand_name"])] = (
            float(r["r_lig_A"]) - float(r["r_lum_A"]),
            -float(r["B_A2"]),
        )
    mw = {r["ligand_name"]: float(r["MW_P0L"]) for r in read_csv(SHAPES)}
    p0b = {}
    for r in read_csv(LUMSUM):
        if r["role"] == "primary":
            p0b[r["barrel_id"]] = -float(r["lumen_radius_A"])
    dk = {}
    for r in read_csv(DOCKP):
        dk[(r["barrel_id"], r["ligand_name"])] = (
            float(r["P1_vina_kcal_mol"]), float(r["P1_V_vinardo_kcal_mol"]))
    L(f"   lookups: geometry {len(geo2)} pairs | MW {len(mw)} ligands | "
      f"r_lum {len(p0b)} barrels | docked {len(dk)} pairs")
    return geo2, mw, p0b, dk


def section4():
    L = Log("comparison_controls_section4_shuffle_null.txt")
    if L.moved:
        L(f"earlier log kept as {os.path.basename(L.moved)}")
    passed = False
    try:
        L("run at", datetime.datetime.now().isoformat(timespec="seconds"))
        tbl = read_csv(OUT_TABLE)
        if len(tbl) != N_PRIMARY:
            raise SystemExit(f"STOP: the analysis table has {len(tbl)} rows, not {N_PRIMARY}")
        y = np.array([float(r["log10_M"]) for r in tbl])
        X = {p: np.array([float(r[p]) for r in tbl]) for p in PREDICTORS}
        ligs = [r["ligand_name"] for r in tbl]
        bars = [r["barrel_id"] for r in tbl]
        n = len(y)
        L(f"   primary set {n} rows | {len(set(ligs))} ligands | {len(set(bars))} barrels")
        for p in PREDICTORS:
            nt = n - len(set(X[p].tolist()))
            L(f"   {p}: {len(set(X[p].tolist()))} distinct values, {nt} rows tied with another")

        L("")
        L("(1) THE PASS/FAIL TEST: the binding values permuted freely across the rows")
        L(f"   {NPERM} permutations | seed {SEED} | every predictor keeps its own row value")
        rng = np.random.default_rng(SEED)
        perms = [rng.permutation(n) for _ in range(NPERM)]
        rows_out = []
        verdicts = {}
        for p in PREDICTORS:
            vals = np.array([spearman(X[p], y[q]) for q in perms])
            lo, hi, nd = interval(vals)
            mean_ok = abs(float(vals.mean())) <= SHUFFLECTRL_MEAN_TOL
            cover = lo <= 0.0 <= hi
            ok = bool(mean_ok and cover and nd == 0)
            verdicts[p] = ok
            L(f"   {p:<5} mean {vals.mean():+.4f} | sd {vals.std(ddof=1):.4f} | "
              f"95% range {lo:+.4f} to {hi:+.4f} | within {SHUFFLECTRL_MEAN_TOL} of zero: {mean_ok} "
              f"| range covers zero: {cover} | {'PASS' if ok else 'FAIL'}")
            rows_out.append(dict(scheme="free", predictor=p, n_perm=NPERM,
                                 n_rows=n, mean=f"{vals.mean():.6f}",
                                 sd=f"{vals.std(ddof=1):.6f}",
                                 lo=f"{lo:.6f}", hi=f"{hi:.6f}",
                                 undefined=nd, verdict="PASS" if ok else "FAIL"))
        passed = all(verdicts.values())
        L(f"   SHUFFLECTRL pass/fail test: {'PASS' if passed else 'FAIL'} "
          f"({sum(verdicts.values())} of {len(PREDICTORS)} predictors)")
        write_csv(OUT_SHUFFLECTRL, ["scheme", "predictor", "n_perm", "n_rows", "mean", "sd",
                           "lo", "hi", "undefined", "verdict"], rows_out, L)

        geo2, mw, p0b, dk = pair_lookups(L)
        cl_rows = []
        for scheme in ("whole_ligand", "whole_barrel"):
            rngc = np.random.default_rng(SEED)
            uniq = sorted(set(ligs)) if scheme == "whole_ligand" else sorted(set(bars))
            key = ligs if scheme == "whole_ligand" else bars
            acc = {p: [] for p in PREDICTORS}
            kept = {p: [] for p in PREDICTORS}
            for _ in range(NPERM):
                d = derangement(len(uniq), rngc)
                mp = {uniq[i]: uniq[d[i]] for i in range(len(uniq))}
                pairs = []
                for i in range(n):
                    if scheme == "whole_ligand":
                        pairs.append((bars[i], mp[key[i]]))
                    else:
                        pairs.append((mp[key[i]], ligs[i]))
                for p in PREDICTORS:
                    xv, yv = [], []
                    for i, (b, l) in enumerate(pairs):
                        if p == "P0_L":
                            v = mw.get(l)
                        elif p == "P0_B":
                            v = p0b.get(b)
                        elif p in ("GEOM", "HYDRO"):
                            g = geo2.get((b, l))
                            v = None if g is None else (g[0] if p == "GEOM" else g[1])
                        else:
                            g = dk.get((b, l))
                            v = None if g is None else (g[0] if p == "DOCK" else g[1])
                        if v is not None:
                            xv.append(v); yv.append(y[i])
                    kept[p].append(len(xv))
                    acc[p].append(spearman(np.array(xv), np.array(yv))
                                  if len(xv) >= 5 else float("nan"))
            L("")
            L(f"   scheme: {scheme.replace('_', '-')} permutation, no fixed point")
            for p in PREDICTORS:
                vals = np.array(acc[p], float)
                lo, hi, nd = interval(vals)
                km = int(np.median(kept[p]))
                note = ""
                if scheme == "whole_ligand" and p == "P0_B":
                    note = "  <- cannot change"
                if scheme == "whole_ligand" and p == "GEOM":
                    note = "  <- order kept inside each ligand block"
                if scheme == "whole_barrel" and p == "P0_L":
                    note = "  <- cannot change"
                if p in ("DOCK", "P1_V"):
                    note = f"  <- median {km} of {n} rows defined"
                L(f"      {p:<5} mean {np.nanmean(vals):+.4f} | 95% range {lo:+.4f} to "
                  f"{hi:+.4f} | rows kept median {km} | undefined draws {nd}{note}")
                cl_rows.append(dict(scheme=scheme, predictor=p, n_perm=NPERM,
                                    rows_kept_median=km,
                                    mean=f"{np.nanmean(vals):.6f}",
                                    lo=f"{lo:.6f}", hi=f"{hi:.6f}", undefined=nd,
                                    verdict="measurement only", note=note.strip(" <-")))
        write_csv(OUT_C3CL, ["scheme", "predictor", "n_perm", "rows_kept_median",
                             "mean", "lo", "hi", "undefined", "verdict", "note"],
                  cl_rows, L)
    except SystemExit as e:
        L(str(e)); passed = False
    except Exception as e:
        L("ERROR: " + str(e)); L(traceback.format_exc()); passed = False
    L("")
    L(f"SHUFFLECTRL {'PASS' if passed else 'FAIL'}")
    L(f"full log: {os.path.relpath(L.path, ROOT)}")
    L("# ---- END OF SECTION 4 ----")
    L.close()
    return passed


# ================================================================== SECTION 5
def section5(done):
    L = Log("comparison_controls_section5_verdict.txt")
    if L.moved:
        L(f"earlier log kept as {os.path.basename(L.moved)}")
    rows = [dict(item=k, result="PASS" if v else "FAIL") for k, v in done.items()]
    both = done.get("WALLCTRL", False) and done.get("SHUFFLECTRL", False)
    for r in rows:
        L(f"   {r['item']:<28} {r['result']}")
    L("")
    if both:
        pass
    else:
        pass
    rows.append(dict(item="may proceed to primary_comparison", result="yes" if both else "no"))
    write_csv(OUT_VERD, ["item", "result"], rows, L)
    L(f"full log: {os.path.relpath(L.path, ROOT)}")
    L("# ---- END OF SECTION 5 ----")
    L.close()
    return both


# --------------------------------------------------------------------------
if __name__ == "__main__":
    t0 = time.time()
    done = {}
    s1 = section1()
    done["section 1 code checks"] = s1
    if not s1:
        print("\nSection 1 failed, so no control was run.")
        sys.exit(1)
    print()
    done["WALLCTRL"] = section2()
    print()
    s3 = section3()
    done["section 3 analysis table"] = s3
    if not s3:
        done["SHUFFLECTRL"] = False
    else:
        print()
        done["SHUFFLECTRL"] = section4()
    print()
    both = section5(done)
    print()
    print("SCRIPT 19 FINISHED in %.1f s | " % (time.time() - t0)
          + " | ".join(f"{k}: {'PASS' if v else 'FAIL'}" for k, v in done.items()))
    print("may proceed to primary_comparison: " + ("YES" if both else "NO"))
