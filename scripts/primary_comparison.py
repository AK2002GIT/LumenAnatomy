"""Primary and secondary comparison of the geometric measure against the docking score.

Run from the repository root:  python scripts/primary_comparison.py
"""
import os, sys, csv, math, time, datetime, platform, traceback
import importlib.util
sys.dont_write_bytecode = True
import numpy as np

ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
LOGDIR  = os.path.join(RESULTS, "logs")
CASES   = os.path.join(ROOT, "data", "barrel_ligand_cases.csv")
TABLE   = os.path.join(RESULTS, "comparison_analysis_table.csv")
VERDICT = os.path.join(RESULTS, "comparison_controls_verdict.csv")
GEOPRED = os.path.join(RESULTS, "geometry_predictors.csv")
P3PRED  = os.path.join(RESULTS, "hydrophobic_predictor.csv")
DOCKP   = os.path.join(RESULTS, "docking_all_pairs.csv")
LIGLOGP = os.path.join(RESULTS, "hydrophobic_ligand_logp.csv")

OUT_SECTBL = os.path.join(RESULTS, "comparison_secondary_table.csv")
OUT_PRIM   = os.path.join(RESULTS, "comparison_primary.csv")
OUT_SEC    = os.path.join(RESULTS, "comparison_secondary.csv")
OUT_CHECKS = os.path.join(RESULTS, "comparison_checks.csv")
OUT_NAMED  = os.path.join(RESULTS, "comparison_named_rows.csv")
OUT_VERD   = os.path.join(RESULTS, "comparison_verdict.csv")

mod_comparison_controls = None            # comparison_controls, imported in main for its statistics code
SEED  = 20261031
NBOOT = 10000
PREDICTORS = ["DOCK", "P1_V", "GEOM", "HYDRO", "P0_L", "P0_B"]
SETTINGS = [("repeat_kcal_mol", "repeat, same seed"),
            ("seed2_kcal_mol", "second seed"),
            ("exh8_kcal_mol", "exhaustiveness 8, looser"),
            ("exh64_kcal_mol", "exhaustiveness 64, stricter"),
            ("P1_V_vinardo_kcal_mol", "Vinardo"),
            ("ad4_kcal_mol", "AutoDock4")]
DUP_ROWS = (57, 59, 66)
FLAGGED = ("8QAA", "8QAC",
           "model_CC-Type2-EEKK-SgLaIdAe-4-SLIA", "model_sc-CC-7-80")
BORDERLINE = (("4PN8", "Prodan"), ("4PN8", "Farnesol"), ("4PN9", "beta-Carotene"))
LABEL_IN_FORCE = "Inconclusive, test not sensitive"
INCONCL_WIDTH = 0.20
A_NP_XLOGP3_10 = 0.6970


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------- statistics (new code)
def boot_indices(clusters, ndraw, seed):
    """One list of row-index arrays, reused for every predictor in a draw, so
    a difference of two correlations is taken on the same resample."""
    cl = np.asarray(list(clusters), dtype=object)
    uniq = np.array(sorted(set(cl.tolist())), dtype=object)
    where = {c: np.flatnonzero(cl == c) for c in uniq}
    rng = np.random.default_rng(seed)
    k = len(uniq)
    out = []
    for _ in range(ndraw):
        pick = uniq[rng.integers(0, k, size=k)]
        out.append(np.concatenate([where[c] for c in pick]))
    return out


def rho_and_interval(x, y, idx):
    """Spearman, and the 95% interval of it over the resamples in idx."""
    rho = mod_comparison_controls.spearman(x, y)
    vals = np.array([mod_comparison_controls.spearman(x[i], y[i]) for i in idx], float)
    lo, hi, nd = mod_comparison_controls.interval(vals)
    return rho, lo, hi, nd


def diff_and_interval(xa, xb, y, idx):
    """rho(xa) - rho(xb), and the 95% interval of the difference."""
    d = mod_comparison_controls.spearman(xa, y) - mod_comparison_controls.spearman(xb, y)
    vals = np.array([mod_comparison_controls.spearman(xa[i], y[i]) - mod_comparison_controls.spearman(xb[i], y[i])
                     for i in idx], float)
    lo, hi, nd = mod_comparison_controls.interval(vals)
    return d, lo, hi, nd


def section5_label(diff, lo, hi):
    if math.isnan(diff) or math.isnan(lo):
        return "Inconclusive"
    if lo > 0.0 or hi < 0.0:
        return "Geometry better" if diff > 0 else "Docking better"
    if (hi - lo) < INCONCL_WIDTH:
        return "Equivalent"
    return "Inconclusive"


def wider_pair(a, b):
    """a, b are (value, lo, hi, nd). Return the one with the wider interval."""
    return a if (a[2] - a[1]) >= (b[2] - b[1]) else b


def compare(x_dict, y, ligs, bars, L, title, label_it=True, indent="   "):
    """The whole of section 4 and section 5 on one set of rows."""
    il = boot_indices(ligs, NBOOT, SEED)
    ib = boot_indices(bars, NBOOT, SEED)
    L(f"{indent}{title}")
    L(f"{indent}  rows {len(y)} | ligands {len(set(ligs))} | barrels {len(set(bars))} "
      f"| {NBOOT} draws | seed {SEED}")
    out = []
    for p in PREDICTORS:
        if p not in x_dict:
            continue
        rl = rho_and_interval(x_dict[p], y, il)
        rb = rho_and_interval(x_dict[p], y, ib)
        use = wider_pair(rl, rb)
        which = "whole-ligand" if use is rl else "whole-barrel"
        L(f"{indent}  {p:<5} Spearman {rl[0]:+.4f} | ligand 95% {rl[1]:+.4f} to {rl[2]:+.4f}"
          f" | barrel 95% {rb[1]:+.4f} to {rb[2]:+.4f} | wider {which}")
        out.append(dict(set=title, quantity=p, value=f"{rl[0]:.6f}",
                        lig_lo=f"{rl[1]:.6f}", lig_hi=f"{rl[2]:.6f}",
                        bar_lo=f"{rb[1]:.6f}", bar_hi=f"{rb[2]:.6f}",
                        wider=which, label=""))
    # the differences
    pairs = [("GEOM", "DOCK", True), ("GEOM", "P0_L", False), ("GEOM", "P0_B", False),
             ("GEOM", "P1_V", False), ("GEOM", "HYDRO", False), ("HYDRO", "DOCK", False)]
    L("")
    for a, b, is_primary in pairs:
        if a not in x_dict or b not in x_dict:
            continue
        dl = diff_and_interval(x_dict[a], x_dict[b], y, il)
        db = diff_and_interval(x_dict[a], x_dict[b], y, ib)
        use = wider_pair(dl, db)
        which = "whole-ligand" if use is dl else "whole-barrel"
        lab = section5_label(use[0], use[1], use[2]) if (is_primary and label_it) else ""
        tag = "  <- PRIMARY STATISTIC of section 4" if is_primary else ""
        L(f"{indent}  {a} minus {b}: {dl[0]:+.4f} | ligand 95% {dl[1]:+.4f} to {dl[2]:+.4f}"
          f" | barrel 95% {db[1]:+.4f} to {db[2]:+.4f} | wider {which}"
          + (f" | section 5 label from the numbers: {lab}" if lab else " | no label")
          + tag)
        out.append(dict(set=title, quantity=f"{a}_minus_{b}", value=f"{dl[0]:.6f}",
                        lig_lo=f"{dl[1]:.6f}", lig_hi=f"{dl[2]:.6f}",
                        bar_lo=f"{db[1]:.6f}", bar_hi=f"{db[2]:.6f}",
                        wider=which, label=lab))
    return out


def primary_label_row(rows, title):
    for r in rows:
        if r["set"] == title and r["quantity"] == "P2_minus_P1":
            return r
    return None


# ================================================================== SECTION 1
def section1():
    L = mod_comparison_controls.Log("primary_comparison_section1_planted_checks.txt")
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

        # T1 one resample index list is shared by both predictors in a difference
        cl = ["L%d" % (i % 6) for i in range(60)]
        idx = boot_indices(cl, 50, SEED)
        idx2 = boot_indices(cl, 50, SEED)
        same = all(np.array_equal(a, b) for a, b in zip(idx, idx2))
        whole = all(len(i) == 60 for i in idx)
        L(f"   same seed twice identical: {same} | every resample 60 rows "
          f"(6 whole clusters of 10): {whole} | {'PASS' if (same and whole) else 'FAIL'}")
        ok.append(same and whole)

        # T2 planted: A really better than B -> the difference interval excludes zero
        L("")
        L("T2 planted set where predictor A beats predictor B")
        rng = np.random.default_rng(3)
        y = rng.normal(size=96)
        xa = y + rng.normal(scale=0.35, size=96)
        xb = y + rng.normal(scale=2.20, size=96)
        clp = np.repeat(np.arange(12), 8)
        ip = boot_indices(clp, 4000, SEED)
        d, lo, hi, nd = diff_and_interval(xa, xb, y, ip)
        lab = section5_label(d, lo, hi)
        good = d > 0 and lo > 0 and lab == "Geometry better"
        L(f"   rho(A) {mod_comparison_controls.spearman(xa, y):+.4f} | rho(B) {mod_comparison_controls.spearman(xb, y):+.4f} | "
          f"difference {d:+.4f} | 95% {lo:+.4f} to {hi:+.4f} | label {lab} | "
          f"{'PASS' if good else 'FAIL'}")
        ok.append(good)

        # T3 planted: A and B the same predictor -> difference exactly zero
        L("")
        L("T3 planted set where A and B are the same numbers")
        d, lo, hi, nd = diff_and_interval(xa, xa.copy(), y, ip)
        good = abs(d) < 1e-12 and abs(lo) < 1e-12 and abs(hi) < 1e-12 \
            and section5_label(d, lo, hi) == "Equivalent"
        L(f"   difference {d:+.2e} | 95% {lo:+.2e} to {hi:+.2e} | "
          f"label {section5_label(d, lo, hi)} | {'PASS' if good else 'FAIL'}")
        ok.append(good)

        # T4 the label function against planted intervals, all four labels
        L("")
        L("T4 the section 5 label function against planted intervals")
        cases = [(+0.30, +0.10, +0.50, "Geometry better"),
                 (-0.30, -0.50, -0.10, "Docking better"),
                 (+0.02, -0.05, +0.09, "Equivalent"),
                 (+0.02, -0.15, +0.19, "Inconclusive"),
                 (+0.00, -0.0999, +0.0999, "Equivalent"),
                 (+0.00, -0.10, +0.10, "Inconclusive"),
                 (+0.00, -0.1001, +0.1001, "Inconclusive"),
                 (+0.05, -0.20, +0.30, "Inconclusive")]
        allok = True
        for d, lo, hi, want in cases:
            got = section5_label(d, lo, hi)
            allok &= (got == want)
            L(f"   difference {d:+.2f}, interval {lo:+.2f} to {hi:+.2f} "
              f"(width {hi-lo:.2f}) -> {got} | want {want} | "
              f"{'ok' if got == want else 'WRONG'}")
        L(f"   {'PASS' if allok else 'FAIL'}")
        ok.append(allok)

        # T5 Spearman against a two-level column against the ROC area
        worst = 0.0
        rng2 = np.random.default_rng(5)
        for _ in range(200):
            n = int(rng2.integers(20, 120))
            g = (rng2.random(n) < 0.2).astype(float)
            x = rng2.normal(size=n) + 1.1 * g
            if g.sum() < 2 or (n - g.sum()) < 2:
                continue
            u = sps.mannwhitneyu(x[g == 1], x[g == 0], alternative="two-sided").statistic
            auc = u / (g.sum() * (n - g.sum()))
            r = mod_comparison_controls.spearman(x, g)
            # both say the same thing about direction and ordering
            if (r > 0) != (auc > 0.5) and abs(auc - 0.5) > 1e-12:
                worst = 1.0
            worst = max(worst, 0.0 if ((r > 0) == (auc > 0.5) or abs(auc - 0.5) < 1e-12) else 1.0)
        good = worst == 0.0
        L(f"   200 planted sets | direction of Spearman and of the ROC area agreed "
          f"every time: {good} | {'PASS' if good else 'FAIL'}")
        ok.append(good)

        # T6 comparison_controls ended PASS, which is why this script may run
        if not os.path.exists(VERDICT):
            raise SystemExit("STOP: results/comparison_controls_verdict.csv is missing. "
                             "Run comparison_controls first.")
        v = {r["item"]: r["result"] for r in read_csv(VERDICT)}
        good = v.get("WALLCTRL") == "PASS" and v.get("SHUFFLECTRL") == "PASS" \
            and v.get("may proceed to primary_comparison") == "yes"
        L(f"   WALLCTRL {v.get('WALLCTRL')} | SHUFFLECTRL {v.get('SHUFFLECTRL')} | "
          f"may proceed {v.get('may proceed to primary_comparison')} | "
          f"{'PASS' if good else 'FAIL'}")
        ok.append(good)
        if not good:
            raise SystemExit("STOP: WALLCTRL or SHUFFLECTRL did not pass. the stored run stops and nothing is "
                             "reported, as the control rule requires.")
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


# ------------------------------------------------------------------ data load
def load_primary():
    tbl = read_csv(TABLE)
    y = np.array([float(r["log10_M"]) for r in tbl])
    X = {p: np.array([float(r[p]) for r in tbl]) for p in PREDICTORS}
    ligs = [r["ligand_name"] for r in tbl]
    bars = [r["barrel_id"] for r in tbl]
    return tbl, y, X, ligs, bars


def build_secondary(L):
    cases = read_csv(CASES)
    geo = {int(r["case_row"]): r for r in read_csv(GEOPRED)}
    p3 = {int(r["case_row"]): r for r in read_csv(P3PRED)}
    dock = {(r["barrel_id"], r["ligand_name"]): r for r in read_csv(DOCKP)}
    rows = []
    for i, r in enumerate(cases, 1):
        if i in DUP_ROWS:
            continue
        d = dock[(r["barrel_id"], r["ligand_name"])]
        rows.append(dict(
            case_row=i, barrel_id=r["barrel_id"], ligand_name=r["ligand_name"],
            outcome=r["outcome"],
            not_detected=1 if r["outcome"] == "no_binding" else 0,
            DOCK=d["P1_vina_kcal_mol"], DOCK_V=d["P1_V_vinardo_kcal_mol"],
            GEOM=geo[i]["P2_A"], HYDRO=p3[i]["HYDRO"],
            P0_L=geo[i]["P0_L_MW"], P0_B=geo[i]["P0_B"],
            non_barrel_control="yes" if "non-barrel control" in r["notes"].lower() else "",
            flagged_barrel="yes" if r["barrel_id"] in FLAGGED else ""))
    mod_comparison_controls.write_csv(OUT_SECTBL,
                  ["case_row", "barrel_id", "ligand_name", "outcome", "not_detected",
                   "DOCK", "P1_V", "GEOM", "HYDRO", "P0_L", "P0_B",
                   "non_barrel_control", "flagged_barrel"], rows, L)
    y = np.array([float(r["not_detected"]) for r in rows])
    X = {p: np.array([float(r[p]) for r in rows]) for p in PREDICTORS}
    return rows, y, X, [r["ligand_name"] for r in rows], [r["barrel_id"] for r in rows]


# ================================================================== SECTION 2
def section2():
    L = mod_comparison_controls.Log("primary_comparison_section2_primary.txt")
    if L.moved:
        L(f"earlier log kept as {os.path.basename(L.moved)}")
    L("# ---- SECTION 2: the primary comparison (section 4, labels of section 5) ----")
    out = []
    try:
        L("run at", datetime.datetime.now().isoformat(timespec="seconds"))
        tbl, y, X, ligs, bars = load_primary()
        nties = len(X["HYDRO"]) - len(set(X["HYDRO"].tolist()))
        L("")
        L("Stated before the numbers, from rules already in force:")
        L(f"  - the docking-side label is already fixed as")
        L(f"    '{LABEL_IN_FORCE}', because positive control REDOCK failed with Vina.")
        L(f"  - Open: HYDRO is tied at 0 in part of the set; in these 73 rows")
        L(f"    {nties} rows share a HYDRO value with another row "
          f"({len(set(X['HYDRO'].tolist()))} distinct values).")
        out = compare(X, y, ligs, bars, L, "primary, 73 quantitative rows")
        mod_comparison_controls.write_csv(OUT_PRIM, ["set", "quantity", "value", "lig_lo", "lig_hi",
                                 "bar_lo", "bar_hi", "wider", "label"], out, L)
        pr = primary_label_row(out, "primary, 73 quantitative rows")
        L("")
        L("THE PRIMARY RESULT")
        L(f"   GEOM minus DOCK = {float(pr['value']):+.4f}")
        L(f"   label from the numbers alone: {pr['label']}")
        L(f"   OVERALL RESULT: {LABEL_IN_FORCE}")
    except Exception as e:
        L("ERROR: " + str(e)); L(traceback.format_exc()); out = []
    L("")
    L(f"full log: {os.path.relpath(L.path, ROOT)}")
    L("# ---- END OF SECTION 2 ----")
    L.close()
    return out


# ================================================================== SECTION 3
def section3():
    L = mod_comparison_controls.Log("primary_comparison_section3_secondary.txt")
    if L.moved:
        L(f"earlier log kept as {os.path.basename(L.moved)}")
    out = []
    rows = []
    try:
        L("run at", datetime.datetime.now().isoformat(timespec="seconds"))
        rows, y, X, ligs, bars = build_secondary(L)
        nd = int(y.sum())
        ctrl = sum(1 for r in rows if r["not_detected"] == 1 and r["non_barrel_control"])
        L(f"   114 unique cases | detected {len(y)-nd} | not detected {nd}")
        L(f"   of the not-detected rows, {ctrl} are non-barrel controls and "
          f"{nd-ctrl} are genuine non-binding barrels")
        out = compare(X, y, ligs, bars, L, "secondary, 114 cases, 0/1 outcome")
        mod_comparison_controls.write_csv(OUT_SEC, ["set", "quantity", "value", "lig_lo", "lig_hi",
                                "bar_lo", "bar_hi", "wider", "label"], out, L)
        pr = primary_label_row(out, "secondary, 114 cases, 0/1 outcome")
        L("")
        L("THE SECONDARY RESULT, which stays secondary (Option A, 2026-10-31 21:04)")
        L(f"   GEOM minus DOCK = {float(pr['value']):+.4f}")
        L(f"   label from the numbers alone: {pr['label']}")
        L(f"   OVERALL RESULT: {LABEL_IN_FORCE}")
        L(f"   weight: only {nd-ctrl} of the {nd} not-detected rows are genuine")
        L("   non-binding barrel cases, which is why this test is secondary")
    except Exception as e:
        L("ERROR: " + str(e)); L(traceback.format_exc())
    L("")
    L(f"full log: {os.path.relpath(L.path, ROOT)}")
    L("# ---- END OF SECTION 3 ----")
    L.close()
    return out, rows


# ================================================================== SECTION 4
def section4(sec_rows):
    L = mod_comparison_controls.Log("primary_comparison_section4_checks.txt")
    if L.moved:
        L(f"earlier log kept as {os.path.basename(L.moved)}")
    L("# ---- SECTION 4: the planned checks ----")
    out = []
    try:
        L("run at", datetime.datetime.now().isoformat(timespec="seconds"))
        tbl, y, X, ligs, bars = load_primary()
        cases = read_csv(CASES)
        doi = [cases[int(r["case_row"]) - 1]["source_doi"] for r in tbl]

        L("")
        L("(1) each of the four source papers left out once ")
        for d in sorted(set(doi)):
            keep = np.array([i for i, v in enumerate(doi) if v != d])
            Xk = {p: X[p][keep] for p in PREDICTORS}
            out += compare(Xk, y[keep], [ligs[i] for i in keep],
                           [bars[i] for i in keep], L,
                           f"primary, {d} left out ({len(doi)-len(keep)} rows removed)")
            L("")

        yk = np.array([float(r["not_detected"]) for r in sec_rows
                       if not r["non_barrel_control"]])
        Xk = {p: np.array([float(r[p]) for r in sec_rows if not r["non_barrel_control"]])
              for p in PREDICTORS}
        lk = [r["ligand_name"] for r in sec_rows if not r["non_barrel_control"]]
        bk = [r["barrel_id"] for r in sec_rows if not r["non_barrel_control"]]
        L(f"   secondary test without them: {len(yk)} rows, {int(yk.sum())} not detected")
        out += compare(Xk, yk, lk, bk, L,
                       "secondary, 7 non-barrel control rows left out")

        keep = np.array([i for i, b in enumerate(bars) if b not in FLAGGED])
        L(f"   primary set without them: {len(keep)} rows "
          f"({len(bars)-len(keep)} removed, all DPH)")
        Xk = {p: X[p][keep] for p in PREDICTORS}
        out += compare(Xk, y[keep], [ligs[i] for i in keep],
                       [bars[i] for i in keep], L,
                       "primary, 4 flagged barrels left out")
        L("")
        yk = np.array([float(r["not_detected"]) for r in sec_rows if not r["flagged_barrel"]])
        Xk = {p: np.array([float(r[p]) for r in sec_rows if not r["flagged_barrel"]])
              for p in PREDICTORS}
        lk = [r["ligand_name"] for r in sec_rows if not r["flagged_barrel"]]
        bk = [r["barrel_id"] for r in sec_rows if not r["flagged_barrel"]]
        out += compare(Xk, yk, lk, bk, L,
                       "secondary, 4 flagged barrels left out")

        dock = {(r["barrel_id"], r["ligand_name"]): r for r in read_csv(DOCKP)}
        il = boot_indices(ligs, NBOOT, SEED)
        ib = boot_indices(bars, NBOOT, SEED)
        for col, name in SETTINGS:
            alt = np.array([float(dock[(r["barrel_id"], r["ligand_name"])][col])
                            for r in tbl])
            Xa = dict(X); Xa["DOCK"] = alt
            r1 = rho_and_interval(alt, y, il)
            dl = diff_and_interval(Xa["GEOM"], alt, y, il)
            db = diff_and_interval(Xa["GEOM"], alt, y, ib)
            use = wider_pair(dl, db)
            which = "whole-ligand" if use is dl else "whole-barrel"
            lab = section5_label(use[0], use[1], use[2])
            L(f"   {name:<28} DOCK Spearman {r1[0]:+.4f} | GEOM minus DOCK {dl[0]:+.4f} "
              f"| wider 95% {use[1]:+.4f} to {use[2]:+.4f} | would read {lab}")
            out.append(dict(set=f"setting panel: {name}", quantity="P2_minus_P1",
                            value=f"{dl[0]:.6f}", lig_lo=f"{dl[1]:.6f}",
                            lig_hi=f"{dl[2]:.6f}", bar_lo=f"{db[1]:.6f}",
                            bar_hi=f"{db[2]:.6f}", wider=which, label=""))
            out.append(dict(set=f"setting panel: {name}", quantity="DOCK",
                            value=f"{r1[0]:.6f}", lig_lo=f"{r1[1]:.6f}",
                            lig_hi=f"{r1[2]:.6f}", bar_lo="", bar_hi="",
                            wider="whole-ligand", label=""))
        mod_comparison_controls.write_csv(OUT_CHECKS, ["set", "quantity", "value", "lig_lo", "lig_hi",
                                   "bar_lo", "bar_hi", "wider", "label"], out, L)
    except Exception as e:
        L("ERROR: " + str(e)); L(traceback.format_exc())
    L("")
    L(f"full log: {os.path.relpath(L.path, ROOT)}")
    L("# ---- END OF SECTION 4 ----")
    L.close()
    return out


# ================================================================== SECTION 5
def section5_named():
    L = mod_comparison_controls.Log("primary_comparison_section5_named_rows.txt")
    if L.moved:
        L(f"earlier log kept as {os.path.basename(L.moved)}")
    L("# ---- SECTION 5: the named rows and the hydrophobicity check ----")
    rows = []
    try:
        L("run at", datetime.datetime.now().isoformat(timespec="seconds"))
        tbl, y, X, ligs, bars = load_primary()
        cases = read_csv(CASES)
        order = {p: mod_comparison_controls.ranks(X[p]) for p in PREDICTORS}
        ry = mod_comparison_controls.ranks(y)
        n = len(y)

        for b, lg in BORDERLINE:
            for i, r in enumerate(tbl):
                if r["barrel_id"] == b and r["ligand_name"] == lg:
                    L(f"   row {r['case_row']} {b} + {lg}: {r['value_uM']} +/- "
                      f"{r['error_uM']} uM, log10 M {float(r['log10_M']):+.3f}, "
                      f"rank {ry[i]:.0f} of {n} (1 = tightest)")
                    L(f"      GEOM {float(r['GEOM']):+.3f} (rank {order['GEOM'][i]:.0f}) | "
                      f"DOCK {float(r['DOCK']):+.3f} (rank {order['DOCK'][i]:.0f}) | "
                      f"HYDRO {float(r['HYDRO']):+.2f} (rank {order['HYDRO'][i]:.0f})")
                    L(f"      notes: {cases[int(r['case_row'])-1]['notes'][:150]}")
                    rows.append(dict(item="borderline", case_row=r["case_row"],
                                     barrel_id=b, ligand_name=lg,
                                     value_uM=r["value_uM"], log10_M=r["log10_M"],
                                     outcome_rank=f"{ry[i]:.1f}",
                                     DOCK=r["DOCK"], GEOM=r["GEOM"], HYDRO=r["HYDRO"],
                                     DOCK_rank=f"{order['DOCK'][i]:.1f}",
                                     GEOM_rank=f"{order['GEOM'][i]:.1f}",
                                     HYDRO_rank=f"{order['HYDRO'][i]:.1f}", note=""))

        for i, r in enumerate(tbl):
            nt = cases[int(r["case_row"]) - 1]["notes"]
            if "REPEAT_MEASUREMENT" in nt or (r["barrel_id"] == "4PN9"
                                              and r["ligand_name"] == "DPH"):
                L(f"   row {r['case_row']} {r['barrel_id']} + {r['ligand_name']}: "
                  f"{r['value_uM']} +/- {r['error_uM']} uM | "
                  f"GEOM {float(r['GEOM']):+.3f} | DOCK {float(r['DOCK']):+.3f}")
                rows.append(dict(item="repeat_measurement", case_row=r["case_row"],
                                 barrel_id=r["barrel_id"], ligand_name=r["ligand_name"],
                                 value_uM=r["value_uM"], log10_M=r["log10_M"],
                                 outcome_rank=f"{ry[i]:.1f}", DOCK=r["DOCK"], GEOM=r["GEOM"],
                                 HYDRO=r["HYDRO"], DOCK_rank="", GEOM_rank="", HYDRO_rank="",
                                 note="both kept, never averaged"))

        lp = read_csv(LIGLOGP)
        anp, xlog, names, nexp = [], [], [], 0
        for r in lp:
            x = r["xlogp3_parent"].strip() or r["xlogp3_record"].strip()
            if not x:
                L(f"   {r['ligand_name']}: no XLogP3 at all, left out")
                continue
            names.append(r["ligand_name"])
            anp.append(float(r["A_np_mean_A2"])); xlog.append(float(x))
            if r["experimental_logp_record"].strip() or r["experimental_logp_parent"].strip():
                nexp += 1
            if r["xlogp3_parent"].strip():
                L(f"   {r['ligand_name']}: parent XLogP3 {x} used "
                  f"(the record carries a counter-ion)")
        rho12 = mod_comparison_controls.spearman(np.array(anp), np.array(xlog))
        L(f"   Spearman of A_np with XLogP3 on {len(names)} ligands: {rho12:+.4f}")
        L(f"   beside the 10-ligand value the stored run computed: {A_NP_XLOGP3_10:+.4f}")
        L(f"   limitation: only {nexp} of the 12 ligands carry an experimental logP on")
        rows.append(dict(item="hydrophobicity", case_row="", barrel_id="",
                         ligand_name=f"{len(names)} ligands",
                         value_uM="", log10_M="", outcome_rank="",
                         DOCK="", GEOM="", HYDRO="", DOCK_rank="", GEOM_rank="", HYDRO_rank="",
                         note=f"Spearman A_np with XLogP3 = {rho12:.4f} on "
                              f"{len(names)} ligands; {A_NP_XLOGP3_10:.4f} on 10 in the stored run; "
                              f"{nexp} of 12 have an experimental logP"))
        mod_comparison_controls.write_csv(OUT_NAMED,
                      ["item", "case_row", "barrel_id", "ligand_name", "value_uM",
                       "log10_M", "outcome_rank", "DOCK", "GEOM", "HYDRO",
                       "P1_rank", "P2_rank", "P3_rank", "note"], rows, L)
    except Exception as e:
        L("ERROR: " + str(e)); L(traceback.format_exc())
    L("")
    L(f"full log: {os.path.relpath(L.path, ROOT)}")
    L("# ---- END OF SECTION 5 ----")
    L.close()
    return rows


# ================================================================== SECTION 6
def section6(prim, sec, checks):
    L = mod_comparison_controls.Log("primary_comparison_section6_verdict.txt")
    if L.moved:
        L(f"earlier log kept as {os.path.basename(L.moved)}")
    L("# ---- SECTION 6: the verdict ----")
    rows = []
    try:
        for name, got in (("primary, 73 quantitative rows", prim),
                          ("secondary, 114 cases, 0/1 outcome", sec)):
            r = primary_label_row(got, name)
            if r is None:
                continue
            L(f"   {name}")
            L(f"      GEOM minus DOCK {float(r['value']):+.4f} | wider interval "
              f"{float(r['bar_lo'] if r['wider']=='whole-barrel' else r['lig_lo']):+.4f}"
              f" to "
              f"{float(r['bar_hi'] if r['wider']=='whole-barrel' else r['lig_hi']):+.4f}")
            L(f"      label from the numbers alone: {r['label']}")
            rows.append(dict(set=name, statistic="P2_minus_P1", value=r["value"],
                             label_from_numbers=r["label"],
                             label_in_force=LABEL_IN_FORCE))
        L("")
        L("   THE OVERALL RESULT, for both sets and for every figure and sentence")
        L(f"   that reports them: {LABEL_IN_FORCE}")
        mod_comparison_controls.write_csv(OUT_VERD, ["set", "statistic", "value",
                                 "label_from_numbers", "label_in_force"], rows, L)
    except Exception as e:
        L("ERROR: " + str(e)); L(traceback.format_exc())
    L(f"full log: {os.path.relpath(L.path, ROOT)}")
    L("# ---- END OF SECTION 6 ----")
    L.close()
    return rows


# --------------------------------------------------------------------------
if __name__ == "__main__":
    t0 = time.time()
    _spec = importlib.util.spec_from_file_location(
        "mod_comparison_controls", os.path.join(ROOT, "scripts", "comparison_controls.py"))
    mod_comparison_controls = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(mod_comparison_controls)
    if not section1():
        print("\nSection 1 failed, so nothing of the comparison was computed.")
        sys.exit(1)
    print()
    prim = section2()
    print()
    sec, sec_rows = section3()
    print()
    checks = section4(sec_rows)
    print()
    section5_named()
    print()
    section6(prim, sec, checks)
    print()
    print("SCRIPT 20 FINISHED in %.1f s" % (time.time() - t0))
