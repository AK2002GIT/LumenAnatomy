"""Sensitivity checks: repeat the comparison over row subsets and predictor substitutions.

Run from the repository root:  python scripts/sensitivity_checks.py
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
LUMSUM  = os.path.join(RESULTS, "lumen_summary.csv")
TRIMMED = os.path.join(RESULTS, "lumen_trimmed.csv")
POOLED  = os.path.join(RESULTS, "geometry_predictors_pooled.csv")
P3COMP  = os.path.join(RESULTS, "hydrophobic_components.csv")
P3SIDE  = os.path.join(RESULTS, "hydrophobic_components_sidechecks.csv")
K2READ  = os.path.join(RESULTS, "docking_reading.csv")
LINSIDE = os.path.join(RESULTS, "lining_sidechecks.csv")
LINSUM  = os.path.join(RESULTS, "lining_summary.csv")

OUT_CHECKS = os.path.join(RESULTS, "sensitivity_checks.csv")
OUT_MODELS = os.path.join(RESULTS, "sensitivity_model_lumens.csv")
OUT_WANDER = os.path.join(RESULTS, "sensitivity_wandering.csv")
OUT_VERD   = os.path.join(RESULTS, "sensitivity_verdict.csv")

mod_comparison_controls = None
mod_primary_comparison = None
SEED  = 20261031
NBOOT = 10000
PREDICTORS = ["DOCK", "P1_V", "GEOM", "HYDRO", "P0_L", "P0_B"]
DIFF_PAIRS = [("GEOM", "DOCK", True), ("GEOM", "P0_L", False), ("GEOM", "P0_B", False),
              ("GEOM", "P1_V", False), ("GEOM", "HYDRO", False), ("HYDRO", "DOCK", False)]
LABEL_IN_FORCE = "Inconclusive, test not sensitive"
ZERO_W = 1e-12
HYDRO_TOL = 0.01

NOT_BLIND = ("DPH", "Nile red", "Coumarin-7", "Methyl orange", "Prodan",
             "Anthracene", "Farnesyl diphosphate (FPP)")
BLIND = ("TMA-DPH", "Farnesol", "Palmitic acid", "Retinol", "beta-Carotene")

EXPECT = {"blind": (18, 5, 5),
          "not blind": (55, 6, 45),
          "DPH only": (45, 1, 44),
          "non-DPH": (28, 10, 7),
          "Kd only": (59, 6, 46),
          "blind and Kd": (5, 1, 5),
          "crystal barrels": (46, 10, 21),
          "model barrels": (27, 4, 25)}
EXPECT_FULL = (73, 11, 46)

SIDE = (("4PN9", "6EIZ"), ("7A1T", "7BIM"), ("7BAT", "7BAW"))
SEC_NAMES = {1: "planted_checks", 2: "subsets", 3: "swaps", 4: "sidechecks",
             5: "crystal_vs_model", 6: "wandering", 7: "summary"}


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def openlog(k):
    L = mod_comparison_controls.Log(f"sensitivity_checks_section{k}_{SEC_NAMES[k]}.txt")
    if L.moved:
        L(f"earlier log kept as {os.path.basename(L.moved)}")
    return L


def width(t):
    """t is (value, lo, hi, ndrop) from primary_comparison."""
    return t[2] - t[1]


def degenerate(t, one_cluster):
    return bool(one_cluster) or width(t) <= ZERO_W


def choose(tl, tb, one_l, one_b):
    gl = not degenerate(tl, one_l)
    gb = not degenerate(tb, one_b)
    if gl and gb:
        use = mod_primary_comparison.wider_pair(tl, tb)
        return use, ("whole-ligand" if use is tl else "whole-barrel"), ""
    if gl:
        return tl, "whole-ligand", "whole-barrel interval degenerate, left out"
    if gb:
        return tb, "whole-barrel", "whole-ligand interval degenerate, left out"
    return None, "none", "both bootstraps degenerate, no label"


def constant(col):
    return float(col.max() - col.min()) == 0.0


def compare_sensitivity(X, y, ligs, bars, L, title, label_it=True, indent="   "):
    nl, nb = len(set(ligs)), len(set(bars))
    one_l, one_b = nl < 2, nb < 2
    il = mod_primary_comparison.boot_indices(ligs, NBOOT, SEED)
    ib = mod_primary_comparison.boot_indices(bars, NBOOT, SEED)
    L(f"{indent}{title}")
    L(f"{indent}  rows {len(y)} | ligands {nl} | barrels {nb} | {NBOOT} draws"
      f" | seed {SEED}")
    if one_l:
        L(f"{indent}  whole-ligand bootstrap DEGENERATE: 1 cluster, every draw is"
          f" the same rows. Never read as excluding zero.")
    if one_b:
        L(f"{indent}  whole-barrel bootstrap DEGENERATE: 1 cluster, every draw is"
          f" the same rows. Never read as excluding zero.")
    out, have = [], {}
    for p in PREDICTORS:
        if p not in X:
            continue
        if constant(X[p]):
            L(f"{indent}  {p:<5} DROPPED: one value in this subset, so it has no"
              f" rank order and no correlation")
            out.append(dict(set=title, quantity=p, value="", lig_lo="", lig_hi="",
                            bar_lo="", bar_hi="", wider="", label="",
                            note="dropped: constant inside this subset"))
            continue
        have[p] = X[p]
        rl = mod_primary_comparison.rho_and_interval(X[p], y, il)
        rb = mod_primary_comparison.rho_and_interval(X[p], y, ib)
        use, which, note = choose(rl, rb, one_l, one_b)
        tag = ""
        if degenerate(rl, one_l):
            tag += " | ligand interval degenerate"
        if degenerate(rb, one_b):
            tag += " | barrel interval degenerate"
        L(f"{indent}  {p:<5} Spearman {rl[0]:+.4f} | ligand 95% {rl[1]:+.4f} to"
          f" {rl[2]:+.4f} | barrel 95% {rb[1]:+.4f} to {rb[2]:+.4f}"
          f" | wider {which}{tag}")
        out.append(dict(set=title, quantity=p, value=f"{rl[0]:.6f}",
                        lig_lo=f"{rl[1]:.6f}", lig_hi=f"{rl[2]:.6f}",
                        bar_lo=f"{rb[1]:.6f}", bar_hi=f"{rb[2]:.6f}",
                        wider=which, label="", note=(note + tag).strip(" |")))
    L("")
    for a, b, is_primary in DIFF_PAIRS:
        if a not in have or b not in have:
            continue
        dl = mod_primary_comparison.diff_and_interval(have[a], have[b], y, il)
        db = mod_primary_comparison.diff_and_interval(have[a], have[b], y, ib)
        use, which, note = choose(dl, db, one_l, one_b)
        lab = ""
        if is_primary and label_it and use is not None:
            lab = mod_primary_comparison.section5_label(use[0], use[1], use[2])
        tag = "  <- PRIMARY STATISTIC of section 4" if is_primary else ""
        L(f"{indent}  {a} minus {b}: {dl[0]:+.4f} | ligand 95% {dl[1]:+.4f} to"
          f" {dl[2]:+.4f} | barrel 95% {db[1]:+.4f} to {db[2]:+.4f}"
          f" | wider {which}"
          + (f" | section 5 label: {lab}" if lab else " | no label") + tag)
        if note:
            L(f"{indent}     {note}")
        out.append(dict(set=title, quantity=f"{a}_minus_{b}", value=f"{dl[0]:.6f}",
                        lig_lo=f"{dl[1]:.6f}", lig_hi=f"{dl[2]:.6f}",
                        bar_lo=f"{db[1]:.6f}", bar_hi=f"{db[2]:.6f}",
                        wider=which, label=lab, note=note))
    return out


# ------------------------------------------------------------- loaders and swaps
def kinds():
    """barrel_id -> crystal or model, from the primary rows of the lumen summary."""
    return {r["barrel_id"]: r["kind"] for r in read_csv(LUMSUM)
            if r["role"] == "primary"}


def radii():
    return {r["structure_id"]: float(r["lumen_radius_A"]) for r in read_csv(LUMSUM)}


def trimmed_radii():
    return {r["barrel_id"]: float(r["posthoc_lumen_radius_trimmed_A"])
            for r in read_csv(TRIMMED) if r["role"] == "primary"}


def p3_parts(path, key):
    """(key, ligand_name) -> the A_np, L_lig, L_pass and L_pass_total."""
    out = {}
    for r in read_csv(path):
        out[(r[key], r["ligand_name"])] = (
            float(r["A_np_A2"]), float(r["L_lig_A"]),
            float(r["L_pass_A"]), float(r["L_pass_total_A"]))
    return out


def p3_from(parts, k, use_total=False):
    a_np, l_lig, l_pass, l_tot = parts[k]
    f = min(1.0, (l_tot if use_total else l_pass) / l_lig)
    return -a_np * f


def subsets(tbl):
    lig = [r["ligand_name"] for r in tbl]
    asy = [r["assay"] for r in tbl]
    kd = kinds()
    idx = lambda f: np.array([i for i in range(len(tbl)) if f(i)], dtype=int)
    return {
        "blind":           idx(lambda i: lig[i] in BLIND),
        "not blind":       idx(lambda i: lig[i] in NOT_BLIND),
        "DPH only":        idx(lambda i: lig[i] == "DPH"),
        "non-DPH":         idx(lambda i: lig[i] != "DPH"),
        "Kd only":         idx(lambda i: asy[i] == "Kd"),
        "blind and Kd":    idx(lambda i: lig[i] in BLIND and asy[i] == "Kd"),
        "crystal barrels": idx(lambda i: kd[tbl[i]["barrel_id"]] == "crystal"),
        "model barrels":   idx(lambda i: kd[tbl[i]["barrel_id"]] == "model"),
    }


def take(X, y, ligs, bars, keep):
    return ({p: X[p][keep] for p in X}, y[keep],
            [ligs[i] for i in keep], [bars[i] for i in keep])


# ================================================================== SECTION 1
def section1():
    L = openlog(1)
    L("# ---- SECTION 1: planted-answer checks of the new code ----")
    ok = []

    def check(name, got, want, tol=0.0):
        good = (abs(got - want) <= tol) if isinstance(want, float) \
            else (got == want)
        ok.append(good)
        L(f"   {'PASS' if good else 'FAIL'}  {name}: got {got}, expected {want}")

    try:
        L("run at", datetime.datetime.now().isoformat(timespec="seconds"))
        L(f"python {platform.python_version()} | numpy {np.__version__}")
        L("")
        L("T1 a bootstrap over one cluster returns a zero-width interval")
        rng = np.random.default_rng(7)
        x = rng.normal(size=20); yy = rng.normal(size=20)
        one = ["only"] * 20
        i1 = mod_primary_comparison.boot_indices(one, 200, SEED)
        t1 = mod_primary_comparison.rho_and_interval(x, yy, i1)
        check("T1.1 zero width", round(width(t1), 12), 0.0, 1e-12)
        check("T1.2 flagged degenerate", degenerate(t1, True), True)
        L("")
        L("T2 a degenerate interval is left out of the wider-interval choice")
        many = [f"c{i//2}" for i in range(20)]
        i2 = mod_primary_comparison.boot_indices(many, 200, SEED)
        t2 = mod_primary_comparison.rho_and_interval(x, yy, i2)
        use, which, note = choose(t1, t2, True, False)
        check("T2.1 the valid interval is used", which, "whole-barrel")
        check("T2.2 the reason is recorded", note.startswith("whole-ligand"), True)
        use, which, note = choose(t1, t1, True, True)
        check("T2.3 both degenerate gives no interval", use, None)
        check("T2.4 and says so", note, "both bootstraps degenerate, no label")
        L("")
        L("T3 a constant predictor column has no rank order")
        check("T3.1 constant detected", constant(np.ones(10)), True)
        check("T3.2 varying not detected", constant(np.arange(10.0)), False)
        check("T3.3 Spearman of a constant is not a number",
              math.isnan(mod_comparison_controls.spearman(np.ones(10), np.arange(10.0))), True)
        r_lum = rng.uniform(1.0, 5.0, size=30)
        p2 = 3.5 - r_lum; p0b = -r_lum
        yv = rng.normal(size=30)
        check("T4.1 the two correlations are equal",
              abs(mod_comparison_controls.spearman(p2, yv) - mod_comparison_controls.spearman(p0b, yv)), 0.0, 1e-12)
        check("T5.1 f below 1", p3_from({("k", "l"): (100.0, 10.0, 2.0, 4.0)},
                                        ("k", "l")), -20.0, 1e-9)
        check("T5.2 f capped at 1", p3_from({("k", "l"): (100.0, 10.0, 25.0, 30.0)},
                                            ("k", "l")), -100.0, 1e-9)
        check("T5.3 L_pass_total used", p3_from({("k", "l"): (100.0, 10.0, 2.0, 4.0)},
                                                ("k", "l"), True), -40.0, 1e-9)
        names = sorted(set(r["ligand_name"] for r in read_csv(CASES)))
        check("T6.1 blind and not-blind cover every name",
              sorted(set(BLIND) | set(NOT_BLIND)), names)
        check("T6.2 no name is in both lists", len(set(BLIND) & set(NOT_BLIND)), 0)
        tbl, y, X, ligs, bars = mod_primary_comparison.load_primary()
        got = (len(tbl), len(set(ligs)), len(set(bars)))
        check("T7.0 full primary", got, EXPECT_FULL)
        subs = subsets(tbl)
        for name, keep in subs.items():
            g = (len(keep), len(set(ligs[i] for i in keep)),
                 len(set(bars[i] for i in keep)))
            check(f"T7 {name}", g, EXPECT[name])
        r_lig = np.array([float(r["r_lig_A"]) for r in tbl])
        r_lum = np.array([float(r["r_lum_A"]) for r in tbl])
        check("T8.1 GEOM = r_lig - r_lum",
              float(np.abs((r_lig - r_lum) - X["GEOM"]).max()), 0.0, 1e-3)
        check("T8.2 P0_B = -r_lum",
              float(np.abs(-r_lum - X["P0_B"]).max()), 0.0, 1e-6)
        parts = p3_parts(P3COMP, "barrel_id")
        rec = np.array([p3_from(parts, (r["barrel_id"], r["ligand_name"]))
                        for r in tbl])
        check("T8.3 HYDRO recomputed is within the CSV rounding tolerance",
              float(np.abs(rec - X["HYDRO"]).max()) <= HYDRO_TOL, True)
        L(f"        largest gap {float(np.abs(rec - X['HYDRO']).max()):.5f}"
          f" against tolerance {HYDRO_TOL}")
        check("T8.4 and carries the identical rank order",
              bool((mod_comparison_controls.ranks(rec) == mod_comparison_controls.ranks(X["HYDRO"])).all()), True)
        L("")
        L("T9 every file the swaps and the side checks need covers every row")
        pool = {int(r["case_row"]): r for r in read_csv(POOLED)}
        check("T9.1 pooled r_lig covers the 73 rows",
              all(int(r["case_row"]) in pool for r in tbl), True)
        trim = trimmed_radii()
        check("T9.2 trimmed radii cover every primary barrel",
              all(r["barrel_id"] in trim for r in tbl), True)
        rad = radii()
        side_parts = p3_parts(P3SIDE, "structure_id")
        for prim, sid in SIDE:
            check(f"T9.3 {sid} has a measured radius", sid in rad, True)
            need = set(r["ligand_name"] for r in tbl if r["barrel_id"] == prim)
            check(f"T9.4 {sid} has HYDRO parts for its {len(need)} ligand(s)",
                  all((sid, lg) in side_parts for lg in need), True)
        L("")
        L(f"{sum(ok)} of {len(ok)} checks passed")
    except Exception as e:
        L("ERROR: " + str(e)); L(traceback.format_exc())
        ok.append(False)
    good = all(ok) and len(ok) > 0
    L("")
    L("SECTION 1 " + ("PASS" if good else "FAIL"))
    if not good:
        pass
    L(f"full log: {os.path.relpath(L.path, ROOT)}")
    L("# ---- END OF SECTION 1 ----")
    L.close()
    return good


# ================================================================== SECTION 2
def section2():
    L = openlog(2)
    L("# ---- SECTION 2: the pre-specified subsets ----")
    out = []
    try:
        L(f"stays \"{LABEL_IN_FORCE}\" in every one of them, because REDOCK failed three")
        L("times. About ten wide intervals are read here, so one or two reading")
        L("\"Geometry better\" or \"Docking better\" is what that many intervals")
        L("produce by chance and is not evidence on its own.")
        L("")
        tbl, y, X, ligs, bars = mod_primary_comparison.load_primary()
        subs = subsets(tbl)
        out += compare_sensitivity(X, y, ligs, bars, L, "full primary, 73 rows (repeated here for comparison)")
        L("")
        for name, note in (("blind", ": the 5 ligands with no published docking"),
                           ("not blind", ": the 7 ligands with published Vina docking"),
                           ("DPH only", ""),
                           ("non-DPH", ""),
                           ("Kd only", ": the Ki rows of Thomas 2018 left out")):
            keep = subs[name]
            Xk, yk, lk, bk = take(X, y, ligs, bars, keep)
            L(f"   {note}")
            out += compare_sensitivity(Xk, yk, lk, bk, L, f"primary, {name} ({len(keep)} rows)")
            if name == "DPH only":
                d = mod_comparison_controls.spearman(Xk["GEOM"], yk) - mod_comparison_controls.spearman(Xk["P0_B"], yk)
                L(f"   GEOM minus BARRAD here is {d:+.1e}: zero by construction, because")
                if abs(d) > 1e-9:
                    raise SystemExit("STOP: GEOM and BARRAD differ inside the DPH subset, "
                                     "which contradicts how they are built")
            L("")
        keep = subs["blind and Kd"]
        L(f"   {len(keep)} rows, all TMA-DPH, 5 barrels. It was fixed in")
        L("   advance that this count is reported and no label is given for it.")
        Xk, yk, lk, bk = take(X, y, ligs, bars, keep)
        out += compare_sensitivity(Xk, yk, lk, bk, L,
                          "primary, blind and Kd",
                          label_it=False)
    except SystemExit:
        raise
    except Exception as e:
        L("ERROR: " + str(e)); L(traceback.format_exc())
    L("")
    L(f"full log: {os.path.relpath(L.path, ROOT)}")
    L("# ---- END OF SECTION 2 ----")
    L.close()
    return out


# ================================================================== SECTION 3
def section3():
    L = openlog(3)
    L("# ---- SECTION 3: the three predictor swaps on the full primary set ----")
    out = []
    try:
        tbl, y, X, ligs, bars = mod_primary_comparison.load_primary()
        r_lig = np.array([float(r["r_lig_A"]) for r in tbl])
        prim_radius = {r["barrel_id"]: float(r["lumen_radius_A"])
                       for r in read_csv(LUMSUM) if r["role"] == "primary"}

        pool = {int(r["case_row"]): r for r in read_csv(POOLED)}
        p2p = np.array([float(pool[int(r["case_row"])]["P2_pooled_A"])
                        for r in tbl])
        moved = int((np.abs(p2p - X["GEOM"]) > 1e-9).sum())
        L(f"   GEOM moves on {moved} of 73 rows, by at most "
          f"{float(np.abs(p2p - X['GEOM']).max()):.3f} A")
        Xs = dict(X); Xs["GEOM"] = p2p
        out += compare_sensitivity(Xs, y, ligs, bars, L,
                          "primary, pooled r_lig post hoc (P2 only)")

        trim = trimmed_radii()
        rt = np.array([trim[r["barrel_id"]] for r in tbl])
        r_lum = np.array([float(r["r_lum_A"]) for r in tbl])
        moved_rows = int((np.abs(rt - r_lum) > 1e-9).sum())
        moved_bars = len(set(r["barrel_id"] for r, a, b in zip(tbl, rt, r_lum)
                             if abs(a - b) > 1e-9))
        all_bars = sum(1 for b, v in trim.items()
                       if abs(v - prim_radius[b]) > 1e-9)
        L(f"   GEOM and BARRAD rebuilt from it: {moved_rows} of 73 rows move, over"
          f" {moved_bars} of the 46 barrels in the primary set"
          f" ({all_bars} of the 61 barrels overall)")
        Xs = dict(X); Xs["GEOM"] = r_lig - rt; Xs["P0_B"] = -rt
        out += compare_sensitivity(Xs, y, ligs, bars, L,
                          "primary, trimmed window post hoc (P2 and BARRAD)")

        parts = p3_parts(P3COMP, "barrel_id")
        keys = [(r["barrel_id"], r["ligand_name"]) for r in tbl]
        p3rec = np.array([p3_from(parts, k) for k in keys])
        p3tot = np.array([p3_from(parts, k, True) for k in keys])
        L(f"   HYDRO recomputed from the CSV differs from the fixed column by at most"
          f" {float(np.abs(p3rec - X['HYDRO']).max()):.5f} and keeps its rank order,")
        L(f"   L_pass_total differs on {int((np.abs(p3tot - p3rec) > 1e-9).sum())} of"
          f" 73 rows. Distinct values: {len(set(np.round(p3rec, 6)))} for HYDRO as fixed,"
          f" {len(set(np.round(p3tot, 6)))} for the alternative.")
        ncap = sum(1 for k in keys if parts[k][2] / parts[k][1] > 1.0)
        ncapt = sum(1 for k in keys if parts[k][3] / parts[k][1] > 1.0)
        L(f"   f is capped at 1 in {ncap} rows for HYDRO and {ncapt} rows for the"
          f" alternative.")
        L(f"   Spearman of the two forms with each other:"
          f" {mod_comparison_controls.spearman(p3tot, p3rec):+.4f}")
        Xs = dict(X); Xs["HYDRO"] = p3tot
        out += compare_sensitivity(Xs, y, ligs, bars, L,
                          "primary, HYDRO from L_pass_total post hoc")
    except Exception as e:
        L("ERROR: " + str(e)); L(traceback.format_exc())
    L("")
    L(f"full log: {os.path.relpath(L.path, ROOT)}")
    L("# ---- END OF SECTION 3 ----")
    L.close()
    return out


# ================================================================== SECTION 4
def section4():
    L = openlog(4)
    out = []
    try:
        tbl, y, X, ligs, bars = mod_primary_comparison.load_primary()
        r_lig = np.array([float(r["r_lig_A"]) for r in tbl])
        r_lum = np.array([float(r["r_lum_A"]) for r in tbl])
        rad = radii()
        sparts = p3_parts(P3SIDE, "structure_id")

        def swap(pairs, title):
            rl = r_lum.copy(); p3 = X["HYDRO"].copy(); n = 0
            for prim, sid in pairs:
                for i, r in enumerate(tbl):
                    if r["barrel_id"] == prim:
                        rl[i] = rad[sid]
                        p3[i] = p3_from(sparts, (sid, r["ligand_name"]))
                        n += 1
            Xs = dict(X); Xs["GEOM"] = r_lig - rl; Xs["P0_B"] = -rl; Xs["HYDRO"] = p3
            return Xs, n

        for prim, sid in SIDE:
            Xs, n = swap([(prim, sid)], sid)
            L(f"   {sid} for {prim}: lumen radius {rad[sid]:.3f} A against"
              f" {rad[prim]:.3f} A, {n} row(s) changed")
            out += compare_sensitivity(Xs, y, ligs, bars, L,
                              f"primary, {sid} for {prim} ({n} rows)")
            L("")
        Xs, n = swap(list(SIDE), "all three")
        L(f"   all three side-check crystals together: {n} of 73 rows changed")
        out += compare_sensitivity(Xs, y, ligs, bars, L,
                          "primary, all three side-check crystals (12 rows)")
    except Exception as e:
        L("ERROR: " + str(e)); L(traceback.format_exc())
    L("")
    L(f"full log: {os.path.relpath(L.path, ROOT)}")
    L("# ---- END OF SECTION 4 ----")
    L.close()
    return out


# ================================================================== SECTION 5
def section5():
    L = openlog(5)
    L("# ---- SECTION 5: crystal barrels against model barrels ----")
    out, mrows = [], []
    try:
        tbl, y, X, ligs, bars = mod_primary_comparison.load_primary()
        subs = subsets(tbl)
        for name in ("crystal barrels", "model barrels"):
            keep = subs[name]
            Xk, yk, lk, bk = take(X, y, ligs, bars, keep)
            out += compare_sensitivity(Xk, yk, lk, bk, L, f"primary, {name} ({len(keep)} rows)")
            L("")
        kd = kinds(); rad = radii()
        mod = sorted(b for b, k in kd.items() if k == "model")
        shared = 0
        for b in mod:
            near = [c for c in mod if c != b and abs(rad[c] - rad[b]) <= 0.01]
            if near:
                shared += 1
            mrows.append(dict(barrel_id=b, lumen_radius_A=f"{rad[b]:.3f}",
                              shares_within_0p01A=";".join(near)))
        L(f"   {shared} of {len(mod)} model barrels share their narrowest radius with")
        L(f"   another model barrel to within 0.01 A. Values in"
          f" {os.path.basename(OUT_MODELS)}.")
        lin = {r["structure_id"]: r for r in read_csv(LINSIDE)}
        k1 = "control_8QAE_from_8QAD"
        if k1 in lin:
            L(f"   the single-chain control {k1} gives"
              f" {lin[k1]['lining_residues']} lining residues against"
              f" {lin[k1]['partner_lining_residues']} in the"
              f" {lin[k1]['partner_structure']} crystal, both all leucine"
              f" ({lin[k1]['identities']} against {lin[k1]['partner_identities']}).")
        else:
            raise SystemExit(f"STOP: {k1} not found in {LINSIDE}")
    except Exception as e:
        L("ERROR: " + str(e)); L(traceback.format_exc())
    L("")
    L(f"full log: {os.path.relpath(L.path, ROOT)}")
    L("# ---- END OF SECTION 5 ----")
    L.close()
    return out, mrows


# ================================================================== SECTION 6
def section6():
    L = openlog(6)
    L("# ---- SECTION 6: does the pose wandering track lumen width ----")
    rows = []
    try:
        rd = read_csv(K2READ)
        rad = radii()
        z = np.array([float(r["top_pose_z_range_A"]) for r in rd])
        rl = np.array([rad[r["structure_id"]] for r in rd])
        wander = np.array([r["flat_and_wandering"].strip().lower() == "true"
                           for r in rd])
        L(f"   {len(rd)} pairs | flat-and-wandering {int(wander.sum())}"
          f" | the rest {int((~wander).sum())}")
        rho = mod_comparison_controls.spearman(z, rl)
        L(f"   (1) Spearman of the five-run top-pose z-range with the barrel's"
          f" lumen radius: {rho:+.4f}")
        a, b = rl[wander], rl[~wander]
        L(f"   (2) lumen radius of the wandering pairs: median {np.median(a):.3f} A"
          f" (range {a.min():.3f} to {a.max():.3f})")
        L(f"       the other pairs:                     median {np.median(b):.3f} A"
          f" (range {b.min():.3f} to {b.max():.3f})")
        for key in ("ligand_name", "barrel_id"):
            seen = {}
            for r, w in zip(rd, wander):
                if w:
                    seen[r[key]] = seen.get(r[key], 0) + 1
            L(f"      {key}: " + ", ".join(f"{k} {v}" for k, v in
                                           sorted(seen.items(), key=lambda t: -t[1])))
        rows = [dict(reading="spearman_zrange_vs_lumen_radius", n=len(rd),
                     value=f"{rho:.6f}", note="no pass rule"),
                dict(reading="median_lumen_radius_wandering", n=int(wander.sum()),
                     value=f"{np.median(a):.6f}",
                     note=f"range {a.min():.3f} to {a.max():.3f}"),
                dict(reading="median_lumen_radius_other", n=int((~wander).sum()),
                     value=f"{np.median(b):.6f}",
                     note=f"range {b.min():.3f} to {b.max():.3f}")]
    except Exception as e:
        L("ERROR: " + str(e)); L(traceback.format_exc())
    L("")
    L(f"full log: {os.path.relpath(L.path, ROOT)}")
    L("# ---- END OF SECTION 6 ----")
    L.close()
    return rows


# ================================================================== SECTION 7
def section7(checks, mrows, wrows):
    L = openlog(7)
    L("# ---- SECTION 7: the summary and the overall result ----")
    rows = []
    try:
        for r in checks:
            if r["quantity"] != "P2_minus_P1":
                continue
            lo = r["lig_lo"] if r["wider"] == "whole-ligand" else r["bar_lo"]
            hi = r["lig_hi"] if r["wider"] == "whole-ligand" else r["bar_hi"]
            span = f"{float(lo):+.4f} to {float(hi):+.4f}" if lo else "no interval"
            L(f"   {r['set']:<56} {float(r['value']):+.4f} | {span}"
              f" | {r['label'] or 'no label'}")
            rows.append(dict(set=r["set"], statistic="P2_minus_P1",
                             value=r["value"], wider=r["wider"],
                             label_from_numbers=r["label"],
                             label_in_force=LABEL_IN_FORCE))
        L("")
        L(f"   THE OVERALL RESULT for every line above: {LABEL_IN_FORCE}")
        cols = ["set", "quantity", "value", "lig_lo", "lig_hi", "bar_lo", "bar_hi",
                "wider", "label", "note"]
        mod_comparison_controls.write_csv(OUT_CHECKS, cols, checks, L)
        mod_comparison_controls.write_csv(OUT_MODELS, ["barrel_id", "lumen_radius_A",
                                   "shares_within_0p01A"], mrows, L)
        mod_comparison_controls.write_csv(OUT_WANDER, ["reading", "n", "value", "note"], wrows, L)
        mod_comparison_controls.write_csv(OUT_VERD, ["set", "statistic", "value", "wider",
                                 "label_from_numbers", "label_in_force"], rows, L)
    except Exception as e:
        L("ERROR: " + str(e)); L(traceback.format_exc())
    L("")
    L(f"full log: {os.path.relpath(L.path, ROOT)}")
    L("# ---- END OF SECTION 7 ----")
    L.close()
    return rows


# --------------------------------------------------------------------------
if __name__ == "__main__":
    t0 = time.time()
    _s19 = importlib.util.spec_from_file_location(
        "mod_comparison_controls", os.path.join(ROOT, "scripts", "comparison_controls.py"))
    mod_comparison_controls = importlib.util.module_from_spec(_s19)
    _s19.loader.exec_module(mod_comparison_controls)
    _s20 = importlib.util.spec_from_file_location(
        "mod_primary_comparison", os.path.join(ROOT, "scripts", "primary_comparison.py"))
    mod_primary_comparison = importlib.util.module_from_spec(_s20)
    _s20.loader.exec_module(mod_primary_comparison)
    mod_primary_comparison.mod_comparison_controls = mod_comparison_controls          # primary_comparison sets this in its own main; we set it here
    if not section1():
        sys.exit(1)
    print()
    checks = section2()
    print()
    checks += section3()
    print()
    checks += section4()
    print()
    c5, mrows = section5()
    checks += c5
    print()
    wrows = section6()
    print()
    section7(checks, mrows, wrows)
    print()
    print("SCRIPT 21 FINISHED in %.1f s" % (time.time() - t0))
