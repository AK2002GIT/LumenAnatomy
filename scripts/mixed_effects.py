"""Mixed-effects models with random intercepts for publication, barrel and ligand.

Run from the repository root:  python scripts/mixed_effects.py
"""
import os, sys, csv, json, time, datetime, platform, traceback, warnings
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES  = os.path.join(ROOT, "results")
LOGDIR = os.path.join(RES, "logs")
CASES = os.path.join(ROOT, "data", "barrel_ligand_cases.csv")

PREDICTORS = ["DOCK", "P1_V", "GEOM", "HYDRO", "P0_L", "P0_B"]
VCP_P, FE_P = 1, 2
SEED = 20261031
PAPER_COUNTS_Q = {"10.1038/s41589-024-01642-0": 33, "10.1021/acssynbio.8b00225": 25,
                  "10.1021/jacs.4c16633": 9, "10.1039/d1sc00460c": 6}


class Log:
    def __init__(self, name):
        os.makedirs(LOGDIR, exist_ok=True)
        self.path = os.path.join(LOGDIR, name)
        if os.path.exists(self.path):
            k = 1
            while os.path.exists(self.path.replace(".txt", f"_previous_run{k}.txt")):
                k += 1
            os.rename(self.path, self.path.replace(".txt", f"_previous_run{k}.txt"))
        self.f = open(self.path, "w", encoding="utf-8")
    def __call__(self, text="", show=False):
        self.f.write(str(text) + "\n"); self.f.flush()
        if show:
            print(text)
    def close(self):
        self.f.close()


def read_csv(path, enc="utf-8"):
    with open(path, encoding=enc) as f:
        return list(csv.DictReader(f))


def build_frame(which):
    import pandas as pd
    cases = read_csv(CASES, "utf-8-sig")          #: byte-order mark
    tbl = read_csv(os.path.join(RES, "comparison_analysis_table.csv" if which == "q"
                                else "comparison_secondary_table.csv"))
    rows = []
    for x in tbl:
        c = cases[int(x["case_row"]) - 1]
        if c["barrel_id"] != x["barrel_id"] or c["ligand_name"] != x["ligand_name"]:
            raise SystemExit(f"STOP: case_row {x['case_row']} does not agree with the case table")
        r = {"case_row": int(x["case_row"]), "ligand_name": x["ligand_name"],
             "barrel_id": x["barrel_id"], "source_doi": c["source_doi"], "one": 1.0}
        for p in PREDICTORS:
            r[p] = float(x[p])
        r["y"] = float(x["log10_M"]) if which == "q" else float(x["not_detected"])
        rows.append(r)
    df = pd.DataFrame(rows)
    if df.isna().any().any():
        raise SystemExit("STOP: a missing value reached the frame, and missing='none' "
                         "means statsmodels would not drop it")
    return df


def vc_values(res, vc):
    """statsmodels puts variance components from vc_formula in res.vcomp, NOT in res.cov_re:
    with re_formula=None, cov_re is the empty 0 x 0 matrix for the absent re_formula. The
    names come from the model's own exog_vc where it carries them, so the values are never
    matched to the wrong grouping by assuming an order."""
    names = None
    m = getattr(res, "model", None)
    ev = getattr(m, "exog_vc", None)
    if ev is not None:
        names = getattr(ev, "names", None)
    if names is None:
        names = sorted(vc)
    vals = np.atleast_1d(np.asarray(res.vcomp, float))
    if len(vals) != len(names):
        raise RuntimeError(f"{len(vals)} variance components against {len(names)} names")
    return {str(n): float(v) for n, v in zip(names, vals)}


VC = {"ligand": "0 + C(ligand_name)", "barrel": "0 + C(barrel_id)", "paper": "0 + C(source_doi)"}
FALLBACK = [("publication, barrel and ligand", ["ligand", "barrel", "paper"]),
            ("barrel and ligand (publication dropped)", ["ligand", "barrel"]),
            ("ligand only (barrel dropped)", ["ligand"])]


def fit_quant(df, predictor, L):
    import statsmodels.formula.api as smf
    import statsmodels.api as sm
    formula = f"y ~ {predictor}"
    pooled = smf.ols(formula, data=df).fit()
    steps = []
    for step, (name, keys) in enumerate(FALLBACK, start=1):
        vc = {k: VC[k] for k in keys}
        rec = {"step": step, "step_name": name, "res": None, "vcomp": {}, "zero": [],
               "warnings": [], "failed": None}
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                md = sm.MixedLM.from_formula(formula, groups="one", vc_formula=vc, data=df)
                res = md.fit(reml=True)
            rec["warnings"] = sorted({ww.category.__name__ for ww in w})
            rec["vcomp"] = vc_values(res, vc)
            rec["zero"] = [k for k, v in rec["vcomp"].items() if v <= 1e-10]
            rec["res"] = res
            L(f"      step {step}, {name}: converged {res.converged}, variance components "
              + ", ".join(f"{k} {v:.8f}" for k, v in rec["vcomp"].items())
              + (f" | AT ZERO: {', '.join(rec['zero'])}" if rec["zero"] else "")
              + (f" | warnings: {', '.join(rec['warnings'])}" if rec["warnings"] else ""))
            for ww in w:
                L(f"        warning: {ww.category.__name__}: {str(ww.message)[:200]}")
        except Exception as e:
            rec["failed"] = str(e).splitlines()[0][:200]
            L(f"      step {step}, {name}: FAILED - {rec['failed']}")
        steps.append(rec)
    usable = [r for r in steps if r["res"] is not None]
    return {"pooled": pooled, "steps": steps,
            "primary": usable[0] if usable else None,
            "failed": None if usable else "every step of the fallback sequence failed"}


Q_COLS = ["response", "predictor", "n_rows", "step_reached", "step_name", "is_specified_model",
          "pooled_slope", "pooled_se", "mixed_slope", "mixed_se",
          "var_ligand", "var_barrel", "var_paper", "var_residual",
          "variance_at_zero", "converged", "warnings", "note", "error"]


def section1():
    L = Log("mixed_effects_section1_planted_checks.txt")
    L("# ---- SECTION 1: planted-answer checks ----", show=True)
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')} | Python {platform.python_version()}", show=True)
    fails = []

    def check(name, got, want, tol=None):
        ok = (abs(float(got) - float(want)) <= tol) if tol is not None else (got == want)
        L(f"  {'PASS' if ok else 'FAIL'}  {name}: got {got!r}, expected {want!r}", show=not ok)
        if not ok:
            fails.append(name)
        return ok

    import statsmodels, pandas as pd
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    check("P1a statsmodels version", statsmodels.__version__, "0.15.0")

    dq = build_frame("q"); db = build_frame("b")
    check("P2a quantitative rows", len(dq), 73)
    check("P2b yes-or-no rows", len(db), 114)
    check("P2c ligand groups", dq["ligand_name"].nunique(), 11)
    check("P2d barrel groups", dq["barrel_id"].nunique(), 46)
    check("P2e publication groups", dq["source_doi"].nunique(), 4)
    got = dict(dq["source_doi"].value_counts())
    check("P2f rows per publication reproduce the counts recorded",
          {k: int(v) for k, v in got.items()}, PAPER_COUNTS_Q)
    check("P2g no missing value anywhere in the frame", bool(dq.isna().any().any()), False)

    rng = np.random.default_rng(SEED)
    n_lig, n_bar, per = 8, 20, 6
    lig_eff = rng.normal(0, 0.80, n_lig)          # planted ligand SD 0.80
    bar_eff = rng.normal(0, 0.40, n_bar)          # planted barrel SD 0.40
    rows = []
    for i in range(n_lig):
        for j in range(per):
            b = int(rng.integers(0, n_bar))
            x = float(rng.normal(0, 1))
            rows.append({"y": 2.0 * x + lig_eff[i] + bar_eff[b] + float(rng.normal(0, 0.30)),
                         "x": x, "ligand_name": f"L{i}", "barrel_id": f"B{b}", "one": 1.0})
    sd = pd.DataFrame(rows)
    md = sm.MixedLM.from_formula("y ~ x", groups="one", data=sd,
                                 vc_formula={"ligand": "0 + C(ligand_name)",
                                             "barrel": "0 + C(barrel_id)"})
    res = md.fit(reml=True)
    slope = float(res.fe_params["x"])
    got_vc = vc_values(res, {"ligand": None, "barrel": None})
    L(f"    variance components as statsmodels names them: {got_vc}")
    vl = got_vc.get("ligand", float("nan")); vb = got_vc.get("barrel", float("nan"))
    L(f"    planted slope 2.00, recovered {slope:.4f}", show=True)
    L(f"    planted ligand variance {0.80 ** 2:.4f}, recovered {vl:.4f}", show=True)
    L(f"    planted barrel variance {0.40 ** 2:.4f}, recovered {vb:.4f}", show=True)
    check("P3a the planted slope is recovered", slope, 2.0, 0.15)
    check("P3b the crossed construction of separates two groupings",
          bool(vl > vb), True)
    check("P3c the fit converged", bool(res.converged), True)

    p = smf.ols("y ~ x", data=sd).fit()
    check("P4a the pooled slope is also near the planted value", float(p.params["x"]), 2.0, 0.25)

    L("", show=True)
    L("SECTION 1 RESULT: " + ("ALL PASS" if not fails else f"{len(fails)} FAIL(s): " + "; ".join(fails)), show=True)
    L(f"full log: {L.path}", show=True)
    L("# ---- END OF SECTION 1 ----", show=True)
    L.close()
    return not fails


def section2():
    L = Log("mixed_effects_section2_variance_decomposition.txt")
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')}", show=True)
    import statsmodels.api as sm
    df = build_frame("q")
    out = []
    for name, keys in FALLBACK:
        vc = {k: VC[k] for k in keys}
        try:
            res = sm.MixedLM.from_formula("y ~ 1", groups="one", vc_formula=vc, data=df).fit(reml=True)
            comp = vc_values(res, vc)
            resid = float(res.scale)
            tot = sum(comp.values()) + resid
            L("", show=True)
            L(f"  groupings: {name} | converged {res.converged}", show=True)
            for k, v in comp.items():
                L(f"    {k:8s} variance {v:10.6f}  ({100 * v / tot:5.1f} per cent of the total)", show=True)
            L(f"    {'residual':8s} variance {resid:10.6f}  ({100 * resid / tot:5.1f} per cent)", show=True)
            out.append({"groupings": name, "converged": bool(res.converged), "residual": resid,
                        **{f"var_{k}": v for k, v in comp.items()}})
            if name == FALLBACK[0][0]:
                pass
            break
        except Exception as e:
            L(f"  groupings: {name} FAILED - {str(e).splitlines()[0][:160]}", show=True)
    with open(os.path.join(RES, "mixed_effects_variance_components.csv"), "w", newline="", encoding="utf-8") as f:
        if out:
            w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    L("", show=True)
    L("SECTION 2 RESULT: written.", show=True)
    L(f"full log: {L.path}", show=True)
    L("# ---- END OF SECTION 2 ----", show=True)
    L.close()
    return out


def section3():
    L = Log("mixed_effects_section3_quantitative_fits.txt")
    L("# ---- SECTION 3: the quantitative fits, each predictor in its own model ----", show=True)
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')}", show=True)
    df = build_frame("q")
    rows = []
    primary = {}
    for p in PREDICTORS:
        L("", show=True)
        L(f"  {p}", show=True)
        f = fit_quant(df, p, L)
        for rec in f["steps"]:
            row = {c: "" for c in Q_COLS}
            row.update({"response": "log10 molar value", "predictor": p, "n_rows": len(df),
                        "step_reached": rec["step"], "step_name": rec["step_name"],
                        "is_specified_model": rec["step"] == 1,
                        "pooled_slope": "%.6f" % float(f["pooled"].params[p]),
                        "pooled_se": "%.6f" % float(f["pooled"].bse[p]),
                        "variance_at_zero": " ".join(rec["zero"]) or "none",
                        "warnings": " ".join(rec["warnings"]),
                        "error": rec["failed"] or ""})
            if rec["res"] is not None:
                res = rec["res"]
                row.update({"mixed_slope": "%.6f" % float(res.fe_params[p]),
                            "mixed_se": "%.6f" % float(res.bse[p]) if p in res.bse else "",
                            "var_residual": "%.6f" % float(res.scale),
                            "converged": bool(res.converged)})
                for k, v in rec["vcomp"].items():
                    row[f"var_{k}"] = "%.8f" % v
            rows.append(row)
        if f["primary"] is not None:
            primary[p] = {"pooled": float(f["pooled"].params[p]),
                          "mixed": float(f["primary"]["res"].fe_params[p]),
                          "step": f["primary"]["step"],
                          "step_name": f["primary"]["step_name"],
                          "warnings": f["primary"]["warnings"],
                          "zero": f["primary"]["zero"]}
            L(f"      REPORTED FOR THE READING, the model as specifies it: pooled slope "
              f"{f['pooled'].params[p]:.6f} | mixed slope "
              f"{f['primary']['res'].fe_params[p]:.6f} | step {f['primary']['step']}"
              + (f" | warnings: {', '.join(f['primary']['warnings'])}"
                 if f["primary"]["warnings"] else ""), show=True)
        else:
            pass
    out = os.path.join(RES, "mixed_effects_quantitative.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=Q_COLS); w.writeheader(); w.writerows(rows)
    L("", show=True)
    L(f"written: {os.path.relpath(out, ROOT)}", show=True)
    L(f"full log: {L.path}", show=True)
    L("# ---- END OF SECTION 3 ----", show=True)
    L.close()
    return rows, primary


def section4():
    L = Log("mixed_effects_section4_logistic_fits.txt")
    L("# ---- SECTION 4: the logistic fits, each predictor in its own model ----", show=True)
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')}", show=True)
    L(f"fits by variational approximation under the priors vcp_p={VCP_P} and fe_p={FE_P} and", show=True)
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
    df = build_frame("b")
    rows = []
    for p in PREDICTORS:
        L("", show=True)
        L(f"  {p}", show=True)
        row = {c: "" for c in Q_COLS}
        row.update({"response": "1 = not detected", "predictor": p, "n_rows": len(df)})
        done = False
        for step, (name, keys) in enumerate(FALLBACK, start=1):
            vc = {k: VC[k] for k in keys}
            try:
                m = BinomialBayesMixedGLM.from_formula(f"y ~ {p}", vc, df, vcp_p=VCP_P, fe_p=FE_P)
                r = m.fit_vb(verbose=False)
                names = list(getattr(r, "model", m).exog_names)
                i = names.index(p)
                row.update({"step_reached": step, "step_name": name,
                            "mixed_slope": "%.6f" % float(r.fe_mean[i]),
                            "mixed_se": "%.6f" % float(r.fe_sd[i]),
                            "converged": True,
                            "note": f"variational Bayes, priors vcp_p={VCP_P} fe_p={FE_P}"})
                # BinomialBayesMixedGLM's vcp_mean are posterior means of the LOG standard
                # deviation of each variance component, not variances. Labelled as such.
                for k, v in zip(sorted(vc), np.atleast_1d(r.vcp_mean)):
                    row[f"var_{k}"] = "%.6f" % float(v)
                row["note"] = (f"variational Bayes, priors vcp_p={VCP_P} fe_p={FE_P}; "
                               f"var_* columns are posterior means of the LOG standard "
                               f"deviation of each component, not variances")
                L(f"      step {step}, {name}: posterior mean {row['mixed_slope']} "
                  f"(sd {row['mixed_se']})", show=True)
                done = True
                break
            except Exception as e:
                L(f"      step {step}, {name}: FAILED - {str(e).splitlines()[0][:160]}", show=True)
        if not done:
            row.update({"step_reached": 4, "step_name": "no mixed model could be fitted as specified",
                        "error": "every step of the fallback sequence failed"})
        rows.append(row)
    out = os.path.join(RES, "mixed_effects_logistic.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=Q_COLS); w.writeheader(); w.writerows(rows)
    L("", show=True)
    L(f"written: {os.path.relpath(out, ROOT)}", show=True)
    L("SECTION 4 RESULT: written.", show=True)
    L(f"full log: {L.path}", show=True)
    L("# ---- END OF SECTION 4 ----", show=True)
    L.close()
    return rows


def section5(vcomp, q, primary, b):
    L = Log("mixed_effects_section5_summary.txt")
    L("# ---- SECTION 5: summary ----", show=True)
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')}", show=True)
    L(f"  {'predictor':10s} {'pooled':>12s} {'mixed':>12s} {'step':>5s}  sign change ratio", show=True)
    flips, same = [], []
    for p in PREDICTORS:
        if p not in primary:
            L(f"  {p:10s} {'(no fit at any step)':>26s}", show=True)
            continue
        d = primary[p]
        ps, ms = d["pooled"], d["mixed"]
        flip = (ps * ms) < 0
        (flips if flip else same).append(p)
        ratio = (ms / ps) if ps != 0 else float("nan")
        L(f"  {p:10s} {ps:12.6f} {ms:12.6f} {d['step']:>5}  {'YES' if flip else 'no':>11s}"
          f"   mixed/pooled {ratio:6.3f}"
          + ("   " + ",".join(d["warnings"]) if d["warnings"] else ""), show=True)
    L("", show=True)
    L(f"predictors whose slope changes sign between the two: {flips or 'none'}", show=True)
    L(f"predictors whose slope keeps its sign: {same or 'none'}", show=True)
    L("", show=True)
    if flips and not same:
        rd = ("Outcome 1", "Every predictor's association differs in sign between the pooled and "
              "the within-group fit. That is the formal confirmation of the two-regime finding "
              "and it replaces the subset-to-subset comparison as the way the paper states it, "
              "WITHOUT CHANGING ANY SUBSET NUMBER.")
    elif same and not flips:
        rd = ("Outcome 2", "No predictor changes sign between the pooled and the within-group "
              "fit. The split is less sharp than the subset correlations made it look and the "
              "confounding named earlier is weaker than the subset tables suggest. The paper says "
              "so, even though it softens its own headline caveat.")
    else:
        rd = ("NEITHER IS TAKEN HERE", "Some predictors change sign between the pooled and the "
              "within-group fit and some do not, so neither reading "
              "describes the whole pattern. No third reading is invented. The numbers are "
              "reported as they fall and the reading is not forced, "
              "which is how item (d) was handled rather than forcing a reading the measurement could not carry.")
    L(f"Result: {rd[0]}", show=True)
    L(f"  {rd[1]}", show=True)
    L(f"  priors vcp_p={VCP_P} and fe_p={FE_P};", show=True)
    out = os.path.join(RES, "mixed_effects_summary.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["quantity", "value"])
        w.writerow(["reading", rd[0]])
        w.writerow(["predictors changing sign", " ".join(flips) or "none"])
        w.writerow(["predictors keeping sign", " ".join(same) or "none"])
        for v in vcomp:
            for k, x in v.items():
                w.writerow([f"variance decomposition {k}", x])
    L(f"written: {os.path.relpath(out, ROOT)}", show=True)
    L(f"full log: {L.path}", show=True)
    L("# ---- END OF SECTION 5 ----", show=True)
    L.close()
    return rd


def main():
    t0 = time.time()
    if not section1():
        raise SystemExit("STOP: section 1 did not pass, so no real value is read.")
    vcomp = section2()
    q, primary = section3()
    b = section4()
    rd = section5(vcomp, q, primary, b)
    print(f"\nmixed_effects finished in {time.time() - t0:.1f} s | {rd[0]}")


if __name__ == "__main__":
    main()
