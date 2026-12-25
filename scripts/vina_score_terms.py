"""Split the Vina score into its terms by leave-one-out weighting.

Run from the repository root:  python scripts/vina_score_terms.py
"""
import os, sys, time, traceback
sys.dont_write_bytecode = True
import numpy as np

ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
SEC_NAMES = {1: "route_proved", 2: "score_terms"}
PROVE_AT  = ["+06.5", "+00.0"]
TOL       = 0.005          # kcal/mol, the same tolerance descriptive_measures used

mod_descriptive_measures = mod_hydrophobic_predictor = mod_docking_setup_redock = None


def runs_for(lig, cen, siz):
    """The six runs: all five weights at their published defaults, then the
    same five with one zeroed, one at a time."""
    base = ["--receptor", mod_descriptive_measures.RECEPT, "--ligand", lig, "--scoring", "vina",
            "--center_x", cen[0], "--center_y", cen[1], "--center_z", cen[2],
            "--size_x", siz[0], "--size_y", siz[1], "--size_z", siz[2],
            "--score_only", "--cpu", mod_docking_setup_redock.THREADS, "--verbosity", 1]
    out = [("full", base + _w(None))]
    for k in mod_descriptive_measures.VINA_TERMS:
        out.append((k, base + _w(k)))
    return out


def _w(zeroed):
    a = []
    for k in mod_descriptive_measures.VINA_TERMS:
        a += [f"--weight_{k}", 0.0 if k == zeroed else mod_descriptive_measures.VINA_W[k]]
    return a


def terms_at(lig, cen, siz):
    """Returns (inter_full, {term: weighted contribution}, {term: raw})."""
    vals = {}
    for label, args in runs_for(lig, cen, siz):
        rc, txt = mod_descriptive_measures.run_vina(args)
        v = mod_descriptive_measures.grab(txt, "Final Intermolecular Energy")
        if rc != 0 or v is None:
            raise SystemExit(f"STOPPED: Vina gave no intermolecular energy for "
                             f"run '{label}' (rc {rc})")
        vals[label] = v
    full = vals["full"]
    wtd = {k: full - vals[k] for k in mod_descriptive_measures.VINA_TERMS}
    raw = {k: wtd[k] / mod_descriptive_measures.VINA_W[k] for k in mod_descriptive_measures.VINA_TERMS}
    return full, wtd, raw


def section1(L):
    mod_descriptive_measures.stamp(L, [mod_descriptive_measures.AXISCSV, mod_descriptive_measures.RECEPT, mod_docking_setup_redock.VINA_EXE],
              extra=f" | Vina md5 {mod_descriptive_measures.md5(mod_docking_setup_redock.VINA_EXE)} | threads {mod_docking_setup_redock.THREADS}")
    L("")
    L("The leave-one-out route proved at the two offsets an earlier script examined,")
    L("before the time is spent on all 52.")
    L("")
    worst = 0.0
    for tag in PROVE_AT:
        lig = os.path.join(mod_descriptive_measures.AXISDIR, f"lig_{tag}.pdbqt")
        ref = os.path.join(mod_descriptive_measures.AXISDIR, f"vina_score_only_{tag}_stdout.txt")
        m1 = mod_descriptive_measures.grab(open(ref, encoding="utf-8", errors="replace").read(),
                      "Final Intermolecular Energy")
        cen, siz = mod_descriptive_measures.box_from_stored_stdout(ref)
        full, wtd, raw = terms_at(lig, cen, siz)
        L(f"=================== offset {tag}")
        L(f"  the stored run recorded inter {m1:.4f}; this run's full-weight inter {full:.4f}")
        if abs(full - m1) > 1e-3:
            raise SystemExit(f"STOPPED: the full-weight run does not reproduce "
                             f"the stored run at offset {tag} ({full} against {m1}). "
                             f"Nothing downstream can be trusted.")
        L("  term raw weighted")
        for k in mod_descriptive_measures.VINA_TERMS:
            L(f"  {k:<12} {raw[k]:>10.4f}   {wtd[k]:>10.4f}")
        tot = sum(wtd.values())
        dev = abs(tot - full)
        worst = max(worst, dev)
        L(f"  the five weighted drops sum to {tot:.4f} against inter {full:.4f}"
          f"  (deviation {dev:.6f})")
        L(f"  for comparison, descriptive_measures's isolation route missed by "
          f"{'0.2686' if tag == '+06.5' else '0.2632'} here")
        L(f"  hydrogen raw {raw['hydrogen']:.4f}, which an earlier script predicted "
          f"would be about {0.2686 / -mod_descriptive_measures.VINA_W['hydrogen']:.4f} at +06.5")
        L("")
    if worst > TOL:
        raise SystemExit(
            f"STOPPED: the leave-one-out identity misses by {worst:.6f} "
            f"kcal/mol, above the {TOL} tolerance. The terms are not additive "
            f"as Vina reports them and this route is dead too. "
            f"the functional-form fallback is the only road left, and it is "
            f"not in this script. Nothing was written.")
    L(f"IDENTITY HOLDS at both offsets, worst deviation {worst:.6f} kcal/mol.")
    return True


def section2(L):
    mod_descriptive_measures.stamp(L, [mod_descriptive_measures.AXISCSV, mod_descriptive_measures.LUMSUM, mod_descriptive_measures.RECEPT])
    rows_in = [r for r in mod_descriptive_measures.read_csv(mod_descriptive_measures.AXISCSV) if r["structure"] == "6EIZ"]
    scored = [r for r in rows_in if mod_descriptive_measures.fnum(r["vina_score_only"]) is not None]
    win_lo = win_hi = None
    for r in mod_descriptive_measures.read_csv(mod_descriptive_measures.LUMSUM):
        if r["structure_id"] == "6EIZ":
            win_lo, win_hi = mod_descriptive_measures.fnum(r["window_lo_A"]), mod_descriptive_measures.fnum(r["window_hi_A"])
    L(f"6EIZ offsets on the stored grid: {len(rows_in)}, scored by the stored run: {len(scored)}")
    L(f"6EIZ lumen window from the stored run: {win_lo} to {win_hi} A (side-check row)")
    L("")

    out, worst, worst_at, t0 = [], 0.0, "", time.time()
    for i, r in enumerate(scored, 1):
        off = mod_descriptive_measures.fnum(r["offset_A"])
        tag = f"{off:+05.1f}"
        lig = os.path.join(mod_descriptive_measures.AXISDIR, f"lig_{tag}.pdbqt")
        ref = os.path.join(mod_descriptive_measures.AXISDIR, f"vina_score_only_{tag}_stdout.txt")
        if not os.path.exists(lig) or not os.path.exists(ref):
            raise SystemExit(f"STOPPED: the stored run files missing for offset {tag}")
        stored = mod_descriptive_measures.grab(open(ref, encoding="utf-8", errors="replace").read(),
                          "Final Intermolecular Energy")
        cen, siz = mod_descriptive_measures.box_from_stored_stdout(ref)
        full, wtd, raw = terms_at(lig, cen, siz)
        dev = abs(sum(wtd.values()) - full)
        if dev > worst:
            worst, worst_at = dev, tag
        if stored is not None and abs(full - stored) > 1e-3:
            raise SystemExit(f"STOPPED: full-weight inter {full} does not match "
                             f"the stored run {stored} at offset {tag}")
        zs = [float(l[46:54]) for l in open(lig, encoding="utf-8", errors="replace")
              if l.startswith(("ATOM", "HETATM"))]
        inside = sum(1 for z in zs if win_lo <= z <= win_hi) / max(len(zs), 1)
        row = {"structure": "6EIZ", "offset_A": off,
               "vina_total_stored": mod_descriptive_measures.fnum(r["vina_score_only"]),
               "vina_inter_stored": stored, "vina_inter_rerun": full,
               "weighted_sum_of_terms": sum(wtd.values()),
               "identity_deviation": dev,
               "burial_fraction_in_window": inside}
        for k in mod_descriptive_measures.VINA_TERMS:
            row[f"raw_{k}"] = raw[k]
            row[f"weighted_{k}"] = wtd[k]
        out.append(row)
        if i % 10 == 0 or i == len(scored):
            L(f"  {i} of {len(scored)} offsets done ({time.time()-t0:.0f} s)")

    L("")
    L(f"IDENTITY CHECK at every offset: largest deviation {worst:.6f} kcal/mol"
      + (f" at {worst_at}." if worst_at else "."))
    if worst > TOL:
        L(f"Above the {TOL} tolerance, so the table is NOT written.")
        return None
    for k in mod_descriptive_measures.VINA_TERMS:
        vals = [r[f"weighted_{k}"] for r in out]
        bur = [r["burial_fraction_in_window"] for r in out]
        rng = max(vals) - min(vals)
        rho = mod_hydrophobic_predictor.spearman(vals, bur) if len(set(bur)) > 1 else float("nan")
        L(f"  {k:<12}  {rng:>8.4f} kcal/mol                    {rho:>8.4f}")
    tot = [r["vina_total_stored"] for r in out]
    itr = [r["vina_inter_rerun"] for r in out]
    L(f"  (inter)       {max(itr)-min(itr):>8.4f} kcal/mol")
    L(f"  (total)       {max(tot)-min(tot):>8.4f} kcal/mol")
    bur = [r["burial_fraction_in_window"] for r in out]
    L(f"  burial fraction runs {min(bur):.4f} to {max(bur):.4f} over the 52 offsets")

    cols = (["structure", "offset_A", "vina_total_stored", "vina_inter_stored",
             "vina_inter_rerun", "weighted_sum_of_terms", "identity_deviation",
             "burial_fraction_in_window"]
            + [f"raw_{k}" for k in mod_descriptive_measures.VINA_TERMS]
            + [f"weighted_{k}" for k in mod_descriptive_measures.VINA_TERMS])
    mod_descriptive_measures.write_csv(mod_descriptive_measures.OUT_TERMS, cols, out, L)
    return out


if __name__ == "__main__":
    t0 = time.time()
    import importlib.util

    def _load(name, fn):
        sp = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", fn))
        m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m

    mod_descriptive_measures = _load("mod_descriptive_measures", "descriptive_measures.py")
    mod_hydrophobic_predictor = _load("mod_hydrophobic_predictor", "hydrophobic_predictor.py")
    mod_docking_setup_redock = _load("mod_docking_setup_redock", "docking_setup_redock.py")
    mod_descriptive_measures.mod_hydrophobic_predictor, mod_descriptive_measures.mod_docking_setup_redock = mod_hydrophobic_predictor, mod_docking_setup_redock

    logs = {}
    try:
        for k, fn in ((1, section1), (2, section2)):
            L = mod_descriptive_measures.Log(f"vina_score_terms_section{k}_{SEC_NAMES[k]}.txt")
            logs[k] = L
            if L.moved:
                L(f"earlier log kept as {os.path.basename(L.moved)}")
            L(f"# ---- SECTION {k}: {SEC_NAMES[k]} ----")
            fn(L)
            L(f"# ---- END OF SECTION {k} ----")
            L.close()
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
    print("SCRIPT 24 FINISHED in %.1f s" % (time.time() - t0))
