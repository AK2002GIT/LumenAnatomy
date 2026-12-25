"""Separate search noise from scoring-function differences and measure pose movement along the lumen axis.

Run from the repository root:  python scripts/docking_spread_and_poses.py
"""
import os, sys, re, json, csv, math, time, platform, datetime, traceback
import importlib.util
import numpy as np

ROOT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGDIR = os.path.join(ROOT, "results", "logs")
SPREAD_DIR = os.path.join(ROOT, "results", "docking_work", "all_cases")

ALL_CSV   = os.path.join(ROOT, "results", "docking_all.csv")
PAIRS_CSV = os.path.join(ROOT, "results", "docking_all_pairs.csv")
MAPS_CSV  = os.path.join(ROOT, "results", "docking_all_maps.csv")
SPREAD_CSV = os.path.join(ROOT, "results", "docking_spread.csv")
POSE_CSV   = os.path.join(ROOT, "results", "docking_pose_movement.csv")
READ_CSV   = os.path.join(ROOT, "results", "docking_reading.csv")
BOX_CSV    = os.path.join(ROOT, "results", "docking_box_protrusion.csv")

VINA5      = ["DOCK", "repeat", "seed2", "exh8", "exh64"]   # one scoring function, five searches
SEED_RUNS  = ["DOCK", "repeat", "seed2"]                     # exhaustiveness 32 throughout
EXH_RUNS   = ["exh8", "DOCK", "exh64"]                       # seed 20261031 throughout
KT         = 0.596
POSE_LIMIT = 2.0
READING1_N = 28
N_PAIRS    = 110
CENTROID_TOL = 0.0005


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


def load_script(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", fn))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def keep_csv(path):
    if not os.path.exists(path):
        return None
    k = 1
    while os.path.exists(path.replace(".csv", f"_previous_run{k}.csv")):
        k += 1
    dest = path.replace(".csv", f"_previous_run{k}.csv")
    os.replace(path, dest)
    return dest


def read_runs(L, mod_docking_setup_redock):
    """results/docking_all.csv as {(pair_n): {run_id: row}}, with the pair facts."""
    with open(ALL_CSV, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    L(f"read {os.path.relpath(ALL_CSV, ROOT)}: {len(rows)} runs, md5 {mod_docking_setup_redock.md5(ALL_CSV)}", show=True)
    by = {}
    for r in rows:
        by.setdefault(int(r["pair_n"]), {})[r["run_id"]] = r
    L(f"pairs {len(by)} | runs per pair {sorted({len(v) for v in by.values()})}", show=True)
    return by, rows


def stats(L, label, vals, unit="kcal/mol", show=True):
    v = sorted(float(x) for x in vals)
    if not v:
        L(f"  {label}: no values", show=show); return {}
    q = lambda f: v[min(len(v) - 1, int(f * (len(v) - 1)))]
    L(f"  {label}: min {v[0]:.3f} | lower quartile {q(0.25):.3f} | median {q(0.5):.3f} | "
      f"upper quartile {q(0.75):.3f} | max {v[-1]:.3f} {unit}  (n {len(v)})", show=show)
    return {"min": v[0], "q25": q(0.25), "median": q(0.5), "q75": q(0.75), "max": v[-1], "n": len(v)}


def section1():
    L = Log("docking_spread_and_poses_section1_spread.txt")
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')} | Python {platform.python_version()}",
      show=True)
    L("No case is docked. No outcome is read.", show=True)
    fails, ok_all = [], False
    try:
        mod_docking_setup_redock = load_script("mod_docking_setup_redock", "docking_setup_redock.py")
        by, _rows = read_runs(L, mod_docking_setup_redock)
        if len(by) != N_PAIRS:
            fails.append(f"{len(by)} pairs in the table, not {N_PAIRS}")
        kept = keep_csv(SPREAD_CSV)
        if kept:
            L(f"earlier table kept as {os.path.basename(kept)}", show=True)
        cols = ["pair_n", "barrel_id", "structure_id", "kind", "ligand_name", "heavy_atoms",
                "P1_vina", "repeat", "seed2", "exh8", "exh64", "vinardo", "ad4",
                "seed_range", "exh_range", "vina5_range", "vina_minus_vinardo_abs",
                "six_setting_range"]
        out = []
        for n in sorted(by):
            g = by[n]
            sc = {k: (float(g[k]["top_score_kcal_mol"]) if k in g and g[k]["top_score_kcal_mol"] else None)
                  for k in list(VINA5) + ["vinardo", "ad4"]}
            any_missing = [k for k, v in sc.items() if v is None]
            if any_missing:
                fails.append(f"pair {n}: no score for {', '.join(any_missing)}")
            rng = lambda keys: (max(sc[k] for k in keys) - min(sc[k] for k in keys)) \
                if all(sc.get(k) is not None for k in keys) else None
            six = rng(list(VINA5) + ["vinardo"])
            r0 = g.get("DOCK") or next(iter(g.values()))
            row = {"pair_n": n, "barrel_id": r0["barrel_id"], "structure_id": r0["structure_id"],
                   "kind": r0["kind"], "ligand_name": r0["ligand_name"], "heavy_atoms": r0["heavy_atoms"],
                   "P1_vina": sc["DOCK"], "repeat": sc["repeat"], "seed2": sc["seed2"],
                   "exh8": sc["exh8"], "exh64": sc["exh64"], "vinardo": sc["vinardo"], "ad4": sc["ad4"],
                   "seed_range": rng(SEED_RUNS), "exh_range": rng(EXH_RUNS), "vina5_range": rng(VINA5),
                   "vina_minus_vinardo_abs": (abs(sc["DOCK"] - sc["vinardo"])
                                              if sc["DOCK"] is not None and sc["vinardo"] is not None else None),
                   "six_setting_range": six}
            out.append(row)
        for r in out:
            L(f"  pair {r['pair_n']:3d} {r['barrel_id'][:38]:38s} {r['ligand_name'][:24]:24s} "
              f"seed {r['seed_range']:.3f} | exh {r['exh_range']:.3f} | five {r['vina5_range']:.3f} | "
              f"Vina-Vinardo {r['vina_minus_vinardo_abs']:.3f} | six {r['six_setting_range']:.3f}")
        with open(SPREAD_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(out)

        L("", show=True); L("The three parts of the spread, over the 110 pairs", show=True)
        s_seed = stats(L, "seed only        (DOCK, repeat, seed2; exhaustiveness 32)",
                       [r["seed_range"] for r in out if r["seed_range"] is not None])
        s_exh  = stats(L, "exhaustiveness   (exh8, DOCK, exh64; seed 20261031)   ",
                       [r["exh_range"] for r in out if r["exh_range"] is not None])
        s_fn   = stats(L, "scoring function (Vina against Vinardo, same search)",
                       [r["vina_minus_vinardo_abs"] for r in out if r["vina_minus_vinardo_abs"] is not None])
        L("", show=True)
        s_v5   = stats(L, "all five Vina runs together                        ",
                       [r["vina5_range"] for r in out if r["vina5_range"] is not None])
        s_six  = stats(L, "all six settings, as docking_all_cases section 4 reported it",
                       [r["six_setting_range"] for r in out
                        if r["six_setting_range"] is not None])
        L("", show=True)
        for label, key, thr in (("the five Vina runs", "vina5_range", 0.1),
                                ("the five Vina runs", "vina5_range", KT)):
            c = sum(1 for r in out if r[key] is not None and r[key] <= thr)
            L(f"  pairs where {label} agree within {thr:.3f} kcal/mol: {c} of {len(out)}", show=True)
        stats(L, "AutoDock4 top score                                ", [r["ad4"] for r in out if r["ad4"] is not None])
        stats(L, "Vina (DOCK) top score                                ", [r["P1_vina"] for r in out if r["P1_vina"] is not None])
        stats(L, "Vinardo (DOCKVDO) top score                           ", [r["vinardo"] for r in out if r["vinardo"] is not None])

        L("", show=True); L("The six largest six-setting ranges, and what drives each", show=True)
        for r in sorted(out, key=lambda x: -(x["six_setting_range"] or 0))[:6]:
            L(f"  {r['barrel_id'][:38]:38s} {r['ligand_name'][:22]:22s} six {r['six_setting_range']:6.3f}"
              f" = five Vina {r['vina5_range']:5.3f} + Vinardo at {r['vinardo']:7.3f} against DOCK {r['P1_vina']:7.3f}",
              show=True)
        L("", show=True)
        L(f"written: {os.path.relpath(SPREAD_CSV, ROOT)} ({len(out)} rows)", show=True)
        if s_fn and s_v5:
            L("", show=True)
            L(f"Plainly: changing the seed or the exhaustiveness moves the top score by "
              f"{s_v5['median']:.3f} kcal/mol at the median; changing the scoring function moves it by "
              f"{s_fn['median']:.3f}. The single six-setting figure of docking_all_cases section 4 "
              f"({s_six['median']:.3f} at the median) is mostly the second of these.", show=True)
        ok_all = not fails
    except Exception as e:
        L("ERROR in section 1: " + str(e), show=True); L(traceback.format_exc()); fails.append(str(e))
    L("", show=True)
    L("SECTION 1 " + ("RAN WITHOUT ERRORS" if ok_all else
                      f"RAN WITH {len(fails)} PROBLEM(S): " + "; ".join(fails[:6])), show=True)
    L(f"full log: {L.path}", show=True)
    L("# ---- END OF SECTION 1 ----", show=True)
    L.close()
    return ok_all


def centroids_of(path, mod_docking_setup_redock):
    """Heavy-atom centroid of every pose in a Vina output file, in order of rank."""
    with open(path, encoding="utf-8", errors="replace") as f:
        models = mod_docking_setup_redock.pdbqt_models(f.read())
    return [np.array([a[2] for a in atoms]).mean(0) for _sc, atoms in models], len(models)


def section2():
    L = Log("docking_spread_and_poses_section2_pose_movement.txt")
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')}", show=True)
    L("Read from the pose files docking_all_cases kept. No case is docked. No outcome is read.", show=True)
    fails, ok_all = [], False
    try:
        mod_docking_setup_redock = load_script("mod_docking_setup_redock", "docking_setup_redock.py")
        by, _rows = read_runs(L, mod_docking_setup_redock)
        kept = keep_csv(POSE_CSV)
        if kept:
            L(f"earlier table kept as {os.path.basename(kept)}", show=True)
        cols = ["pair_n", "barrel_id", "structure_id", "kind", "ligand_name", "heavy_atoms",
                "z_P1", "z_repeat", "z_seed2", "z_exh8", "z_exh64",
                "z_range_five_vina", "max_centroid_distance_from_P1",
                "axial_part_of_that", "lateral_part_of_that",
                "z_range_nine_poses_of_P1", "n_poses_P1", "check_max_z_difference_from_table"]
        out, worst_check = [], 0.0
        for n in sorted(by):
            g = by[n]
            r0 = g.get("DOCK") or next(iter(g.values()))
            wd = os.path.join(SPREAD_DIR, f"{r0['structure_id']}__{r0['ligand_stem']}")
            row = {"pair_n": n, "barrel_id": r0["barrel_id"], "structure_id": r0["structure_id"],
                   "kind": r0["kind"], "ligand_name": r0["ligand_name"], "heavy_atoms": r0["heavy_atoms"]}
            cs, ok = {}, True
            for rid in VINA5:
                p = os.path.join(wd, f"{rid}.pdbqt")
                if not os.path.exists(p):
                    fails.append(f"pair {n}: {rid}.pdbqt missing"); ok = False; continue
                cents, npose = centroids_of(p, mod_docking_setup_redock)
                cs[rid] = cents
                # check against what docking_all_cases wrote
                if rid in g and g[rid]["top_pose_centroid_z_A"]:
                    tab = float(g[rid]["top_pose_centroid_z_A"])
                    d = abs(cents[0][2] - tab)
                    worst_check = max(worst_check, d)
                    # docking_all_cases printed this column with %.3f, so the comparison is made at that
                    # precision: a true 2.4015 was printed as 2.401 and is not a disagreement.
                    if abs(round(float(cents[0][2]), 3) - tab) > 1e-9:
                        fails.append(f"pair {n} {rid}: centroid z {cents[0][2]:.4f} against table "
                                     f"{g[rid]['top_pose_centroid_z_A']}")
                row[f"z_{'DOCK' if rid == 'DOCK' else rid}"] = round(float(cents[0][2]), 4)
                if rid == "DOCK":
                    zs = [float(c[2]) for c in cents]
                    row["z_range_nine_poses_of_P1"] = round(max(zs) - min(zs), 4)
                    row["n_poses_P1"] = npose
            if ok and len(cs) == len(VINA5):
                tops = {k: v[0] for k, v in cs.items()}
                zs = [float(c[2]) for c in tops.values()]
                row["z_range_five_vina"] = round(max(zs) - min(zs), 4)
                base = tops["DOCK"]
                far, fard = None, -1.0
                for k, c in tops.items():
                    if k == "DOCK":
                        continue
                    d = float(np.linalg.norm(c - base))
                    if d > fard:
                        far, fard = k, d
                row["max_centroid_distance_from_P1"] = round(fard, 4)
                dv = tops[far] - base
                row["axial_part_of_that"] = round(float(abs(dv[2])), 4)
                row["lateral_part_of_that"] = round(float(np.hypot(dv[0], dv[1])), 4)
            out.append(row)
            L(f"  pair {n:3d} {row['barrel_id'][:36]:36s} {row['ligand_name'][:22]:22s} "
              f"z range five {row.get('z_range_five_vina', float('nan')):7.3f} A | "
              f"max move from DOCK {row.get('max_centroid_distance_from_P1', float('nan')):7.3f} A "
              f"(axial {row.get('axial_part_of_that', float('nan')):6.3f}, "
              f"lateral {row.get('lateral_part_of_that', float('nan')):6.3f}) | "
              f"nine poses of DOCK span {row.get('z_range_nine_poses_of_P1', float('nan')):7.3f} A")
        for r in out:
            row_default = {c: r.get(c, "") for c in cols}
            r.clear(); r.update(row_default)
        with open(POSE_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(out)

        L("", show=True)
        L(f"check: every centroid z recomputed here, rounded to the three decimals docking_all_cases printed, "
          f"equals the value in results/docking_all.csv -> {'PASS' if not fails else 'FAIL'}", show=True)
        L(f"  largest raw difference before rounding {worst_check:.6f} A, which is at most half of the "
          f"last printed digit (0.0005 A)", show=True)
        L("", show=True); L("How far the top pose moves, over the 110 pairs", show=True)
        stats(L, "range of the top-pose centroid z over the five Vina runs",
              [r["z_range_five_vina"] for r in out if r["z_range_five_vina"] != ""], "A")
        stats(L, "largest centroid move from the DOCK pose                   ",
              [r["max_centroid_distance_from_P1"] for r in out if r["max_centroid_distance_from_P1"] != ""], "A")
        stats(L, "   its axial part                                        ",
              [r["axial_part_of_that"] for r in out if r["axial_part_of_that"] != ""], "A")
        stats(L, "   its lateral part                                      ",
              [r["lateral_part_of_that"] for r in out if r["lateral_part_of_that"] != ""], "A")
        stats(L, "range of the centroid z over the nine poses of the DOCK run",
              [r["z_range_nine_poses_of_P1"] for r in out if r["z_range_nine_poses_of_P1"] != ""], "A")
        for thr in (1.0, POSE_LIMIT, 5.0):
            c = sum(1 for r in out if r["z_range_five_vina"] != "" and float(r["z_range_five_vina"]) > thr)
            L(f"  pairs whose five top poses span more than {thr:.1f} A along the axis: {c} of {len(out)}",
              show=True)
        L("", show=True)
        L(f"written: {os.path.relpath(POSE_CSV, ROOT)} ({len(out)} rows)", show=True)
        ok_all = not fails
    except Exception as e:
        L("ERROR in section 2: " + str(e), show=True); L(traceback.format_exc()); fails.append(str(e))
    L("", show=True)
    L("SECTION 2 " + ("RAN WITHOUT ERRORS" if ok_all else
                      f"RAN WITH {len(fails)} PROBLEM(S): " + "; ".join(fails[:6])), show=True)
    L(f"full log: {L.path}", show=True)
    L("# ---- END OF SECTION 2 ----", show=True)
    L.close()
    return ok_all


def section3():
    L = Log("docking_spread_and_poses_section3_reading.txt")
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')}", show=True)
    L("The rule used for the counts below:", show=True)
    L(f"  a pair counts as flat-and-wandering if the five Vina runs agree on the top score within", show=True)
    L(f"  kT = {KT} kcal/mol AND their top-pose centroid z spans more than {POSE_LIMIT} A.", show=True)
    L(f"  Outcome 1 at {READING1_N} or more of {N_PAIRS} pairs; Outcome 2 at {READING1_N - 1} or fewer.", show=True)
    fails, ok_all = [], False
    try:
        mod_docking_setup_redock = load_script("mod_docking_setup_redock", "docking_setup_redock.py")
        with open(SPREAD_CSV, encoding="utf-8", newline="") as f:
            sp = {int(r["pair_n"]): r for r in csv.DictReader(f)}
        with open(POSE_CSV, encoding="utf-8", newline="") as f:
            pz = {int(r["pair_n"]): r for r in csv.DictReader(f)}
        L(f"read results/docking_spread.csv ({len(sp)} rows, md5 {mod_docking_setup_redock.md5(SPREAD_CSV)}) and "
          f"results/docking_pose_movement.csv ({len(pz)} rows, md5 {mod_docking_setup_redock.md5(POSE_CSV)})", show=True)
        kept = keep_csv(READ_CSV)
        if kept:
            L(f"earlier table kept as {os.path.basename(kept)}", show=True)
        rows, n_both, n_score, n_pose = [], 0, 0, 0
        for n in sorted(sp):
            if n not in pz or not sp[n]["vina5_range"] or not pz[n]["z_range_five_vina"]:
                fails.append(f"pair {n}: a quantity is missing"); continue
            s = float(sp[n]["vina5_range"]); z = float(pz[n]["z_range_five_vina"])
            a, b = s <= KT, z > POSE_LIMIT
            n_score += a; n_pose += b; n_both += (a and b)
            rows.append({"pair_n": n, "barrel_id": sp[n]["barrel_id"], "structure_id": sp[n]["structure_id"],
                         "ligand_name": sp[n]["ligand_name"], "vina5_score_range_kcal_mol": "%.3f" % s,
                         "top_pose_z_range_A": "%.3f" % z,
                         "score_within_kT": a, "pose_spans_over_2A": b, "flat_and_wandering": (a and b)})
        with open(READ_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        L("", show=True); L("Counts", show=True)
        L(f"  pairs scored within kT by the five Vina runs          {n_score} of {len(rows)}", show=True)
        L(f"  pairs whose five top poses span more than {POSE_LIMIT} A       {n_pose} of {len(rows)}", show=True)
        L(f"  pairs meeting BOTH (flat-and-wandering)               {n_both} of {len(rows)}", show=True)
        L("", show=True)
        if n_both >= READING1_N:
            L(f"Outcome 1 HOLDS ({n_both} >= {READING1_N}). The run-to-run behaviour "
              f"supports the flatness account: the score settles while the placement does not.", show=True)
        else:
            L(f"Outcome 2 HOLDS ({n_both} <= {READING1_N - 1}). The five Vina runs agree on one placement, "
              f"so the run-to-run variation is NOT evidence for flatness, and the paper "
              f"says so. The flatness account rests on the stored axis profile and the PMF as "
              f" reads it.", show=True)
        L(f"written: {os.path.relpath(READ_CSV, ROOT)} ({len(rows)} rows)", show=True)
        ok_all = not fails
    except Exception as e:
        L("ERROR in section 3: " + str(e), show=True); L(traceback.format_exc()); fails.append(str(e))
    L("", show=True)
    L("SECTION 3 " + ("RAN WITHOUT ERRORS" if ok_all else
                      f"RAN WITH {len(fails)} PROBLEM(S): " + "; ".join(fails[:6])), show=True)
    L(f"full log: {L.path}", show=True)
    L("# ---- END OF SECTION 3 ----", show=True)
    L.close()
    return ok_all


def section4():
    L = Log("docking_spread_and_poses_section4_box.txt")
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')}", show=True)
    fails, ok_all = [], False
    try:
        mod_docking_setup_redock = load_script("mod_docking_setup_redock", "docking_setup_redock.py")
        by, rows_all = read_runs(L, mod_docking_setup_redock)
        with open(MAPS_CSV, encoding="utf-8", newline="") as f:
            maps = {r["structure_id"]: r for r in csv.DictReader(f)}
        L(f"read {os.path.relpath(MAPS_CSV, ROOT)}: {len(maps)} map sets", show=True)
        kept = keep_csv(BOX_CSV)
        if kept:
            L(f"earlier table kept as {os.path.basename(kept)}", show=True)
        boxes = {}
        for sid in {r["structure_id"] for r in rows_all}:
            with open(os.path.join(mod_docking_setup_redock.REC_DIR, f"{sid}_box.json"), encoding="utf-8") as f:
                boxes[sid] = json.load(f)["primary_box"]
        out, n_runs, n_out = [], 0, 0
        for n in sorted(by):
            for rid, r in by[n].items():
                n_runs += 1
                wd = os.path.join(SPREAD_DIR, f"{r['structure_id']}__{r['ligand_stem']}")
                p = os.path.join(wd, f"{rid}.pdbqt")
                if not os.path.exists(p):
                    fails.append(f"pair {n} {rid}: pose file missing"); continue
                with open(p, encoding="utf-8", errors="replace") as f:
                    models = mod_docking_setup_redock.pdbqt_models(f.read())
                if not models:
                    fails.append(f"pair {n} {rid}: no poses"); continue
                P = np.array([a[2] for a in models[0][1]])
                box = boxes[r["structure_id"]]
                ins = mod_docking_setup_redock.inside(P, box)
                k = int((~ins).sum())
                if k == 0:
                    continue
                n_out += 1
                row = {"pair_n": n, "barrel_id": r["barrel_id"], "structure_id": r["structure_id"],
                       "ligand_name": r["ligand_name"], "run_id": rid, "scoring": r["scoring"],
                       "heavy_atoms": len(P), "atoms_outside_primary_box": k,
                       "worst_overshoot_A": "", "atoms_outside_map_box": "", "note": ""}
                lo = np.array(box["center"]) - np.array(box["size"]) / 2
                hi = np.array(box["center"]) + np.array(box["size"]) / 2
                over = np.maximum(np.maximum(lo - P, P - hi), 0.0)
                row["worst_overshoot_A"] = "%.3f" % float(over.max())
                m = maps.get(r["structure_id"])
                if m and m.get("map_extent_A"):
                    mbox = {"center": [float(v) for v in m["box_center"].split()],
                            "size": [float(v) for v in m["map_extent_A"].split()]}
                    kk = int((~mod_docking_setup_redock.inside(P, mbox)).sum())
                    row["atoms_outside_map_box"] = kk
                    if r["scoring"] == "ad4":
                        row["note"] = ("inside the AutoGrid map box, which is the searched space for ad4"
                                       if kk == 0 else "outside the map box too")
                out.append(row)
                L(f"  pair {n:3d} {r['barrel_id'][:34]:34s} {r['ligand_name'][:20]:20s} {rid:8s} "
                  f"{k:2d} of {len(P):2d} atoms outside | overshoot {row['worst_overshoot_A']:>6s} A | "
                  f"outside map box {str(row['atoms_outside_map_box']):>2s} {row['note']}", show=True)
        cols = ["pair_n", "barrel_id", "structure_id", "ligand_name", "run_id", "scoring", "heavy_atoms",
                "atoms_outside_primary_box", "worst_overshoot_A", "atoms_outside_map_box", "note"]
        with open(BOX_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(out)
        L("", show=True)
        L(f"runs with any top-pose atom outside the primary box: {n_out} of {n_runs}", show=True)
        byb = {}
        for r in out:
            byb[r["barrel_id"]] = byb.get(r["barrel_id"], 0) + 1
        L(f"barrels involved: {len(byb)} -> " + ", ".join(f"{k} ({v} runs)" for k, v in
                                                          sorted(byb.items(), key=lambda x: -x[1])), show=True)
        ad4_ok = [r for r in out if r["scoring"] == "ad4" and r["atoms_outside_map_box"] == 0]
        L(f"AutoDock4 runs whose protruding atoms are still inside the map box they searched: "
          f"{len(ad4_ok)} of {sum(1 for r in out if r['scoring'] == 'ad4')}", show=True)
        if out:
            stats(L, "worst overshoot beyond the primary box face           ",
                  [float(r["worst_overshoot_A"]) for r in out], "A")
        L("", show=True)
        L(f"written: {os.path.relpath(BOX_CSV, ROOT)} ({len(out)} rows)", show=True)
        ok_all = not fails
    except Exception as e:
        L("ERROR in section 4: " + str(e), show=True); L(traceback.format_exc()); fails.append(str(e))
    L("", show=True)
    L("SECTION 4 " + ("RAN WITHOUT ERRORS" if ok_all else
                      f"RAN WITH {len(fails)} PROBLEM(S): " + "; ".join(fails[:6])), show=True)
    L(f"full log: {L.path}", show=True)
    L("# ---- END OF SECTION 4 ----", show=True)
    L.close()
    return ok_all


SECTIONS = {1: section1, 2: section2, 3: section3, 4: section4}

if __name__ == "__main__":
    args = sys.argv[1:] or ["1", "2", "3", "4"]
    try:
        want = sorted({int(a) for a in args})
    except ValueError:
        want = []
    if not want or any(k not in SECTIONS for k in want):
        print("usage: python scripts\\docking_spread_and_poses.py [section numbers 1 to 4]")
        sys.exit(2)
    done = {}
    for k in want:
        done[k] = SECTIONS[k]()
        print()
        if k in (1, 2) and not done[k]:
            print(f"Section {k} had a problem, so section 3 was not reached. "
                  f"The reading is not stated on incomplete numbers.")
            break
    print("SCRIPT 18 FINISHED | " + " | ".join(f"section {k} {'ok' if v else 'PROBLEM'}" for k, v in done.items()))
