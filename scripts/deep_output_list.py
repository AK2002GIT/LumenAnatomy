"""Repeat the docking controls with a longer docking output list.

Run from the repository root:  python scripts/deep_output_list.py
"""
import os, sys, re, csv, json, math, shutil, datetime, traceback
import importlib.util

import numpy as np

ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
LOGDIR  = os.path.join(RESULTS, "logs")
WORK    = os.path.join(RESULTS, "deep_list_work")
REC_DIR = os.path.join(ROOT, "data", "docking_inputs", "receptors")

OUT_BAR = os.path.join(RESULTS, "deep_list_barrel.csv")
OUT_POC = os.path.join(RESULTS, "deep_list_pockets.csv")
OUT_GST = os.path.join(RESULTS, "deep_list_guests.csv")
OUT_SUM = os.path.join(RESULTS, "deep_list_summary.csv")

NUM_MODES_DEEPCTRL    = 200
ENERGY_RANGE_DEEPCTRL = 10
NUM_MODES_OLD    = 9
ENERGY_RANGE_OLD = 3

PASS_A        = 2.0
GAP_BOUNDARY  = 1.0

LABEL_IN_FORCE = "Inconclusive, test not sensitive"
ROLE_LABEL     = "pipeline control, not a barrel result"
posthoc_LABEL  = "post hoc"
POCKETCTRL_STANDING    = "POCKETCTRL FAIL stands"
I14_STANDING   = "the crystal-guest outcome stands"

SEC_NAMES = {1: "settings and planted checks", 2: "6EIZ with farnesol, deepened",
             3: "the eight POCKETCTRL pockets, deepened", 4: "the eleven guests, deepened",
             5: "the reading"}

mod_docking_setup_redock = mod_crystal_guest_redocking = mod_pocket_control = None


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
class Log:
    def __init__(self, name):
        os.makedirs(LOGDIR, exist_ok=True)
        self.path = os.path.join(LOGDIR, name)
        self.f = open(self.path, "w", encoding="utf-8", newline="\n")

    def __call__(self, text="", show=True):
        self.f.write(str(text) + "\n")
        self.f.flush()
        if show:
            print(text)

    def close(self):
        self.f.close()


def md5(path):
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_scripts():
    """Import docking_setup_redock, 26 and 31 as modules. Importing runs no section of
    any of them. Same route crystal_guest_redocking used for docking_setup_redock and pocket_control for all
    of them."""
    global mod_docking_setup_redock, mod_crystal_guest_redocking, mod_pocket_control
    out = {}
    for fn, name in (("docking_setup_redock.py", "mod_docking_setup_redock"),
                     ("crystal_guest_redocking.py", "mod_crystal_guest_redocking"),
                     ("pocket_control.py", "mod_pocket_control")):
        path = os.path.join(ROOT, "scripts", fn)
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        out[name] = (m, md5(path))
    mod_docking_setup_redock, mod_crystal_guest_redocking, mod_pocket_control = out["mod_docking_setup_redock"][0], out["mod_crystal_guest_redocking"][0], out["mod_pocket_control"][0]
    return {k: v[1] for k, v in out.items()}


def write_csv(path, cols, rows, L):
    keep = []
    if os.path.exists(path):
        k = 1
        while os.path.exists(path.replace(".csv", f"_previous_run{k}.csv")):
            k += 1
        dest = path.replace(".csv", f"_previous_run{k}.csv")
        shutil.copy2(path, dest)
        keep.append(os.path.relpath(dest, ROOT))
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
    L(f"written: {os.path.relpath(path, ROOT)} ({len(rows)} rows)"
      + (f" | previous run kept as {keep[0]}" if keep else ""))


def first_within(rms, mark=PASS_A):
    for k, r in enumerate(rms):
        if r <= mark:
            return k + 1
    return None


def gap(top_score, other_score):
    return float(other_score) - float(top_score)


def score_from_stdout(text):
    m = re.search(r"Estimated Free Energy of Binding\s*:\s*(-?\d+\.\d+)", text)
    return m.group(1) if m else "not found"


COMMON_COLS = ["case", "block", "run_id", "scoring", "exhaustiveness", "seed", "box",
               "num_modes", "energy_range", "top_score_kcal_mol", "rmsd_top_A",
               "n_poses_returned", "Q1_first_rank_within_2A", "Q2_gap_to_first_within_kcal",
               "rmsd_of_that_pose_A", "best_rmsd_any_pose_A", "copy_of_top",
               "graph_automorphisms", "all_scores", "nine_mode_comparison",
               "seconds", "out_md5", "role", "posthoc", "label_in_force", "standing", "note", "error"]


def dock_deepened(case, block, receptor, lig_pdbqt, lig_rows, lig_map, lig_heavy,
                  ref_heavy, ref_copies, ref_chains, box, outdir, runs, L,
                  standing="", maps=None):
    """One case, the existing pipeline, the two deepened OUTPUT settings.
    Returns a list of rows. Nothing about the receptor, the ligand, the box,
    the seeds, the exhaustiveness or the RMSD code differs from docking_setup_redock."""
    os.makedirs(outdir, exist_ok=True)
    rows = []
    for run_id, scoring, exh, seed, boxname, box_used in runs:
        row = dict.fromkeys(COMMON_COLS, "")
        row.update({"case": case, "block": block, "run_id": run_id, "scoring": scoring,
                    "exhaustiveness": exh, "seed": seed, "box": boxname,
                    "num_modes": NUM_MODES_DEEPCTRL, "energy_range": ENERGY_RANGE_DEEPCTRL,
                    "role": ROLE_LABEL, "posthoc": posthoc_LABEL,
                    "label_in_force": LABEL_IN_FORCE, "standing": standing})
        try:
            out = os.path.join(outdir, f"{run_id}.pdbqt")
            args = ["--receptor", receptor, "--ligand", lig_pdbqt, "--scoring", scoring]
            if maps is not None and scoring == "ad4":
                args = ["--maps", maps, "--ligand", lig_pdbqt, "--scoring", "ad4"]
            else:
                args += list(mod_docking_setup_redock.box_args(box_used))
            args += ["--exhaustiveness", exh, "--seed", seed, "--out", out,
                     "--num_modes", NUM_MODES_DEEPCTRL, "--energy_range", ENERGY_RANGE_DEEPCTRL,
                     "--cpu", mod_docking_setup_redock.THREADS, "--verbosity", 1]
            if maps is None or scoring != "ad4":
                args += ["--spacing", 0.375]
            so, secs = mod_docking_setup_redock.run_vina(args, os.path.join(outdir, f"{run_id}_stdout.txt"))
            with open(out, encoding="utf-8") as f:
                models = mod_docking_setup_redock.pdbqt_models(f.read())
            if not models:
                raise RuntimeError("no poses in the Vina output")
            rms, nmatch = [], 0
            for score, atoms_m in models:
                if [a[0] for a in atoms_m] != [a[0] for a in lig_rows]:
                    raise RuntimeError("atom order in the Vina output differs from the input ligand")
                P = np.array([a[2] for a in atoms_m])
                (r, ci), nmatch = mod_docking_setup_redock.sym_rmsd(P, lig_map, lig_heavy, ref_heavy, ref_copies)
                rms.append((r, ci))
            rlist = [r for r, _c in rms]
            q1 = first_within(rlist)
            top = models[0][0]
            row.update({
                "top_score_kcal_mol": "%.3f" % top,
                "rmsd_top_A": "%.3f" % rlist[0],
                "n_poses_returned": len(models),
                "Q1_first_rank_within_2A": q1 if q1 else "none",
                "Q2_gap_to_first_within_kcal": ("%.3f" % gap(top, models[q1 - 1][0])) if q1 else "",
                "rmsd_of_that_pose_A": ("%.3f" % rlist[q1 - 1]) if q1 else "",
                "best_rmsd_any_pose_A": "%.3f" % min(rlist),
                "copy_of_top": ref_chains[rms[0][1]] if ref_chains and rms[0][1] < len(ref_chains) else "",
                "graph_automorphisms": nmatch,
                "all_scores": " ".join("%.2f" % m[0] for m in models[:30])
                              + (" ..." if len(models) > 30 else ""),
                "nine_mode_comparison": f"deepened output list, {NUM_MODES_DEEPCTRL} modes. NOT "
                                        f"strictly nested with the nine-mode run of the same case: "
                                        f"the two runs can differ in the top score itself, so the "
                                        f"first {NUM_MODES_OLD} here are NOT the nine-mode list "
                                        f"",
                "seconds": "%.1f" % secs, "out_md5": md5(out)})
            L(f"    {case:26s} {run_id:14s} {scoring:7s} top {top:+8.3f} | RMSD(top) "
              f"{rlist[0]:7.3f} A | poses {len(models):4d} | Q1 "
              f"{str(row['Q1_first_rank_within_2A']):>5s} | Q2 "
              f"{str(row['Q2_gap_to_first_within_kcal']):>7s} | best {min(rlist):7.3f} A | {secs:7.1f} s")
        except Exception as e:
            row["error"] = (str(e).splitlines()[0][:300] if str(e) else repr(e))
            L(f"    {case} {run_id}: ERROR {row['error']}")
            L(traceback.format_exc(), show=False)
        rows.append(row)
    return rows


def crystal_both_modes(case, block, receptor, cryst_pdbqt, cryst_map, cryst_heavy,
                       ref_heavy, ref_copies, box, outdir, L, standing="", scorings=("vina",)):
    rows = []
    for scoring in scorings:
        for mode in ("score_only", "local_only"):
            run_id = f"crystal_{mode}_{scoring}"
            row = dict.fromkeys(COMMON_COLS, "")
            row.update({"case": case, "block": block, "run_id": run_id, "scoring": scoring,
                        "box": "as the docking run", "role": ROLE_LABEL,
                        "posthoc": posthoc_LABEL, "label_in_force": LABEL_IN_FORCE,
                        "standing": standing,
                        "note": "Q3; local_only is the fair comparison "
                                "the pocket control did not make"})
            try:
                args = ["--receptor", receptor, "--ligand", cryst_pdbqt, "--scoring", scoring,
                        *mod_docking_setup_redock.box_args(box), f"--{mode}", "--cpu", mod_docking_setup_redock.THREADS, "--verbosity", 1]
                out = None
                if mode == "local_only":
                    out = os.path.join(outdir, f"{run_id}.pdbqt")
                    args += ["--out", out]
                so, secs = mod_docking_setup_redock.run_vina(args, os.path.join(outdir, f"{run_id}_stdout.txt"))
                row.update({"top_score_kcal_mol": score_from_stdout(so), "seconds": "%.1f" % secs})
                if out and os.path.exists(out):
                    with open(out, encoding="utf-8") as f:
                        txt = f.read()
                    ms = mod_docking_setup_redock.pdbqt_models(txt)
                    hv = ms[0][1] if ms else mod_docking_setup_redock.heavy_rows(txt)
                    P = np.array([a[2] for a in hv])
                    (r, _ci), _n = mod_docking_setup_redock.sym_rmsd(P, cryst_map, cryst_heavy, ref_heavy, ref_copies)
                    row.update({"rmsd_top_A": "%.3f" % r, "out_md5": md5(out)})
                L(f"    {case:26s} {run_id:27s} {row['top_score_kcal_mol']:>9s} kcal/mol"
                  + (f" | moved {row['rmsd_top_A']} A from the crystal pose" if row["rmsd_top_A"] else ""))
            except Exception as e:
                row["error"] = (str(e).splitlines()[0][:300] if str(e) else repr(e))
                L(f"    {case} {run_id}: ERROR {row['error']}")
            rows.append(row)
    return rows


# --------------------------------------------------------------------------
# Section 1: settings and planted checks. NOTHING IS DOCKED.
# --------------------------------------------------------------------------
def section1():
    L = Log("deep_output_list_section1_settings_and_planted_checks.txt")
    L("# ---- SECTION 1: settings, install check, planted answers ----")
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')}")
    L(f"{posthoc_LABEL} | every number is a {ROLE_LABEL}")
    L(f'the overall result stays "{LABEL_IN_FORCE}" under all three outcomes')
    L("")
    fails = []

    def check(name, ok, detail=""):
        L(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"   {detail}" if detail else ""))
        if not ok:
            fails.append(name)
        return ok

    md5s = load_scripts()
    L("scripts imported (importing runs no section of them):")
    for k, v in md5s.items():
        L(f"  {k}  md5 {v}")

    check("vina_1.2.7_win.exe is where docking_setup_redock expects it", os.path.exists(mod_docking_setup_redock.VINA_EXE),
          os.path.relpath(mod_docking_setup_redock.VINA_EXE, ROOT))
    if os.path.exists(mod_docking_setup_redock.VINA_EXE):
        m = md5(mod_docking_setup_redock.VINA_EXE)
        check("its md5 is the one read in the stored run", m == mod_docking_setup_redock.VINA_MD5, m)

    L(f"  --num_modes      {NUM_MODES_OLD:>4d}  ->  {NUM_MODES_DEEPCTRL:>4d}")
    L(f"  --energy_range   {ENERGY_RANGE_OLD:>4d}  ->  {ENERGY_RANGE_DEEPCTRL:>4d}")
    L("  --local_only on the crystal pose wherever --score_only is run")
    check("the deepened list is 200", NUM_MODES_DEEPCTRL == 200)
    check("the energy window is 10", ENERGY_RANGE_DEEPCTRL == 10)
    check("the pass mark is docking_setup_redock's own REDOCK_PASS_A", PASS_A == mod_docking_setup_redock.REDOCK_PASS_A,
          f"{PASS_A} against {mod_docking_setup_redock.REDOCK_PASS_A}")
    check("the outcome boundary is 1.0 kcal/mol",
          GAP_BOUNDARY == 1.0)
    check("exhaustiveness and seeds are docking_setup_redock's", mod_docking_setup_redock.SEED1 == 20261031 and mod_docking_setup_redock.SEED2 == 20261107,
          f"{mod_docking_setup_redock.SEED1} {mod_docking_setup_redock.SEED2}")

    check("first_within finds rank 1 when the top pose is within the mark",
          first_within([1.2, 5.0, 6.0]) == 1)
    check("first_within finds rank 6 the way POCKETCTRL's 1G9V row reads",
          first_within([4.393, 3.9, 3.5, 3.2, 2.4, 1.556, 2.9, 3.0, 3.1]) == 6)
    check("first_within returns None when nothing is within the mark",
          first_within([7.539, 7.6, 8.0]) is None)
    check("first_within uses <= and not <, so exactly 2.0 A counts",
          first_within([2.0]) == 1)
    check("gap of the REDOCK fair comparison is 0.458 kcal/mol",
          abs(gap(-6.621, -6.163) - 0.458) < 5e-4, "%.4f" % gap(-6.621, -6.163))
    check("gap of the REDOCK ad4 fair comparison is 0.119 kcal/mol",
          abs(gap(-5.218, -5.099) - 0.119) < 5e-4, "%.4f" % gap(-5.218, -5.099))
    check("gap is zero for the top pose against itself", abs(gap(-6.621, -6.621)) < 1e-12)
    check("score_from_stdout reads Vina's own line",
          score_from_stdout("Estimated Free Energy of Binding   : -6.163 (kcal/mol)") == "-6.163")
    check("score_from_stdout says so when the line is absent",
          score_from_stdout("no such line here") == "not found")
    L("")

    L("The stored numbers this control was built from (read only, nothing recomputed):")
    for fn, what in ((os.path.join(RESULTS, "redock.csv"), "REDOCK, vina and vinardo"),
                     (os.path.join(RESULTS, "redock_ad4.csv"), "REDOCK, AutoDock4"),
                     (os.path.join(RESULTS, "pocket_control_redock.csv"), "POCKETCTRL, eight pockets"),
                     (os.path.join(RESULTS, "crystal_guest_redock.csv"), "the crystal guests")):
        check(f"{what} is on disk", os.path.exists(fn), os.path.relpath(fn, ROOT))

    L("  - POCKETCTRL's pass rule is NOT touched. " + POCKETCTRL_STANDING)
    L("  -'s reading is NOT touched. " + I14_STANDING)
    L(f"SECTION 1 RESULT: {len(fails)} FAIL(s).")
    if fails:
        for n in fails:
            L(f"  FAILED: {n}")
    L("Nothing has been docked.")
    L(f"full log: {os.path.relpath(L.path, ROOT)}")
    L("# ---- END OF SECTION 1 ----")
    L.close()
    return not fails


# --------------------------------------------------------------------------
# Section 2: 6EIZ with farnesol, deepened. THIS SECTION DECIDES THE OUTCOME.
# --------------------------------------------------------------------------
def section2():
    L = Log("deep_output_list_section2_barrel_deepened.txt")
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')} | {posthoc_LABEL}")
    L(f"every number is a {ROLE_LABEL}; the overall result stays \"{LABEL_IN_FORCE}\"")
    load_scripts()
    if md5(mod_docking_setup_redock.VINA_EXE) != mod_docking_setup_redock.VINA_MD5:
        raise SystemExit("the Vina program's md5 has changed since it was recorded; DEEPCTRL is not run")

    outdir = os.path.join(WORK, "6EIZ_farnesol")
    os.makedirs(outdir, exist_ok=True)

    for fn in ("crystal_farnesol_6EIZframe.pdbqt", "crystal_farnesol_6EIZframe.sdf"):
        for d in (os.path.join(RESULTS, "docking_work", "redock_ad4"),
                  os.path.join(RESULTS, "docking_work", "REDOCK")):
            p = os.path.join(d, fn)
            if os.path.exists(p) and not os.path.exists(p + ".preC5"):
                shutil.copy2(p, p + ".preC5")
                L(f"kept a copy of {os.path.relpath(p, ROOT)} as *.preC5 before it is rewritten")

    boxes = {}
    for sid in ("6EIZ", "4PN9"):
        with open(os.path.join(REC_DIR, f"{sid}_box.json"), encoding="utf-8") as f:
            boxes[sid] = json.load(f)
    c = mod_docking_setup_redock.redock_reference(L, boxes)
    L(f"check: crystal farnesol matches the file the stored run wrote: same_as_s4 = {c.get('same_as_s4')}")
    L(f"check: crystal pose PDBQT is byte-identical to the stored run: "
      f"cryst_same_as_s4 = {c.get('cryst_same_as_s4')}")
    L("")

    box6 = boxes["6EIZ"]["primary_box"]
    whole = boxes["6EIZ"]["whole_barrel_box"]
    rec6 = os.path.join(REC_DIR, "6EIZ.pdbqt")
    rec9 = os.path.join(REC_DIR, "4PN9.pdbqt")

    runs = [("primary", "vina",    32, mod_docking_setup_redock.SEED1, "primary_box", box6),
            ("repeat",  "vina",    32, mod_docking_setup_redock.SEED1, "primary_box", box6),
            ("seed2",   "vina",    32, mod_docking_setup_redock.SEED2, "primary_box", box6),
            ("exh8",    "vina",     8, mod_docking_setup_redock.SEED1, "primary_box", box6),
            ("exh64",   "vina",    64, mod_docking_setup_redock.SEED1, "primary_box", box6),
            ("vinardo", "vinardo", 32, mod_docking_setup_redock.SEED1, "primary_box", box6),
            ("whole_box", "vina",  32, mod_docking_setup_redock.SEED1, "whole_barrel_box", whole)]

    L("deepened runs on 6EIZ (receptor, ligand, box, seeds and exhaustiveness all unchanged):")
    rows = dock_deepened("6EIZ_farnesol", "barrel", rec6, c["lig_path"], c["lig_rows"],
                         c["lig_map"], c["lig_heavy"], c["ref_heavy"], c["copies"],
                         c["chains6"], box6, outdir, runs, L,
                         standing="REDOCK's nine-mode run is kept and reported in full")

    L("")
    L("the 4PN9 cross-dock, deepened:")
    rows += dock_deepened("4PN9_farnesol_crossdock", "barrel", rec9, c["lig_path"], c["lig_rows"],
                          c["lig_map"], c["lig_heavy"], c["ref_heavy"], c["copies"],
                          c["chains6"], box6, os.path.join(outdir, "crossdock"),
                          [("crossdock_4PN9", "vina", 32, mod_docking_setup_redock.SEED1, "primary_box", box6)], L,
                          standing="cross-dock, reported only")

    rows += crystal_both_modes("6EIZ_farnesol", "barrel", rec6, c["cryst_path"], c["cryst_map"],
                               c["cryst_heavy"], c["ref_heavy"], c["copies"], box6, outdir, L,
                               standing="Q3",
                               scorings=("vina", "vinardo"))

    write_csv(OUT_BAR, COMMON_COLS, rows, L)
    L("")
    prim = [r for r in rows if r["case"] == "6EIZ_farnesol" and r["run_id"] == "primary"]
    if prim and not prim[0]["error"]:
        p = prim[0]
        L(f"  poses returned              {p['n_poses_returned']}")
        L(f"  top score                   {p['top_score_kcal_mol']} kcal/mol")
        L(f"  RMSD of the top pose        {p['rmsd_top_A']} A")
        L(f"  Q1, first rank within 2.0 A {p['Q1_first_rank_within_2A']}")
        L(f"  Q2, gap to that pose        {p['Q2_gap_to_first_within_kcal'] or '-'} kcal/mol")
        L(f"  best RMSD of any pose       {p['best_rmsd_any_pose_A']} A")
    L(f"full log: {os.path.relpath(L.path, ROOT)}")
    L("# ---- END OF SECTION 2 ----")
    L.close()
    return rows


def section3():
    L = Log("deep_output_list_section3_pockets_deepened.txt")
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')} | {posthoc_LABEL}")
    L(POCKETCTRL_STANDING)
    load_scripts()
    mod_pocket_control.load_scripts()
    if md5(mod_docking_setup_redock.VINA_EXE) != mod_docking_setup_redock.VINA_MD5:
        raise SystemExit("the Vina program's md5 has changed since it was recorded; DEEPCTRL is not run")
    with open(mod_pocket_control.STATE, encoding="utf-8") as f:
        state = json.load(f)
    prep = state.get("prepared", {})
    if isinstance(prep, dict):
        prep = list(prep.values())
    with open(os.path.join(RESULTS, "pocket_control_redock.csv"), encoding="utf-8") as f:
        used = {(r["pdb_code"], r["component"]) for r in csv.DictReader(f)}
    entries, dropped = [], []
    for d in prep:
        if not isinstance(d, dict) or d.get("block") not in ("benchmark", "matched"):
            continue
        if (d.get("code"), d.get("comp")) in used:
            entries.append(d)
        else:
            dropped.append(f"{d.get('block')}:{d.get('code')}:{d.get('comp')}")
    L(f"{len(prep)} prepared entries in {os.path.relpath(mod_pocket_control.STATE, ROOT)}; "
      f"{len(entries)} of them are entries POCKETCTRL docked, {len(dropped)} not run")
    for x in dropped:
        L(f"  NOT RUN, not one of the eight entries POCKETCTRL docked: {x}")
    if len(entries) != 8:
        L(f"  WARNING: expected 8 entries and matched {len(entries)}; every one is reported either way")
    rows = []
    for d in entries:
        try:
            p = mod_pocket_control.rebuild_prepared(d, L)
        except Exception as e:
            row = dict.fromkeys(COMMON_COLS, "")
            row.update({"case": f"{d.get('code')}_{d.get('comp')}", "block": d.get("block"),
                        "role": ROLE_LABEL, "posthoc": posthoc_LABEL,
                        "label_in_force": LABEL_IN_FORCE, "standing": POCKETCTRL_STANDING,
                        "error": f"could not be rebuilt: {str(e).splitlines()[0][:200]}"})
            rows.append(row)
            L(f"  {d.get('code')} {d.get('comp')}: could not be rebuilt, {row['error']}")
            continue
        from rdkit import Chem
        with open(p["lig"]["pdbqt"], encoding="utf-8") as f:
            lig_txt = f.read()
        lig_rows = mod_docking_setup_redock.heavy_rows(lig_txt)
        lig_map = mod_docking_setup_redock.map_rows_to_mol(lig_rows, p["lig"]["mol"])
        lig_heavy = mod_docking_setup_redock.heavy_copy(Chem.Mol(p["lig"]["mol"]))
        box = {"center": p["box"]["center"], "size": p["box"]["size"]}
        outdir = os.path.join(WORK, f"{p['code']}_{p['comp']}")
        case = f"{p['code']}_{p['comp']}"
        runs = [("primary", "vina",    32, mod_docking_setup_redock.SEED1, "pocket box", box),
                ("seed2",   "vina",    32, mod_docking_setup_redock.SEED2, "pocket box", box),
                ("vinardo", "vinardo", 32, mod_docking_setup_redock.SEED1, "pocket box", box)]
        rows += dock_deepened(case, p["block"], p["receptor"], p["lig"]["pdbqt"], lig_rows,
                              lig_map, lig_heavy, p["ref"]["ref_heavy"], p["ref"]["copies"],
                              p["ref"].get("chains", d.get("ref_chains", [])), box, outdir, runs, L,
                              standing=POCKETCTRL_STANDING)
        try:
            from rdkit import Chem as _C
            from meeko import MoleculePreparation, PDBQTWriterLegacy
            refH = _C.AddHs(p["ref"]["ref_heavy"], addCoords=True)
            q, okw, err = PDBQTWriterLegacy.write_string(MoleculePreparation().prepare(refH)[0])
            if not okw:
                raise RuntimeError(f"Meeko could not write the crystal pose: {err}")
            os.makedirs(outdir, exist_ok=True)
            cp = os.path.join(outdir, "crystal_pose.pdbqt")
            with open(cp, "w", encoding="utf-8", newline="\n") as f:
                f.write(q)
            cmap = mod_docking_setup_redock.map_rows_to_mol(mod_docking_setup_redock.heavy_rows(q), refH)
            chvy = mod_docking_setup_redock.heavy_copy(_C.Mol(refH))
            rows += crystal_both_modes(case, p["block"], p["receptor"], cp, cmap, chvy,
                                       p["ref"]["ref_heavy"], p["ref"]["copies"], box, outdir, L,
                                       standing=POCKETCTRL_STANDING)
        except Exception as e:
            L(f"  {case} crystal both modes: ERROR {str(e).splitlines()[0][:200]}")
    write_csv(OUT_POC, COMMON_COLS, rows, L)
    L("against the 3 of 5 and 2 of 3 fixed before any POCKETCTRL number existed. " + POCKETCTRL_STANDING)
    L(f"full log: {os.path.relpath(L.path, ROOT)}")
    L("# ---- END OF SECTION 3 ----")
    L.close()
    return rows


def section4():
    L = Log("deep_output_list_section4_guests_deepened.txt")
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')} | {posthoc_LABEL}")
    L(I14_STANDING)
    load_scripts()
    if md5(mod_docking_setup_redock.VINA_EXE) != mod_docking_setup_redock.VINA_MD5:
        raise SystemExit("the Vina program's md5 has changed since it was recorded; DEEPCTRL is not run")
    src = os.path.join(RESULTS, "crystal_guest_redock.csv")
    with open(src, encoding="utf-8") as f:
        src_rows = [r for r in csv.DictReader(f)]
    seen, cases = set(), []
    for r in src_rows:
        key = (r["structure_id"], r["component"], r["label_asym_id"])
        if key in seen or r.get("error"):
            continue
        seen.add(key)
        cases.append(r)
    L(f"{len(cases)} distinct guests read back from {os.path.relpath(src, ROOT)}")
    rows = []
    for r in cases:
        sid, comp, asym = r["structure_id"], r["component"], r["label_asym_id"]
        case = f"{sid}_{comp}_{asym}"
        outdir = os.path.join(WORK, case)
        row_err = dict.fromkeys(COMMON_COLS, "")
        row_err.update({"case": case, "block": "guest_guest", "role": ROLE_LABEL,
                        "posthoc": posthoc_LABEL, "label_in_force": LABEL_IN_FORCE,
                        "standing": I14_STANDING})
        try:
            from rdkit import Chem
            lig = mod_crystal_guest_redocking.build_guest_ligand(comp, L)
            with open(os.path.join(REC_DIR, f"{sid}_box.json"), encoding="utf-8") as f:
                bx = json.load(f)
            box = bx["primary_box"]          # center and size, for --center_x and the rest
            rec = os.path.join(REC_DIR, f"{sid}.pdbqt")
            fixed = os.path.join(REC_DIR, f"{sid}_fixed.pdb")
            ref = mod_crystal_guest_redocking.crystal_reference(sid, comp, asym, bx, fixed, lig["smiles"], mod_docking_setup_redock, L)
            with open(lig["pdbqt"], encoding="utf-8") as f:
                lig_txt = f.read()
            lig_rows = mod_docking_setup_redock.heavy_rows(lig_txt)
            lig_map = mod_docking_setup_redock.map_rows_to_mol(lig_rows, lig["mol"])
            lig_heavy = mod_docking_setup_redock.heavy_copy(Chem.Mol(lig["mol"]))
            runs = [("primary", "vina",    32, mod_docking_setup_redock.SEED1, "primary_box", box),
                    ("vinardo", "vinardo", 32, mod_docking_setup_redock.SEED1, "primary_box", box)]
            rows += dock_deepened(case, "guest_guest", rec, lig["pdbqt"], lig_rows, lig_map,
                                  lig_heavy, ref["ref_heavy"], ref["copies"],
                                  ref.get("chains", []), box, outdir, runs, L,
                                  standing=I14_STANDING)
        except Exception as e:
            row_err["error"] = f"{str(e).splitlines()[0][:300]}"
            L(f"  {case}: ERROR {row_err['error']}")
            L(traceback.format_exc(), show=False)
            rows.append(row_err)
    write_csv(OUT_GST, COMMON_COLS, rows, L)
    L("")
    L("the crystal-guest outcome is unchanged: 0 of 11 within 2.0 A at the TOP RANK. " + I14_STANDING)
    L(f"full log: {os.path.relpath(L.path, ROOT)}")
    L("# ---- END OF SECTION 4 ----")
    L.close()
    return rows


def section5():
    L = Log("deep_output_list_section5_reading.txt")
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')} | {posthoc_LABEL}")
    if not os.path.exists(OUT_BAR):
        raise SystemExit("section 2 has not been run; there is nothing to read")
    with open(OUT_BAR, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)]
    prim = [r for r in rows if r["case"] == "6EIZ_farnesol" and r["run_id"] == "primary"]
    if not prim:
        raise SystemExit("the primary run of 6EIZ is not in the barrel file")
    p = prim[0]
    if p.get("error"):
        raise SystemExit(f"the primary run errored: {p['error']}")

    q1 = p["Q1_first_rank_within_2A"]
    q2 = p["Q2_gap_to_first_within_kcal"]
    L(f"  Q1, first rank within {PASS_A} A : {q1}")
    L(f"  Q2, gap to that pose       : {q2 or '-'} kcal/mol")
    loc = [r for r in rows if r["run_id"] == "crystal_local_only_vina" and r["case"] == "6EIZ_farnesol"]
    q3 = loc[0]["top_score_kcal_mol"] if loc else "not run"
    q3gap = ""
    if loc and q3 not in ("", "not found", "not run"):
        try:
            q3gap = "%.3f" % gap(float(p["top_score_kcal_mol"]), float(q3))
        except Exception:
            q3gap = ""
    L(f"  Q3, relaxed crystal pose   : {q3} kcal/mol, gap {q3gap or '-'} kcal/mol")
    L("")

    if q1 == "none" or q1 == "":
        reading = "Outcome 3"
        words = ("THE SITE IS GENUINELY NOT SAMPLED. No pose within 2.0 A anywhere in "
                 f"{NUM_MODES_DEEPCTRL} modes across a {ENERGY_RANGE_DEEPCTRL} kcal/mol window. The "
                 "sampling-depth explanation is ruled out for this case. REDOCK's failure stands "
                 "exactly as reported and the scoring-side account is stronger than it was, "
                 "because an alternative was tested and excluded.")
    else:
        g = float(q2) if q2 not in ("", None) else float("nan")
        if g >= GAP_BOUNDARY:
            reading = "Outcome 1"
            words = ("SAMPLING DEPTH WAS THE FAULT. The crystal site was reachable by the search "
                     f"all along, at rank {q1} of {p['n_poses_returned']}, and was discarded by "
                     f"--num_modes {NUM_MODES_OLD}. The scoring function does separate it from the "
                     f"top pose, by {q2} kcal/mol. REDOCK's reported \"no pose within 2.0 A\" is an "
                     "output-depth artefact. BOTH runs are reported in full, the nine-mode and the "
                     "two-hundred-mode, and the artefact is stated in Results and in Methods.")
        else:
            reading = "Outcome 2"
            words = ("DEGENERACY AND NOT BLINDNESS. The crystal site is in the list, at rank "
                     f"{q1} of {p['n_poses_returned']}, and the scoring function puts it only "
                     f"{q2} kcal/mol behind the top pose, which is under the 1.0 kcal/mol this "
                     "pipeline can resolve. The lumen produces a set of poses the scoring function "
                     "cannot separate, with the true pose inside that set. The mechanism statement "
                     "becomes that conventional scoring functions do not FAIL TO SEE this site, "
                     "they FAIL TO RANK it against its own neighbours. This agrees with the PMF of "
                     ", whose lowest point sits at the crystal site.")
    L(f"Result: {reading}.")
    L("")
    for line in words.split(". "):
        if line.strip():
            L("  " + line.strip() + ("." if not line.strip().endswith(".") else ""))
    L("")
    L(f'THE OVERALL RESULT IS UNCHANGED: "{LABEL_IN_FORCE}".')
    L(POCKETCTRL_STANDING)
    L(I14_STANDING)

    srows = [
        {"item": "pass_rule_applied", "value": f"boundary {GAP_BOUNDARY} kcal/mol",
         "detail": "fixed before any DEEPCTRL number existed"},
        {"item": "settings_changed", "value": f"num_modes {NUM_MODES_OLD}->{NUM_MODES_DEEPCTRL}, "
                                              f"energy_range {ENERGY_RANGE_OLD}->{ENERGY_RANGE_DEEPCTRL}",
         "detail": "output settings only; receptor, ligand, box, seeds, exhaustiveness and RMSD code unchanged"},
        {"item": "Q1_first_rank_within_2A", "value": q1, "detail": f"of {p['n_poses_returned']} poses returned"},
        {"item": "Q2_gap_to_first_within_kcal", "value": q2 or "-", "detail": "top pose minus that pose"},
        {"item": "Q3_relaxed_crystal_score", "value": q3, "detail": f"gap to top pose {q3gap or '-'} kcal/mol"},
        {"item": "top_score_kcal_mol", "value": p["top_score_kcal_mol"], "detail": "deepened primary run"},
        {"item": "rmsd_top_A", "value": p["rmsd_top_A"], "detail": "deepened primary run"},
        {"item": "best_rmsd_any_pose_A", "value": p["best_rmsd_any_pose_A"], "detail": "deepened primary run"},
        {"item": "nine_mode_run_REDOCK", "value": "9 poses, -6.621, 9.730 A, Q1 none, best 7.539 A",
         "detail": "kept and reported in full"},
        {"item": "deep_list_reading", "value": reading, "detail": words},
        {"item": "label_in_force", "value": LABEL_IN_FORCE, "detail": "unchanged by DEEPCTRL"},
        {"item": "pocket_control_pass_rule", "value": "untouched", "detail": POCKETCTRL_STANDING},
        {"item": "guest_reading", "value": "untouched", "detail": I14_STANDING},
        {"item": "role", "value": ROLE_LABEL, "detail": "every DEEPCTRL number"},
        {"item": "posthoc", "value": posthoc_LABEL, "detail": ""},
    ]
    write_csv(OUT_SUM, ["item", "value", "detail"], srows, L)
    L(f"full log: {os.path.relpath(L.path, ROOT)}")
    L("# ---- END OF SECTION 5 ----")
    L.close()
    return reading


def main():
    ok = ("1", "2", "3", "4", "5", "all")
    if len(sys.argv) < 2 or sys.argv[1] not in ok:
        sys.exit(2)
    k = sys.argv[1]
    os.makedirs(WORK, exist_ok=True)
    print(f"deep_output_list, DEEPCTRL section {k}: {SEC_NAMES.get(int(k)) if k != 'all' else 'all sections'}.")
    print(f"{posthoc_LABEL}. Every number is a {ROLE_LABEL}.")
    print(f'The overall result stays "{LABEL_IN_FORCE}".\n')
    if k in ("1", "all"):
        if not section1():
            raise SystemExit("STOP: section 1 did not pass, so nothing is docked.")
    if k in ("2", "3", "4", "5") and k != "1":
        if not section1():
            raise SystemExit("STOP: section 1 did not pass, so nothing is docked.")
    if k == "2" or k == "all":
        section2()
    if k == "3" or k == "all":
        section3()
    if k == "4" or k == "all":
        section4()
    if k == "5" or k == "all":
        section5()


if __name__ == "__main__":
    main()
