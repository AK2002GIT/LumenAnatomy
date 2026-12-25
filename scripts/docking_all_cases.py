"""Dock every barrel and ligand pair at all docking settings.

Run from the repository root:  python scripts/docking_all_cases.py
"""
import os, sys, re, json, csv, math, time, shutil, inspect, platform, datetime, subprocess, traceback
import importlib.util
import numpy as np

ROOT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGDIR = os.path.join(ROOT, "results", "logs")

SPREAD_DIR    = os.path.join(ROOT, "results", "docking_work", "all_cases")
MAPS_DIR  = os.path.join(SPREAD_DIR, "maps")
CASES_CSV = os.path.join(ROOT, "data", "barrel_ligand_cases.csv")
BARRELS   = os.path.join(ROOT, "data", "barrels.csv")
PLAN_CSV  = os.path.join(ROOT, "results", "docking_all_plan.csv")
MAPS_CSV  = os.path.join(ROOT, "results", "docking_all_maps.csv")
ALL_CSV   = os.path.join(ROOT, "results", "docking_all.csv")
PAIRS_CSV = os.path.join(ROOT, "results", "docking_all_pairs.csv")
SUMM_CSV  = os.path.join(ROOT, "results", "docking_all_summary.csv")

N_PAIRS_EXPECTED = 110
POSE_LABEL       = "failed pose control"

RUNS = [("DOCK",      "vina",    32, "SEED1"),
        ("repeat",  "vina",    32, "SEED1"),
        ("seed2",   "vina",    32, "SEED2"),
        ("exh8",    "vina",     8, "SEED1"),
        ("exh64",   "vina",    64, "SEED1"),
        ("vinardo", "vinardo", 32, "SEED1"),
        ("ad4",     "ad4",     32, "SEED1")]
VINA_FAMILY = ["DOCK", "repeat", "seed2", "exh8", "exh64", "vinardo"]


class Log:
    """Writes everything to the log file; console gets only lines marked show=True."""
    def __init__(self, name):
        os.makedirs(LOGDIR, exist_ok=True)
        self.path = os.path.join(LOGDIR, name)
        if os.path.exists(self.path):                      # never overwrite an earlier run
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
    """Moves an earlier run's output table aside (nothing is deleted). Work folders are left in
    place on purpose, so that section 2 and section 3 can resume from them."""
    if not os.path.exists(path):
        return None
    k = 1
    while os.path.exists(path.replace(".csv", f"_previous_run{k}.csv")):
        k += 1
    dest = path.replace(".csv", f"_previous_run{k}.csv")
    os.replace(path, dest)
    return dest


def fmt(v, nd=3):
    return "" if v is None or v == "" else ("%." + str(nd) + "f") % float(v)


def hms(secs):
    secs = int(round(secs))
    return f"{secs // 3600:d}h{(secs % 3600) // 60:02d}m{secs % 60:02d}s"


# --------------------------------------------------------------------------
# the plan: pairs, receptors, ligands, boxes. Re-derived by every section.
# --------------------------------------------------------------------------

def build_plan(L, mod_docking_setup_redock):
    """Pair list and input files. Reads barrel_id and ligand_name from the case table and
    nothing else from it."""
    problems = []

    # ---- 1. the pairs. Only two columns are opened. ----
    cols_read = ["barrel_id", "ligand_name"]
    with open(CASES_CSV, encoding="utf-8-sig", newline="") as f:
        rdr = csv.DictReader(f)
        header = list(rdr.fieldnames or [])
        rows = [{c: (r.get(c) or "").strip() for c in cols_read} for r in rdr]
    L(f"case table: {os.path.relpath(CASES_CSV, ROOT)}, {len(rows)} rows, md5 {mod_docking_setup_redock.md5(CASES_CSV)}", show=True)
    L(f"columns read: {', '.join(cols_read)} only (of {len(header)} in the file). "
      f"No outcome, value or notes column is opened by this script.", show=True)
    missing = [i for i, r in enumerate(rows, 2) if not r["barrel_id"] or not r["ligand_name"]]
    if missing:
        problems.append(f"{len(missing)} case rows have an empty barrel_id or ligand_name (lines {missing[:5]})")
    seen = {}
    for r in rows:
        seen.setdefault((r["barrel_id"], r["ligand_name"]), 0)
        seen[(r["barrel_id"], r["ligand_name"])] += 1
    pairs = sorted(seen)
    L(f"distinct barrel_id x ligand_name pairs: {len(pairs)} "
      f"(from {len(rows)} case rows; {sum(1 for p in pairs if seen[p] > 1)} pairs carry more than one row)",
      show=True)

    # ---- 2. barrels.csv gives the primary structure of each barrel ----
    with open(BARRELS, encoding="utf-8-sig", newline="") as f:
        barrels = {r["barrel_id"].strip(): r for r in csv.DictReader(f)}
    L(f"barrels table: {os.path.relpath(BARRELS, ROOT)}, {len(barrels)} barrels, md5 {mod_docking_setup_redock.md5(BARRELS)}", show=True)

    with open(os.path.join(ROOT, "data", "docking_inputs", "receptor_report.csv"),
              encoding="utf-8-sig", newline="") as f:
        rec_rep = list(csv.DictReader(f))
    rec_by_sid = {r["structure_id"].strip(): r for r in rec_rep}

    rec_of, boxes = {}, {}
    for bid in sorted({b for b, _l in pairs}):
        if bid not in barrels:
            problems.append(f"{bid}: not in data/barrels.csv"); continue
        ps = (barrels[bid].get("primary_structure") or "").strip()
        if not ps:
            problems.append(f"{bid}: barrels.csv gives no primary_structure"); continue
        # barrels.csv writes a bare PDB code for a crystal (4PN8) and a path for a model
        # (models/model_<name>.pdb). receptor_report.csv keys both by the stem, as build_barrel_table wrote it.
        sid = os.path.splitext(os.path.basename(ps.replace("\\", "/")))[0]
        if sid not in rec_by_sid:
            problems.append(f"{bid}: primary structure {ps} (stem {sid}) has no row in "
                            f"receptor_report.csv"); continue
        if (rec_by_sid[sid].get("barrel_id") or "").strip() != bid:
            problems.append(f"{bid}: receptor_report.csv files {sid} under barrel "
                            f"{rec_by_sid[sid].get('barrel_id')}"); continue
        pdbqt = os.path.join(mod_docking_setup_redock.REC_DIR, f"{sid}.pdbqt")
        boxjs = os.path.join(mod_docking_setup_redock.REC_DIR, f"{sid}_box.json")
        if not (os.path.exists(pdbqt) and os.path.exists(boxjs)):
            problems.append(f"{bid}: {sid}.pdbqt or {sid}_box.json is missing"); continue
        got, want = mod_docking_setup_redock.md5(pdbqt), (rec_by_sid[sid].get("pdbqt_md5") or "").strip()
        if want and got != want:
            problems.append(f"{bid}: {sid}.pdbqt md5 {got} is not the stored md5 {want}"); continue
        with open(boxjs, encoding="utf-8") as f:
            bx = json.load(f)
        if "primary_box" not in bx:
            problems.append(f"{bid}: {sid}_box.json has no primary_box"); continue
        rec_of[bid] = {"structure_id": sid, "pdbqt": pdbqt, "kind": (rec_by_sid[sid].get("kind") or "").strip(),
                       "pdbqt_md5": got, "primary_structure": ps}
        boxes[bid] = bx

    with open(os.path.join(ROOT, "data", "docking_inputs", "ligand_report.csv"),
              encoding="utf-8-sig", newline="") as f:
        lig_rep = {r["ligand_name"].strip(): r for r in csv.DictReader(f)}
    lig_of = {}
    for lname in sorted({l for _b, l in pairs}):
        if lname not in lig_rep:
            problems.append(f"ligand {lname!r}: no row in ligand_report.csv"); continue
        stem = (lig_rep[lname].get("file_stem") or "").strip()
        pdbqt = os.path.join(mod_docking_setup_redock.LIG_DIR, f"{stem}.pdbqt")
        if not os.path.exists(pdbqt):
            problems.append(f"ligand {lname}: {stem}.pdbqt is missing"); continue
        got, want = mod_docking_setup_redock.md5(pdbqt), (lig_rep[lname].get("pdbqt_md5") or "").strip()
        if want and got != want:
            problems.append(f"ligand {lname}: {stem}.pdbqt md5 {got} is not the stored md5 {want}"); continue
        with open(pdbqt, encoding="utf-8") as f:
            txt = f.read()
        rowsL = mod_docking_setup_redock.heavy_rows(txt)
        types = sorted({t for _n, t, _x in rowsL})
        lig_of[lname] = {"stem": stem, "pdbqt": pdbqt, "pdbqt_md5": got, "heavy": len(rowsL),
                         "names": [n for n, _t, _x in rowsL], "types": types,
                         "charge": (lig_rep[lname].get("formal_charge") or "").strip(),
                         "rotatable": (lig_rep[lname].get("rotatable_bonds") or "").strip()}

    plan = [{"n": i + 1, "barrel_id": b, "ligand_name": l, "case_rows": seen[(b, l)]}
            for i, (b, l) in enumerate(pairs) if b in rec_of and l in lig_of]
    for p in plan:
        p["structure_id"] = rec_of[p["barrel_id"]]["structure_id"]
        p["kind"] = rec_of[p["barrel_id"]]["kind"]
        p["ligand_stem"] = lig_of[p["ligand_name"]]["stem"]
        p["work_dir"] = os.path.join(SPREAD_DIR, f"{p['structure_id']}__{p['ligand_stem']}")
    return {"pairs": pairs, "plan": plan, "rec_of": rec_of, "lig_of": lig_of, "boxes": boxes,
            "n_case_rows": len(rows), "problems": problems, "rows_per_pair": seen}


# --------------------------------------------------------------------------
# Section 1: plan and pre-flight checks
# --------------------------------------------------------------------------

def section1():
    L = Log("docking_all_cases_section1_plan.txt")
    L("# ---- SECTION 1: plan and pre-flight checks ----", show=True)
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')} | Python {platform.python_version()} | "
      f"{platform.platform()}", show=True)
    fails = []
    def check(label, ok, detail=""):
        L(f"  {label:62s} {'PASS' if ok else 'FAIL'}  {detail}", show=True)
        if not ok:
            fails.append(label)
        return ok
    ok_all = False
    try:
        mod_docking_setup_redock = load_script("mod_docking_setup_redock", "docking_setup_redock.py")
        pass; pass
        check("Vina program present", os.path.exists(mod_docking_setup_redock.VINA_EXE), os.path.relpath(mod_docking_setup_redock.VINA_EXE, ROOT))
        if os.path.exists(mod_docking_setup_redock.VINA_EXE):
            got = mod_docking_setup_redock.md5(mod_docking_setup_redock.VINA_EXE)
            check("Vina md5 is the stored md5", got == mod_docking_setup_redock.VINA_MD5, got)
        check("autogrid4.exe present", os.path.exists(mod_docking_setup_redock.AUTOGRID_EXE), mod_docking_setup_redock.AUTOGRID_EXE)
        if os.path.exists(mod_docking_setup_redock.AUTOGRID_EXE):
            L(f"  autogrid4.exe md5 {mod_docking_setup_redock.md5(mod_docking_setup_redock.AUTOGRID_EXE)}", show=True)
        L(f"  CPU threads for every Vina run: {mod_docking_setup_redock.THREADS} | seeds {mod_docking_setup_redock.SEED1} and {mod_docking_setup_redock.SEED2}",
          show=True)

        L("", show=True); L("The pair list", show=True)
        P = build_plan(L, mod_docking_setup_redock)
        for p in P["problems"]:
            L(f"  PROBLEM  {p}", show=True)
        check("no missing or mismatched input file", not P["problems"],
              f"{len(P['problems'])} problem(s)" if P["problems"] else "")
        check(f"pair count is the {N_PAIRS_EXPECTED}",
              len(P["pairs"]) == N_PAIRS_EXPECTED, f"the case table gives {len(P['pairs'])}")
        check("every pair has a receptor and a ligand file", len(P["plan"]) == len(P["pairs"]),
              f"{len(P['plan'])} of {len(P['pairs'])}")

        L("", show=True); L("Receptors used", show=True)
        kinds = {}
        for bid, r in sorted(P["rec_of"].items()):
            kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
        L(f"  {len(P['rec_of'])} receptors: " + ", ".join(f"{v} {k}" for k, v in sorted(kinds.items())), show=True)
        L(f"  6EIZ is not used: it is the REDOCK structure, and the primary structure of barrel 4PN9 "
          f"is {P['rec_of'].get('4PN9', {}).get('structure_id', '(4PN9 is not a case barrel)')}.", show=True)
        for bid, r in sorted(P["rec_of"].items()):
            bx = P["boxes"][bid]["primary_box"]
            L(f"    {bid:52s} {r['structure_id']:52s} {r['kind']:7s} box centre "
              f"{' '.join('%8.3f' % v for v in bx['center'])}  size {' '.join('%7.3f' % v for v in bx['size'])}")

        L("", show=True); L("Ligands used", show=True)
        alltypes = sorted({t for v in P["lig_of"].values() for t in v["types"]})
        check("every ligand atom type is in the map types",
              set(alltypes) <= set(mod_docking_setup_redock.AD4_LIG_TYPES),
              f"ligands have {' '.join(alltypes)}; maps {' '.join(mod_docking_setup_redock.AD4_LIG_TYPES)} e d")
        for lname, v in sorted(P["lig_of"].items()):
            L(f"    {lname:30s} {v['stem']:26s} {v['heavy']:3d} heavy charge {v['charge']:>3s}  "
              f"rot {v['rotatable']:>3s}  types {' '.join(v['types'])}", show=True)

        L("", show=True); L("What section 3 will run", show=True)
        n_runs = len(P["plan"]) * len(RUNS)
        L(f"  {len(RUNS)} runs per pair x {len(P['plan'])} pairs = {n_runs} runs", show=True)
        for rid, scoring, exh, seed in RUNS:
            L(f"    {rid:8s} scoring {scoring:7s} exhaustiveness {exh:2d} seed "
              f"{getattr(mod_docking_setup_redock, seed)}{'   <- DOCK' if rid == 'DOCK' else ('   <- DOCKVDO' if rid == 'vinardo' else '')}",
              show=True)
        L(f"  every score is written with the label \"{POSE_LABEL}\"", show=True)
        L(f"  from the REDOCK timings, 59.1 s per pair: about "
          f"{hms(59.1 * len(P['plan']))} for a farnesol-sized ligand, longer for the larger ones "
          f", plus about "
          f"{hms(13 * len(P['rec_of']))} of AutoGrid in section 2", show=True)

        cols = ["n", "barrel_id", "structure_id", "kind", "ligand_name", "ligand_stem", "case_rows"]
        with open(PLAN_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(P["plan"])
        L("", show=True)
        L(f"written: {os.path.relpath(PLAN_CSV, ROOT)} ({len(P['plan'])} rows)", show=True)
        ok_all = not fails
    except Exception as e:
        L("ERROR in section 1: " + str(e), show=True)
        L(traceback.format_exc())
        fails.append(str(e))
    L("", show=True)
    L("SECTION 1 " + ("ALL PASS" if ok_all else f"STOPPED WITH {len(fails)} PROBLEM(S): " + "; ".join(fails)),
      show=True)
    L(f"full log: {L.path}", show=True)
    L("# ---- END OF SECTION 1 ----", show=True)
    L.close()
    return ok_all


# --------------------------------------------------------------------------
# Section 2: AutoGrid maps, one set per receptor
# --------------------------------------------------------------------------

def gpf_writer(L, mod_docking_setup_redock):
    """Meeko's grid parameter writer and the names of the arguments we pass it (as section 5 of 09)."""
    from meeko import gridbox
    fn = gridbox.get_gpf_string
    sig = inspect.signature(fn)
    L(f"\n==== meeko.gridbox.get_gpf_string{sig} ====")
    L(inspect.getsource(fn))
    names = list(sig.parameters)
    argname, missing = {}, []
    for key, pat in (("center", r"center\w*"), ("size", r"size\w*"),
                     ("rec_file", r"rec\w*(fname|file\w*|name|path)"),
                     ("rec_types", r"rec\w*types?"), ("lig_types", r"lig\w*types?")):
        hits = [n for n in names if re.fullmatch(pat, n)]
        if len(hits) == 1:
            argname[key] = hits[0]
        else:
            missing.append(key)
    if missing:
        raise RuntimeError(f"get_gpf_string arguments not recognised: {missing}")
    L(f"  meeko.gridbox.get_gpf_string arguments: " + ", ".join(f"{k}={v}" for k, v in argname.items()), show=True)
    return fn, argname


def map_set_ok(folder, prefix, npts, box, mod_docking_setup_redock):
    """True if a map set already on disk is complete and has the right headers and value count."""
    n_expected = int(np.prod(np.array(npts) + 1))
    for t in list(mod_docking_setup_redock.AD4_LIG_TYPES) + ["e", "d"]:
        path = f"{prefix}.{t}.map"
        if not os.path.exists(path):
            return False, f"{os.path.basename(path)} missing"
        try:
            hdr, vals = mod_docking_setup_redock.read_map(path)
        except Exception as e:
            return False, f"{os.path.basename(path)} unreadable ({e})"
        ne = [int(v) for v in hdr.get("NELEMENTS", [])]
        ce = [float(v) for v in hdr.get("CENTER", [])]
        sp = float(hdr.get("SPACING", ["nan"])[0])
        if not (ne == list(npts) and abs(sp - mod_docking_setup_redock.AD4_SPACING) < 1e-9 and len(ce) == 3 and
                max(abs(a - b) for a, b in zip(ce, box["center"])) <= 0.001 and
                len(vals) == n_expected and np.all(np.isfinite(vals))):
            return False, (f"{os.path.basename(path)} wrong: NELEMENTS {ne}, SPACING {sp}, CENTER {ce}, "
                           f"{len(vals)} values (expected {n_expected})")
    return True, ""


def make_maps_spread(sid, rec_pdbqt, box, gpf_fn, argname, L, mod_docking_setup_redock):
    folder = os.path.join(MAPS_DIR, sid)
    os.makedirs(folder, exist_ok=True)
    rep = {"structure_id": sid}
    npts = [mod_docking_setup_redock.even_up(s, mod_docking_setup_redock.AD4_SPACING) for s in box["size"]]
    ext  = [n * mod_docking_setup_redock.AD4_SPACING for n in npts]
    prefix = os.path.join(folder, "r")

    ok, why = map_set_ok(folder, prefix, npts, box, mod_docking_setup_redock)
    if ok:
        rep.update({"reused": True, "box_center": " ".join("%.3f" % v for v in box["center"]),
                    "box_size": " ".join("%.3f" % v for v in box["size"]),
                    "npts": " ".join(map(str, npts)), "map_extent_A": " ".join("%.3f" % v for v in ext),
                    "autogrid_seconds": ""})
        gpf_path = prefix + ".gpf"
        if os.path.exists(gpf_path):
            rep["gpf_md5"] = mod_docking_setup_redock.md5(gpf_path)
        L(f"  maps {sid[:44]:44s} reused from the earlier run (headers and value count checked)", show=True)
        return prefix, rep
    if os.path.exists(prefix + ".gpf"):
        L(f"  maps {sid[:44]:44s} an unusable earlier set is rebuilt ({why})", show=True)

    rec_name = "r.pdbqt"
    dst = os.path.join(folder, rec_name)
    shutil.copyfile(rec_pdbqt, dst)            # same file, so the grid file can name it without a path
    if mod_docking_setup_redock.md5(rec_pdbqt) != mod_docking_setup_redock.md5(dst):
        raise RuntimeError("receptor copy differs from data/docking_inputs/receptors")
    with open(dst, encoding="utf-8") as f:
        rec_types = sorted({l[77:79].strip() for l in f if l.startswith(("ATOM", "HETATM"))})

    res = gpf_fn(**{argname["center"]: list(box["center"]), argname["size"]: list(box["size"]),
                    argname["rec_file"]: rec_name, argname["rec_types"]: rec_types,
                    argname["lig_types"]: list(mod_docking_setup_redock.AD4_LIG_TYPES)})
    gpf = res[0] if isinstance(res, tuple) else res
    if not isinstance(gpf, str):
        raise RuntimeError(f"get_gpf_string returned {type(gpf).__name__}, not text")
    m = re.search(r"^npts\s+(\d+)\s+(\d+)\s+(\d+)", gpf, re.M)
    if not m:
        raise RuntimeError("no npts line in Meeko's grid parameter file")
    meeko_npts = [int(v) for v in m.groups()]
    gpf = gpf[:m.start()] + "npts %d %d %d" % tuple(npts) + gpf[m.end():]   # rounded up to even (spec)

    def field(key):
        mm = re.search(r"^" + key + r"\s+([^#\n]*)", gpf, re.M)
        return mm.group(1).split() if mm else []
    spacing, smooth, diel = field("spacing"), field("smooth"), field("dielectric")
    gc, recline = field("gridcenter"), field("receptor")
    ltypes, rtypes = field("ligand_types"), field("receptor_types")
    emap, dmap = field("elecmap"), field("dsolvmap")
    maps = re.findall(r"^map\s+(\S+)", gpf, re.M)
    pstem = emap[0][:-len(".e.map")] if emap and emap[0].endswith(".e.map") else None
    problems = []
    if not (spacing and abs(float(spacing[0]) - mod_docking_setup_redock.AD4_SPACING) < 1e-9): problems.append(f"spacing {spacing}")
    if not (smooth and abs(float(smooth[0]) - 0.5) < 1e-9):               problems.append(f"smooth {smooth}")
    if not (diel and float(diel[0]) < 0):                                  problems.append(f"dielectric {diel}")
    if not (len(gc) == 3 and max(abs(float(a) - b) for a, b in zip(gc, box["center"])) <= 0.001):
        problems.append(f"gridcenter {gc} against box centre {box['center']}")
    if recline != [rec_name]:                                              problems.append(f"receptor {recline}")
    if sorted(ltypes) != sorted(mod_docking_setup_redock.AD4_LIG_TYPES):                        problems.append(f"ligand_types {ltypes}")
    if sorted(rtypes) != rec_types:                                        problems.append(f"receptor_types {rtypes}")
    if pstem != "r" or dmap != ["r.d.map"] or \
            sorted(maps) != sorted(f"r.{t}.map" for t in mod_docking_setup_redock.AD4_LIG_TYPES):
        problems.append(f"map names {maps} {emap} {dmap}")
    if re.search(r"^parameter_file", gpf, re.M):
        problems.append("a parameter_file line is present (AutoGrid's built-in AD4 parameters expected)")
    if problems:
        raise RuntimeError("Meeko's grid parameter file is not as expected: " + "; ".join(problems))
    gpf_path = prefix + ".gpf"
    with open(gpf_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(gpf)
    L(f"\n==== {sid}: grid parameter file as run ====\n{gpf}")

    t0 = time.time()
    p = subprocess.run([mod_docking_setup_redock.AUTOGRID_EXE, "-p", "r.gpf", "-l", "r.glg"], cwd=folder,
                       capture_output=True, text=True, errors="replace", stdin=subprocess.DEVNULL)
    secs = time.time() - t0
    with open(os.path.join(folder, "autogrid_stdout.txt"), "w", encoding="utf-8") as f:
        f.write((p.stdout or "") + (p.stderr or ""))
    glg_path = os.path.join(folder, "r.glg")
    glg = open(glg_path, encoding="utf-8", errors="replace").read() if os.path.exists(glg_path) else ""
    if p.returncode != 0 or "Successful Completion" not in glg:
        last = (glg or p.stdout or p.stderr or "").strip().splitlines()[-1:]
        raise RuntimeError(f"AutoGrid did not finish (exit code {p.returncode}); last log line: {last}")

    ok, why = map_set_ok(folder, prefix, npts, box, mod_docking_setup_redock)
    if not ok:
        raise RuntimeError("AutoGrid finished but the maps are not as expected: " + why)
    ranges = []
    for t in list(mod_docking_setup_redock.AD4_LIG_TYPES) + ["e", "d"]:
        _hdr, vals = mod_docking_setup_redock.read_map(f"{prefix}.{t}.map")
        ranges.append(f"{t} {vals.min():.3g} to {vals.max():.3g}")
    L(f"  {sid} map value ranges: " + " | ".join(ranges))
    rep.update({"reused": False,
                "box_center": " ".join("%.3f" % v for v in box["center"]),
                "box_size": " ".join("%.3f" % v for v in box["size"]),
                "npts": " ".join(map(str, npts)), "meeko_npts": " ".join(map(str, meeko_npts)),
                "map_extent_A": " ".join("%.3f" % v for v in ext), "receptor_types": " ".join(rec_types),
                "autogrid_seconds": "%.1f" % secs, "gpf_md5": mod_docking_setup_redock.md5(gpf_path),
                "autogrid_version_4.2.6_in_log": "4.2.6" in glg,
                "distance_dependent_dielectric_in_log": re.search(r"distance[- ]dependent", glg, re.I) is not None})
    L(f"  maps {sid[:44]:44s} types {' '.join(rec_types):14s} box {rep['box_size']} -> points "
      f"{rep['npts']} (Meeko gave {rep['meeko_npts']}) | AutoGrid {secs:5.1f} s", show=True)
    return prefix, rep


def section2():
    L = Log("docking_all_cases_section2_maps.txt")
    L("# ---- SECTION 2: AutoGrid maps, one set per receptor ----", show=True)
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')} | Python {platform.python_version()}",
      show=True)
    fails, ok_all = [], False
    try:
        mod_docking_setup_redock = load_script("mod_docking_setup_redock", "docking_setup_redock.py")
        if mod_docking_setup_redock.md5(mod_docking_setup_redock.VINA_EXE) != mod_docking_setup_redock.VINA_MD5:
            raise RuntimeError("the Vina program md5 has changed since it was recorded")
        if not os.path.exists(mod_docking_setup_redock.AUTOGRID_EXE):
            raise RuntimeError(f"autogrid4.exe not found at {mod_docking_setup_redock.AUTOGRID_EXE}")
        L(f"autogrid4.exe md5 {mod_docking_setup_redock.md5(mod_docking_setup_redock.AUTOGRID_EXE)} | map types "
          f"{' '.join(mod_docking_setup_redock.AD4_LIG_TYPES)} plus e and d | spacing {mod_docking_setup_redock.AD4_SPACING} A", show=True)
        P = build_plan(L, mod_docking_setup_redock)
        if P["problems"]:
            for p in P["problems"]:
                L(f"  PROBLEM  {p}", show=True)
            raise RuntimeError(f"{len(P['problems'])} input problem(s); section 1 lists them")
        if len(P["pairs"]) != N_PAIRS_EXPECTED:
            raise RuntimeError(f"the case table gives {len(P['pairs'])} pairs, not the "
                               f"{N_PAIRS_EXPECTED}")
        os.makedirs(MAPS_DIR, exist_ok=True)
        gpf_fn, argname = gpf_writer(L, mod_docking_setup_redock)
        kept = keep_csv(MAPS_CSV)
        if kept:
            L(f"earlier table kept as {os.path.basename(kept)}", show=True)
        L("", show=True)
        L(f"{len(P['rec_of'])} receptors, one map set each, on the primary box", show=True)
        rows, t0 = [], time.time()
        for i, (bid, r) in enumerate(sorted(P["rec_of"].items()), 1):
            try:
                _prefix, rep = make_maps_spread(r["structure_id"], r["pdbqt"], P["boxes"][bid]["primary_box"],
                                            gpf_fn, argname, L, mod_docking_setup_redock)
                rep["barrel_id"] = bid
            except Exception as e:
                rep = {"structure_id": r["structure_id"], "barrel_id": bid,
                       "error": (str(e).splitlines()[0][:300] if str(e) else repr(e))}
                fails.append(f"{r['structure_id']}: {rep['error']}")
                L(f"  maps {r['structure_id'][:44]:44s} ERROR: {rep['error']}", show=True)
                L(traceback.format_exc())
            rows.append(rep)
            if i % 10 == 0:
                print(f"  {i} of {len(P['rec_of'])} receptors done ({hms(time.time() - t0)})")
        cols = ["barrel_id", "structure_id", "reused", "box_center", "box_size", "npts", "meeko_npts",
                "map_extent_A", "receptor_types", "autogrid_seconds", "gpf_md5",
                "autogrid_version_4.2.6_in_log", "distance_dependent_dielectric_in_log", "error"]
        with open(MAPS_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
        built = [r for r in rows if r.get("reused") is False]
        reused = [r for r in rows if r.get("reused") is True]
        tg = [float(r["autogrid_seconds"]) for r in built if r.get("autogrid_seconds")]
        L("", show=True)
        L(f"map sets: {len(built)} built now, {len(reused)} reused, {len(fails)} failed", show=True)
        if tg:
            L(f"AutoGrid time per receptor {min(tg):.1f} to {max(tg):.1f} s, {sum(tg):.0f} s in all", show=True)
        du = sum(os.path.getsize(os.path.join(dp, fn)) for dp, _dn, fns in os.walk(MAPS_DIR) for fn in fns)
        L(f"maps on disk: {du / 2**30:.2f} GB under results/docking_work/all_cases/maps/", show=True)
        L(f"written: {os.path.relpath(MAPS_CSV, ROOT)} ({len(rows)} rows)", show=True)
        ok_all = not fails
    except Exception as e:
        L("ERROR in section 2: " + str(e), show=True)
        L(traceback.format_exc())
        fails.append(str(e))
    L("", show=True)
    L("SECTION 2 " + ("RAN WITHOUT ERRORS" if ok_all else
                      f"RAN WITH {len(fails)} PROBLEM(S): " + "; ".join(fails[:6])), show=True)
    L(f"full log: {L.path}", show=True)
    L("# ---- END OF SECTION 2 ----", show=True)
    L.close()
    return ok_all


# --------------------------------------------------------------------------
# Section 3: the runs
# --------------------------------------------------------------------------

def reusable(out_path, stdout_path, lig_names, mod_docking_setup_redock):
    """A finished run is reused only if its output file parses and matches the input ligand."""
    if not (os.path.exists(out_path) and os.path.exists(stdout_path)):
        return None
    try:
        with open(out_path, encoding="utf-8", errors="replace") as f:
            models = mod_docking_setup_redock.pdbqt_models(f.read())
    except Exception:
        return None
    if not models:
        return None
    for _sc, atoms_m in models:
        if [a[0] for a in atoms_m] != lig_names:
            return None
        if _sc is None:
            return None
    return models


def section3():
    L = Log("docking_all_cases_section3_docking.txt")
    L("# ---- SECTION 3: the docking runs over every case ----", show=True)
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')} | Python {platform.python_version()}",
      show=True)
    fails, ok_all = [], False
    try:
        mod_docking_setup_redock = load_script("mod_docking_setup_redock", "docking_setup_redock.py")
        if mod_docking_setup_redock.md5(mod_docking_setup_redock.VINA_EXE) != mod_docking_setup_redock.VINA_MD5:
            raise RuntimeError("the Vina program md5 has changed since it was recorded")
        L(f"Vina md5 {mod_docking_setup_redock.md5(mod_docking_setup_redock.VINA_EXE)} | threads {mod_docking_setup_redock.THREADS} | seeds {mod_docking_setup_redock.SEED1} and {mod_docking_setup_redock.SEED2}", show=True)
        P = build_plan(L, mod_docking_setup_redock)
        if P["problems"]:
            for p in P["problems"]:
                L(f"  PROBLEM  {p}", show=True)
            raise RuntimeError(f"{len(P['problems'])} input problem(s); section 1 lists them")
        if len(P["pairs"]) != N_PAIRS_EXPECTED:
            raise RuntimeError(f"the case table gives {len(P['pairs'])} pairs, not the "
                               f"{N_PAIRS_EXPECTED}")
        plan = P["plan"]
        seeds = {"SEED1": mod_docking_setup_redock.SEED1, "SEED2": mod_docking_setup_redock.SEED2}
        kept = keep_csv(ALL_CSV), keep_csv(PAIRS_CSV)
        if any(kept):
            L("earlier tables kept as " + ", ".join(os.path.basename(k) for k in kept if k), show=True)
        L("Work folders are left in place on purpose: a finished run is reused, not re-run, so this "
          "section can be started again after a freeze.", show=True)
        L("", show=True)
        L(f"{len(plan)} pairs x {len(RUNS)} runs = {len(plan) * len(RUNS)} runs. "
          f"Every score carries the label \"{POSE_LABEL}\".", show=True)
        L("", show=True)

        cols = ["pair_n", "barrel_id", "structure_id", "kind", "ligand_name", "ligand_stem", "case_rows",
                "run_id", "scoring", "exhaustiveness", "seed", "box", "pose_control",
                "top_score_kcal_mol", "n_poses", "all_scores", "score_range_over_poses",
                "top_pose_centroid_z_A", "top_pose_centroid_r_A", "pose_centroid_z_spread_A",
                "top_pose_atoms_in_box", "heavy_atoms", "seconds", "reused", "out_md5", "note"]
        rows, pair_rows = [], []
        n_reused = n_run = 0
        t_all = time.time()
        common_v = ["--num_modes", 9, "--energy_range", 3, "--spacing", 0.375,
                    "--cpu", mod_docking_setup_redock.THREADS, "--verbosity", 1]
        common_a = ["--num_modes", 9, "--energy_range", 3, "--cpu", mod_docking_setup_redock.THREADS, "--verbosity", 1]

        for p in plan:
            bid, lname, sid, stem = p["barrel_id"], p["ligand_name"], p["structure_id"], p["ligand_stem"]
            lig = P["lig_of"][lname]
            box = P["boxes"][bid]["primary_box"]
            wd = p["work_dir"]
            os.makedirs(wd, exist_ok=True)
            prefix = os.path.join(MAPS_DIR, sid, "r")
            t_pair = time.time()
            got = {}
            for rid, scoring, exh, seedkey in RUNS:
                seed = seeds[seedkey]
                row = dict.fromkeys(cols, "")
                row.update({"pair_n": p["n"], "barrel_id": bid, "structure_id": sid, "kind": p["kind"],
                            "ligand_name": lname, "ligand_stem": stem, "case_rows": p["case_rows"],
                            "run_id": rid, "scoring": scoring, "exhaustiveness": exh, "seed": seed,
                            "box": "primary_box", "pose_control": POSE_LABEL,
                            "heavy_atoms": lig["heavy"]})
                try:
                    out = os.path.join(wd, f"{rid}.pdbqt")
                    sop = os.path.join(wd, f"{rid}_stdout.txt")
                    models = reusable(out, sop, lig["names"], mod_docking_setup_redock)
                    if models is not None:
                        secs, was_reused = None, True
                        n_reused += 1
                    else:
                        if scoring == "ad4":
                            if not os.path.exists(prefix + ".e.map"):
                                raise RuntimeError(f"no map set for {sid}; run section 2 first")
                            args = ["--ligand", lig["pdbqt"], "--maps", prefix, "--scoring", "ad4",
                                    "--exhaustiveness", exh, "--seed", seed, "--out", out, *common_a]
                        else:
                            args = ["--receptor", P["rec_of"][bid]["pdbqt"], "--ligand", lig["pdbqt"],
                                    "--scoring", scoring, *mod_docking_setup_redock.box_args(box), "--exhaustiveness", exh,
                                    "--seed", seed, "--out", out, *common_v]
                        _so, secs = mod_docking_setup_redock.run_vina(args, sop)
                        n_run += 1
                        with open(out, encoding="utf-8") as f:
                            models = mod_docking_setup_redock.pdbqt_models(f.read())
                        if not models:
                            raise RuntimeError("no poses in the Vina output")
                        if [a[0] for a in models[0][1]] != lig["names"]:
                            raise RuntimeError("atom order in the Vina output differs from the input ligand")
                        was_reused = False
                    scores = [m[0] for m in models]
                    cz = [float(np.array([a[2] for a in m[1]]).mean(0)[2]) for m in models]
                    c0 = np.array([a[2] for a in models[0][1]]).mean(0)
                    P0 = np.array([a[2] for a in models[0][1]])
                    inbox = int(mod_docking_setup_redock.inside(P0, box).sum()) if hasattr(mod_docking_setup_redock, "inside") else ""
                    row.update({"top_score_kcal_mol": "%.3f" % scores[0], "n_poses": len(models),
                                "all_scores": " ".join("%.2f" % s for s in scores),
                                "score_range_over_poses": "%.3f" % (max(scores) - min(scores)),
                                "top_pose_centroid_z_A": "%.3f" % c0[2],
                                "top_pose_centroid_r_A": "%.3f" % float(np.hypot(c0[0], c0[1])),
                                "pose_centroid_z_spread_A": "%.3f" % (max(cz) - min(cz)),
                                "top_pose_atoms_in_box": inbox,
                                "seconds": "" if secs is None else "%.1f" % secs,
                                "reused": was_reused, "out_md5": mod_docking_setup_redock.md5(out)})
                    got[rid] = row
                except Exception as e:
                    row["note"] = "ERROR: " + (str(e).splitlines()[0][:200] if str(e) else repr(e))
                    fails.append(f"{bid} {lname} {rid}: {row['note']}")
                    L(f"  pair {p['n']:3d} {bid[:30]:30s} {lname[:26]:26s} {rid:8s} {row['note']}", show=True)
                    L(traceback.format_exc())
                rows.append(row)
                L(f"    pair {p['n']:3d} {bid[:34]:34s} {lname[:26]:26s} {rid:8s} "
                  f"top {row['top_score_kcal_mol']:>8s} | poses {str(row['n_poses']):>2s} | "
                  f"centroid z {row['top_pose_centroid_z_A']:>8s} | "
                  f"{'reused' if row['reused'] is True else (row['seconds'] + ' s')}")

            fam = [float(got[r]["top_score_kcal_mol"]) for r in VINA_FAMILY if r in got]
            pr = {"pair_n": p["n"], "barrel_id": bid, "structure_id": sid, "kind": p["kind"],
                  "ligand_name": lname, "ligand_stem": stem, "case_rows": p["case_rows"],
                  "pose_control": POSE_LABEL,
                  "P1_vina_kcal_mol": got["DOCK"]["top_score_kcal_mol"] if "DOCK" in got else "",
                  "P1_V_vinardo_kcal_mol": got["vinardo"]["top_score_kcal_mol"] if "vinardo" in got else "",
                  "ad4_kcal_mol": got["ad4"]["top_score_kcal_mol"] if "ad4" in got else "",
                  "repeat_kcal_mol": got["repeat"]["top_score_kcal_mol"] if "repeat" in got else "",
                  "seed2_kcal_mol": got["seed2"]["top_score_kcal_mol"] if "seed2" in got else "",
                  "exh8_kcal_mol": got["exh8"]["top_score_kcal_mol"] if "exh8" in got else "",
                  "exh64_kcal_mol": got["exh64"]["top_score_kcal_mol"] if "exh64" in got else "",
                  "vina_family_range_kcal_mol": "%.3f" % (max(fam) - min(fam)) if len(fam) > 1 else "",
                  "repeat_identical_file": (got["DOCK"]["out_md5"] == got["repeat"]["out_md5"])
                                            if ("DOCK" in got and "repeat" in got) else "",
                  "runs_done": len(got), "runs_failed": len(RUNS) - len(got),
                  "pair_seconds": "%.1f" % (time.time() - t_pair)}
            pair_rows.append(pr)
            done, left = p["n"], len(plan) - p["n"]
            el = time.time() - t_all
            print(f"[{done:3d}/{len(plan)}] {bid[:34]:34s} {lname[:24]:24s} "
                  f"DOCK {pr['P1_vina_kcal_mol']:>7s}  DOCKVDO {pr['P1_V_vinardo_kcal_mol']:>7s}  "
                  f"ad4 {pr['ad4_kcal_mol']:>7s}  spread {pr['vina_family_range_kcal_mol']:>6s}  "
                  f"{pr['pair_seconds']:>6s} s | elapsed {hms(el)}"
                  + (f", about {hms(el / done * left)} left" if done else ""))
            # the two tables are rewritten after every pair, so a freeze never loses finished work
            with open(ALL_CSV, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
            pcols = list(pair_rows[0].keys())
            with open(PAIRS_CSV, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=pcols, extrasaction="ignore"); w.writeheader(); w.writerows(pair_rows)

        L("", show=True)
        L(f"runs: {n_run} run now, {n_reused} reused from an earlier run of this section, "
          f"{len(fails)} failed", show=True)
        L(f"wall time {hms(time.time() - t_all)}", show=True)
        sec = [float(r["seconds"]) for r in rows if r["seconds"]]
        if sec:
            L(f"time per run {min(sec):.1f} to {max(sec):.1f} s", show=True)
        ps = [float(r["pair_seconds"]) for r in pair_rows if r["pair_seconds"]]
        if ps:
            L(f"time per pair {min(ps):.1f} to {max(ps):.1f} s, mean {sum(ps) / len(ps):.1f} s", show=True)
        L(f"written: {os.path.relpath(ALL_CSV, ROOT)} ({len(rows)} rows), "
          f"{os.path.relpath(PAIRS_CSV, ROOT)} ({len(pair_rows)} rows), "
          f"results/docking_work/all_cases/", show=True)
        ok_all = not fails
    except Exception as e:
        L("ERROR in section 3: " + str(e), show=True)
        L(traceback.format_exc())
        fails.append(str(e))
    L("", show=True)
    L("SECTION 3 " + ("RAN WITHOUT ERRORS" if ok_all else
                      f"RAN WITH {len(fails)} PROBLEM(S): " + "; ".join(fails[:6])), show=True)
    L(f"full log: {L.path}", show=True)
    L("# ---- END OF SECTION 3 ----", show=True)
    L.close()
    return ok_all


# --------------------------------------------------------------------------
# Section 4: checks on what section 3 wrote
# --------------------------------------------------------------------------

def section4():
    L = Log("docking_all_cases_section4_checks.txt")
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')}", show=True)
    fails, ok_all, summ = [], False, []
    def check(label, ok, detail=""):
        L(f"  {label:62s} {'PASS' if ok else 'FAIL'}  {detail}", show=True)
        if not ok:
            fails.append(label)
        return ok
    try:
        mod_docking_setup_redock = load_script("mod_docking_setup_redock", "docking_setup_redock.py")
        with open(ALL_CSV, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        with open(PAIRS_CSV, encoding="utf-8", newline="") as f:
            prs = list(csv.DictReader(f))
        L(f"read {os.path.relpath(ALL_CSV, ROOT)} ({len(rows)} rows) and "
          f"{os.path.relpath(PAIRS_CSV, ROOT)} ({len(prs)} rows)", show=True)

        # ---- 1. completeness ----
        L("", show=True); L("Completeness", show=True)
        check("pairs in the table", len(prs) == N_PAIRS_EXPECTED, f"{len(prs)} of {N_PAIRS_EXPECTED}")
        check("runs in the table", len(rows) == N_PAIRS_EXPECTED * len(RUNS),
              f"{len(rows)} of {N_PAIRS_EXPECTED * len(RUNS)}")
        scored = [r for r in rows if r["top_score_kcal_mol"]]
        check("every run has a score", len(scored) == len(rows), f"{len(scored)} of {len(rows)}")
        check("every score carries the failed-pose-control label",
              all(r["pose_control"] == POSE_LABEL for r in rows))
        summ += [("pairs", len(prs)), ("runs", len(rows)), ("runs_with_a_score", len(scored))]

        pass; pass
        ident = [p for p in prs if p["repeat_identical_file"] == "True"]
        d = [abs(float(p["P1_vina_kcal_mol"]) - float(p["repeat_kcal_mol"]))
             for p in prs if p["P1_vina_kcal_mol"] and p["repeat_kcal_mol"]]
        L(f"  output file identical in {len(ident)} of {len(prs)} pairs", show=True)
        if d:
            L(f"  largest difference in the top score {max(d):.3f} kcal/mol, "
              f"{sum(1 for v in d if v > 0.0005)} pairs differ at all", show=True)
        summ += [("repeat_identical_pairs", len(ident)),
                 ("repeat_max_abs_difference_kcal_mol", "%.3f" % max(d) if d else "")]

        pass; pass
        sp = sorted(float(p["vina_family_range_kcal_mol"]) for p in prs if p["vina_family_range_kcal_mol"])
        if sp:
            q = lambda f: sp[min(len(sp) - 1, int(f * (len(sp) - 1)))]
            L(f"  range of the top score over the six runs, per pair: "
              f"min {sp[0]:.3f}, lower quartile {q(0.25):.3f}, median {q(0.5):.3f}, "
              f"upper quartile {q(0.75):.3f}, max {sp[-1]:.3f} kcal/mol", show=True)
            L(f"  pairs where the six runs agree within 0.1 kcal/mol: {sum(1 for v in sp if v <= 0.1)} of {len(sp)}",
              show=True)
            summ += [("vina_family_range_median_kcal_mol", "%.3f" % q(0.5)),
                     ("vina_family_range_max_kcal_mol", "%.3f" % sp[-1])]

        pass; pass
        c1 = {}
        if os.path.exists(os.path.join(ROOT, "results", "redock.csv")):
            with open(os.path.join(ROOT, "results", "redock.csv"), encoding="utf-8", newline="") as f:
                c1 = {r["run_id"]: r for r in csv.DictReader(f)}
        xd = c1.get("crossdock_4PN9")
        mine = [r for r in rows if r["structure_id"] == "4PN9" and r["ligand_stem"] == "farnesol"
                and r["run_id"] == "DOCK"]
        if xd and mine:
            same_md5 = xd["out_md5"] == mine[0]["out_md5"]
            same_sc = abs(float(xd["top_score_kcal_mol"]) - float(mine[0]["top_score_kcal_mol"])) < 0.0005
            check("4PN9 + farnesol reproduces the stored cross-dock exactly", same_md5 and same_sc,
                  f"the stored run {xd['top_score_kcal_mol']} kcal/mol, here {mine[0]['top_score_kcal_mol']}, "
                  f"same output file: {same_md5}")
            summ.append(("k1_crossdock_reproduced", bool(same_md5 and same_sc)))
        else:
            summ.append(("k1_crossdock_reproduced", "not applicable"))

        # ---- 5. did the top pose stay inside the primary box ----
        L("", show=True); L("Top pose inside the primary box", show=True)
        inb = [r for r in rows if r["top_pose_atoms_in_box"] not in ("", None)]
        if inb:
            whole = [r for r in inb if int(r["top_pose_atoms_in_box"]) == int(r["heavy_atoms"])]
            L(f"  top pose wholly inside the box in {len(whole)} of {len(inb)} runs", show=True)
            for r in inb:
                if int(r["top_pose_atoms_in_box"]) != int(r["heavy_atoms"]):
                    L(f"    {r['structure_id']} {r['ligand_name']} {r['run_id']}: "
                      f"{r['top_pose_atoms_in_box']} of {r['heavy_atoms']} atoms inside")
            summ.append(("top_pose_wholly_in_box_runs", f"{len(whole)} of {len(inb)}"))

        # ---- 6. errors ----
        L("", show=True); L("Errors", show=True)
        errs = [r for r in rows if r["note"]]
        L(f"  {len(errs)} runs carry an error note", show=True)
        for r in errs[:20]:
            L(f"    {r['structure_id']} {r['ligand_name']} {r['run_id']}: {r['note']}", show=True)
        summ.append(("runs_with_an_error", len(errs)))

        with open(SUMM_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["quantity", "value"]); w.writerows(summ)
        L("", show=True)
        L(f"written: {os.path.relpath(SUMM_CSV, ROOT)} ({len(summ)} rows)", show=True)
        ok_all = not fails
    except Exception as e:
        L("ERROR in section 4: " + str(e), show=True)
        L(traceback.format_exc())
        fails.append(str(e))
    L("", show=True)
    L("SECTION 4 " + ("ALL PASS" if ok_all else f"WITH {len(fails)} PROBLEM(S): " + "; ".join(fails[:6])),
      show=True)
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
        print("usage: python scripts\\docking_all_cases.py [section numbers 1 to 4]")
        sys.exit(2)
    done = {}
    for k in want:
        done[k] = SECTIONS[k]()
        print()
        if k in (1, 2) and not done[k]:
            print(f"Section {k} did not pass, so no later section was run. "
                  f"Nothing was docked past this point.")
            break
    print("SCRIPT 17 FINISHED | " + " | ".join(f"section {k} {'ok' if v else 'PROBLEM'}" for k, v in done.items()))
