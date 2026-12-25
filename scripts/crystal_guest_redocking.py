"""Find other bound molecules in the crystal structures and re-dock those inside a lumen.

Run from the repository root:  python scripts/crystal_guest_redocking.py
"""
import os, sys, csv, json, math, time, datetime, platform, traceback, hashlib
import importlib.util
import urllib.request
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW  = os.path.join(ROOT, "data", "structures", "pdb_raw")
RES  = os.path.join(ROOT, "results")
WORK = os.path.join(RES, "docking_work", "crystal_guests")
GLIG = os.path.join(ROOT, "data", "docking_inputs", "guest_ligands")
CCD  = os.path.join(ROOT, "data", "ccd")

SEARCH_SET = ["3R4A", "4DZL", "4PN8", "4PN9", "4PNA", "4PNB", "6EIK", "6EIZ",
              "6G65", "6G66", "6G67", "7A1T", "7BAS", "7BAT", "7BAU", "7BAW",
              "7BIM", "7NFF", "7NFG", "7NFI", "7NFJ", "7NFM", "8QAA", "8QAB",
              "8QAC", "8QAD", "8QAE", "8QAF", "8QAG", "8QAH", "8QAI", "8QKD",
              "9F5A"]

ADDITIVES = {
    # polyols and cryoprotectants
    "GOL": "glycerol", "EDO": "1,2-ethanediol", "PGO": "s-1,2-propanediol",
    "PGR": "r-1,2-propanediol", "PDO": "1,3-propanediol", "BU3": "(r,r)-2,3-butanediol",
    "MPD": "(4s)-2-methyl-2,4-pentanediol", "MRD": "(4r)-2-methyl-2,4-pentanediol",
    "TRT": "fragment of triacetyl-glycerol", "ETE": "3,6,9,12-tetraoxatetradecane-1,14-diol",
    # polyethylene glycols and ethers
    "PEG": "di(hydroxyethyl)ether", "PG4": "tetraethylene glycol",
    "PGE": "triethylene glycol", "1PE": "pentaethylene glycol",
    "2PE": "nonaethylene glycol", "P6G": "hexaethylene glycol",
    "PE4": "poly(ethylene glycol) fragment", "PE8": "octaethylene glycol",
    "PE3": "3,6,9,12,15-pentaoxaheptadecane", "7PE": "peg fragment",
    "12P": "dodecaethylene glycol", "15P": "poly(ethylene glycol) fragment",
    "XPE": "peg fragment", "M2M": "1-methoxy-2-(2-methoxyethoxy)ethane",
    "TOE": "2-(2-ethoxyethoxy)ethanol", "DIO": "1,4-diethylene dioxide",
    "DOX": "dioxane", "MOH": "methanol", "EOH": "ethanol", "IPA": "isopropyl alcohol",
    # buffers
    "TRS": "tris buffer", "EPE": "hepes", "MES": "mes buffer", "MPO": "mops buffer",
    "PIN": "pipes buffer", "BTB": "bis-tris buffer", "BIS": "bis-tris propane",
    "CAC": "cacodylate ion", "IMD": "imidazole", "EEE": "ethyl acetate",
    "ACT": "acetate ion", "ACY": "acetic acid", "FMT": "formic acid",
    "CIT": "citric acid", "FLC": "citrate anion", "TLA": "l(+)-tartaric acid",
    "TAR": "d(-)-tartaric acid", "MLI": "malonate ion", "MLA": "malonic acid",
    "SIN": "succinic acid", "SUC": "sucrose", "GLC": "glucose", "TAM": "tris(hydroxyethyl)aminomethane",
    # polyatomic counter-ions and small inorganics
    "SO4": "sulfate ion", "PO4": "phosphate ion", "2HP": "dihydrogen phosphate",
    "NO3": "nitrate ion", "SCN": "thiocyanate ion", "AZI": "azide ion",
    "CO3": "carbonate ion", "NH4": "ammonium ion", "BR3": "tribromide",
    "PER": "perchlorate", "WO4": "tungstate", "MOO": "molybdate",
    # reducing agents, detergents and other common drop components
    "BME": "beta-mercaptoethanol", "DTT": "dithiothreitol", "DTU": "dithiothreitol",
    "DTV": "dithiothreitol", "TCE": "tris(2-carboxyethyl)phosphine",
    "DMS": "dimethyl sulfoxide", "URE": "urea", "GAI": "guanidine",
    "BOG": "beta-octylglucoside", "LDA": "lauryl dimethylamine-n-oxide",
    "SPD": "spermidine", "SPM": "spermine", "EDT": "edta", "EDO2": "unused",
}
ADDITIVES.pop("EDO2")

PROBE_A   = 1.4
PASS_A    = 2.0
BORDERLINE_A = 1.0   # how near the cut a guest is named borderline in the log
REDOCK_RMSD   = 9.730
REDOCK_COPY   = "C"
CCD_URLS  = ["https://files.rcsb.org/ligands/download/{R}.cif",
             "https://www.ebi.ac.uk/pdbe/static/files/pdbechem_v2/{R}.cif"]
LOGDIR    = os.path.join(RES, "logs")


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


def load_script(fn, name):
    path = os.path.join(ROOT, "scripts", fn)
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m, hashlib.md5(open(path, "rb").read()).hexdigest()


def sha256_of_additives():
    txt = "\n".join(f"{k}\t{ADDITIVES[k]}" for k in sorted(ADDITIVES))
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------
# mmCIF reading: the file's own entity types, no structure-level heuristics
# --------------------------------------------------------------------------
def nonpolymer_components(path):
    import gemmi
    doc = gemmi.cif.read(path)
    block = doc.sole_block()
    etype, edesc = {}, {}
    for row in block.find("_entity.", ["id", "type", "?pdbx_description"]):
        etype[row.str(0)] = row.str(1).lower()
        edesc[row.str(0)] = row.str(2) if len(row) > 2 and row.has(2) else ""
    tags = ["group_PDB", "label_atom_id", "label_comp_id", "label_asym_id",
            "label_entity_id", "type_symbol", "Cartn_x", "Cartn_y", "Cartn_z",
            "label_alt_id"]
    inst, seen = {}, set()
    for row in block.find("_atom_site.", tags):
        comp, asym, eid = row.str(2), row.str(3), row.str(4)
        el, alt, atom = row.str(5).upper(), row.str(9), row.str(1)
        if el in ("H", "D"):
            continue
        if alt not in (".", "?", "", "A"):
            continue
        key = (asym, comp)
        if (asym, comp, atom) in seen:
            continue
        seen.add((asym, comp, atom))
        d = inst.setdefault(key, {"comp": comp, "asym": asym, "entity_id": eid,
                                  "entity_type": etype.get(eid, "unknown"),
                                  "description": edesc.get(eid, ""),
                                  "xyz": [], "elements": []})
        d["xyz"].append([float(row.str(6)), float(row.str(7)), float(row.str(8))])
        d["elements"].append(el)
    out = []
    for key in sorted(inst):
        d = inst[key]
        d["xyz"] = np.array(d["xyz"], float)
        d["n_heavy"] = len(d["elements"])
        out.append(d)
    return out


def classify_guest(centroid, axis, cpoint, window, prof_s, prof_r):
    v = np.asarray(centroid, float) - np.asarray(cpoint, float)
    ax = np.asarray(axis, float); ax = ax / np.linalg.norm(ax)
    s = float(v @ ax)
    radial = float(np.linalg.norm(v - s * ax))
    w0, w1 = window
    in_window = (s >= w0) and (s <= w1)
    local = float(np.interp(s, prof_s, prof_r)) if len(prof_s) else float("nan")
    margin = (local + PROBE_A) - radial          # >= 0 means inside the tube
    return bool(in_window and margin >= 0.0), s, radial, local, margin


# --------------------------------------------------------------------------
# Section 1: planted-answer checks of the new code
# --------------------------------------------------------------------------
def section1():
    L = Log("crystal_guest_redocking_section1_planted_checks.txt")
    L("# ---- SECTION 1: planted-answer checks ----", show=True)
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')} | Python {platform.python_version()}", show=True)
    fails = []

    def check(name, got, want, tol=None):
        if tol is None:
            ok = (got == want)
        else:
            ok = abs(float(got) - float(want)) <= tol
        L(f"  {'PASS' if ok else 'FAIL'}  {name}: got {got!r}, expected {want!r}"
          + (f" (tolerance {tol})" if tol is not None else ""), show=not ok)
        if not ok:
            fails.append(name)
        return ok

    L(f"    {len(ADDITIVES)} components, sha256 {sha256_of_additives()}", show=True)
    check("P1a additive codes are unique", len(set(ADDITIVES)), len(ADDITIVES))
    check("P1b no additive code is longer than five characters",
          max(len(k) for k in ADDITIVES) <= 5, True)
    forbidden = {"FOF", "DPH", "NRD", "PRO", "RET", "PLM", "FPP", "BCR", "C07", "MO1"}
    check("P1c no project ligand component code is on the additive list",
          sorted(set(ADDITIVES) & forbidden), [])
    check("P1d no monatomic ion code is on the additive list",
          sorted(set(ADDITIVES) & {"NA", "CL", "K", "MG", "CA", "ZN", "CD", "BR", "IOD", "F"}), [])

    ax, cp = np.array([0.0, 0.0, 1.0]), np.array([10.0, 20.0, 30.0])
    prof_s = np.linspace(-20.0, 20.0, 161)
    prof_r = np.full_like(prof_s, 3.0)
    lum, s, rad, loc, marg = classify_guest(cp + np.array([2.0, 0.0, 5.0]), ax, cp,
                                            (-15.0, 15.0), prof_s, prof_r)
    check("P2a axial coordinate of a planted point", round(s, 6), 5.0, 1e-9)
    check("P2b radial distance of a planted point", round(rad, 6), 2.0, 1e-9)
    check("P2c local radius read off a flat profile", round(loc, 6), 3.0, 1e-9)
    check("P2d a point 2.0 A out in a 3.0 A tube is lumen-located", lum, True)
    lum2, _, rad2, _, _ = classify_guest(cp + np.array([4.5, 0.0, 5.0]), ax, cp,
                                         (-15.0, 15.0), prof_s, prof_r)
    check("P2e a point 4.5 A out (3.0 + 1.4 = 4.4) is surface-located", lum2, False)
    lum3, _, _, _, _ = classify_guest(cp + np.array([0.0, 0.0, 18.0]), ax, cp,
                                      (-15.0, 15.0), prof_s, prof_r)
    check("P2f a point on the axis but outside the window is surface-located", lum3, False)
    # the probe is applied, not assumed: 4.3 in is inside, 4.5 is not
    lum4, _, _, _, _ = classify_guest(cp + np.array([4.3, 0.0, 0.0]), ax, cp,
                                      (-15.0, 15.0), prof_s, prof_r)
    check("P2g the 1.4 A water probe is applied", lum4, True)
    # the frame is used, not the raw coordinate: a tilted axis gives the same answer
    ax2 = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)
    lum5, s5, rad5, _, _ = classify_guest(cp + 5.0 * ax2 + 2.0 * np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0),
                                          ax2, cp, (-15.0, 15.0), prof_s, prof_r)
    check("P2h a tilted axis gives the same s", round(s5, 6), 5.0, 1e-6)
    check("P2i a tilted axis gives the same radial distance", round(rad5, 6), 2.0, 1e-6)

    p7 = os.path.join(RAW, "7A1T-assembly1.cif.gz")
    comps7 = nonpolymer_components(p7)
    bf = [c for c in comps7 if c["comp"] == "4BF"]
    check("P3a 7A1T holds 4-bromophenylalanine components", len(bf) > 0, True)
    check("P3b every 4BF in 7A1T is inside a polymer entity",
          sorted({c["entity_type"] for c in bf}), ["polymer"])
    check("P3c therefore no 4BF is a candidate guest",
          [c["comp"] for c in comps7 if c["entity_type"] == "non-polymer" and c["comp"] == "4BF"], [])
    p4 = os.path.join(RAW, "4DZL-assembly1.cif.gz")
    phi = [c for c in nonpolymer_components(p4) if c["comp"] == "PHI"]
    check("P3d 4DZL's 4-iodophenylalanine is inside a polymer entity too",
          sorted({c["entity_type"] for c in phi}) or ["(none found)"], ["polymer"])

    mono = [c for c in comps7 if c["entity_type"] == "non-polymer" and c["n_heavy"] == 1]
    check("P4a a one-heavy-atom component is monatomic", all(len(c["elements"]) == 1 for c in mono), True)

    mod_lumen_profiles, s07md5 = load_script("lumen_profiles.py", "mod_lumen_profiles")
    L(f"    lumen_profiles imported, md5 {s07md5}", show=True)
    with open(os.path.join(RES, "lumen_summary.csv"), encoding="utf-8") as f:
        lum_sum = {r["structure_id"]: r for r in csv.DictReader(f)}
    g = mod_lumen_profiles.lumen_helices(os.path.join(RAW, "6EIZ-assembly1.cif.gz"))
    w0, w1 = g["window"]
    check("P5a 6EIZ window low matches results/lumen_summary.csv",
          round(w0, 2), round(float(lum_sum["6EIZ"]["window_lo_A"]), 2), 0.011)
    check("P5b 6EIZ window high matches results/lumen_summary.csv",
          round(w1, 2), round(float(lum_sum["6EIZ"]["window_hi_A"]), 2), 0.011)

    mod_docking_setup_redock, s09md5 = load_script("docking_setup_redock.py", "mod_docking_setup_redock")
    L(f"    docking_setup_redock imported, md5 {s09md5}", show=True)
    with open(os.path.join(ROOT, "data", "docking_inputs", "receptors", "6EIZ_box.json"),
              encoding="utf-8") as f:
        box6 = json.load(f)
    boxes = {"6EIZ": box6}
    Lq = Log("crystal_guest_redocking_section1_c1_reference_rebuild.txt")
    try:
        c = mod_docking_setup_redock.redock_reference(Lq, boxes)
    finally:
        Lq.close()
    with open(os.path.join(RES, "docking_work", "REDOCK", "primary.pdbqt"), encoding="utf-8") as f:
        models = mod_docking_setup_redock.pdbqt_models(f.read())
    (r_top, ci), nmatch = mod_docking_setup_redock.sym_rmsd(np.array([x for _n, _t, x in models[0][1]]),
                                       c["lig_map"], c["lig_heavy"],
                                       c["ref_heavy"], c["copies"])
    L(f"    graph automorphisms {nmatch}, helix copies {len(c['copies'])}", show=True)
    check("P6a REDOCK top-pose RMSD", round(r_top, 3), REDOCK_RMSD, 0.0011)
    check("P6b REDOCK top-pose copy", c["chains6"][ci], REDOCK_COPY)

    L("", show=True)
    L("SECTION 1 RESULT: " + ("ALL PASS" if not fails else
                              f"{len(fails)} FAIL(s): " + "; ".join(fails)), show=True)
    L(f"full log: {L.path}", show=True)
    L("# ---- END OF SECTION 1 ----", show=True)
    L.close()
    return not fails


# --------------------------------------------------------------------------
# Section 2: the unfiltered hit list
# --------------------------------------------------------------------------
HIT_COLS = ["structure_id", "file", "md5", "md5_matches_B1", "label_asym_id",
            "component", "entity_id", "entity_type", "description", "n_heavy_atoms",
            "elements", "is_polymer", "is_water", "is_monatomic", "is_listed_additive",
            "additive_name", "candidate_guest", "excluded_because"]


def section2():
    L = Log("crystal_guest_redocking_section2_unfiltered_hits.txt")
    L("# ---- SECTION 2: the unfiltered hit list ----", show=True)
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')}", show=True)
    L("Every non-polymer component in every one of the 33 files, before any filter.", show=True)
    L(f"additive list: {len(ADDITIVES)} components, sha256 {sha256_of_additives()}", show=True)
    with open(os.path.join(RES, "lumen_summary.csv"), encoding="utf-8") as f:
        lum_sum = {r["structure_id"]: r for r in csv.DictReader(f)}
    rows, bad_md5 = [], []
    for sid in SEARCH_SET:
        path = os.path.join(RAW, f"{sid}-assembly1.cif.gz")
        if not os.path.exists(path):
            raise SystemExit(f"STOP: {sid} is named and is not on disk")
        m = hashlib.md5(open(path, "rb").read()).hexdigest()
        want = (lum_sum.get(sid) or {}).get("md5", "")
        ok = (m == want)
        if not ok:
            bad_md5.append(sid)
        comps = nonpolymer_components(path)
        kept = [c for c in comps if c["entity_type"] != "polymer"]
        for c in kept:
            comp = c["comp"]
            is_water = (c["entity_type"] == "water") or comp in ("HOH", "DOD")
            is_mono = (c["n_heavy"] == 1)
            is_add = comp in ADDITIVES
            why = ("water" if is_water else
                   "monatomic ion" if is_mono else
                   "crystallisation additive on the fixed list" if is_add else "")
            rows.append({
                "structure_id": sid, "file": os.path.relpath(path, ROOT).replace("/", "\\"),
                "md5": m, "md5_matches_B1": ok, "label_asym_id": c["asym"],
                "component": comp, "entity_id": c["entity_id"], "entity_type": c["entity_type"],
                "description": c["description"], "n_heavy_atoms": c["n_heavy"],
                "elements": " ".join(sorted(set(c["elements"]))),
                "is_polymer": False, "is_water": is_water, "is_monatomic": is_mono,
                "is_listed_additive": is_add, "additive_name": ADDITIVES.get(comp, ""),
                "candidate_guest": not (is_water or is_mono or is_add),
                "excluded_because": why})
        npoly = sum(1 for c in comps if c["entity_type"] == "polymer")
        L(f"  {sid}  md5 {'ok' if ok else 'CHANGED'} | polymer components {npoly:4d} | "
          f"non-polymer instances {len(kept):3d} | "
          f"{' '.join(sorted({c['comp'] for c in kept})) or '(none)'}", show=True)
    out = os.path.join(RES, "crystal_guest_hits_unfiltered.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HIT_COLS); w.writeheader(); w.writerows(rows)
    cand = [r for r in rows if r["candidate_guest"]]
    L("", show=True)
    L(f"non-polymer instances in all 33 files: {len(rows)}", show=True)
    L(f"  water                     {sum(1 for r in rows if r['is_water'])}", show=True)
    L(f"  monatomic ions            {sum(1 for r in rows if r['is_monatomic'] and not r['is_water'])}", show=True)
    L(f"  listed additives          {sum(1 for r in rows if r['is_listed_additive'])}", show=True)
    L(f"  CANDIDATE GUESTS          {len(cand)}", show=True)
    for r in cand:
        L(f"      {r['structure_id']} {r['component']:5s} chain {r['label_asym_id']:3s} "
          f"{r['n_heavy_atoms']:3d} heavy atoms  {r['description']}", show=True)
    if bad_md5:
        raise SystemExit(f"STOP: md5 changed since it was recorded for {', '.join(bad_md5)}")
    L(f"written: {os.path.relpath(out, ROOT)}", show=True)
    L(f"full log: {L.path}", show=True)
    L("# ---- END OF SECTION 2 ----", show=True)
    L.close()
    return rows, cand


# --------------------------------------------------------------------------
# Section 3: the candidate-guest filter and the lumen-or-surface classification
# --------------------------------------------------------------------------
CLS_COLS = ["structure_id", "barrel_id", "role", "label_asym_id", "component",
            "description", "n_heavy_atoms", "elements",
            "centroid_x_A", "centroid_y_A", "centroid_z_A",
            "s_A", "radial_A", "window_lo_A", "window_hi_A", "inside_window",
            "local_HOLE_radius_A", "probe_A", "margin_A", "location",
            "borderline", "re_docked", "not_docked_because"]


def section3(cand):
    L = Log("crystal_guest_redocking_section3_classification.txt")
    L("# ---- SECTION 3: lumen or surface ----", show=True)
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')}", show=True)
    L(f"its radial distance from the helix-fit axis is at or below the local HOLE radius + {PROBE_A} A.", show=True)
    L("STATED COST: a long molecule lying partly in and partly out is judged on its centroid alone.", show=True)
    mod_lumen_profiles, s07md5 = load_script("lumen_profiles.py", "mod_lumen_profiles")
    with open(os.path.join(RES, "lumen_summary.csv"), encoding="utf-8") as f:
        lum_sum = {r["structure_id"]: r for r in csv.DictReader(f)}
    prof = {}
    with open(os.path.join(RES, "lumen_profiles.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            prof.setdefault(r["structure_id"], ([], []))
            prof[r["structure_id"]][0].append(float(r["s_A"]))
            prof[r["structure_id"]][1].append(float(r["radius_A"]))
    rows = []
    by_structure = {}
    for r in cand:
        by_structure.setdefault(r["structure_id"], []).append(r)
    if not cand:
        pass
    for sid in [s for s in SEARCH_SET if s in by_structure]:
        path = os.path.join(RAW, f"{sid}-assembly1.cif.gz")
        g = mod_lumen_profiles.lumen_helices(path)
        w0, w1 = g["window"]
        ref = lum_sum.get(sid, {})
        if ref:
            if abs(float(ref["window_lo_A"]) - w0) > 0.011 or abs(float(ref["window_hi_A"]) - w1) > 0.011:
                raise SystemExit(f"STOP: {sid} window differs from results/lumen_summary.csv")
        ps, pr = prof.get(sid, ([], []))
        order = np.argsort(ps)
        ps, pr = np.array(ps)[order], np.array(pr)[order]
        comps = {(c["asym"], c["comp"]): c for c in nonpolymer_components(path)}
        for hit in by_structure[sid]:
            c = comps[(hit["label_asym_id"], hit["component"])]
            cen = c["xyz"].mean(0)
            lum, s, radial, local, margin = classify_guest(cen, g["axis"], g["cpoint"], (w0, w1), ps, pr)
            border = abs(margin) <= BORDERLINE_A or min(abs(s - w0), abs(s - w1)) <= BORDERLINE_A
            rows.append({
                "structure_id": sid, "barrel_id": ref.get("barrel_id", ""), "role": ref.get("role", ""),
                "label_asym_id": c["asym"], "component": c["comp"], "description": c["description"],
                "n_heavy_atoms": c["n_heavy"], "elements": " ".join(sorted(set(c["elements"]))),
                "centroid_x_A": "%.3f" % cen[0], "centroid_y_A": "%.3f" % cen[1],
                "centroid_z_A": "%.3f" % cen[2], "s_A": "%.3f" % s, "radial_A": "%.3f" % radial,
                "window_lo_A": "%.2f" % w0, "window_hi_A": "%.2f" % w1,
                "inside_window": bool(w0 <= s <= w1),
                "local_HOLE_radius_A": "%.3f" % local, "probe_A": PROBE_A,
                "margin_A": "%.3f" % margin,
                "location": "lumen" if lum else "surface",
                "borderline": border, "re_docked": lum,
                "not_docked_because": "" if lum else "surface-located"})
            L(f"  {sid} {c['comp']:5s} chain {c['asym']:3s} | heavy {c['n_heavy']:3d} | "
              f"s {s:+8.3f} (window {w0:+7.2f} to {w1:+7.2f}) | radial {radial:7.3f} | "
              f"local r {local:6.3f} | margin {margin:+7.3f} | "
              f"{'LUMEN' if lum else 'surface'}{'  BORDERLINE' if border else ''}", show=True)
    out = os.path.join(RES, "crystal_guest_guests.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CLS_COLS); w.writeheader(); w.writerows(rows)
    inlum = [r for r in rows if r["location"] == "lumen"]
    L("", show=True)
    L(f"candidate guests {len(rows)} | lumen-located {len(inlum)} | surface-located {len(rows) - len(inlum)}", show=True)
    for r in [x for x in rows if x["borderline"]]:
        L(f"  BORDERLINE, named as requires: {r['structure_id']} {r['component']} "
          f"margin {r['margin_A']} A, s {r['s_A']} A", show=True)
    L(f"written: {os.path.relpath(out, ROOT)}", show=True)
    L(f"full log: {L.path}", show=True)
    L("# ---- END OF SECTION 3 ----", show=True)
    L.close()
    return rows, inlum


# --------------------------------------------------------------------------
# Section 4: inputs for the lumen-located guests
# --------------------------------------------------------------------------
def fetch_ccd(comp, L):
    os.makedirs(CCD, exist_ok=True)
    dest = os.path.join(CCD, f"{comp}.cif")
    meta = os.path.join(CCD, f"{comp}.source.txt")
    if os.path.exists(dest) and os.path.exists(meta):
        url, day = open(meta, encoding="utf-8").read().split("\n")[:2]
        return dest, url, day
    last = ""
    for tpl in CCD_URLS:
        url = tpl.format(R=comp)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "lumen-anatomy/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                body = r.read()
            if len(body) < 200:
                last = f"{url} returned only {len(body)} bytes"
                continue
            with open(dest, "wb") as f:
                f.write(body)
            day = datetime.date.today().isoformat()
            with open(meta, "w", encoding="utf-8") as f:
                f.write(url + "\n" + day + "\n")
            L(f"    fetched {comp} from {url}")
            return dest, url, day
        except Exception as e:
            last = f"{url}: {e}"
    raise RuntimeError(f"could not fetch the CCD entry for {comp} ({last})")


def ccd_heavy_count(path):
    """Heavy atoms in the component's dictionary definition, for the reason text."""
    import gemmi
    block = gemmi.cif.read(path).sole_block()
    n = 0
    for row in block.find("_chem_comp_atom.", ["type_symbol"]):
        if row.str(0).upper() not in ("H", "D"):
            n += 1
    return n


def ccd_smiles(path):
    """The component's canonical SMILES, from the wwPDB Chemical Component Dictionary."""
    import gemmi
    block = gemmi.cif.read(path).sole_block()
    best = None
    for row in block.find("_pdbx_chem_comp_descriptor.", ["type", "program", "descriptor"]):
        ty, prog, d = row.str(0).upper(), row.str(1), row.str(2)
        if ty == "SMILES_CANONICAL" and "OpenEye" in prog:
            return d
        if ty.startswith("SMILES") and best is None:
            best = d
    if best is None:
        raise RuntimeError("the CCD entry carries no SMILES descriptor")
    return best


def build_guest_ligand(comp, L):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Chem import rdForceFieldHelpers
    from meeko import MoleculePreparation, PDBQTWriterLegacy
    os.makedirs(GLIG, exist_ok=True)
    path, url, day = fetch_ccd(comp, L)
    smi = ccd_smiles(path)
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        raise RuntimeError(f"RDKit could not read the CCD SMILES {smi!r}")
    mh = Chem.AddHs(mol)
    p = AllChem.ETKDGv3(); p.randomSeed = 20261031; p.numThreads = 1
    cids = list(AllChem.EmbedMultipleConfs(mh, numConfs=300, params=p))
    if not cids:
        raise RuntimeError("ETKDGv3 produced no shape")
    if not rdForceFieldHelpers.MMFFHasAllMoleculeParams(mh):
        raise RuntimeError("MMFF94s has no parameters for this component")
    res = AllChem.MMFFOptimizeMoleculeConfs(mh, numThreads=1, maxIters=2000, mmffVariant="MMFF94s")
    energies = [(e, cid, conv) for (conv, e), cid in zip(res, cids)]
    energies.sort()
    emin, best_cid, conv = energies[0]
    keep = Chem.Mol(mh)
    keep.RemoveAllConformers()
    keep.AddConformer(mh.GetConformer(best_cid), assignId=True)
    q_before = Chem.GetFormalCharge(keep)
    nrem = 0
    for smarts in ("[CX3](=O)[OX2][H]", "[PX4][OX2][H]"):
        patt = Chem.MolFromSmarts(smarts)
        hits = keep.GetSubstructMatches(patt)
        if not hits:
            continue
        h_idx = sorted({m[-1] for m in hits}, reverse=True)
        o_idx = {m[-2] for m in hits}
        rw = Chem.RWMol(keep)
        for i in o_idx:
            rw.GetAtomWithIdx(i).SetFormalCharge(-1)
            rw.GetAtomWithIdx(i).SetNoImplicit(True)
        for i in h_idx:
            rw.RemoveAtom(i)
        keep = rw.GetMol()
        Chem.SanitizeMol(keep)
        nrem += len(h_idx)
    q = Chem.GetFormalCharge(keep)
    keep.SetProp("_Name", comp)
    keep.SetProp("source", f"26: CCD {comp} ({url}, read {day}); ETKDGv3 seed 20261031, "
                           f"MMFF94s, lowest energy of {len(cids)}; pH 7.4 form, formal charge {q:+d}")
    Chem.MolToMolFile(keep, os.path.join(GLIG, f"{comp}_pH7.4.sdf"))
    setups = MoleculePreparation().prepare(keep)
    if len(setups) != 1:
        raise RuntimeError(f"Meeko returned {len(setups)} setups, expected 1")
    pdbqt, ok, err = PDBQTWriterLegacy.write_string(setups[0])
    if not ok:
        raise RuntimeError(f"Meeko PDBQT error: {err}")
    fn = os.path.join(GLIG, f"{comp}.pdbqt")
    with open(fn, "w", encoding="utf-8", newline="\n") as f:
        f.write(pdbqt)
    return {"comp": comp, "smiles": smi, "url": url, "date": day, "sdf": os.path.join(GLIG, f"{comp}_pH7.4.sdf"),
            "pdbqt": fn, "pdbqt_text": pdbqt, "mol": keep, "charge": q, "h_removed": nrem,
            "emin": emin, "nconf": len(cids), "rotatable": sum(1 for l in pdbqt.splitlines() if l.startswith("BRANCH")),
            "types": sorted({l[77:79].strip() for l in pdbqt.splitlines() if l.startswith(("ATOM", "HETATM"))})}


def build_receptor(sid, bid, path, mod_lumen_profiles, mod_docking_setup_redock, target_dir, L):
    import collections, gemmi, openmm
    from openmm import app, unit
    from pdbfixer import PDBFixer
    from meeko import Polymer, ResidueChemTemplates, MoleculePreparation, PDBQTWriterLegacy
    os.makedirs(target_dir, exist_ok=True)
    ff_amber = app.ForceField("amber14-all.xml", "implicit/gbn2.xml")
    platform_cpu = openmm.Platform.getPlatformByName("CPU")
    templates = ResidueChemTemplates.create_from_defaults()
    mk_prep = MoleculePreparation()
    g = mod_lumen_profiles.lumen_helices(path)
    R, c0 = mod_docking_setup_redock.frame(g)
    w0, w1 = g["window"]
    counts = [sum(len(r) for r in res) for _, res, _ in g["helices"]]
    if sum(counts) != len(g["atoms"]):
        raise RuntimeError("helix atom counts do not add up to lumen_profiles's atom list")
    lines, serial, k, nhal, renamed, ca = [], 0, 0, 0, set(), []
    for h, n in enumerate(counts):
        chain = mod_docking_setup_redock.CHAIN_IDS[h]
        for (name, resname, _c, num, el, pos) in g["atoms"][k:k + n]:
            if name == "OXT":
                continue
            if resname in mod_docking_setup_redock.HALO_RES:
                renamed.add((chain, num))
                if el == mod_docking_setup_redock.HALO_RES[resname]:
                    nhal += 1
                    continue
                resname = "PHE"
            xyz = R @ (np.array(pos) - c0)
            if name == "CA":
                ca.append(xyz)
            serial += 1
            lines.append(mod_docking_setup_redock.pdb_line(serial, name, resname, chain, num, xyz, el))
        lines.append("TER")
        k += n
    lines.append("END")
    in_pdb = "\n".join(lines) + "\n"
    ca = np.array(ca)
    d_ax = float(np.mean(np.hypot(ca[:, 0], ca[:, 1])))
    box = {"center": [0.0, 0.0, round((w0 + w1) / 2, 3)],
           "size": [round(2 * d_ax, 3), round(2 * d_ax, 3), round((w1 - w0) + 2 * mod_docking_setup_redock.MOUTH, 3)]}
    fn_in = os.path.join(target_dir, f"{sid}_input.pdb")
    with open(fn_in, "w", encoding="utf-8", newline="\n") as f:
        f.write(in_pdb)
    A_in = mod_docking_setup_redock.read_pdb_atoms(in_pdb)
    fx = PDBFixer(filename=fn_in, platform=platform_cpu)
    fx.missingResidues = {}
    fx.findMissingAtoms()
    fx.addMissingAtoms(seed=mod_docking_setup_redock.SEED1)
    fx.addMissingHydrogens(7.4)
    top = fx.topology
    atoms_t = list(top.atoms())
    key_of = lambda a: (a.residue.chain.id, int(a.residue.id), a.name)
    is_h = [a.element is not None and a.element.symbol in ("H", "D") for a in atoms_t]
    orig = [key_of(a) in A_in for a in atoms_t]
    missing = [kk for kk in A_in if kk not in {key_of(a) for a in atoms_t}]
    if missing:
        raise RuntimeError(f"PDBFixer dropped {len(missing)} atoms, first {missing[:3]}")
    system = ff_amber.createSystem(top, nonbondedMethod=app.CutoffNonPeriodic,
                                   nonbondedCutoff=1.2 * unit.nanometer, constraints=None)
    for a, o in zip(atoms_t, orig):
        if o:
            system.setParticleMass(a.index, 0.0)
    sim = app.Simulation(top, system,
                         openmm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond,
                                                         0.002 * unit.picoseconds),
                         platform_cpu, {"Threads": "2"})
    sim.context.setPositions(fx.positions)
    sim.minimizeEnergy(tolerance=5 * unit.kilojoule_per_mole / unit.nanometer, maxIterations=600)
    pos = np.asarray(sim.context.getState(getPositions=True).getPositions(asNumpy=True)
                     .value_in_unit(unit.angstrom))
    shift = max(float(np.linalg.norm(A_in[key_of(a)][2] - pos[a.index]))
                for a, o in zip(atoms_t, orig) if o)
    if shift > 0.0011:
        raise RuntimeError(f"an existing atom moved by {shift:.4f} A")
    added_idx = [a.index for a, o, h in zip(atoms_t, orig, is_h)
                 if not o and not h and a.name != "OXT"]
    heavy_idx = [a.index for a, h in zip(atoms_t, is_h) if not h and a.name != "OXT"]
    nbr = collections.defaultdict(set)
    for b1, b2 in top.bonds():
        nbr[b1.index].add(b2.index); nbr[b2.index].add(b1.index)
    sym = {a.index: (a.element.symbol if a.element is not None else "") for a in atoms_t}
    worst_bond, closest = None, None
    for i in added_idx:
        for j in nbr[i]:
            if is_h[j] or atoms_t[j].name == "OXT":
                continue
            d = float(np.linalg.norm(pos[i] - pos[j]))
            lo, hi = (1.70, 1.90) if "S" in (sym[i], sym[j]) else (1.15, 1.65)
            bad = 0.0 if lo <= d <= hi else min(abs(d - lo), abs(d - hi))
            if worst_bond is None or bad > worst_bond[0]:
                worst_bond = (bad, d, key_of(atoms_t[i]), key_of(atoms_t[j]))
        near = nbr[i] | {k2 for j in nbr[i] for k2 in nbr[j]} | {i}
        hv = np.array([j for j in heavy_idx if j not in near])
        if len(hv):
            dd = np.linalg.norm(pos[hv] - pos[i], axis=1)
            m = int(np.argmin(dd))
            if closest is None or dd[m] < closest[0]:
                closest = (float(dd[m]), key_of(atoms_t[i]), key_of(atoms_t[hv[m]]))
    if worst_bond and worst_bond[0] > 0:
        raise RuntimeError(f"added-atom bond {worst_bond[1]:.3f} A {worst_bond[2]}-{worst_bond[3]}")
    if closest and closest[0] < 2.0:
        raise RuntimeError(f"added atom {closest[1]} {closest[0]:.3f} A from {closest[2]}")
    out_lines, serial, prev_chain = [], 0, None
    for a, h in zip(atoms_t, is_h):
        if h or a.name == "OXT":
            continue
        ch = a.residue.chain.id
        if prev_chain is not None and ch != prev_chain:
            out_lines.append("TER")
        prev_chain = ch
        serial += 1
        out_lines.append(mod_docking_setup_redock.pdb_line(serial, a.name, a.residue.name, ch, int(a.residue.id),
                                      pos[a.index], sym[a.index].upper()))
    out_lines += ["TER", "END"]
    fixed_pdb = "\n".join(out_lines) + "\n"
    with open(os.path.join(target_dir, f"{sid}_fixed.pdb"), "w", encoding="utf-8", newline="\n") as f:
        f.write(fixed_pdb)
    polymer = Polymer.from_pdb_string(fixed_pdb, templates, mk_prep)
    valid = polymer.get_valid_monomers()
    if len(valid) != len(polymer.monomers):
        raise RuntimeError(f"Meeko could not match {len(polymer.monomers) - len(valid)} residues")
    rigid, flex = PDBQTWriterLegacy.write_from_polymer(polymer)
    if flex:
        raise RuntimeError("unexpected flexible residues")
    fn_q = os.path.join(target_dir, f"{sid}.pdbqt")
    with open(fn_q, "w", encoding="utf-8", newline="\n") as f:
        f.write(rigid)
    qxyz = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])]
                     for l in rigid.splitlines() if l.startswith(("ATOM", "HETATM"))])
    qel = [l[77:79].strip() for l in rigid.splitlines() if l.startswith(("ATOM", "HETATM"))]
    heavy = qxyz[[e not in ("H", "HD") for e in qel]]
    rmax = float(np.max(np.hypot(heavy[:, 0], heavy[:, 1])))
    zlo, zhi = float(heavy[:, 2].min()), float(heavy[:, 2].max())
    whole = {"center": [0.0, 0.0, round((zlo + zhi) / 2, 3)],
             "size": [round(2 * (rmax + mod_docking_setup_redock.WHOLE_PAD), 3)] * 2 + [round(zhi - zlo + 2 * mod_docking_setup_redock.WHOLE_PAD, 3)]}
    with open(os.path.join(target_dir, f"{sid}_box.json"), "w", encoding="utf-8") as f:
        json.dump({"structure_id": sid, "barrel_id": bid, "rotation_rows": R.tolist(),
                   "origin_cpoint": c0.tolist(), "axis": list(map(float, g["axis"])),
                   "window": [w0, w1], "mean_CA_distance_from_axis": d_ax,
                   "primary_box": box, "whole_barrel_box": whole}, f, indent=1)
    added_keys = {key_of(atoms_t[i]) for i in added_idx}
    # the residue number is read back out of PDB text, so it is compared as text
    added_residues = {(c, str(n)) for (c, n, _nm) in added_keys}
    import importlib.metadata as _md
    versions = {"openmm": openmm.__version__, "pdbfixer": _md.version("pdbfixer"),
                "meeko": _md.version("meeko"), "gemmi": gemmi.__version__}
    return {"pdbqt": fn_q, "pdbqt_text": rigid, "box": box, "added": len(added_idx),
            "shift": shift, "halogens": nhal, "residues": len(valid),
            "added_keys": added_keys, "added_residues": added_residues, "versions": versions}


def crystal_reference(sid, comp, asym, box, fixed_pdb_path, smiles, mod_docking_setup_redock, L):
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdDetermineBonds
    path = os.path.join(RAW, f"{sid}-assembly1.cif.gz")
    comps = {(c["asym"], c["comp"]): c for c in nonpolymer_components(path)}
    c = comps[(asym, comp)]
    R = np.array(box["rotation_rows"]); c0 = np.array(box["origin_cpoint"])
    xyz = np.array([R @ (p - c0) for p in c["xyz"]])
    xyzblock = f"{len(xyz)}\n{sid} {comp}\n" + "\n".join(
        f"{el.capitalize()} {x:.4f} {y:.4f} {z:.4f}" for el, (x, y, z) in zip(c["elements"], xyz))
    raw = Chem.MolFromXYZBlock(xyzblock)
    if raw is None:
        raise RuntimeError("RDKit could not read the crystal coordinates")
    rdDetermineBonds.DetermineConnectivity(raw)
    ref = AllChem.AssignBondOrdersFromTemplate(Chem.MolFromSmiles(smiles), raw)
    Chem.AssignStereochemistryFrom3D(ref)
    ca = mod_docking_setup_redock.ca_by_chain(fixed_pdb_path)
    chains = sorted(ca)
    copies, oprms = [], []
    for ch in chains:
        a, b = mod_docking_setup_redock.fit_chains(ca, ca, chains[0], ch)
        Rk, tk = mod_docking_setup_redock.kabsch(a, b)
        oprms.append(float(np.sqrt(np.mean(np.sum((a @ Rk.T + tk - b) ** 2, axis=1)))))
        copies.append(xyz @ Rk.T + tk)
    L(f"    helix copies {len(copies)} (chains {' '.join(chains)}), CA fit RMSD of each turn "
      f"{' '.join('%.2f' % r for r in oprms)} A")
    n_in = int(mod_docking_setup_redock.inside(xyz, box["primary_box"]).sum())
    return {"xyz": xyz, "copies": copies, "chains": chains, "ref_heavy": Chem.RemoveHs(ref),
            "n_heavy": len(xyz), "n_in_box": n_in}


def compare_receptor(want_text, got_text, added_residues, L):
    def rows_of(t):
        out = []
        for l in t.splitlines():
            if l.startswith(("ATOM", "HETATM")):
                out.append((l[6:11], l[12:16].strip(), l[17:20], l[21], l[22:26].strip(),
                            (float(l[30:38]), float(l[38:46]), float(l[46:54])), l[54:].rstrip()))
        return out
    a, b = rows_of(want_text), rows_of(got_text)
    if len(a) != len(b):
        L(f"  FAIL  atom count {len(a)} against {len(b)}", show=True)
        return False, f"atom count {len(a)} against {len(b)}"
    bad_id = [i for i, (x, y) in enumerate(zip(a, b))
              if x[0:5] != y[0:5] or x[6] != y[6]]
    if bad_id:
        L(f"  FAIL  {len(bad_id)} atom(s) differ in identity, order, type or partial charge", show=True)
        return False, f"{len(bad_id)} atoms differ in identity or type"
    L(f"  PASS  {len(a)} atoms: identity, order, serials, atom types and partial charges identical", show=True)
    may_differ, must_match, worst_added, worst_fixed = 0, 0, 0.0, (0.0, None)
    for x, y in zip(a, b):
        dev = max(abs(p - q) for p, q in zip(x[5], y[5]))
        if (x[3], x[4]) in added_residues:
            may_differ += 1
            worst_added = max(worst_added, dev)
        else:
            must_match += 1
            if dev > worst_fixed[0]:
                worst_fixed = (dev, (x[3], x[4], x[1]))
    ok = worst_fixed[0] <= 0.0011
    L(f"  {'PASS' if ok else 'FAIL'}  {must_match} atoms outside the rebuilt residues: largest "
      f"coordinate difference {worst_fixed[0]:.4f} A"
      + (f" at {worst_fixed[1]}" if worst_fixed[1] else ""), show=True)
    L(f"  REPORTED, not gated: {may_differ} atoms in the {len(added_residues)} residues PDBFixer "
      f"rebuilt differ by at most {worst_added:.3f} A", show=True)
    return ok, (f"{len(a)} atoms, non-rebuilt largest difference {worst_fixed[0]:.4f} A, "
                f"rebuilt-residue largest difference {worst_added:.3f} A")


IN_COLS = ["structure_id", "component", "label_asym_id", "what", "detail", "error"]


def section4(inlum):
    L = Log("crystal_guest_redocking_section4_inputs.txt")
    L("# ---- SECTION 4: inputs for the lumen-located guests ----", show=True)
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')}", show=True)
    rows, prepared, notdockable = [], {}, []
    if not inlum:
        L.close()
        return {}, []
    mod_lumen_profiles, s07md5 = load_script("lumen_profiles.py", "mod_lumen_profiles")
    mod_docking_setup_redock, s09md5 = load_script("docking_setup_redock.py", "mod_docking_setup_redock")
    L(f"lumen_profiles md5 {s07md5} | docking_setup_redock md5 {s09md5}", show=True)
    rec_dir = os.path.join(ROOT, "data", "docking_inputs", "receptors")
    need = sorted({r["structure_id"] for r in inlum
                   if not os.path.exists(os.path.join(rec_dir, f"{r['structure_id']}.pdbqt"))})
    if need:
        chk = os.path.join(WORK, "receptor_route_check")
        got = build_receptor("6EIZ", "4PN9", os.path.join(RAW, "6EIZ-assembly1.cif.gz"),
                             mod_lumen_profiles, mod_docking_setup_redock, chk, L)
        L("", show=True)
        L(f"  packages now: {got['versions']}", show=True)
        with open(os.path.join(rec_dir, "6EIZ.pdbqt"), encoding="utf-8") as f:
            want_text = f.read()
        ok_gate, detail = compare_receptor(want_text, got["pdbqt_text"], got["added_residues"], L)
        rows.append({"structure_id": "6EIZ", "component": "", "label_asym_id": "",
                     "what": "receptor route gate", "detail": detail,
                     "error": "" if ok_gate else "the copied receptor route does not reproduce the stored run file"})
        if not ok_gate:
            raise SystemExit("STOP: the copied receptor route does not reproduce "
                             "the stored run 6EIZ receptor, so no new receptor is built.")
        for sid in need:
            bid = ""
            with open(os.path.join(RES, "lumen_summary.csv"), encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if r["structure_id"] == sid:
                        bid = r["barrel_id"]
            got = build_receptor(sid, bid, os.path.join(RAW, f"{sid}-assembly1.cif.gz"),
                                 mod_lumen_profiles, mod_docking_setup_redock, rec_dir, L)
            L(f"  receptor built for {sid}: added {got['added']} atoms, largest shift "
              f"{got['shift']:.4f} A, {got['residues']} residues, box "
              f"{got['box']['size'][0]:.1f} x {got['box']['size'][2]:.1f} A", show=True)
            rows.append({"structure_id": sid, "component": "", "label_asym_id": "",
                         "what": "receptor built",
                         "detail": f"added {got['added']}, shift {got['shift']:.4f} A", "error": ""})
    else:
        pass

    for comp in sorted({r["component"] for r in inlum}):
        try:
            g = build_guest_ligand(comp, L)
            prepared[comp] = g
            L(f"  {comp:5s} charge {g['charge']:+d} (H removed {g['h_removed']}) | "
              f"heavy {g['mol'].GetNumHeavyAtoms():3d} | rotatable {g['rotatable']:2d} | "
              f"types {' '.join(g['types'])} | lowest MMFF94s energy {g['emin']:.3f} of {g['nconf']}", show=True)
            rows.append({"structure_id": "", "component": comp, "label_asym_id": "",
                         "what": "ligand prepared", "detail": g["smiles"], "error": ""})
        except Exception as e:
            msg = str(e).splitlines()[0][:200] or repr(e)
            notdockable.append((comp, msg))
            L(f"  {comp:5s} NOT DOCKABLE: {msg}", show=True)
            L(traceback.format_exc())
            rows.append({"structure_id": "", "component": comp, "label_asym_id": "",
                         "what": "ligand NOT dockable", "detail": "", "error": msg})
    out = os.path.join(RES, "crystal_guest_inputs.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=IN_COLS); w.writeheader(); w.writerows(rows)
    L("", show=True)
    L(f"prepared {len(prepared)} guest ligand(s); not dockable {len(notdockable)}", show=True)
    for comp, msg in notdockable:
        L(f"  reported as found and not dockable, with the reason named: "
          f"{comp} - {msg}", show=True)
    L(f"written: {os.path.relpath(out, ROOT)}", show=True)
    L("SECTION 4 RESULT: inputs written.", show=True)
    L(f"full log: {L.path}", show=True)
    L("# ---- END OF SECTION 4 ----", show=True)
    L.close()
    return prepared, notdockable


# --------------------------------------------------------------------------
# Section 5: the re-docking
# --------------------------------------------------------------------------
DOCK_COLS = ["structure_id", "barrel_id", "component", "label_asym_id", "scoring",
             "exhaustiveness", "seed", "box", "crystal_heavy_atoms", "crystal_atoms_in_box",
             "graph_automorphisms", "helix_copies", "top_score_kcal_mol", "rmsd_top_A",
             "copy_of_top", "first_rank_within_2A", "best_rmsd_any_pose_A", "n_poses",
             "all_scores", "pass_2A", "seconds", "pose_control_label", "posthoc", "error"]


def section5(inlum, prepared):
    L = Log("crystal_guest_redocking_section5_redocking.txt")
    L("# ---- SECTION 5: re-docking the lumen-located guests ----", show=True)
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')}", show=True)
    rows, not_dockable_here = [], []
    if not inlum or not prepared:
        L("", show=True)
        L("Nothing was re-docked.", show=True)
        out = os.path.join(RES, "crystal_guest_redock.csv")
        with open(out, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=DOCK_COLS).writeheader()
        L(f"written (header only): {os.path.relpath(out, ROOT)}", show=True)
        L("SECTION 5 RESULT: no re-docking was possible.", show=True)
        L("# ---- END OF SECTION 5 ----", show=True)
        L.close()
        return rows, not_dockable_here
    mod_docking_setup_redock, s09md5 = load_script("docking_setup_redock.py", "mod_docking_setup_redock")
    if mod_docking_setup_redock.md5(mod_docking_setup_redock.VINA_EXE) != mod_docking_setup_redock.VINA_MD5:
        raise SystemExit("STOP: the Vina program md5 has changed since it was recorded")
    L(f"Vina md5 {mod_docking_setup_redock.VINA_MD5} checked | threads {mod_docking_setup_redock.THREADS}", show=True)
    os.makedirs(WORK, exist_ok=True)
    rec_dir = os.path.join(ROOT, "data", "docking_inputs", "receptors")
    from rdkit import Chem
    for r in inlum:
        sid, comp, asym = r["structure_id"], r["component"], r["label_asym_id"]
        if comp not in prepared:
            continue
        g = prepared[comp]
        with open(os.path.join(rec_dir, f"{sid}_box.json"), encoding="utf-8") as f:
            box = json.load(f)
        try:
            ref = crystal_reference(sid, comp, asym, box,
                                    os.path.join(rec_dir, f"{sid}_fixed.pdb"), g["smiles"], mod_docking_setup_redock, L)
            lig_rows = mod_docking_setup_redock.heavy_rows(g["pdbqt_text"])
            lig_map = mod_docking_setup_redock.map_rows_to_mol(lig_rows, g["mol"])
            lig_heavy = mod_docking_setup_redock.heavy_copy(Chem.Mol(g["mol"]))
        except Exception as e:
            msg = str(e).splitlines()[0][:200] or repr(e)
            try:
                n_def = ccd_heavy_count(os.path.join(CCD, f"{comp}.cif"))
                n_cry = int(r["n_heavy_atoms"])
                if n_cry < n_def:
                    msg = (f"the crystal models only {n_cry} of the {n_def} heavy atoms in the "
                           f"dictionary definition of {comp}, so the deposited fragment does not "
                           f"match the template and no reference pose can be built by the "
                           f" route ({msg})")
            except Exception:
                pass
            L(f"  {sid} {comp} FOUND AND NOT DOCKABLE: {msg}", show=True)
            L(traceback.format_exc())
            rows.append({c: "" for c in DOCK_COLS} | {
                "structure_id": sid, "barrel_id": box.get("barrel_id", ""), "component": comp,
                "label_asym_id": asym, "pose_control_label": "failed pose control",
                "posthoc": "post hoc", "error": msg})
            not_dockable_here.append((f"{sid} {comp} chain {asym}", msg))
            continue
        for scoring in ("vina", "vinardo"):
            tag = f"{sid}_{comp}_{asym}_{scoring}"
            outq = os.path.join(WORK, f"{tag}.pdbqt")
            args = ["--receptor", os.path.join(rec_dir, f"{sid}.pdbqt"), "--ligand", g["pdbqt"],
                    "--out", outq] + mod_docking_setup_redock.box_args(box["primary_box"]) + [
                   "--exhaustiveness", 32, "--num_modes", 9, "--energy_range", 3,
                   "--spacing", 0.375, "--seed", mod_docking_setup_redock.SEED1, "--cpu", mod_docking_setup_redock.THREADS]
            if scoring == "vinardo":
                args += ["--scoring", "vinardo"]
            row = {c: "" for c in DOCK_COLS}
            row.update({"structure_id": sid, "barrel_id": box.get("barrel_id", ""),
                        "component": comp, "label_asym_id": asym, "scoring": scoring,
                        "exhaustiveness": 32, "seed": mod_docking_setup_redock.SEED1, "box": "primary_box",
                        "crystal_heavy_atoms": ref["n_heavy"], "crystal_atoms_in_box": ref["n_in_box"],
                        "helix_copies": len(ref["copies"]),
                        "pose_control_label": "failed pose control",
                        "posthoc": "post hoc"})
            try:
                _stdout, secs = mod_docking_setup_redock.run_vina(args, os.path.join(WORK, f"{tag}_stdout.txt"))
                with open(outq, encoding="utf-8") as f:
                    models = mod_docking_setup_redock.pdbqt_models(f.read())
                rms, firsthit, best = [], "none", None
                for k, (score, atoms) in enumerate(models):
                    (rr, ci), nmatch = mod_docking_setup_redock.sym_rmsd(np.array([x for _n, _t, x in atoms]),
                                                    lig_map, lig_heavy, ref["ref_heavy"], ref["copies"])
                    rms.append((rr, ci))
                    if best is None or rr < best:
                        best = rr
                    if firsthit == "none" and rr <= PASS_A:
                        firsthit = k + 1
                r_top, ci_top = rms[0]
                row.update({"graph_automorphisms": nmatch,
                            "top_score_kcal_mol": "%.3f" % models[0][0],
                            "rmsd_top_A": "%.3f" % r_top, "copy_of_top": ref["chains"][ci_top],
                            "first_rank_within_2A": firsthit,
                            "best_rmsd_any_pose_A": "%.3f" % best, "n_poses": len(models),
                            "all_scores": " ".join("%.2f" % s for s, _ in models),
                            "pass_2A": "PASS" if (scoring == "vina" and r_top <= PASS_A) else
                                       ("FAIL" if scoring == "vina" else "not used for the pass"),
                            "seconds": "%.1f" % secs})
                L(f"  {sid} {comp:5s} {scoring:8s} top {models[0][0]:+7.3f} | RMSD {r_top:7.3f} A "
                  f"(copy {ref['chains'][ci_top]}) | best any pose {best:7.3f} | first within 2.0 A: "
                  f"{firsthit} | {row['pass_2A']}", show=True)
            except Exception as e:
                row["error"] = str(e).splitlines()[0][:200] or repr(e)
                L(f"  {sid} {comp} {scoring} ERROR: {row['error']}", show=True)
                L(traceback.format_exc())
            rows.append(row)
    out = os.path.join(RES, "crystal_guest_redock.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=DOCK_COLS); w.writeheader(); w.writerows(rows)
    vina_rows = [r for r in rows if r["scoring"] == "vina" and not r["error"]]
    L("", show=True)
    L(f"re-docked {len(vina_rows)} lumen-located guest(s) at the primary settings", show=True)
    L(f"  PASS at {PASS_A} A: {sum(1 for r in vina_rows if r['pass_2A'] == 'PASS')}", show=True)
    L(f"  FAIL at {PASS_A} A: {sum(1 for r in vina_rows if r['pass_2A'] == 'FAIL')}", show=True)
    L(f"written: {os.path.relpath(out, ROOT)}", show=True)
    L("Every score above carries the label 'failed pose control' and nothing here changes it.", show=True)
    for what, why in not_dockable_here:
        L(f"  found and not dockable, with the reason named: {what} - {why}", show=True)
    L("SECTION 5 RESULT: re-docking written.", show=True)
    L(f"full log: {L.path}", show=True)
    L("# ---- END OF SECTION 5 ----", show=True)
    L.close()
    return rows, not_dockable_here


# --------------------------------------------------------------------------
# Section 6: summary and which reading
# --------------------------------------------------------------------------
def section6(hits, cand, cls, inlum, prepared, notdockable, dock, nd5):
    L = Log("crystal_guest_redocking_section6_summary.txt")
    L("# ---- SECTION 6: summary ----", show=True)
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')}", show=True)
    vina_rows = [r for r in dock if r["scoring"] == "vina" and not r["error"]]
    npass = sum(1 for r in vina_rows if r["pass_2A"] == "PASS")
    nfail = sum(1 for r in vina_rows if r["pass_2A"] == "FAIL")
    lines = [
        ("non-polymer instances searched", len(hits)),
        ("candidate guests found", len(cand)),
        ("lumen-located", len(inlum)),
        ("surface-located", len(cls) - len(inlum)),
        ("prepared and re-docked", len(vina_rows)),
        ("found and not dockable", len(notdockable) + len(nd5)),
        ("PASS at 2.0 A", npass),
        ("FAIL at 2.0 A", nfail),
    ]
    for k, v in lines:
        L(f"  {k:46s} {v}", show=True)
    for what, why in list(notdockable) + list(nd5):
        L(f"    not dockable: {what} - {why}", show=True)
    if len(cand) == 0 or len(inlum) == 0:
        reading = ("Outcome 1", "No candidate guest is found, or none is lumen-located. The pose "
                   "evidence rests on 6EIZ alone and no further complex exists in this set to test "
                   "it on. This is reported as a result in those words. It is not the item having "
                   "failed.")
    elif npass >= 1:
        reading = ("Outcome 2", "Complexes are found and re-docking passes on one or more of them. "
                   "Then the pose failure is not general across this fold class, "
                   "and the mechanism account is weakened by it.")
    elif nfail >= 1 and npass == 0:
        reading = ("Outcome 3", "Complexes are found and all of them fail. The pose verdict then "
                   "rests on more than one complex and limitation 4 narrows accordingly. The "
                   "overall result still does not change.")
    else:
        reading = ("NONE OF THE THREE", "The result fits none of the three readings "
                   "as written. No third reading is invented here. The script stops and the "
                   "case is reported.")
    L("", show=True)
    L(f"Result: {reading[0]}", show=True)
    L(f"  {reading[1]}", show=True)
    out = os.path.join(RES, "crystal_guest_summary.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["quantity", "value"])
        for k, v in lines:
            w.writerow([k, v])
        w.writerow(["reading", reading[0]])
        w.writerow(["additive list sha256", sha256_of_additives()])
    L(f"written: {os.path.relpath(out, ROOT)}", show=True)
    if reading[0] == "NONE OF THE THREE":
        L("SECTION 6 RESULT: STOPPED. The result fits none of the fixed readings.", show=True)
    else:
        pass
    L(f"full log: {L.path}", show=True)
    L("# ---- END OF SECTION 6 ----", show=True)
    L.close()
    return reading


def main():
    t0 = time.time()
    if not section1():
        raise SystemExit("STOP: section 1 did not pass, so no real value is read.")
    hits, cand = section2()
    cls, inlum = section3(cand)
    prepared, notdockable = section4(inlum)
    dock, nd5 = section5(inlum, prepared)
    reading = section6(hits, cand, cls, inlum, prepared, notdockable, dock, nd5)
    print(f"\ncrystal_guest_redocking finished in {time.time() - t0:.1f} s | {reading[0]}")


if __name__ == "__main__":
    main()
