"""Test whether pose ranking depends on ligand flexibility, on sixteen enclosed pockets.

Run from the repository root:  python scripts/ligand_flexibility_test.py
"""
import os, sys, re, csv, json, time, shutil, datetime, traceback
import importlib.util

import numpy as np

ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
LOGDIR  = os.path.join(RESULTS, "logs")
WORK    = os.path.join(RESULTS, "flex_test_work")

OUT_SEL  = os.path.join(RESULTS, "flex_test_selection.csv")
OUT_PREP = os.path.join(RESULTS, "flex_test_prepared.csv")
OUT_GATE = os.path.join(RESULTS, "flex_test_gate.csv")
OUT_RANK = os.path.join(RESULTS, "flex_test_ranks.csv")
OUT_SUM  = os.path.join(RESULTS, "flex_test_summary.csv")
STATE    = os.path.join(WORK, "flex_test_state.json")

EXCLUDED_BY_RULE = ("1G9V", "1GKC", "1GM8", "1GPK", "1HNN")
ASTEX_N        = 85
GROUP_N        = 8                                           # (e) 3
GATE_MIN_DIFF  = 6                                           # (f), the gate
READING_A_H_MIN = 10                                         # (f) Outcome A
READING_A_L_MAX = 3                                          # (f) Outcome A
READING_B_MAX   = 5                                          # (f) Outcome B
Q1_NOT_FOUND    = 201

NUM_MODES_DEEPCTRL    = 200
ENERGY_RANGE_DEEPCTRL = 10
PASS_A          = 2.0

LABEL_IN_FORCE = "Inconclusive, test not sensitive"
ROLE_LABEL     = "pipeline control, not a barrel result"
posthoc_LABEL  = "post hoc"
STANDING = ("the ligand-class test set. The nine DEEPCTRL discovery ranks are NOT test data. "
            "The site-class claim is dropped whatever this returns. POCKETCTRL's FAIL, DEEPCTRL's "
            "Outcome 2, every predictor, every verdict and the overall result are "
            "untouched.")

DISCOVERY_TEXT = [
    "DEEPCTRL section 3, primary run, rank of the first pose within 2.0 A:",
    "  compact or rigid ligands : 1GKC 1, 1HNN 1, 1GM8 5, 1G9V 7, 1GPK none",
    "  palmitic acid            : 4TKJ 1, 6S2S 13, 6S2M 43",
    "  the 6EIZ barrel, farnesol: 31",
    "  6S2M, AN ORDINARY ENCLOSED POCKET, GAVE 43, WORSE THAN THE BARREL'S 31",
    "DISCOVERY SET. States the hypothesis, MAY NEVER TEST IT.",
]


SEC_NAMES = {1: "settings, sentinel and planted checks",
             2: "the selection, nothing docked",
             3: "preparing the sixteen, nothing docked",
             4: "the gate",
             5: "docking the sixteen at DEEPCTRL's settings",
             6: "outcomes A, B and C"}

mod_ligand_shapes = mod_docking_setup_redock = mod_crystal_guest_redocking = mod_pocket_control = mod_deep_output_list = None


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
            print(text, flush=True)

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
    """Import ligand_shapes, 09, 26, 31 and 32 as modules. Importing runs no
    section of any of them. Same route deep_output_list used (its load_scripts)."""
    global mod_ligand_shapes, mod_docking_setup_redock, mod_crystal_guest_redocking, mod_pocket_control, mod_deep_output_list
    out = {}
    for fn, name in (("ligand_shapes.py", "mod_ligand_shapes"),
                     ("docking_setup_redock.py", "mod_docking_setup_redock"),
                     ("crystal_guest_redocking.py", "mod_crystal_guest_redocking"),
                     ("pocket_control.py", "mod_pocket_control"),
                     ("deep_output_list.py", "mod_deep_output_list")):
        path = os.path.join(ROOT, "scripts", fn)
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        out[name] = (m, md5(path))
    mod_ligand_shapes, mod_docking_setup_redock, mod_crystal_guest_redocking, mod_pocket_control, mod_deep_output_list = (out["mod_ligand_shapes"][0], out["mod_docking_setup_redock"][0], out["mod_crystal_guest_redocking"][0],
                               out["mod_pocket_control"][0], out["mod_deep_output_list"][0])
    mod_pocket_control.load_scripts()
    mod_deep_output_list.load_scripts()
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


def save_state(extra, L):
    os.makedirs(WORK, exist_ok=True)
    st = json.load(open(STATE, encoding="utf-8")) if os.path.exists(STATE) else {}
    st.update(extra)
    with open(STATE, "w", encoding="utf-8") as f:
        json.dump(st, f, indent=1, sort_keys=True)
    L(f"state written: {os.path.relpath(STATE, ROOT)}")
    return st


def read_state():
    if not os.path.exists(STATE):
        raise SystemExit(f"{os.path.relpath(STATE, ROOT)} is missing; run the earlier section first")
    return json.load(open(STATE, encoding="utf-8"))


# --------------------------------------------------------------------------
# the NEW code of this file, every piece of it planted in section 1
# --------------------------------------------------------------------------
def order_candidates(entries, direction):
    if direction == "H":
        return sorted(entries, key=lambda e: (-int(e["torsions"]), str(e["code"])))
    if direction == "L":
        return sorted(entries, key=lambda e: (int(e["torsions"]), str(e["code"])))
    raise ValueError(f"direction must be 'H' or 'L', not {direction!r}")


def median_of(vals):
    """The median, with the even-length convention written out so there is no
    doubt: eight per group means the average of the fourth and fifth values."""
    v = sorted(float(x) for x in vals)
    n = len(v)
    if n == 0:
        return None
    if n % 2:
        return v[n // 2]
    return (v[n // 2 - 1] + v[n // 2]) / 2.0


def q1_value(raw):
    s = str(raw).strip().lower()
    if s in ("", "none", "nan", "na"):
        return Q1_NOT_FOUND
    return int(float(s))


def elongation(length_A, radius_A):
    r = float(radius_A)
    if r <= 0:
        raise ValueError("a cylinder radius of zero or less has no diameter to divide by")
    return float(length_A) / (2.0 * r)


def shape_xr(mol):
    confs = mol.GetConformers()
    if not confs:
        raise RuntimeError("the built ligand carries no conformer")
    X = mol.GetConformer(confs[0].GetId()).GetPositions()
    el = [a.GetSymbol() for a in mol.GetAtoms()]
    keep = [i for i, e in enumerate(el) if e != "H"]
    missing = sorted({el[i] for i in keep if el[i] not in mod_ligand_shapes.SIMPLE2})
    if missing:
        raise RuntimeError("ligand_shapes has no SIMPLE2 radius for " + " ".join(missing)
                           + "; the secondary measure is left blank and nothing is guessed")
    return X[keep], np.array([mod_ligand_shapes.SIMPLE2[el[i]] for i in keep])


def pose_measuring_check(p):
    from rdkit import Chem
    with open(p["lig"]["pdbqt"], encoding="utf-8") as f:
        lig_txt = f.read()
    lig_rows = mod_docking_setup_redock.heavy_rows(lig_txt)
    glue = sorted({t for _n, t, _x in lig_rows if t.upper().startswith(("G", "CG"))})
    lig_map = mod_docking_setup_redock.map_rows_to_mol(lig_rows, p["lig"]["mol"])
    lig_heavy = mod_docking_setup_redock.heavy_copy(Chem.Mol(p["lig"]["mol"]))
    heavy_of = {a.GetIntProp("orig_idx"): a.GetIdx() for a in lig_heavy.GetAtoms()}
    missing = sorted(set(lig_map) - set(heavy_of))
    if missing:
        raise RuntimeError(f"{len(missing)} PDBQT row(s) map to a molecule atom that docking_setup_redock's "
                           f"heavy_copy does not keep, so sym_rmsd could not place them")
    m = p["ref"]["ref_heavy"].GetSubstructMatches(lig_heavy, uniquify=False,
                                                  useChirality=False, maxMatches=100000)
    if not m:
        raise RuntimeError("the built ligand and the crystal ligand graphs do not match, so "
                           "docking_setup_redock's sym_rmsd has nothing to measure against")
    return {"heavy_rows_pdbqt": len(lig_rows), "graph_automorphisms": len(m),
            "glue_atom_types": " ".join(glue)}


# --------------------------------------------------------------------------
# Section 1: settings, sentinel, install check, planted answers.
# NOTHING IS FETCHED AND NOTHING IS DOCKED.
# --------------------------------------------------------------------------
def section1():
    L = Log("ligand_flexibility_test_section1_settings_and_planted_checks.txt")
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')}")
    L(f"{posthoc_LABEL} | every number is a {ROLE_LABEL}")
    L(f'the overall result stays "{LABEL_IN_FORCE}" under every outcome '
      f"")
    L("")
    for line in DISCOVERY_TEXT:
        L("  " + line)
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


    L(f"  group size, each direction          {GROUP_N}")
    L(f"  the gate, median torsion H - L      at least {GATE_MIN_DIFF}")
    L(f"  Outcome A needs median Q1 in H      at least {READING_A_H_MIN}")
    L(f"  Outcome A needs median Q1 in L      at most  {READING_A_L_MAX}")
    L(f"  Outcome B needs both medians at most  {READING_B_MAX}")
    L(f"  a true pose never found counts as   Q1 = {Q1_NOT_FOUND}")
    check("the group size is 8", GROUP_N == 8)
    check("the gate is 6 torsions", GATE_MIN_DIFF == 6)
    check("Outcome A is 10 and 3",
          READING_A_H_MIN == 10 and READING_A_L_MAX == 3)
    check("Outcome B is 5", READING_B_MAX == 5)
    check("the not-found convention is 201", Q1_NOT_FOUND == 201)

    check("deep_output_list's deepened list is still 200", mod_deep_output_list.NUM_MODES_DEEPCTRL == NUM_MODES_DEEPCTRL,
          f"{mod_deep_output_list.NUM_MODES_DEEPCTRL}")
    check("deep_output_list's energy window is still 10", mod_deep_output_list.ENERGY_RANGE_DEEPCTRL == ENERGY_RANGE_DEEPCTRL,
          f"{mod_deep_output_list.ENERGY_RANGE_DEEPCTRL}")
    check("the pass mark is docking_setup_redock's own REDOCK_PASS_A", PASS_A == mod_docking_setup_redock.REDOCK_PASS_A,
          f"{PASS_A} against {mod_docking_setup_redock.REDOCK_PASS_A}")
    check("the two seeds are docking_setup_redock's", mod_docking_setup_redock.SEED1 == 20261031 and mod_docking_setup_redock.SEED2 == 20261107,
          f"{mod_docking_setup_redock.SEED1} {mod_docking_setup_redock.SEED2}")
    check("vina_1.2.7_win.exe is where docking_setup_redock expects it", os.path.exists(mod_docking_setup_redock.VINA_EXE),
          os.path.relpath(mod_docking_setup_redock.VINA_EXE, ROOT))
    if os.path.exists(mod_docking_setup_redock.VINA_EXE):
        m = md5(mod_docking_setup_redock.VINA_EXE)
        check("its md5 is the one read in the stored run", m == mod_docking_setup_redock.VINA_MD5, m)
    check("pocket_control's box margin is POCKETCTRL's 5.0 A", mod_pocket_control.BOX_MARGIN == 5.0, f"{mod_pocket_control.BOX_MARGIN}")
    check("pocket_control's exhaustiveness is 32", mod_pocket_control.EXHAUSTIVENESS == 32)

    c4sel = os.path.join(RESULTS, "pocket_control_selection.csv")
    if check("POCKETCTRL's selection table is on disk", os.path.exists(c4sel),
             os.path.relpath(c4sel, ROOT)):
        with open(c4sel, encoding="utf-8") as f:
            bench = sorted({r["pdb_code"].upper() for r in csv.DictReader(f)
                            if r.get("block") == "benchmark"})
        check("they are exactly the five POCKETCTRL's benchmark block opened",
              bench == sorted(EXCLUDED_BY_RULE), " ".join(bench))
    L("")

    L("Planted answers for the NEW code in this file:")
    plant = [{"code": "2AAA", "torsions": 12, "rdkit": 2},
             {"code": "1ZZZ", "torsions": 12, "rdkit": 30},
             {"code": "1AAA", "torsions": 12, "rdkit": 1},
             {"code": "3BBB", "torsions": 20, "rdkit": 0},
             {"code": "4CCC", "torsions": 0,  "rdkit": 99}]
    hi = [e["code"] for e in order_candidates(plant, "H")]
    lo = [e["code"] for e in order_candidates(plant, "L")]
    check("order_candidates puts the highest torsion count first in direction H",
          hi[0] == "3BBB", " ".join(hi))
    check("order_candidates puts the lowest torsion count first in direction L",
          lo[0] == "4CCC", " ".join(lo))
    check("a tie is broken by ASCENDING PDB code in direction H",
          hi[1:4] == ["1AAA", "1ZZZ", "2AAA"], " ".join(hi[1:4]))
    check("a tie is broken by ASCENDING PDB code in direction L as well",
          lo[1:4] == ["1AAA", "1ZZZ", "2AAA"], " ".join(lo[1:4]))
    check("the ordering follows the PDBQT torsion count and NOT RDKit's: "
          "1ZZZ has RDKit 30 and is still ranked by its 12",
          hi[0] == "3BBB" and hi[1] == "1AAA")
    check("order_candidates refuses a direction that is neither H nor L",
          _raises(lambda: order_candidates(plant, "X"), ValueError))
    L("")
    check("median_of of eight values is the average of the fourth and fifth",
          abs(median_of([1, 2, 3, 4, 5, 6, 7, 100]) - 4.5) < 1e-12,
          "%.3f" % median_of([1, 2, 3, 4, 5, 6, 7, 100]))
    check("median_of of an odd count is the middle value",
          abs(median_of([5, 1, 3]) - 3.0) < 1e-12)
    check("median_of does not care about the order it is given",
          median_of([7, 1, 4, 2]) == median_of([1, 2, 4, 7]))
    check("median_of of nothing is None, not zero", median_of([]) is None)
    L("")
    check('q1_value turns "none" into 201, by the stated convention',
          q1_value("none") == 201)
    check("q1_value turns an empty cell into 201 as well", q1_value("") == 201)
    check("q1_value reads the barrel's own 31 as 31", q1_value("31") == 31)
    check("q1_value reads 6S2M's own 43 as 43", q1_value(43) == 43)
    check("a group of eight that all failed has a median of exactly 201",
          median_of([q1_value("none")] * 8) == 201.0)
    L("")
    check("elongation of a 13.700 A rod of radius 1.850 A is 3.7027",
          abs(elongation(13.700, 1.850) - 3.702702702702703) < 1e-9,
          "%.6f" % elongation(13.700, 1.850))
    check("elongation of a ball whose length is its own diameter is 1.0",
          abs(elongation(3.700, 1.850) - 1.0) < 1e-12)
    check("elongation refuses a radius of zero instead of dividing by it",
          _raises(lambda: elongation(10.0, 0.0), ValueError))
    L("")
    L("ligand_shapes's own length code, on two carbon atoms 10.000 A apart along x:")
    X = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    r = np.array([1.85, 1.85])
    ln = mod_ligand_shapes._length(X - X.mean(0), r, np.array([1.0, 0.0, 0.0]))
    check("it gives 10.000 + 2 x 1.850 = 13.700 A", abs(ln - 13.700) < 1e-9, "%.4f A" % ln)
    check("ligand_shapes's SIMPLE2 carbon radius is still 1.85", mod_ligand_shapes.SIMPLE2["C"] == 1.85)
    bne = os.path.join(mod_crystal_guest_redocking.GLIG, "BNE.pdbqt") if mod_crystal_guest_redocking else ""
    if os.path.exists(bne):
        txt = open(bne, encoding="utf-8").read()
        rws = mod_docking_setup_redock.heavy_rows(txt)
        gl = sorted({t for _n, t, _x in rws if t.upper().startswith(("G", "CG"))})
        coords = ["%.3f %.3f %.3f" % tuple(x) for _n, _t, x in rws]
        dup = len(coords) - len(set(coords))
        check("1MZC's ligand BNE carries Meeko macrocycle glue atoms", bool(gl), " ".join(gl))
        check("two or more of its heavy rows share one coordinate, which is what "
              "map_rows_to_mol stops on", dup >= 1, f"{dup} duplicated row(s)")
    else:
        L("    BNE.pdbqt is not on disk yet; section 2 builds it")
    check("ligand_shapes has no SIMPLE2 radius for chlorine, bromine, fluorine or iodine",
          not any(e in mod_ligand_shapes.SIMPLE2 for e in ("CL", "Cl", "BR", "Br", "F", "I")),
          "so those ligands get a BLANK secondary column with the element named")
    L("")

    L("The stored files this test is built from (read only, nothing recomputed):")
    for fn, what in ((os.path.join(RESULTS, "pocket_control_work", "pocket_control_state.json"),
                      "POCKETCTRL's state, which holds the 85 codes and their components"),
                     (os.path.join(RESULTS, "deep_list_pockets.csv"),
                      "DEEPCTRL's pocket ranks, the DISCOVERY set, never test data"),
                     (c4sel, "POCKETCTRL's selection table")):
        check(f"{what} is on disk", os.path.exists(fn), os.path.relpath(fn, ROOT))

    L(f'  - the overall result stays "{LABEL_IN_FORCE}" under all three outcomes.')
    L("")
    L(f"SECTION 1 RESULT: {len(fails)} FAIL(s).")
    if fails:
        for n in fails:
            L(f"  FAILED: {n}")
    L("Nothing has been fetched and nothing has been docked.")
    L(f"full log: {os.path.relpath(L.path, ROOT)}")
    L("# ---- END OF SECTION 1 ----")
    L.close()
    return not fails


def _raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    except Exception:
        return False
    return False


# --------------------------------------------------------------------------
# Section 2: THE SELECTION. NOTHING IS DOCKED AND NO RANK EXISTS YET.
# --------------------------------------------------------------------------
SEL_COLS = ["order_read", "pdb_code", "listed_component", "in_discovery_set",
            "torsions_pdbqt_BRANCH", "rdkit_rotatable_bonds_REPORTED_ONLY",
            "heavy_atoms", "formal_charge", "n_conformers", "mmff_min_kcal_mol",
            "r_lig_A_REPORTED_ONLY", "length_along_axis_A_REPORTED_ONLY",
            "elongation_REPORTED_ONLY", "secondary_measure_note",
            "ccd_url", "ccd_read_date", "pdbqt_md5", "pdbqt_md5_before_rebuild",
            "pdbqt_rebuild_identical", "seconds", "role", "posthoc",
            "label_in_force", "standing", "note", "error"]


def astex_membership_from_state(L):
    st_path = os.path.join(RESULTS, "pocket_control_work", "pocket_control_state.json")
    if not os.path.exists(st_path):
        codes, prov, pairs = mod_pocket_control.astex_membership(L)
        return sorted(codes), prov, pairs
    st = json.load(open(st_path, encoding="utf-8"))
    pairs = {k.upper(): v.upper() for k, v in (st.get("astex_pairs") or {}).items()}
    codes = sorted(pairs)
    prov = st.get("astex_provenance", "")
    L(f"  {len(codes)} PDB code / component pairs read from "
      f"{os.path.relpath(st_path, ROOT)}")
    L(f"  provenance recorded by POCKETCTRL: {prov}")
    if len(codes) != ASTEX_N:
        raise SystemExit(f"POCKETCTRL's state holds {len(codes)} pairs, not the {ASTEX_N} the set has. "
                         f"Nothing is guessed.")
    agreed = 0
    for name, group, url, parser in mod_pocket_control.ASTEX_SOURCES:
        cached = os.path.join(mod_pocket_control.C4DIR, f"astex_{name}.txt")
        if not os.path.exists(cached):
            L(f"    {name}: not cached on disk, so not used as a check")
            continue
        txt = open(cached, encoding="utf-8", errors="replace").read()
        got = {k.upper(): v.upper() for k, v in _parse(parser, txt).items()}
        if len(got) != ASTEX_N:
            L(f"    {name}: {len(got)} pairs re-parsed, not {ASTEX_N}; not used as a check")
            continue
        if got == pairs:
            agreed += 1
            L(f"    {name}: {len(got)} pairs, AGREES with POCKETCTRL's state code for code and "
              f"component for component (md5 {md5(cached)})")
        else:
            diff = sorted(set(got) ^ set(pairs))
            bad = sorted(k for k in set(got) & set(pairs) if got[k] != pairs[k])
            raise SystemExit(f"the cached listing {name} no longer agrees with POCKETCTRL's state: "
                             f"{len(diff)} code(s) in one only {diff[:6]}, {len(bad)} component "
                             f"disagreement(s) {bad[:6]}. NOTHING IS GUESSED.")
    if agreed < 1:
        raise SystemExit("no cached listing could be re-parsed to check POCKETCTRL's state. Nothing is "
                         "guessed and no PDB code is typed from memory: rerun pocket_control section 2, "
                         "or put the list by hand into data\\c4\\astex_diverse_set.txt.")
    L(f"  {agreed} cached listing(s) re-parsed and agreeing; the membership is POCKETCTRL's own, unchanged")
    return codes, prov, pairs


def _parse(parser_name, text):
    return getattr(mod_pocket_control, parser_name)(text)


def section2():
    L = Log("ligand_flexibility_test_section2_selection.txt")
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')} | {posthoc_LABEL}")
    L(f"every number is a {ROLE_LABEL}; the overall result stays \"{LABEL_IN_FORCE}\"")
    load_scripts()

    codes, prov, pairs = astex_membership_from_state(L)
    L("")
    excl = sorted(c for c in codes if c in EXCLUDED_BY_RULE)
    rest = sorted(c for c in codes if c not in EXCLUDED_BY_RULE)
    L(f"EXCLUDED because their ranks are in the discovery set: {' '.join(excl)}")
    if sorted(excl) != sorted(EXCLUDED_BY_RULE):
        raise SystemExit(f"the five excluded entries are not all in the membership: "
                         f"found {excl}, expected {sorted(EXCLUDED_BY_RULE)}")
    L(f"THE REMAINING {len(rest)} ENTRIES are the pool this test selects from.")

    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    rows, ranked = [], []
    for code in excl:
        rows.append({"order_read": "", "pdb_code": code, "listed_component": pairs.get(code, ""),
                     "in_discovery_set": True, "role": ROLE_LABEL, "posthoc": posthoc_LABEL,
                     "label_in_force": LABEL_IN_FORCE, "standing": STANDING,
                     "note": "EXCLUDED: this entry's rank is in the "
                             "DEEPCTRL discovery set, which may never test the hypothesis it "
                             "generated (b). No ligand is built and no number is read for it."})

    t_all = time.time()
    for i, code in enumerate(rest, 1):
        comp = pairs.get(code, "")
        row = dict.fromkeys(SEL_COLS, "")
        row.update({"order_read": i, "pdb_code": code, "listed_component": comp,
                    "in_discovery_set": False, "role": ROLE_LABEL, "posthoc": posthoc_LABEL,
                    "label_in_force": LABEL_IN_FORCE, "standing": STANDING})
        t0 = time.time()
        try:
            if not comp:
                raise RuntimeError("the two listings name no component for this entry, so "
                                   "there is nothing to build from; reported, not guessed")
            dest = os.path.join(mod_crystal_guest_redocking.GLIG, f"{comp}.pdbqt")
            before = md5(dest) if os.path.exists(dest) else ""
            g = mod_crystal_guest_redocking.build_guest_ligand(comp, L)
            after = md5(g["pdbqt"])
            row["pdbqt_md5"] = after
            if before:
                row["pdbqt_md5_before_rebuild"] = before
                row["pdbqt_rebuild_identical"] = (before == after)
            row.update({"torsions_pdbqt_BRANCH": int(g["rotatable"]),
                        "rdkit_rotatable_bonds_REPORTED_ONLY":
                            int(rdMolDescriptors.CalcNumRotatableBonds(Chem.RemoveHs(g["mol"]))),
                        "heavy_atoms": g["mol"].GetNumHeavyAtoms(),
                        "formal_charge": g["charge"], "n_conformers": g.get("nconf", ""),
                        "mmff_min_kcal_mol": ("%.3f" % g["emin"]) if g.get("emin") is not None else "",
                        "ccd_url": g.get("url", ""), "ccd_read_date": g.get("date", "")})
            try:
                X, rr = shape_xr(g["mol"])
                rad, _u, ln = mod_ligand_shapes.rlig(X, rr)
                row.update({"r_lig_A_REPORTED_ONLY": "%.3f" % rad,
                            "length_along_axis_A_REPORTED_ONLY": "%.3f" % ln,
                            "elongation_REPORTED_ONLY": "%.3f" % elongation(ln, rad),
                            "secondary_measure_note": "ligand_shapes's own rlig on the lowest-energy "
                                                      "shape; reports and never selects"})
            except Exception as e2:
                row["secondary_measure_note"] = ("BLANK: " + str(e2).splitlines()[0][:200])
            row["seconds"] = "%.1f" % (time.time() - t0)
            ranked.append({"code": code, "torsions": int(g["rotatable"]), "comp": comp,
                           "rdkit": row["rdkit_rotatable_bonds_REPORTED_ONLY"],
                           "elongation": row["elongation_REPORTED_ONLY"]})
            L(f"  [{i:2d} of {len(rest)}] {code} {comp:>4s} | torsions {int(g['rotatable']):3d} "
              f"| RDKit {row['rdkit_rotatable_bonds_REPORTED_ONLY']:3d} | heavy "
              f"{g['mol'].GetNumHeavyAtoms():3d} | elongation "
              f"{row['elongation_REPORTED_ONLY'] or '-':>6s} | {row['seconds']:>6s} s")
        except Exception as e:
            row["error"] = (str(e).splitlines()[0][:300] if str(e) else repr(e))
            row["seconds"] = "%.1f" % (time.time() - t0)
            L(f"  [{i:2d} of {len(rest)}] {code} {comp:>4s} | NOT BUILT: {row['error']}")
            L(traceback.format_exc(), show=False)
        rows.append(row)

    write_csv(OUT_SEL, SEL_COLS, rows, L)
    L("")
    L(f"{len(ranked)} of the {len(rest)} entries have a torsion count; "
      f"{len(rest) - len(ranked)} could not be built and are named in the table above.")
    L(f"the whole selection took {(time.time() - t_all) / 60.0:.1f} minutes")
    L("")
    hi = order_candidates(ranked, "H")
    lo = order_candidates(ranked, "L")
    L(f"THE CANDIDATE ORDER, highest torsion count first:")
    for e in hi[:GROUP_N + 6]:
        L(f"  {e['code']} {e['comp']:>4s}  torsions {e['torsions']:3d}")
    L(f"THE CANDIDATE ORDER, lowest torsion count first:")
    for e in lo[:GROUP_N + 6]:
        L(f"  {e['code']} {e['comp']:>4s}  torsions {e['torsions']:3d}")
    save_state({"membership_provenance": prov, "astex_pairs": pairs,
                "excluded_by_e1": sorted(excl), "pool": rest,
                "ranked": ranked, "order_H": [e["code"] for e in hi],
                "order_L": [e["code"] for e in lo],
                "selection_written": datetime.datetime.now().isoformat(timespec="seconds")}, L)
    L(f"full log: {os.path.relpath(L.path, ROOT)}")
    L("# ---- END OF SECTION 2 ----")
    L.close()
    return rows


# --------------------------------------------------------------------------
# Section 3: prepare the sixteen. NOTHING IS DOCKED.
# --------------------------------------------------------------------------
PREP_COLS = ["group", "position_in_group", "order_opened", "pdb_code", "component",
             "torsions_pdbqt_BRANCH", "substituted_for", "prepared", "pose_measurable",
             "heavy_rows_pdbqt", "graph_automorphisms", "glue_atom_types",
             "buriedness_REPORTED_ONLY",
             "box_center", "box_size", "box_rule", "copy_used", "copies_of_component",
             "polymer_chains", "residues", "heavy_atoms_in", "heavy_atoms_added",
             "deleted_nonpolymer_within_5A", "deleted_nonpolymer_named",
             "equivalent_copies", "reference_chain", "receptor_pdbqt_md5",
             "ligand_pdbqt_md5", "ligand_source", "seconds", "role", "posthoc",
             "label_in_force", "standing", "note", "error"]


def section3():
    L = Log("ligand_flexibility_test_section3_prepare_the_sixteen.txt")
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')} | {posthoc_LABEL}")
    L(f"every number is a {ROLE_LABEL}; the overall result stays \"{LABEL_IN_FORCE}\"")
    load_scripts()
    st = read_state()
    ranked = {e["code"]: e for e in st["ranked"]}
    taken, rows, prepared, order = set(), [], {}, 0

    for direction, label in (("H", "GROUP H, the highest torsion count"),
                             ("L", "GROUP L, the lowest torsion count")):
        L("")
        L(f"==== {label} ====")
        want = st[f"order_{direction}"]
        got, pos, pending = [], 0, []
        for code in want:
            if len(got) >= GROUP_N:
                break
            if code in taken:
                L(f"  {code}: ALREADY TAKEN BY THE OTHER GROUP. The two directions have met, "
                  f"which the selection rule does not provide for. Reported and not taken.")
                rows.append({"group": direction, "pdb_code": code,
                             "component": ranked[code]["comp"], "prepared": False,
                             "torsions_pdbqt_BRANCH": ranked[code]["torsions"],
                             "role": ROLE_LABEL, "posthoc": posthoc_LABEL,
                             "label_in_force": LABEL_IN_FORCE, "standing": STANDING,
                             "error": "already taken by the other group; the two directions met "
                                      "and the test is NOT TESTABLE on this set if this leaves a "
                                      "group short"})
                continue
            order += 1
            pos_try = len(got) + 1
            comp = ranked[code]["comp"]
            L(f"  [{direction}{pos_try} of {GROUP_N}] {code} {comp}  "
              f"torsions {ranked[code]['torsions']}"
              + (f"  (replacing {'; '.join(pending)})" if pending else ""))
            outdir = os.path.join(WORK, direction, code)
            t0 = time.time()
            srow, prep = mod_pocket_control.open_entry("benchmark", code, comp, comp, "", order, outdir, L,
                                        template_from=mod_pocket_control.benchmark_ligand,
                                        substituted_for="; ".join(pending))
            row = dict.fromkeys(PREP_COLS, "")
            row.update({"group": direction, "order_opened": order, "pdb_code": code,
                        "component": comp, "torsions_pdbqt_BRANCH": ranked[code]["torsions"],
                        "substituted_for": "; ".join(pending), "role": ROLE_LABEL,
                        "posthoc": posthoc_LABEL, "label_in_force": LABEL_IN_FORCE,
                        "standing": STANDING})
            for k_src, k_dst in (("buriedness", "buriedness_REPORTED_ONLY"),
                                 ("box_center", "box_center"), ("box_size", "box_size"),
                                 ("box_rule", "box_rule"), ("copy_used", "copy_used"),
                                 ("copies_of_component", "copies_of_component"),
                                 ("polymer_chains", "polymer_chains"),
                                 ("residues", "residues"),
                                 ("heavy_atoms_in", "heavy_atoms_in"),
                                 ("heavy_atoms_added", "heavy_atoms_added"),
                                 ("deleted_nonpolymer_within_5A", "deleted_nonpolymer_within_5A"),
                                 ("deleted_nonpolymer_named", "deleted_nonpolymer_named"),
                                 ("equivalent_copies", "equivalent_copies"),
                                 ("reference_chain", "reference_chain"),
                                 ("receptor_pdbqt_md5", "receptor_pdbqt_md5"),
                                 ("ligand_pdbqt_md5", "ligand_pdbqt_md5"),
                                 ("ligand_source", "ligand_source"),
                                 ("note", "note"), ("error", "error")):
                if srow.get(k_src) not in (None, ""):
                    row[k_dst] = srow[k_src]
            if prep:
                try:
                    chk = pose_measuring_check(prep)
                    row.update({"pose_measurable": True,
                                "heavy_rows_pdbqt": chk["heavy_rows_pdbqt"],
                                "graph_automorphisms": chk["graph_automorphisms"],
                                "glue_atom_types": chk["glue_atom_types"]})
                    L(f"      pose-measuring check: PASS ({chk['heavy_rows_pdbqt']} heavy PDBQT "
                      f"rows, {chk['graph_automorphisms']} graph automorphisms"
                      + (f", glue atoms {chk['glue_atom_types']}" if chk["glue_atom_types"] else "")
                      + ")")
                except Exception as ce:
                    prep = None
                    row["pose_measurable"] = False
                    row["error"] = ((row.get("error") or "") +
                                    " | pose-measuring check FAILED: "
                                    + (str(ce).splitlines()[0][:240] if str(ce) else repr(ce))).strip(" |")
                    L(f"      pose-measuring check: FAIL, {row['error']}")
                    L(traceback.format_exc(), show=False)
            row["seconds"] = "%.1f" % (time.time() - t0)
            if prep:
                pos += 1
                row["prepared"] = True
                row["position_in_group"] = f"{direction}{pos}"
                got.append(code)
                taken.add(code)
                prepared[f"{direction}:{code}:{comp}"] = {
                    "code": code, "comp": comp, "block": "benchmark", "group": direction,
                    "copy": prep["copy"], "receptor": prep["receptor"], "outdir": outdir,
                    "buriedness": prep["buriedness"],
                    "torsions": ranked[code]["torsions"],
                    "substituted_for": "; ".join(pending)}
                pending = []
                L(f"      PREPARED as {direction}{pos}")
            else:
                row["prepared"] = False
                pending.append(f"{code} ({row['error'] or 'not prepared'})"[:200])
                L(f"      NOT PREPARED: named here and replaced by the next "
                  f"entry in direction {direction}")
            rows.append(row)
        if len(got) < GROUP_N:
            L(f"  GROUP {direction} HAS ONLY {len(got)} PREPARED ENTRIES, not {GROUP_N}. "
              f"The pool in this direction ran out.")
        else:
            L(f"  GROUP {direction}: {' '.join(got)}")

    write_csv(OUT_PREP, PREP_COLS, rows, L)
    nH = len([k for k in prepared if k.startswith("H:")])
    nL = len([k for k in prepared if k.startswith("L:")])
    save_state({"prepared": prepared, "nH": nH, "nL": nL,
                "prepared_written": datetime.datetime.now().isoformat(timespec="seconds")}, L)
    L("")
    L(f"SECTION 3 RESULT: GROUP H {nH} of {GROUP_N} prepared, GROUP L {nL} of {GROUP_N}.")
    if nH < GROUP_N or nL < GROUP_N:
        pass
    L("Nothing has been docked. Run section 4 next, which checks the gate.")
    L(f"full log: {os.path.relpath(L.path, ROOT)}")
    L("# ---- END OF SECTION 3 ----")
    L.close()
    return rows


# --------------------------------------------------------------------------
# Section 4: THE GATE. Checked before any rank is read. Nothing is docked.
# --------------------------------------------------------------------------
def section4():
    L = Log("ligand_flexibility_test_section4_the_gate.txt")
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')} | {posthoc_LABEL}")
    st = read_state()
    prepared = st.get("prepared", {})
    if not prepared:
        raise SystemExit("section 3 has not been run; there are no groups to gate")
    H = sorted((d for d in prepared.values() if d["group"] == "H"), key=lambda d: d["code"])
    Lo = sorted((d for d in prepared.values() if d["group"] == "L"), key=lambda d: d["code"])
    L(f"GROUP H ({len(H)} entries): " + "  ".join(f"{d['code']}:{d['torsions']}" for d in H))
    L(f"GROUP L ({len(Lo)} entries): " + "  ".join(f"{d['code']}:{d['torsions']}" for d in Lo))
    L("")
    mH = median_of([d["torsions"] for d in H]) if H else None
    mL = median_of([d["torsions"] for d in Lo]) if Lo else None
    diff = (mH - mL) if (mH is not None and mL is not None) else None
    L(f"  median torsion count, GROUP H : {mH}")
    L(f"  median torsion count, GROUP L : {mL}")
    L(f"  the difference                : {diff}")
    L(f"  the gate needs it to be        : at least {GATE_MIN_DIFF} (fixed in advance, before any "
      f"number of this test existed)")
    L("")

    short = (len(H) < GROUP_N or len(Lo) < GROUP_N)
    if short:
        verdict = "NOT TESTABLE"
        why = (f"a group is short: GROUP H has {len(H)} and GROUP L has {len(Lo)} prepared "
               f"entries against the {GROUP_N} the plan fixes. Nothing is reworked to rescue it. "
               f"Under the fixed rule this is Outcome C: the ligand-class statement stays an OBSERVATION "
               f"generated by nine cases after their numbers were seen, and may not be called a "
               f"result, a finding or a mechanism anywhere in the paper.")
    elif diff is None or diff < GATE_MIN_DIFF:
        verdict = "FAIL"
        why = (f"the stratification failed: the median torsion counts differ by {diff}, under the "
               f"{GATE_MIN_DIFF} the gate requires. The test is reported as NOT TESTABLE on this "
               f"set and nothing is reworked to rescue it. Under the fixed rule this is Outcome C.")
    else:
        verdict = "PASS"
        why = (f"the stratification worked: the median torsion counts differ by {diff}, at or above "
               f"the {GATE_MIN_DIFF} the gate requires. The test may run. The sixteen are docked at "
               f"DEEPCTRL's settings in section 5 and outcomes A, B and C are applied in section 6.")
    L(f"THE GATE: {verdict}")
    for part in why.split(". "):
        if part.strip():
            L("  " + part.strip() + ("." if not part.strip().endswith(".") else ""))
    L("")
    rows = [{"item": "gate_rule", "value": f"median torsions H minus median torsions L, at least "
                                           f"{GATE_MIN_DIFF}",
             "detail": "fixed before any number of this test existed"},
            {"item": "group_H_size", "value": len(H), "detail": f"of the {GROUP_N} the plan fixes"},
            {"item": "group_L_size", "value": len(Lo), "detail": f"of the {GROUP_N} the plan fixes"},
            {"item": "group_H_entries", "value": " ".join(d["code"] for d in H),
             "detail": " ".join(f"{d['code']}:{d['comp']}:{d['torsions']}" for d in H)},
            {"item": "group_L_entries", "value": " ".join(d["code"] for d in Lo),
             "detail": " ".join(f"{d['code']}:{d['comp']}:{d['torsions']}" for d in Lo)},
            {"item": "median_torsions_H", "value": mH, "detail": "primary measure, BRANCH count"},
            {"item": "median_torsions_L", "value": mL, "detail": "primary measure, BRANCH count"},
            {"item": "median_difference", "value": diff, "detail": "H minus L"},
            {"item": "gate", "value": verdict, "detail": why},
            {"item": "ranks_read", "value": "none", "detail": "the gate is checked "
                                                              "before any rank is read"},
            {"item": "label_in_force", "value": LABEL_IN_FORCE,
             "detail": "unchanged under every outcome"},
            {"item": "role", "value": ROLE_LABEL, "detail": "every number of this test"},
            {"item": "posthoc", "value": posthoc_LABEL, "detail": ""},
            {"item": "standing", "value": "unchanged", "detail": STANDING}]
    write_csv(OUT_GATE, ["item", "value", "detail"], rows, L)
    save_state({"gate": verdict, "gate_why": why, "median_torsions_H": mH,
                "median_torsions_L": mL, "median_difference": diff}, L)
    L("")
    L("Nothing has been docked.")
    L(f"full log: {os.path.relpath(L.path, ROOT)}")
    L("# ---- END OF SECTION 4 ----")
    L.close()
    return verdict


def section5():
    L = Log("ligand_flexibility_test_section5_docking.txt")
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')} | {posthoc_LABEL}")
    L(f"every number is a {ROLE_LABEL}; the overall result stays \"{LABEL_IN_FORCE}\"")
    L(f"  --num_modes {NUM_MODES_DEEPCTRL}, --energy_range {ENERGY_RANGE_DEEPCTRL}, exhaustiveness 32, "
      f"seeds {mod_docking_setup_redock.SEED1 if mod_docking_setup_redock else 20261031} and {mod_docking_setup_redock.SEED2 if mod_docking_setup_redock else 20261107},")
    L(f"  spacing 0.375, the {PASS_A} A mark, docking_setup_redock's sym_rmsd, --local_only on every "
      f"crystal pose.")
    L("")
    load_scripts()
    st = read_state()
    if st.get("gate") != "PASS":
        raise SystemExit(f"the gate is {st.get('gate')!r} and not PASS, so nothing is docked. "
                         f"Section 4's log says why. That is "
                         f"Outcome C and the test is reported as NOT TESTABLE on this set.")
    if md5(mod_docking_setup_redock.VINA_EXE) != mod_docking_setup_redock.VINA_MD5:
        raise SystemExit("the Vina program's md5 has changed since it was recorded; this test is not run")
    prepared = st["prepared"]
    L(f"the gate passed, so the {len(prepared)} prepared entries are docked.")
    L("")

    from rdkit import Chem
    from meeko import MoleculePreparation, PDBQTWriterLegacy

    cols = mod_deep_output_list.COMMON_COLS + ["group", "torsions_pdbqt_BRANCH", "substituted_for"]
    rows, t_all = [], time.time()
    for key in sorted(prepared):
        d = prepared[key]
        case = f"{d['code']}_{d['comp']}"
        L(f"  GROUP {d['group']}  {case}  torsions {d['torsions']}")
        extra = {"group": d["group"], "torsions_pdbqt_BRANCH": d["torsions"],
                 "substituted_for": d.get("substituted_for", "")}
        try:
            p = mod_pocket_control.rebuild_prepared(d, L)
            with open(p["lig"]["pdbqt"], encoding="utf-8") as f:
                lig_txt = f.read()
            lig_rows = mod_docking_setup_redock.heavy_rows(lig_txt)
            lig_map = mod_docking_setup_redock.map_rows_to_mol(lig_rows, p["lig"]["mol"])
            lig_heavy = mod_docking_setup_redock.heavy_copy(Chem.Mol(p["lig"]["mol"]))
            box = {"center": p["box"]["center"], "size": p["box"]["size"]}
        except Exception as e:
            row = dict.fromkeys(mod_deep_output_list.COMMON_COLS, "")
            row.update({"case": case, "block": f"flex_test_group_{d['group']}", "role": ROLE_LABEL,
                        "posthoc": posthoc_LABEL, "label_in_force": LABEL_IN_FORCE,
                        "standing": STANDING,
                        "error": f"could not be rebuilt or read: {str(e).splitlines()[0][:200]}"})
            row.update(extra)
            rows.append(row)
            L(f"    could not be rebuilt or read: {row['error']} "
              f"")
            L(traceback.format_exc(), show=False)
            continue
        outdir = os.path.join(WORK, d["group"], d["code"], "dock")
        runs = [("primary", "vina", 32, mod_docking_setup_redock.SEED1, "pocket box", box),
                ("seed2",   "vina", 32, mod_docking_setup_redock.SEED2, "pocket box", box)]
        got = mod_deep_output_list.dock_deepened(case, f"flex_test_group_{d['group']}", p["receptor"],
                                p["lig"]["pdbqt"], lig_rows, lig_map, lig_heavy,
                                p["ref"]["ref_heavy"], p["ref"]["copies"],
                                p["ref"].get("chains", []), box, outdir, runs, L,
                                standing=STANDING)
        for r in got:
            r.update(extra)
        rows += got
        try:
            refH = Chem.AddHs(p["ref"]["ref_heavy"], addCoords=True)
            q, okw, err = PDBQTWriterLegacy.write_string(MoleculePreparation().prepare(refH)[0])
            if not okw:
                raise RuntimeError(f"Meeko could not write the crystal pose: {err}")
            os.makedirs(outdir, exist_ok=True)
            cp = os.path.join(outdir, "crystal_pose.pdbqt")
            with open(cp, "w", encoding="utf-8", newline="\n") as f:
                f.write(q)
            cmap = mod_docking_setup_redock.map_rows_to_mol(mod_docking_setup_redock.heavy_rows(q), refH)
            chvy = mod_docking_setup_redock.heavy_copy(Chem.Mol(refH))
            got2 = mod_deep_output_list.crystal_both_modes(case, f"flex_test_group_{d['group']}", p["receptor"], cp,
                                          cmap, chvy, p["ref"]["ref_heavy"], p["ref"]["copies"],
                                          box, outdir, L, standing=STANDING)
            for r in got2:
                r.update(extra)
            rows += got2
        except Exception as e:
            L(f"    crystal both modes: ERROR {str(e).splitlines()[0][:200]}")
            L(traceback.format_exc(), show=False)

    write_csv(OUT_RANK, cols, rows, L)
    L("")
    L(f"the whole docking took {(time.time() - t_all) / 60.0:.1f} minutes")
    for r in rows:
        if r["run_id"] == "primary":
            L(f"  GROUP {r['group']}  {r['case']:14s} torsions "
              f"{str(r['torsions_pdbqt_BRANCH']):>3s} | poses "
              f"{str(r['n_poses_returned']):>4s} | Q1 {str(r['Q1_first_rank_within_2A']):>5s} "
              f"| Q2 {str(r['Q2_gap_to_first_within_kcal'] or '-'):>7s}")
    L(f"full log: {os.path.relpath(L.path, ROOT)}")
    L("# ---- END OF SECTION 5 ----")
    L.close()
    return rows


def section6():
    L = Log("ligand_flexibility_test_section6_reading.txt")
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')} | {posthoc_LABEL}")
    if not os.path.exists(OUT_GATE):
        raise SystemExit("section 4 has not been run; the gate has not been checked")
    with open(OUT_GATE, encoding="utf-8") as f:
        gate = {r["item"]: r for r in csv.DictReader(f)}
    verdict = gate.get("gate", {}).get("value", "")
    L(f"THE GATE, read back from the file section 4 wrote: {verdict}")
    L(f"  median torsions H {gate.get('median_torsions_H', {}).get('value', '')}, "
      f"L {gate.get('median_torsions_L', {}).get('value', '')}, difference "
      f"{gate.get('median_difference', {}).get('value', '')}, "
      f"against the {GATE_MIN_DIFF} the gate requires")
    L("")

    rows, mH, mL, perH, perL = [], None, None, [], []
    if verdict == "PASS":
        if not os.path.exists(OUT_RANK):
            raise SystemExit("section 5 has not been run; there are no ranks to read")
        with open(OUT_RANK, encoding="utf-8") as f:
            dock = [r for r in csv.DictReader(f)]
        prim = [r for r in dock if r["run_id"] == "primary"]
        for r in prim:
            v = q1_value(r["Q1_first_rank_within_2A"]) if not r.get("error") else Q1_NOT_FOUND
            note = ""
            if r.get("error"):
                note = (f"errored and counts as Q1 = {Q1_NOT_FOUND}, the worst rank, because "
                        f"a case that never shows the true pose as {Q1_NOT_FOUND} "
                        f"and never a dropped row")
            (perH if r["group"] == "H" else perL).append((r["case"], r["torsions_pdbqt_BRANCH"],
                                                          r["Q1_first_rank_within_2A"], v, note))
        L("GROUP H, the many-torsion group, primary run of each case:")
        for case, t, raw, v, note in sorted(perH):
            L(f"  {case:14s} torsions {str(t):>3s} | Q1 {str(raw):>5s} -> {v}"
              + (f"  [{note}]" if note else ""))
        L("GROUP L, the few-torsion group, primary run of each case:")
        for case, t, raw, v, note in sorted(perL):
            L(f"  {case:14s} torsions {str(t):>3s} | Q1 {str(raw):>5s} -> {v}"
              + (f"  [{note}]" if note else ""))
        L("")
        mH = median_of([v for _c, _t, _r, v, _n in perH]) if perH else None
        mL = median_of([v for _c, _t, _r, v, _n in perL]) if perL else None
        L(f"  median Q1 in GROUP H : {mH}")
        L(f"  median Q1 in GROUP L : {mL}")
        L(f"  H minus L            : {(mH - mL) if (mH is not None and mL is not None) else '-'}")
        L("")

    if verdict != "PASS":
        reading = "Outcome C"
        words = ("INCONCLUSIVE. The gate did not pass, so under the fixed rule this is Outcome C whatever "
                 "else is true. The ligand-class statement stays an OBSERVATION in the "
                 "Discussion, labelled as generated by nine cases after their numbers were seen "
                 "and not tested, and it may not be called a result, a finding or a mechanism "
                 "anywhere in the paper.")
    elif mH is None or mL is None:
        reading = "Outcome C"
        words = ("INCONCLUSIVE. A group has no primary run to read, so no median exists. Under "
                 "anything other than Outcome A or Outcome B is Outcome C. The ligand-class "
                 "statement stays an OBSERVATION only.")
    elif mH >= READING_A_H_MIN and mL <= READING_A_L_MAX:
        reading = "Outcome A"
        words = (f"LIGAND CLASS CONFIRMED. Median Q1 in GROUP H is {mH}, at or above the "
                 f"{READING_A_H_MIN} (f) fixed, and median Q1 in GROUP L is {mL}, at or below the "
                 f"{READING_A_L_MAX} it fixed. The hypothesis is confirmed on a set whose "
                 f"numbers did not exist when it was written. The paper may state as a result "
                 f"that conventional scoring functions cannot rank the true pose of an elongated "
                 f"flexible ligand, in any site class.")
    elif mH <= READING_B_MAX and mL <= READING_B_MAX:
        reading = "Outcome B"
        words = (f"NO LIGAND-CLASS EFFECT. Median Q1 in GROUP H is {mH} and median Q1 in GROUP L "
                 f"is {mL}, both at or below the {READING_B_MAX} fixed in advance. The nine-case pattern "
                 f"was a coincidence of nine cases. The ligand-class statement is WITHDRAWN IN "
                 f"FULL from the paper, and the Discussion says it was generated, tested and "
                 f"refuted.")
    else:
        reading = "Outcome C"
        words = (f"INCONCLUSIVE. Median Q1 in GROUP H is {mH} and median Q1 in GROUP L is {mL}, "
                 f"which is neither Outcome A ({READING_A_H_MIN} and {READING_A_L_MAX}) nor "
                 f"Outcome B ({READING_B_MAX} and {READING_B_MAX}). Under (f) that is Outcome C. "
                 f"The ligand-class statement stays an OBSERVATION in the Discussion, labelled as "
                 f"generated by nine cases after their numbers were seen and not tested, and it "
                 f"may not be called a result, a finding or a mechanism anywhere in the paper.")

    L(f"Result: {reading}.")
    L("")
    for part in words.split(". "):
        if part.strip():
            L("  " + part.strip() + ("." if not part.strip().endswith(".") else ""))
    L(f'  - THE OVERALL RESULT STAYS "{LABEL_IN_FORCE}".')

    srows = [
        {"item": "test", "value": "the ligand-class comparison",
         "detail": "sixteen new Astex pockets, site class held constant, only the ligand varies"},
        {"item": "rule_applied", "value": f"Outcome A {READING_A_H_MIN} and "
                                         f"{READING_A_L_MAX}, Outcome B {READING_B_MAX}, gate "
                                         f"{GATE_MIN_DIFF}, not-found {Q1_NOT_FOUND}",
         "detail": "all fixed before any number of this test existed"},
        {"item": "gate", "value": verdict,
         "detail": gate.get("gate", {}).get("detail", "")},
        {"item": "median_torsions_H", "value": gate.get("median_torsions_H", {}).get("value", ""),
         "detail": "primary measure, the BRANCH count of the Meeko PDBQT"},
        {"item": "median_torsions_L", "value": gate.get("median_torsions_L", {}).get("value", ""),
         "detail": "primary measure, the BRANCH count of the Meeko PDBQT"},
        {"item": "group_H_entries", "value": gate.get("group_H_entries", {}).get("value", ""),
         "detail": gate.get("group_H_entries", {}).get("detail", "")},
        {"item": "group_L_entries", "value": gate.get("group_L_entries", {}).get("value", ""),
         "detail": gate.get("group_L_entries", {}).get("detail", "")},
        {"item": "Q1_group_H", "value": " ".join(f"{c}:{v}" for c, _t, _r, v, _n in sorted(perH)),
         "detail": f"primary run of each case; a true pose never found counts as {Q1_NOT_FOUND}"},
        {"item": "Q1_group_L", "value": " ".join(f"{c}:{v}" for c, _t, _r, v, _n in sorted(perL)),
         "detail": f"primary run of each case; a true pose never found counts as {Q1_NOT_FOUND}"},
        {"item": "median_Q1_H", "value": mH if mH is not None else "", "detail": "primary statistic"},
        {"item": "median_Q1_L", "value": mL if mL is not None else "", "detail": "primary statistic"},
        {"item": "median_Q1_H_minus_L",
         "value": (mH - mL) if (mH is not None and mL is not None) else "",
         "detail": "the primary statistic"},
        {"item": "reading", "value": reading, "detail": words},
        {"item": "site_class_claim", "value": "DROPPED IN FULL",
         "detail": "under every outcome. 6S2M rank 43 against the 6EIZ barrel's "
                   "rank 31; 6S2M's 43 appears beside the barrel's 31 everywhere"},
        {"item": "discovery_set_used_as_test_data", "value": "NO",
         "detail": "The nine DEEPCTRL ranks state the hypothesis and may never test it"},
        {"item": "label_in_force", "value": LABEL_IN_FORCE,
         "detail": "unchanged by this test under all three outcomes"},
        {"item": "pocket_control_pass_rule", "value": "untouched", "detail": mod_deep_output_list.POCKETCTRL_STANDING if mod_deep_output_list else
                                                                "POCKETCTRL FAIL stands"},
        {"item": "deep_list_reading", "value": "untouched", "detail": "Outcome 2 stands"},
        {"item": "role", "value": ROLE_LABEL, "detail": "every number of this test"},
        {"item": "posthoc", "value": posthoc_LABEL, "detail": ""},
    ]
    write_csv(OUT_SUM, ["item", "value", "detail"], srows, L)
    save_state({"reading": reading, "median_Q1_H": mH, "median_Q1_L": mL}, L)
    L(f"full log: {os.path.relpath(L.path, ROOT)}")
    L("# ---- END OF SECTION 6 ----")
    L.close()
    return reading


def main():
    ok = ("1", "2", "3", "4", "5", "6", "all", "rerun")
    if len(sys.argv) < 2 or sys.argv[1] not in ok:
        sys.exit(2)
    k = sys.argv[1]
    os.makedirs(WORK, exist_ok=True)
    shown = ("all sections" if k == "all" else
             "sections 3 to 6, keeping section 2's selection table" if k == "rerun" else
             SEC_NAMES.get(int(k)))
    print(f"ligand_flexibility_test, section {k}: {shown}.")
    print(f"{posthoc_LABEL}. Every number is a {ROLE_LABEL}.")
    print(f'The overall result stays "{LABEL_IN_FORCE}".\n')
    if not section1():
        raise SystemExit("STOP: section 1 did not pass, so nothing is fetched and nothing is docked.")
    if k in ("2", "all"):
        section2()
    if k in ("3", "all", "rerun"):
        section3()
    if k in ("4", "all", "rerun"):
        section4()
    if k in ("5", "all", "rerun"):
        section5()
    if k in ("6", "all", "rerun"):
        section6()


if __name__ == "__main__":
    main()
