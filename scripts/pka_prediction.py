"""Predicted side-chain pKa at candidate catalytic positions (PROPKA).

Run from the repository root:  python scripts/pka_prediction.py
"""
import os, sys, csv, math, time, datetime, platform, traceback, hashlib, logging
sys.dont_write_bytecode = True
import numpy as np

ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
LOGDIR  = os.path.join(RESULTS, "logs")
WORK    = os.path.join(RESULTS, "propka_work")
DATA    = os.path.join(ROOT, "data")
CCDDIR  = os.path.join(DATA, "ccd")
ROTDIR  = os.path.join(DATA, "rotamers")

LUMSUM  = os.path.join(RESULTS, "lumen_summary.csv")
LINRES  = os.path.join(RESULTS, "lining_residues.csv")
CATPOS  = os.path.join(RESULTS, "catalytic_positions.csv")
REACHT  = os.path.join(RESULTS, "reach_table.csv")
HB_PAIR = os.path.join(RESULTS, "hbond_pairs.csv")
ROT20   = os.path.join(RESULTS, "rotamer_pairs.csv")
POS20   = os.path.join(RESULTS, "rotamer_positions.csv")

OUT_WT   = os.path.join(RESULTS, "pka_wildtype_baseline.csv")
OUT_MUT  = os.path.join(RESULTS, "pka_predictions.csv")
OUT_GRP  = os.path.join(RESULTS, "pka_all_groups.csv")
OUT_BURT = os.path.join(RESULTS, "pka_burton_triad.csv")
OUT_SUM  = os.path.join(RESULTS, "pka_summary.csv")
OUT_NOTRUN = os.path.join(RESULTS, "pka_NOT_RUN.csv")


SEC_NAMES = {1: "smoke_run_and_checks", 2: "wildtype_baselines",
             3: "mutants", 4: "burton_and_summary"}

LABEL_IN_FORCE = "Inconclusive, test not sensitive"
POSE_LABEL     = "failed pose control"

#. PROPKA reports a pKa for these seven. The other four candidates are
# OUTSIDE level 5 and are written as outside it, never as failures.
IONISABLE = ["ASP", "GLU", "HIS", "CYS", "TYR", "LYS", "ARG"]
ACIDIC    = {"ASP", "GLU", "CYS", "TYR"}       # neutral when pKa is ABOVE pH
BASIC     = {"LYS", "ARG", "HIS"}              # neutral when pKa is BELOW pH

WORKING_PH    = 7.0        #: PROPKA's own default, and's flag is read here
SMOKE_BARREL  = "4PNA"
BUDGET_HOURS  = 3.0
N_SEQ_POS     = 458
N_PRIMARY     = 61

#. Section 1 stops if the installed package disagrees with any of these.
K7_DEFAULTS = {"pH": 7.0, "reference": "neutral", "keep_protons": False,
               "protonate_all": False, "titrate_only": None, "chains": None}
K7_PARAMS = {"coulomb_diel": 80.0, "desolv_cutoff": 20.0, "buried_cutoff": 15.0,
             "coulomb_cutoff1": 4.0, "coulomb_cutoff2": 10.0,
             "desolvationPrefactor": -13.0,
             "desolvationSurfaceScalingFactor": 0.25,
             "CYS_HIS_exception": 1.6, "CYS_CYS_exception": 3.6,
             "min_pka": 0.0, "max_pka": 10.0}
K7_VERSION = "3.5.1"

mod_catalytic_suitability = None


# ------------------------------------------------------------------ helpers
def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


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


def fmt(v, n=4):
    if v is None or v == "":
        return ""
    if isinstance(v, float):
        if not np.isfinite(v):
            return ""
        return f"{v:.{n}f}"
    return str(v)


def write_csv(path, cols, rows, L, nd=4):
    moved = keep_earlier(path)
    if moved:
        L(f"earlier {os.path.basename(path)} kept as {os.path.basename(moved)}")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(r.get(k), nd) for k in cols})
    L(f"written: {os.path.relpath(path, ROOT)} ({len(rows)} rows)")


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def fnum(s):
    try:
        if s is None or s == "":
            return None
        return float(s)
    except ValueError:
        return None


def stamp(L, inputs, extra=""):
    try:
        import gemmi
        gv = gemmi.__version__
    except Exception:
        gv = "(absent)"
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')}")
    L(f"interpreter {sys.executable}")
    L(f"Python {platform.python_version()} on {platform.platform()} | "
      f"numpy {np.__version__} | gemmi {gv}{extra}")
    for p in inputs:
        if os.path.exists(p):
            L(f"input {os.path.relpath(p, ROOT)} md5 {md5(p)}")
        else:
            L(f"input {os.path.relpath(p, ROOT)} MISSING")


# ------------------------------------------------------- the PDB this writes
def chain_map(chains):
    names = sorted(chains)
    if len(names) > 26:
        raise RuntimeError(f"{len(names)} chains cannot be mapped to single "
                           f"PDB characters")
    fwd = {nm: chr(ord("A") + i) for i, nm in enumerate(names)}
    if len(set(fwd.values())) != len(fwd):
        raise RuntimeError("the chain map is not one to one")
    return fwd, {v: k for k, v in fwd.items()}


def pdb_atom_line(serial, name, resname, chain, resnum, xyz, element):
    """One ATOM record in the fixed PDB columns PROPKA reads. The atom name is
    padded the standard way: a one-letter element starts in column 14.
    EVERY LINE IS CHECKED TO BE EXACTLY 78 CHARACTERS before it is returned.
    A field that overruns its columns shifts every field after it and PROPKA
    reads a wrong number out of the wrong place, which is how 4PNB failed during
    development: a three-character chain name pushed the
    coordinates two columns right. The guard makes that impossible to repeat
    silently, for a chain name, a coordinate, a serial or a residue number."""
    nm = name if len(name) >= 4 else " " + name
    if len(chain) != 1:
        raise RuntimeError(f"chain id {chain!r} is not one character; it must be "
                           f"mapped with chain_map() before writing")
    line = (f"ATOM  {serial:5d} {nm:<4s} {resname:>3s} {chain:1s}{resnum:4d}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{1.00:6.2f}{0.00:6.2f}"
            f"          {element:>2s}")
    if len(line) != 78:
        raise RuntimeError(
            f"the ATOM record came out {len(line)} characters and not 78, so a "
            f"field has overrun its columns: serial {serial}, name {name!r}, "
            f"residue {resname!r} {resnum}, chain {chain!r}, xyz {xyz}. "
            f"Nothing was written.")
    return line


def write_pdb(path, atoms, fwd=None):
    """atoms: ordered list of (chain, resnum, resname, atomname, element, xyz).
    fwd maps this project's chain names to the single PDB character; built by
    chain_map(). A TER closes each chain, as PROPKA expects for a multi-chain
    assembly."""
    if fwd is None:
        fwd = {c: c for c in {a[0] for a in atoms}}
    with open(path, "w", encoding="utf-8") as f:
        serial, last_chain, last = 1, None, None
        for (ch0, rn, rname, an, el, xyz) in atoms:
            ch = fwd[ch0]
            if last_chain is not None and ch != last_chain:
                f.write(f"TER   {serial:5d}      {last[2]:>3s} {last[0]:1s}"
                        f"{last[1]:4d}\n")
                serial += 1
            f.write(pdb_atom_line(serial, an, rname, ch, rn, xyz, el) + "\n")
            serial += 1
            last_chain, last = ch, (ch, rn, rname)
        if last is not None:
            f.write(f"TER   {serial:5d}      {last[2]:>3s} {last[0]:1s}"
                    f"{last[1]:4d}\n")
        f.write("END\n")


def read_pdb_back(path):
    """A minimal reader, used only to check the writer's own columns."""
    out = []
    for line in open(path, encoding="utf-8"):
        if not line.startswith("ATOM"):
            continue
        out.append((line[21], int(line[22:26]), line[17:20].strip(),
                    line[12:16].strip(),
                    (float(line[30:38]), float(line[38:46]), float(line[46:54])),
                    line[76:78].strip()))
    return out


# ------------------------------------------------------------ PROPKA itself
def run_propka(pdb_path):
    import propka.run
    return propka.run.single(str(pdb_path), optargs=(), write_pka=False)


def extract_groups(mol):
    """Every titratable group PROPKA returned, with the conformation it came
    from. Written defensively and the object's own shape is printed in section
    1, so a change in the package is diagnosed from the log and not guessed at."""
    confs = getattr(mol, "conformations", None)
    if not confs:
        raise RuntimeError("the PROPKA result carries no conformations")
    key = "AVR" if "AVR" in confs else sorted(confs)[0]
    conf = confs[key]
    groups = getattr(conf, "groups", None)
    if groups is None:
        raise RuntimeError("the PROPKA conformation carries no groups")
    out = []
    for g in groups:
        pka = getattr(g, "pka_value", None)
        if pka is None:
            continue
        at = getattr(g, "atom", None)
        gtype = getattr(g, "residue_type", None) or getattr(g, "type", None) or "?"
        out.append(dict(group_type=str(gtype),
                        chain=str(getattr(at, "chain_id", "") or ""),
                        resnum=getattr(at, "res_num", None),
                        resname=str(getattr(at, "res_name", "") or "").strip(),
                        pka=float(pka),
                        model_pka=float(getattr(g, "model_pka", float("nan"))),
                        buried=float(getattr(g, "buried", float("nan")))
                        if getattr(g, "buried", None) is not None else None))
    return key, out


# -------------------------------------------------- structures and mutants
def load_struct(path):
    g, residues, flat = mod_catalytic_suitability.inner_atoms(path)
    xyz = np.array([f[4] for f in flat], float)
    el = [f[3] for f in flat]
    rad = np.array([mod_catalytic_suitability.SIMPLE2[e] for e in el], float)
    keys = [(f[0], f[1]) for f in flat]
    order, seen = [], set()
    for k in keys:
        if k not in seen:
            seen.add(k); order.append(k)
    return dict(residues=residues, xyz=xyz, el=el, rad=rad, keys=keys,
                order=order, axis=np.asarray(g["axis"], float),
                cpoint=np.asarray(g["cpoint"], float),
                window=tuple(float(x) for x in g["window"]),
                n_inner=int(g["n_inner"]),
                rmax=float(rad.max()) if len(rad) else 0.0,
                chains=sorted({c for c, _ in keys}),
                **dict(zip(("chain_to_pdb", "pdb_to_chain"),
                           chain_map({c for c, _ in keys}))))


def frame_check(st, row):
    want_h = int(row["helices_found"])
    want_lo, want_hi = float(row["window_lo_A"]), float(row["window_hi_A"])
    d = max(abs(st["window"][0] - want_lo), abs(st["window"][1] - want_hi))
    return (st["n_inner"] == want_h and d <= 0.005), st["n_inner"], want_h, d


def residue_atoms(st, key, resname=None, side=None, cand=None, tmpl=None):
    """The atom records for one residue: wild type, or the candidate with its
    rebuilt side chain.: the wild-type N, CA, C and O are kept and only
    CB outward is rebuilt."""
    rec = st["residues"][key]
    ch, rn = key
    out = []
    if side is None:
        for nm, xyz in rec["atoms"].items():
            out.append((ch, rn, rec["resname"], nm, rec["el"][nm], xyz))
        return out
    for nm in ("N", "CA", "C", "O", "OXT"):
        if nm in rec["atoms"]:
            out.append((ch, rn, cand, nm, rec["el"][nm], rec["atoms"][nm]))
    for nm in tmpl.sidechain:
        out.append((ch, rn, cand, nm, tmpl.el[nm], side[nm]))
    return out


def wildtype_atoms(st):
    return [a for k in st["order"] for a in residue_atoms(st, k)]


def build_mutant(st, resnum, cand, tmpl, libr, reach):
    t = tmpl[cand]
    newside, placeable, overlaps, chis_used, kept = {}, {}, {}, [], []
    for ch in st["chains"]:
        key = (ch, resnum)
        rec = st["residues"].get(key)
        if rec is None:
            continue
        if not all(nm in rec["atoms"] for nm in ("N", "CA", "C")):
            kept.append(ch); continue
        phi, psi = mod_catalytic_suitability.phi_psi(st["residues"], key)
        if phi is None or psi is None:
            kept.append(ch); continue
        b = mod_catalytic_suitability.snap_bin(phi, psi)
        A, probs, chis, mob = mod_catalytic_suitability.rotamer_block(t, libr[cand], b)
        if A.shape[0] == 0:
            kept.append(ch); continue
        j = int(np.argmax(probs))
        bb = {nm: rec["atoms"][nm] for nm in ("N", "CA", "C")}
        Y = mod_catalytic_suitability.place_only(t, A[j:j + 1], mob, bb)[0]
        own = np.array([i for i, k in enumerate(st["keys"]) if k == key], int)
        mask = np.ones(len(st["xyz"]), bool); mask[own] = False
        dca = np.linalg.norm(st["xyz"] - bb["CA"], axis=1)
        cut = reach[cand] + st["rmax"] - mod_catalytic_suitability.CLASH_ALLOWANCE_A
        sel = np.where(mask & (dca <= cut))[0]
        rads = np.array([mod_catalytic_suitability.SIMPLE2[t.el[nm]] for nm in t.sidechain], float)
        if len(sel):
            d = np.linalg.norm(Y[:, None, :] - st["xyz"][None, sel, :], axis=2)
            ov = float(((rads[:, None] + st["rad"][sel][None, :]) - d).max())
        else:
            ov = -99.0
        newside[ch] = {nm: Y[k] for k, nm in enumerate(t.sidechain)}
        placeable[ch] = bool(ov <= mod_catalytic_suitability.CLASH_ALLOWANCE_A)
        overlaps[ch] = ov
        chis_used.append(tuple(round(float(c), 1) for c in chis[j]))
    atoms = []
    for key in st["order"]:
        ch, rn = key
        if rn == resnum and ch in newside:
            atoms += residue_atoms(st, key, side=newside[ch], cand=cand, tmpl=t)
        else:
            atoms += residue_atoms(st, key)
    info = dict(n_sub=len(newside), n_kept=len(kept),
                n_distinct_chi=len(set(chis_used)),
                placeable=placeable, overlaps=overlaps,
                chains_sub=sorted(newside))
    return atoms, info


# ===================================================================== SECTION 1
def section1(L):
    global mod_catalytic_suitability
    stamp(L, [LUMSUM, LINRES, CATPOS, REACHT, HB_PAIR, ROT20, POS20])
    L("")
    L("SECTION 1. The disclosure re-checked against the installed")
    L("package, planted-answer checks of the code new in this script, THEN")
    L("the smoke run on one wild-type barrel, then the projected run time.")
    L("")
    L(f"overall result, unchanged: {LABEL_IN_FORCE}")
    L(f"every Vina number still carries: {POSE_LABEL}")
    L("")
    fails = []

    def check(name, ok, got=""):
        L(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"   got {got}" if got != "" else ""))
        if not ok:
            fails.append(name)

    def not_run(reason):
        rows = [dict(item="23", level="5", status="NOT RUN", reason=reason,
                     inference="none: fixes in advance that nothing is "
                     "inferred from the absence of level 5",
                     other_items=" are unaffected and "
                     "stand as catalytic_suitability wrote them",
                     substitute_method="none: allows no other pKa method "
                     "on any ground")]
        write_csv(OUT_NOTRUN, ["item", "level", "status", "reason", "inference",
                               "other_items", "substitute_method"], rows, L)

    # ---------------------------------------------------------------- 1a
    L("1a. catalytic_suitability's code is imported and its constants are checked, not copied")
    mod_catalytic_suitability = None
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "mod_catalytic_suitability", os.path.join(ROOT, "scripts", "catalytic_suitability.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    mod_catalytic_suitability = m
    mod_catalytic_suitability.mod_ligand_shapes = mod_catalytic_suitability.load_script("mod_ligand_shapes", "ligand_shapes.py")
    mod_catalytic_suitability.mod_descriptive_measures = mod_catalytic_suitability.load_script("mod_descriptive_measures", "descriptive_measures.py")
    mod_catalytic_suitability.mod_lumen_profiles = mod_catalytic_suitability.load_script("mod_lumen_profiles", "lumen_profiles.py")
    check("SIMPLE2 is the set in force", mod_catalytic_suitability.SIMPLE2 == mod_catalytic_suitability.mod_ligand_shapes.SIMPLE2, str(mod_catalytic_suitability.SIMPLE2))
    check("the backbone set is the one descriptive_measures used", mod_catalytic_suitability.BACKBONE == mod_catalytic_suitability.mod_descriptive_measures.BACKBONE)
    check("the eleven candidates are in the fixed order",
          mod_catalytic_suitability.CANDIDATES == mod_catalytic_suitability.mod_descriptive_measures.CANDIDATES, ", ".join(mod_catalytic_suitability.CANDIDATES))
    check("the clash allowance is the rotamer-library rule's 0.5 A",
          abs(mod_catalytic_suitability.CLASH_ALLOWANCE_A - 0.5) < 1e-12, str(mod_catalytic_suitability.CLASH_ALLOWANCE_A))
    check("the rotamer library is pinned to the disclosed identification code",
          mod_catalytic_suitability.ROT_EXPECT_ID == "196875718", mod_catalytic_suitability.ROT_EXPECT_ID)
    check("the seven ionisable candidates are a subset of the eleven",
          set(IONISABLE) <= set(mod_catalytic_suitability.CANDIDATES),
          "outside level 5: " + ", ".join(sorted(set(mod_catalytic_suitability.CANDIDATES) - set(IONISABLE))))

    # ---------------------------------------------------------------- 1b
    L("")
    L("1b. the disclosure re-checked against the package as installed.")
    L("    was written before any value from PROPKA existed; if the")
    L("    installed package no longer matches it, the disclosure is stale and")
    L("    this script stops instead of computing against an undisclosed build.")
    try:
        import propka, propka.run, propka.lib, propka.parameters
    except Exception as e:
        L(f"    propka could not be imported: {type(e).__name__}: {e}")
        not_run(f"propka could not be imported in this interpreter: "
                f"{type(e).__name__}: {e}")
        return None
    ver = getattr(propka, "__version__", "")
    L(f"    propka version: {ver}")
    check(f"the version is the disclosed {K7_VERSION}", ver == K7_VERSION, ver)
    o = propka.lib.loadOptions(("dummy.pdb",))
    for k, want in K7_DEFAULTS.items():
        got = getattr(o, k, "<absent>")
        check(f"option {k} is still {want!r}", got == want, repr(got))
    P = propka.parameters.Parameters()
    for k, want in K7_PARAMS.items():
        got = getattr(P, k, None)
        ok = got is not None and abs(float(got) - float(want)) < 1e-9
        check(f"parameter {k} is still {want}", ok, repr(got))
    L("    write_pka is passed as False, so every output stays under results\\ and")
    L("    nothing is written beside the input.")
    logging.getLogger("propka").setLevel(logging.ERROR)
    logging.basicConfig(level=logging.ERROR)
    L("    propka's own logging is set to ERROR so the console stays readable.")
    L("    That changes no value.")

    # ---------------------------------------------------------------- 1c
    L("")
    L("1c. planted-answer checks of the PDB writer, on geometry with a known")
    L("    answer, because PROPKA reads fixed columns and a column out of place")
    L("    is a silent wrong answer")
    os.makedirs(WORK, exist_ok=True)
    tp = os.path.join(WORK, "_planted_writer.pdb")
    planted = [("A", 7, "GLU", "N", "N", (1.234, -5.678, 9.012)),
               ("A", 7, "GLU", "CA", "C", (2.000, 0.000, -3.500)),
               ("A", 7, "GLU", "OE1", "O", (-11.111, 22.222, -33.333)),
               ("A-2", 7, "GLU", "CA", "C", (0.500, 0.500, 0.500))]
    pfwd, pinv = chain_map({a[0] for a in planted})
    check("a symmetry-generated chain name maps to one PDB character",
          pfwd == {"A": "A", "A-2": "B"}, str(pfwd))
    write_pdb(tp, planted, pfwd)
    back = read_pdb_back(tp)
    check("every planted atom reads back", len(back) == len(planted), f"{len(back)}")
    if len(back) == len(planted):
        worst = max(max(abs(a - b) for a, b in zip(p[5], q[4]))
                    for p, q in zip(planted, back))
        check("every written ATOM record is exactly 78 characters",
              all(len(x) == 78 for x in open(tp, encoding="utf-8").read().splitlines()
                  if x.startswith("ATOM")),
              "a field overrunning its columns is what broke 4PNB")
        check("the chain maps back to the name this project uses",
              [pinv[q[0]] for q in back] == [p[0] for p in planted],
              str([pinv[q[0]] for q in back]))
        check("coordinates survive the fixed columns to 0.001 A", worst <= 0.0005,
              f"largest difference {worst:.6f} A")
        check("chain, residue number, residue name, atom name and element land in "
              "their own columns",
              all((pinv[q[0]], q[1], q[2], q[3], q[5])
                  == (p[0], p[1], p[2], p[3], p[4])
                  for p, q in zip(planted, back)))
    txt = open(tp, encoding="utf-8").read().splitlines()
    check("a chain change writes a TER", sum(1 for x in txt if x.startswith("TER")) == 2,
          f"{sum(1 for x in txt if x.startswith('TER'))} TER records")
    check("the file ends with END", txt[-1].strip() == "END", txt[-1])

    # ---------------------------------------------------------------- 1d
    L("")
    L(f"1d. planted-answer check of the mutant builder on {SMOKE_BARREL}")
    files = {r["structure_id"]: (os.path.join(ROOT, r["file"].replace("/", os.sep)),
                                 r["barrel_id"], r["kind"])
             for r in read_csv(LUMSUM) if r["role"] == "primary"}
    reach = {r["residue"]: fnum(r["reach_ccd_A"]) for r in read_csv(REACHT)}
    tmpl = {res: mod_catalytic_suitability.Template(res, os.path.join(CCDDIR, f"{res}.cif"))
            for res in mod_catalytic_suitability.CANDIDATES}
    sumrows = {r["structure_id"]: r for r in read_csv(LUMSUM)}
    st = load_struct(files[SMOKE_BARREL][0])
    L(f"    {SMOKE_BARREL}: {len(st['chains'])} chains, {len(st['xyz'])} heavy atoms "
      f"in lumen_profiles's set")
    ok, got_h, want_h, dwin = frame_check(st, sumrows[SMOKE_BARREL])
    check("the frame reproduces the stored run, on this interpreter and this gemmi", ok,
          f"helices {got_h} against {want_h}, window differs by {dwin:.6f} A")
    bins = set()
    for key in st["order"]:
        ph, ps = mod_catalytic_suitability.phi_psi(st["residues"], key)
        if ph is not None and ps is not None:
            bins.add(mod_catalytic_suitability.snap_bin(ph, ps))
    libr = {}
    for res in mod_catalytic_suitability.CANDIDATES:
        _h, rr = mod_catalytic_suitability.parse_rot_lib(
            os.path.join(ROTDIR, res.lower() + mod_catalytic_suitability.ROT_STEP1_SUFFIX), bins=bins)
        libr[res] = rr
    wt = wildtype_atoms(st)
    mut, info = build_mutant(st, 25, "GLU", tmpl, libr, reach)
    check("the wild type writes every atom of lumen_profiles's set",
          len(wt) == len(st["xyz"]), f"{len(wt)} of {len(st['xyz'])}")
    L(f"    GLU at residue 25: substituted on {info['n_sub']} chains, "
      f"{info['n_kept']} kept wild type, {info['n_distinct_chi']} distinct chi set(s)")
    wtmap = {(a[0], a[1], a[3]): a[5] for a in wt}
    moved_outside, moved_backbone, renamed = 0, 0, 0
    cb_shift = []
    for a in mut:
        ch, rn, rname, an = a[0], a[1], a[2], a[3]
        k = (ch, rn, an)
        same = (k in wtmap
                and max(abs(x - y) for x, y in zip(a[5], wtmap[k])) <= 1e-9)
        if rn == 25:
            if an in mod_catalytic_suitability.BACKBONE:
                if not same:
                    moved_backbone += 1
            elif an == "CB" and k in wtmap:
                cb_shift.append(
                    math.dist(a[5], wtmap[k]))
            if rname == "GLU":
                renamed += 1
        elif k in wtmap and not same:
            moved_outside += 1
    check("no atom of any OTHER residue moved at all", moved_outside == 0,
          f"{moved_outside} atoms moved")
    check("the substituted residue keeps its wild-type N, CA, C and O exactly "
          "", moved_backbone == 0, f"{moved_backbone} backbone atoms moved")
    if cb_shift:
        L(f"    the rebuilt CB sits {min(cb_shift):.4f} to {max(cb_shift):.4f} A "
          f"from the wild-type CB over {len(cb_shift)} chains.")
        L("    THIS IS A MEASUREMENT AND NOT A GATE, and a non-zero value is")
        L("    EXPECTED: rebuilds FROM CB OUTWARD, so the CB comes from the")
        L("    dictionary's idealised bond lengths and angles and not from the")
        L("    crystal's. catalytic_suitability's own 1g check measured the same idealisation")
        L("    at 0.0679 to 0.4045 A rmsd over eight candidate types. No threshold")
        L("    is invented for it here, because the backbone identity above is what")
        L("    the build has to get right and that is gated exactly.")
    check("the substituted residue is renamed on every substituted chain",
          renamed > 0, f"{renamed} atom records carry GLU at residue 25")
    nb = sum(1 for a in mut if a[1] == 25 and a[2] == "GLU"
             and a[3] not in mod_catalytic_suitability.BACKBONE)
    check("each substituted chain carries the candidate's side-chain atoms",
          nb == info["n_sub"] * len(tmpl["GLU"].sidechain),
          f"{nb} side-chain atoms over {info['n_sub']} chains")

    if fails:
        L("")
        L(f"SECTION 1 STOPPED BEFORE THE SMOKE RUN: {len(fails)} check(s) failed: "
          + ", ".join(fails))
        L("No pKa was computed. This is NOT's smoke-run failure; it is this")
        L("script's own code failing its planted checks, and it is diagnosed before")
        L("anything is changed.")
        return None

    # ---------------------------------------------------------------- 1e
    L("")
    L(f"1e. THE SMOKE RUN: wild-type {SMOKE_BARREL} through PROPKA.")
    smoke_pdb = os.path.join(WORK, f"{SMOKE_BARREL}_wildtype.pdb")
    write_pdb(smoke_pdb, wt, st["chain_to_pdb"])
    t0 = time.time()
    try:
        mol = run_propka(smoke_pdb)
    except Exception as e:
        L("")
        L(f"    THE SMOKE RUN FAILED: {type(e).__name__}: {e}")
        L(traceback.format_exc())
        not_run(f"the smoke run on wild-type {SMOKE_BARREL} failed: "
                f"{type(e).__name__}: {e}")
        return None
    dt = time.time() - t0
    L(f"    the run completed in {dt:.2f} s")
    L("")
    L("    the returned object's own shape, printed so that a change in the")
    L("    package is diagnosed from this log and never guessed at:")
    confs = getattr(mol, "conformations", {}) or {}
    L(f"      conformations: {sorted(confs)}")
    try:
        key, groups = extract_groups(mol)
    except Exception as e:
        L("")
        L(f"    THE RUN COMPLETED BUT ITS RESULT COULD NOT BE READ: "
          f"{type(e).__name__}: {e}")
        L(traceback.format_exc())
        try:
            L(f"      type: {type(mol).__name__}")
            L(f"      attributes: {', '.join(sorted(a for a in dir(mol) if not a.startswith('_')))}")
            cs = getattr(mol, "conformations", None)
            L(f"      conformations: {sorted(cs) if cs else cs}")
            if cs:
                c0 = cs[sorted(cs)[0]]
                L(f"      conformation attributes: "
                  f"{', '.join(sorted(a for a in dir(c0) if not a.startswith('_')))}")
                gs = getattr(c0, "groups", None)
                L(f"      groups: {type(gs).__name__}, "
                  f"{len(gs) if gs is not None else 'n/a'}")
                if gs:
                    L(f"      group attributes: "
                      f"{', '.join(sorted(a for a in dir(gs[0]) if not a.startswith('_')))}")
        except Exception as e2:
            L(f"      the object could not be introspected either: {e2}")
        return None
    L(f"      conformation used: {key}")
    L(f"      titratable groups returned: {len(groups)}")
    if groups:
        g0 = confs[key].groups[0]
        attrs = [a for a in ("residue_type", "type", "pka_value", "model_pka",
                             "buried", "atom") if hasattr(g0, a)]
        L(f"      attributes read off a group: {', '.join(attrs)}")
    check("the smoke run returned at least one titratable group", len(groups) >= 1,
          f"{len(groups)} groups")
    for g in groups[:8]:
        L(f"      {g['group_type']:<6s} {g['chain']}{g['resnum']}  "
          f"pKa {g['pka']:.2f}  model {g['model_pka']:.2f}")
    if len(groups) > 8:
        L(f"      ... and {len(groups) - 8} more")
    if fails:
        L("")
        not_run("the smoke run returned no titratable group")
        return None

    # ---------------------------------------------------------------- 1f
    npos = len({(r["structure_id"], int(r["resnum"])) for r in read_csv(POS20)})
    check(f"the sequence-position count is the {N_SEQ_POS} catalytic_suitability wrote",
          npos == N_SEQ_POS, str(npos))
    if fails:
        L("")
        L(f"SECTION 1 STOPPED: {len(fails)} check(s) failed: " + ", ".join(fails))
        L("No pKa beyond the smoke run was computed.")
        return None
    runs = npos * len(IONISABLE) + N_PRIMARY
    proj = dt * runs / 3600.0
    L(f"    {npos} sequence positions x {len(IONISABLE)} ionisable candidates "
      f"+ {N_PRIMARY} wild-type baselines = {runs} PROPKA runs")
    L(f"    at {dt:.2f} s a run that projects to {proj:.2f} hours")
    if proj > BUDGET_HOURS and "--go" not in sys.argv:
        L("")
        L(f"    STOPPING BEFORE THE MAIN LOOP. The projection is over the declared")
        L(f"    budget of {BUDGET_HOURS} hours. Nothing is wrong and no result is")
        L(f"    involved. To run it anyway:")
        L(f"        python scripts\\pka_prediction.py --go")
        return None
    if proj > BUDGET_HOURS:
        L(f"    over the {BUDGET_HOURS}-hour budget, and --go was given, so it runs.")

    return dict(st_cache={SMOKE_BARREL: st}, files=files, reach=reach, tmpl=tmpl,
                libr=libr, bins=bins, smoke_seconds=dt, runs=runs,
                smoke_groups=groups, smoke_conf=key, propka_version=ver)


# ===================================================================== SECTION 2
def section2(L, s1):
    stamp(L, [LUMSUM])
    L("")
    L("SECTION 2. THE 61 WILD-TYPE BASELINES. requires the wild type to be")
    L("run too, so a shift is a shift from something. What it gives is the")
    L("baseline pKa of every ionisable group ALREADY PRESENT in each barrel,")
    L("which is what tells a reader whether the barrel perturbs anything at all")
    L("before a substitution is made. 92 per cent of the 1,461 lining residues")
    L("are isoleucine or leucine and have no ionisable group, so for almost every")
    L("position there is no wild-type pKa AT THAT POSITION to subtract; the")
    L("perturbation is measured from PROPKA's own model pKa instead, and both are")
    L("reported. Where the wild-type residue at the position IS ionisable, its own")
    L("pKa is carried into section 3 as a third column.")
    L("")
    files, reach, tmpl = s1["files"], s1["reach"], s1["tmpl"]
    lin = [r for r in read_csv(LINRES) if r["lining"] == "1"]
    lining_chains = {}
    for r in lin:
        lining_chains.setdefault((r["structure_id"], int(r["resnum"])), set()).add(r["chain"])
    st_cache = s1["st_cache"]
    sumrows = {r["structure_id"]: r for r in read_csv(LUMSUM)}
    rows, bins = [], set(s1["bins"])
    t0 = time.time()
    for n, sid in enumerate(sorted(files), 1):
        if sid not in st_cache:
            st_cache[sid] = load_struct(files[sid][0])
        st = st_cache[sid]
        ok, got_h, want_h, dwin = frame_check(st, sumrows[sid])
        if not ok:
            raise SystemExit(
                f"STOP: {sid} frame does not reproduce the stored run on this "
                f"interpreter: helices {got_h} against {want_h}, window differs "
                f"by {dwin:.6f} A against a 0.005 A limit. NOTHING WAS WRITTEN. "
                f"This is diagnosed before anything is changed; the limit is "
                f"lumen_lining section 1's own and is not touched.")
        for key in st["order"]:
            ph, ps = mod_catalytic_suitability.phi_psi(st["residues"], key)
            if ph is not None and ps is not None:
                bins.add(mod_catalytic_suitability.snap_bin(ph, ps))
        pdb = os.path.join(WORK, f"{sid}_wildtype.pdb")
        write_pdb(pdb, wildtype_atoms(st), st["chain_to_pdb"])
        try:
            key_c, groups = extract_groups(run_propka(pdb))
        except Exception as e:
            L(f"    {n:>3}/{len(files)}  {sid:<24} FAILED: {type(e).__name__}: {e}")
            raise SystemExit(
                f"STOP: the wild-type baseline for {sid} failed. The smoke run "
                f"passed, so this is not the gated condition; it is diagnosed "
                f"before anything is changed, the route the stored runs took.")
        for g in groups:
            neutral = ""
            if g["group_type"] in ACIDIC:
                neutral = "yes" if g["pka"] > WORKING_PH else "no"
            elif g["group_type"] in BASIC:
                neutral = "yes" if g["pka"] < WORKING_PH else "no"
            real = st["pdb_to_chain"].get(g["chain"], g["chain"])
            rows.append(dict(
                structure_id=sid, barrel_id=files[sid][1], kind=files[sid][2],
                conformation=key_c, group_type=g["group_type"], chain=real,
                pdb_chain=g["chain"],
                resnum=g["resnum"], resname=g["resname"], pka=g["pka"],
                model_pka=g["model_pka"], pka_minus_model=g["pka"] - g["model_pka"],
                buried=g["buried"], predicted_neutral_at_pH7=neutral,
                at_a_lining_position=(
                    "yes" if real in lining_chains.get((sid, g["resnum"]), set())
                    else "no"),
                propka_version=s1["propka_version"]))
        L(f"    {n:>3}/{len(files)}  {sid:<24} {len(groups):>3} titratable groups "
          f"({time.time() - t0:.1f} s)")
    cols = ["structure_id", "barrel_id", "kind", "conformation", "group_type",
            "chain", "pdb_chain", "resnum", "resname", "pka", "model_pka",
            "pka_minus_model",
            "buried", "predicted_neutral_at_pH7", "at_a_lining_position",
            "propka_version"]
    cols = [c for i, c in enumerate(cols) if c not in cols[:i]]
    write_csv(OUT_WT, cols, rows, L, nd=3)
    L("")
    L(f"    {len(rows)} titratable groups over {len(files)} wild-type barrels")
    at_lin = [r for r in rows if r["at_a_lining_position"] == "yes"]
    L(f"    of those, {len(at_lin)} sit at a lumen-lining position")
    if at_lin:
        L(f"    their pKa runs {min(r['pka'] for r in at_lin):.2f} to "
          f"{max(r['pka'] for r in at_lin):.2f}, shift from model "
          f"{min(r['pka_minus_model'] for r in at_lin):+.2f} to "
          f"{max(r['pka_minus_model'] for r in at_lin):+.2f}")
    L("")
    L("    reading the rotamer library for every bin reached across all 61")
    libr = {}
    for res in mod_catalytic_suitability.CANDIDATES:
        _h, rr = mod_catalytic_suitability.parse_rot_lib(
            os.path.join(ROTDIR, res.lower() + mod_catalytic_suitability.ROT_STEP1_SUFFIX), bins=bins)
        libr[res] = rr
    L(f"    distinct bins: {len(bins)}")
    wt_at_pos = {(r["structure_id"], r["chain"], r["resnum"]): r["pka"] for r in rows}
    return dict(rows=rows, libr=libr, bins=bins, lining_chains=lining_chains,
                wt_at_pos=wt_at_pos)


# ===================================================================== SECTION 3
def section3(L, s1, s2):
    L(f"IN SCOPE: {', '.join(IONISABLE)}.")
    L(f"OUTSIDE LEVEL 5: {', '.join(sorted(set(mod_catalytic_suitability.CANDIDATES) - set(IONISABLE)))},")
    L("written into the table as outside it, NEVER as failures and never blank.")
    L("")
    files, reach, tmpl = s1["files"], s1["reach"], s1["tmpl"]
    st_cache, libr = s1["st_cache"], s2["libr"]
    lining_chains, wt_at_pos = s2["lining_chains"], s2["wt_at_pos"]
    pos = read_csv(POS20)
    units = sorted({(r["structure_id"], int(r["resnum"])) for r in pos})
    lev2 = {}
    for r in read_csv(ROT20):
        lev2[(r["structure_id"], r["chain"], int(r["resnum"]), r["candidate"])] = r
    cols = ["barrel_id", "structure_id", "kind", "resnum", "candidate",
            "in_scope_level5", "chain", "pdb_chain", "n_chains_substituted",
            "n_chains_kept_wildtype", "n_chains_lining", "n_distinct_chi_sets",
            "rotamer_placeable_level2", "rotamer_worst_overlap_A",
            "any_rotamer_placeable_level2", "n_placeable_rotamers_level2", "pka",
            "model_pka", "pka_minus_model", "buried", "predicted_neutral_at_pH7",
            "wildtype_pka_at_this_position", "conformation", "library_step",
            "propka_version", "note"]
    moved = keep_earlier(OUT_MUT)
    if moved:
        L(f"earlier {os.path.basename(OUT_MUT)} kept as {os.path.basename(moved)}")
    fh = open(OUT_MUT, "w", newline="", encoding="utf-8")
    w = csv.DictWriter(fh, fieldnames=cols)
    w.writeheader()
    nrow, nrun, nfail = 0, 0, 0
    t0 = time.time()
    keep = []
    for u, (sid, rn) in enumerate(units, 1):
        if sid not in st_cache:
            st_cache[sid] = load_struct(files[sid][0])
        st = st_cache[sid]
        nlin = len(lining_chains.get((sid, rn), set()))
        base = dict(barrel_id=files[sid][1], structure_id=sid, kind=files[sid][2],
                    resnum=rn, n_chains_lining=nlin,
                    library_step="step1_bbdep2010_ExtendedOpt1-5_id196875718",
                    propka_version=s1["propka_version"])
        for cand in mod_catalytic_suitability.CANDIDATES:
            if cand not in IONISABLE:
                r = dict(base, candidate=cand,
                         in_scope_level5="no: outside level 5",
                         note="PROPKA reports no pKa for this residue type; "
                              "outside level 5 and never a failure")
                w.writerow({k: fmt(r.get(k), 3) for k in cols}); nrow += 1
                continue
            atoms, info = build_mutant(st, rn, cand, tmpl, libr, reach)
            pdb = os.path.join(WORK, f"{sid}_{rn}_{cand}.pdb")
            write_pdb(pdb, atoms, st["chain_to_pdb"])
            try:
                key_c, groups = extract_groups(run_propka(pdb))
            except Exception as e:
                nfail += 1
                r = dict(base, candidate=cand, in_scope_level5="yes",
                         n_chains_substituted=info["n_sub"],
                         n_chains_kept_wildtype=info["n_kept"],
                         n_distinct_chi_sets=info["n_distinct_chi"],
                         note=f"PROPKA failed on this mutant: {type(e).__name__}: {e}")
                w.writerow({k: fmt(r.get(k), 3) for k in cols}); nrow += 1
                continue
            nrun += 1
            got = {(st["pdb_to_chain"].get(g["chain"], g["chain"]), g["resnum"]): g
                   for g in groups
                   if g["resnum"] == rn and g["group_type"] == cand}
            for ch in info["chains_sub"]:
                l2 = lev2.get((sid, ch, rn, cand)) or {}
                g = got.get((ch, rn))
                neutral = ""
                if g is not None:
                    if cand in ACIDIC:
                        neutral = "yes" if g["pka"] > WORKING_PH else "no"
                    else:
                        neutral = "yes" if g["pka"] < WORKING_PH else "no"
                r = dict(base, candidate=cand, in_scope_level5="yes", chain=ch,
                         n_chains_substituted=info["n_sub"],
                         n_chains_kept_wildtype=info["n_kept"],
                         n_distinct_chi_sets=info["n_distinct_chi"],
                         rotamer_placeable_level2=(
                             "yes" if info["placeable"][ch] else "no"),
                         rotamer_worst_overlap_A=info["overlaps"][ch],
                         any_rotamer_placeable_level2=l2.get("placeable", ""),
                         n_placeable_rotamers_level2=l2.get("n_placeable", ""),
                         conformation=key_c,
                         pdb_chain=st["chain_to_pdb"][ch],
                         wildtype_pka_at_this_position=wt_at_pos.get((sid, ch, rn)),
                         note="" if g is not None else
                              "PROPKA returned no group for this chain")
                if g is not None:
                    r.update(pka=g["pka"], model_pka=g["model_pka"],
                             pka_minus_model=g["pka"] - g["model_pka"],
                             buried=g["buried"], predicted_neutral_at_pH7=neutral)
                    keep.append(dict(r))
                w.writerow({k: fmt(r.get(k), 3) for k in cols}); nrow += 1
            for ch in sorted(set(st["chains"]) - set(info["chains_sub"])):
                if (ch, rn) not in st["residues"]:
                    continue
                r = dict(base, candidate=cand, in_scope_level5="yes", chain=ch,
                         n_chains_substituted=info["n_sub"],
                         n_chains_kept_wildtype=info["n_kept"],
                         n_distinct_chi_sets=info["n_distinct_chi"],
                         conformation=key_c,
                         note="chain kept wild type: phi or psi not measurable "
                              "at this position")
                w.writerow({k: fmt(r.get(k), 3) for k in cols}); nrow += 1
        if u % 25 == 0 or u == len(units):
            el = time.time() - t0
            L(f"    {u:>4}/{len(units)} positions  {nrun} runs  {el / 60.0:.1f} min "
              f"elapsed, about {(el / u) * (len(units) - u) / 60.0:.1f} min left")
    fh.close()
    L(f"    written: {os.path.relpath(OUT_MUT, ROOT)} ({nrow} rows)")
    L(f"    PROPKA runs that completed: {nrun}; failed: {nfail}")
    if keep:
        pl = [r for r in keep if r["rotamer_placeable_level2"] == "yes"]
        L("")
        L("    WHAT CAME OUT, with no reading attached here:")
        L(f"      per-chain predicted pKa values: {len(keep)}, of which {len(pl)}")
        L("      used a rotamer that was placeable at level 2 and the rest did not")
        for c in IONISABLE:
            s = [r for r in keep if r["candidate"] == c]
            if not s:
                continue
            sh = [r["pka_minus_model"] for r in s]
            nn = sum(1 for r in s if r["predicted_neutral_at_pH7"] == "yes")
            L(f"      {c}  n {len(s):>5}  pKa {min(r['pka'] for r in s):5.2f} to "
              f"{max(r['pka'] for r in s):5.2f}  shift from model {min(sh):+5.2f} to "
              f"{max(sh):+5.2f} (median {float(np.median(sh)):+5.2f})  "
              f"predicted neutral at pH 7: {nn} of {len(s)}")
    return dict(rows=nrow, runs=nrun, failed=nfail, keep=keep)


# ===================================================================== SECTION 4
def section4(L, s1, s2, s3):
    brows = []
    for rn, cand in ((18, "CYS"), (22, "HIS"), (25, "GLU")):
        got = [r for r in s3["keep"] if r["structure_id"] == "4PNA"
               and r["resnum"] == rn and r["candidate"] == cand]
        for r in sorted(got, key=lambda x: x["chain"]):
            brows.append(dict(
                structure_id="4PNA", barrel_id=r["barrel_id"], chain=r["chain"],
                resnum=rn, burton_candidate=cand, pka=r["pka"],
                model_pka=r["model_pka"], pka_minus_model=r["pka_minus_model"],
                predicted_neutral_at_pH7=r["predicted_neutral_at_pH7"],
                rotamer_placeable_level2=r["rotamer_placeable_level2"],
                rotamer_worst_overlap_A=r["rotamer_worst_overlap_A"],
                measured_pka_burton="ABSENT: none reported in Burton's main text "
                                    "; nothing inferred from the blank",
                coupling="none modelled: the one-substitution rule substitutes one sequence "
                         "position at a time; Burton's protein carries all three",
                propka_version=s1["propka_version"]))
        if got:
            L(f"    4PNA {rn} {cand}: pKa "
              f"{min(r['pka'] for r in got):.2f} to {max(r['pka'] for r in got):.2f} "
              f"over {len(got)} chains, shift from model "
              f"{min(r['pka_minus_model'] for r in got):+.2f} to "
              f"{max(r['pka_minus_model'] for r in got):+.2f}, predicted neutral at "
              f"pH 7 on "
              f"{sum(1 for r in got if r['predicted_neutral_at_pH7'] == 'yes')} "
              f"of {len(got)}")
        else:
            L(f"    4PNA {rn} {cand}: no value returned")
    write_csv(OUT_BURT, ["structure_id", "barrel_id", "chain", "resnum",
                         "burton_candidate", "pka", "model_pka", "pka_minus_model",
                         "predicted_neutral_at_pH7", "rotamer_placeable_level2",
                         "rotamer_worst_overlap_A", "measured_pka_burton",
                         "coupling", "propka_version"], brows, L, nd=3)

    L("")
    L("4b. the files this script may never write, md5 recorded again")
    for p in (HB_PAIR, CATPOS, REACHT, ROT20, POS20, LINRES, LUMSUM):
        L(f"    {os.path.relpath(p, ROOT)}  md5 {md5(p)}")


    rows = [dict(item="23", level="5", status="RUN",
                 propka_version=s1["propka_version"],
                 smoke_barrel=SMOKE_BARREL,
                 smoke_seconds=round(s1["smoke_seconds"], 2),
                 wildtype_groups=len(s2["rows"]),
                 mutant_rows=s3["rows"], propka_runs=s3["runs"] + N_PRIMARY,
                 failed_runs=s3["failed"],
                 per_chain_pka_values=len(s3["keep"]),
                 detail="one row per barrel, sequence position, candidate and "
                        "chain; the four candidates outside level 5 carry one row "
                        "each marked outside it; placeability at level 2 is "
                        "a column and never a filter")]
    write_csv(OUT_SUM, list(rows[0]), rows, L, nd=2)
    if os.path.exists(OUT_NOTRUN):
        mv = keep_earlier(OUT_NOTRUN)
        L("")
        L(f"    the earlier NOT RUN record is superseded and kept as "
          f"{os.path.basename(mv)}. It was correct when it was written and it")
        L("    is not deleted, but level 5 HAS now run, so it must not be left")
        L("    where a reader would take it as the state of the item.")
    return True


# -------------------------------------------------------------------- main
if __name__ == "__main__":
    t0 = time.time()
    logs = {}

    def open_log(k):
        L = Log(f"pka_prediction_section{k}_{SEC_NAMES[k]}.txt")
        logs[k] = L
        if L.moved:
            L(f"earlier log kept as {os.path.basename(L.moved)}")
        L(f"# ---- SECTION {k}: {SEC_NAMES[k]} ----")
        return L

    def close_log(k, ta):
        L = logs.pop(k)
        L("")
        L(f"elapsed {time.time() - ta:.1f} s")
        L(f"# ---- END OF SECTION {k} ----")
        L.close()

    try:
        ta = time.time(); L1 = open_log(1); s1 = section1(L1); close_log(1, ta)
        if s1 is None:
            sys.exit(1)
        ta = time.time(); L2 = open_log(2); s2 = section2(L2, s1); close_log(2, ta)
        ta = time.time(); L3 = open_log(3); s3 = section3(L3, s1, s2); close_log(3, ta)
        ta = time.time(); L4 = open_log(4); section4(L4, s1, s2, s3); close_log(4, ta)
        print("")
        print(f", level 5, complete in {(time.time() - t0) / 60.0:.1f} min.")
    except SystemExit:
        for k, L in list(logs.items()):
            try:
                L(traceback.format_exc()); L(f"# ---- END OF SECTION {k} ----"); L.close()
            except Exception:
                pass
        raise
    except Exception:
        for k, L in list(logs.items()):
            try:
                L(traceback.format_exc()); L(f"# ---- END OF SECTION {k} ----"); L.close()
            except Exception:
                pass
        raise
