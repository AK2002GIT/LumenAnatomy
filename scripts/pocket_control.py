"""Re-docking control on conventional enclosed pockets.

Run from the repository root:  python scripts/pocket_control.py
"""
import os, sys, csv, json, time, gzip, hashlib, datetime, platform, traceback
import importlib.util, urllib.request, urllib.error, collections
sys.dont_write_bytecode = True
import numpy as np

ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
LOGDIR  = os.path.join(RESULTS, "logs")
WORK    = os.path.join(RESULTS, "pocket_control_work")
DATA    = os.path.join(ROOT, "data")
C4DIR   = os.path.join(DATA, "c4")                 # downloads and hand-placed lists
RAWDIR  = os.path.join(C4DIR, "pdb_raw")
LIGDIR  = os.path.join(DATA, "docking_inputs", "ligands")
CCDDIR  = os.path.join(DATA, "ccd")                # the cache descriptive_measures and 26 already fill

OUT_SEL = os.path.join(RESULTS, "pocket_control_selection.csv")
OUT_DCK = os.path.join(RESULTS, "pocket_control_redock.csv")
OUT_SUM = os.path.join(RESULTS, "pocket_control_summary.csv")
STATE   = os.path.join(WORK, "pocket_control_state.json")      # what section 2 and 3 hand to section 4

SEC_NAMES = {1: "settings_and_planted_checks", 2: "benchmark_block",
             3: "matched_ligand_block", 4: "docking_and_verdict"}

PASS_A              = 2.0
BURIED_MIN          = 0.90
BOX_MARGIN          = 5.0
N_BENCH             = 5
N_MATCHED           = 3          # (c)
FALLBACK_BENCH_MIN  = 3
FALLBACK_MATCHED_MIN = 2
EXHAUSTIVENESS      = 32         # (f)
SPACING             = 0.375      # (f)
ASTEX_N             = 85         # Hartshorn abstract, checked in section 1
BUDGET_HOURS        = 3.0
PROBE               = 1.4
NPTS                = 960

LABEL_IN_FORCE = "Inconclusive, test not sensitive"
ROLE_LABEL     = "pipeline control, not a barrel result"
posthoc_LABEL  = "post hoc"
BENCH_CHARGE_NOTE = (" pH 7.4 rule by SMARTS; basic groups are not "
                     "protonated by it")

MATCHED_COMPS = {"PLM": "Palmitic acid", "RET": "Retinol"}
MATCHED_LIGFILE = {"PLM": "palmitic_acid", "RET": "retinol"}

# (d): 6EIZ with farnesol, measured by the same code and reported beside the
# controls. FOF is the component code docking_setup_redock section 4 already used.
ANCHOR = ("6EIZ", "FOF", "Farnesol")


# FROM MEMORY, and checked by code in section 1 against PubMed (the stated
# rule, and (e) which names the citation as from-memory).
ASTEX_CITATION = {"pmid": "17300160", "doi": "10.1021/jm061277y",
                  "journal": "J Med Chem", "year": "2007", "volume": "50",
                  "issue": "4", "pages": "726-41", "first_author": "Hartshorn",
                  "n_entries": 85}
VINA12_CITATION = {"pmid": "34278794", "doi": "10.1021/acs.jcim.1c00203",
                   "journal": "J Chem Inf Model", "year": "2021", "volume": "61",
                   "pages": "3891-3898", "first_author": "Eberhardt"}

ASTEX_SOURCES = [
    ("arxiv_posebusters_S5_v3", "arxiv",
     "https://arxiv.org/html/2308.05777v3", "astex_pairs_from_selection"),
    ("arxiv_posebusters_S5_latest", "arxiv",
     "https://arxiv.org/html/2308.05777", "astex_pairs_from_selection"),
    ("huggingface_astex_test_csv", "huggingface",
     "https://huggingface.co/datasets/BioinfoMachineLearning/astex_diverse_set/raw/main/test.csv",
     "astex_pairs_from_ids"),
]
ASSEMBLY_URL = "https://files.rcsb.org/download/{CODE}-assembly1.cif.gz"
ENTRY_URL    = "https://data.rcsb.org/rest/v1/core/entry/{CODE}"
SEARCH_URL   = "https://search.rcsb.org/rcsbsearch/v2/query"
PUBMED_URL   = ("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
                "?db=pubmed&retmode=json&id={PMID}")
UA = {"User-Agent": "lumen-anatomy/1.0"}

MASS = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999, "F": 18.998,
        "P": 30.974, "S": 32.06, "CL": 35.45, "BR": 79.904, "I": 126.904,
        "SE": 78.971, "B": 10.811}

mod_lumen_profiles = mod_ligand_shapes = mod_docking_setup_redock = mod_hydrophobic_predictor = mod_crystal_guest_redocking = None   # filled by load_scripts()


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


def load_scripts():
    """Import lumen_profiles, 08, 09 and 15 as modules. Importing runs no section
    of any of them. Same route crystal_guest_redocking used for docking_setup_redock."""
    global mod_lumen_profiles, mod_ligand_shapes, mod_docking_setup_redock, mod_hydrophobic_predictor, mod_crystal_guest_redocking
    out = {}
    for fn, name in (("lumen_profiles.py", "mod_lumen_profiles"), ("ligand_shapes.py", "mod_ligand_shapes"),
                     ("docking_setup_redock.py", "mod_docking_setup_redock"), ("hydrophobic_predictor.py", "mod_hydrophobic_predictor"),
                     ("crystal_guest_redocking.py", "mod_crystal_guest_redocking")):
        path = os.path.join(ROOT, "scripts", fn)
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        out[name] = (m, md5(path))
    mod_lumen_profiles, mod_ligand_shapes = out["mod_lumen_profiles"][0], out["mod_ligand_shapes"][0]
    mod_docking_setup_redock, mod_hydrophobic_predictor = out["mod_docking_setup_redock"][0], out["mod_hydrophobic_predictor"][0]
    mod_crystal_guest_redocking = out["mod_crystal_guest_redocking"][0]
    return {k: v[1] for k, v in out.items()}


def ssl_ctx():
    import ssl
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def fetch(url, dest, L, binary=True, timeout=120):
    """Fetch once, cache, record where it came from. descriptive_measures's pattern."""
    meta = dest + ".source.txt"
    if os.path.exists(dest) and os.path.exists(meta):
        src = open(meta, encoding="utf-8").read().split("\n")[:2]
        return dest, src[0], src[1]
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout, context=ssl_ctx()) as r:
        body = r.read()
    if len(body) < 100:
        raise RuntimeError(f"{url} returned only {len(body)} bytes")
    if binary:
        with open(dest, "wb") as f:
            f.write(body)
    else:
        with open(dest, "w", encoding="utf-8") as f:
            f.write(body.decode("utf-8", "replace"))
    day = datetime.date.today().isoformat()
    with open(meta, "w", encoding="utf-8") as f:
        f.write(url + "\n" + day + "\n")
    L(f"    fetched {url} -> {os.path.relpath(dest, ROOT)} ({len(body)} bytes)", show=False)
    return dest, url, day


def get_json(url, timeout=120, payload=None):
    data = None
    headers = dict(UA)
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout, context=ssl_ctx()) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def stop(msg):
    raise SystemExit("STOPPED: " + msg)


# --------------------------------------------------------------------------
# NEW CODE. Every function below is checked against a planted answer in
# section 1 before any structure is opened.
# --------------------------------------------------------------------------
def polymer_atoms(path):
    import gemmi
    block = gemmi.cif.read(path).sole_block()
    etype = {}
    for row in block.find("_entity.", ["id", "type"]):
        etype[row.str(0)] = row.str(1).lower()
    poly = set()
    for row in block.find("_entity_poly.", ["entity_id", "type"]):
        if "polypeptide" in row.str(1).lower():
            poly.add(row.str(0))
    if not poly:                       # assemblies without _entity_poly
        poly = {k for k, v in etype.items() if v == "polymer"}
    tags = ["label_atom_id", "label_comp_id", "label_asym_id", "label_entity_id",
            "type_symbol", "Cartn_x", "Cartn_y", "Cartn_z", "label_alt_id",
            "?auth_seq_id", "?label_seq_id"]
    xyz, els, labs, seen = [], [], [], set()
    for row in block.find("_atom_site.", tags):
        eid = row.str(3)
        if eid not in poly:
            continue
        el, alt = row.str(4).upper(), row.str(8)
        if el in ("H", "D"):
            continue
        if alt not in (".", "?", "", "A"):
            continue
        num = row.str(9) if (len(row) > 9 and row.has(9)) else (
              row.str(10) if (len(row) > 10 and row.has(10)) else "")
        key = (row.str(2), num, row.str(1), row.str(0))
        if key in seen:
            continue
        seen.add(key)
        xyz.append([float(row.str(5)), float(row.str(6)), float(row.str(7))])
        els.append(el)
        labs.append(key)
    return np.array(xyz, float).reshape(-1, 3), els, labs


def radii_for(elements):
    miss = sorted({e for e in elements if e not in mod_ligand_shapes.SIMPLE2})
    if miss:
        return None, miss
    return np.array([mod_ligand_shapes.SIMPLE2[e] for e in elements], float), []


def buriedness(lig_xyz, lig_el, prot_xyz, prot_el, cut=8.0):
    lr, miss = radii_for(lig_el)
    if lr is None:
        return None, f"ligand element {'/'.join(miss)} has no SIMPLE2 radius"
    lig_xyz = np.asarray(lig_xyz, float)
    if len(prot_xyz):
        lo, hi = lig_xyz.min(0) - cut, lig_xyz.max(0) + cut
        idx = np.where(np.all((prot_xyz >= lo) & (prot_xyz <= hi), axis=1))[0]  # cheap first pass
        if len(idx):                                                  # then the exact distance
            d = np.min(np.linalg.norm(prot_xyz[idx][:, None, :] - lig_xyz[None, :, :], axis=2),
                       axis=1)
            idx = idx[d <= cut]
        pxyz = prot_xyz[idx]
        pel = [prot_el[i] for i in idx]
    else:
        pxyz, pel = np.zeros((0, 3)), []
    pr, miss = radii_for(pel)
    if pr is None:
        return None, f"protein element {'/'.join(miss)} has no SIMPLE2 radius"
    free = float(mod_hydrophobic_predictor.sasa_atoms(lig_xyz, lr).sum())
    if free <= 0:
        return None, "the free ligand has no accessible surface"
    allxyz = np.vstack([lig_xyz, pxyz]) if len(pxyz) else lig_xyz
    allr = np.concatenate([lr, pr]) if len(pr) else lr
    cplx = float(mod_hydrophobic_predictor.sasa_atoms(allxyz, allr)[:len(lig_xyz)].sum())
    return (1.0 - cplx / free), free, cplx, len(pxyz)


def pocket_box(lig_xyz, lig_el, margin=BOX_MARGIN):
    X = np.asarray(lig_xyz, float)
    miss = sorted({e for e in lig_el if e not in MASS})
    if miss:
        raise RuntimeError(f"no standard mass for element {'/'.join(miss)}")
    w = np.array([MASS[e] for e in lig_el], float)
    com = (X * w[:, None]).sum(0) / w.sum()
    cen = X.mean(0)
    size = (X.max(0) - X.min(0)) + margin
    box = {"center": [round(float(v), 3) for v in com],
           "size": [round(float(v), 3) for v in size]}
    box["centroid"] = [round(float(v), 3) for v in cen]
    box["com_to_centroid_A"] = round(float(np.linalg.norm(com - cen)), 4)
    box["extent"] = [round(float(v), 3) for v in (X.max(0) - X.min(0))]
    box["all_inside"] = bool(np.all(mod_docking_setup_redock.inside(X, box)))
    box["n_inside"] = int(mod_docking_setup_redock.inside(X, box).sum())
    return box


def order_by_resolution(items):
    """(c): best resolution first, ties broken by PDB code ascending. `items`
    is a list of (code, resolution_or_None); an entry with no resolution goes
    last, because an entry with no stated resolution cannot be placed in a
    resolution order and is reported rather than guessed at."""
    have = sorted([(r, c) for c, r in items if r is not None])
    none = sorted([c for c, r in items if r is None])
    return [c for _r, c in have] + none


def cif_resolution(path):
    import gemmi
    block = gemmi.cif.read(path).sole_block()
    for tag, col in (("_refine.", "ls_d_res_high"), ("_reflns.", "d_resolution_high")):
        for row in block.find(tag, [col]):
            v = row.str(0)
            if v not in (".", "?", ""):
                try:
                    return float(v)
                except ValueError:
                    pass
    return None


def cif_method(path):
    import gemmi
    block = gemmi.cif.read(path).sole_block()
    for row in block.find("_exptl.", ["method"]):
        return row.str(0)
    return ""


def entries_with_components(comps, L):
    hand = os.path.join(C4DIR, "matched_entries.txt")
    if os.path.exists(hand):
        codes = [x.strip().upper() for x in open(hand, encoding="utf-8")
                 if x.strip() and not x.strip().startswith("#")]
        if codes:
            L(f"  {len(codes)} entries read from {os.path.relpath(hand, ROOT)}, in the order "
              f"written there")
            return codes, f"hand-placed file matched_entries.txt, md5 {md5(hand)}"
    payload = {
        "query": {"type": "group", "logical_operator": "and", "nodes": [
            {"type": "group", "logical_operator": "or", "nodes": [
                {"type": "terminal", "service": "text_chem",
                 "parameters": {"attribute": "rcsb_chem_comp_container_identifiers.comp_id",
                                "operator": "exact_match", "value": c}} for c in sorted(comps)]},
            {"type": "terminal", "service": "text",
             "parameters": {"attribute": "rcsb_entry_info.experimental_method",
                            "operator": "exact_match", "value": "X-ray"}}]},
        "return_type": "entry",
        "request_options": {"return_all_hits": True,
                            "results_content_type": ["experimental"],
                            "sort": [{"sort_by": "rcsb_entry_info.resolution_combined",
                                      "direction": "asc"}]}}
    cache = os.path.join(C4DIR, "matched_search.json")
    if os.path.exists(cache):
        res = json.load(open(cache, encoding="utf-8"))
        prov = f"cached search result matched_search.json, md5 {md5(cache)}"
    else:
        try:
            res = get_json(SEARCH_URL, payload=payload)
        except Exception as e:
            cert = "CERTIFICATE_VERIFY_FAILED" in str(e)
            stop(f"could not list the PDB entries holding {' or '.join(sorted(comps))}.\n"
                 f"  {type(e).__name__}: {e}\n"
                 + ("  THIS IS A CERTIFICATE PROBLEM AND NOT A CONNECTION PROBLEM. Python on\n"
                    "  Windows could not find the intermediate certificate for this host. The\n"
                    "  fix is one line, and verification stays ON:\n"
                    "      pip install certifi\n"
                    "  then rerun this section. This script uses certifi's bundle whenever the\n"
                    "  package is installed.\n" if cert else "")
                 + f"  Nothing was guessed and no entry was invented. Failing that, put the\n"
                   f"  list by hand into {os.path.relpath(hand, ROOT)}, one PDB\n"
                   f"  code per line, best resolution first, and rerun.")
        os.makedirs(C4DIR, exist_ok=True)
        with open(cache, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        prov = f"search.rcsb.org, fetched {datetime.date.today().isoformat()}"
    codes = [x["identifier"].upper() for x in res.get("result_set", [])]
    if not codes:
        stop(f"the PDB search returned no X-ray entry holding {' or '.join(sorted(comps))}. "
             f"Nothing was guessed.")
    L(f"  {len(codes)} X-ray entries hold {' or '.join(sorted(comps))}, in the service's own "
      f"resolution order, best first. First eight: {' '.join(codes[:8])}")
    return codes, prov


def astex_pairs_from_selection(text):
    """The PoseBusters supplementary section S5 lists the Astex Diverse set as a
    comma-separated run of "PDBCODE LIGAND" pairs in one paragraph, between the
    heading "Astex Diverse set" and the heading "PoseBusters Benchmark set".
    Tags are stripped, every block between those two headings is parsed, and the
    block with the most pairs is returned; the CALLER decides whether the count
    is right. Checked against a planted snippet in section 1."""
    import re
    flat = re.sub(r"<[^>]+>", " ", text)
    flat = flat.replace("&amp;", "&").replace("&nbsp;", " ")
    low = flat.lower()
    best = {}
    start = low.find("astex diverse set")
    while start != -1:
        end = low.find("posebusters benchmark set", start)
        block = flat[start:end if end != -1 else len(flat)]
        pairs = {}
        for m in re.finditer(r"(?<![0-9A-Za-z])([1-9][0-9A-Za-z]{3})[\s,]+([0-9A-Za-z]{1,3})"
                             r"(?![0-9A-Za-z])", block):
            code, comp = m.group(1).upper(), m.group(2).upper()
            if any(ch.isalpha() for ch in code[1:]):
                pairs.setdefault(code, comp)
        if len(pairs) > len(best):
            best = pairs
        start = low.find("astex diverse set", start + 1)
    return best


def astex_pairs_from_ids(text):
    """A listing of identifiers of the form PDBCODE_LIGAND, one per line or one
    per comma-separated field, as the dataset's own table of cases carries them.
    Checked against a planted snippet in section 1."""
    import re
    pairs = {}
    for m in re.finditer(r"(?<![0-9A-Za-z])([1-9][0-9A-Za-z]{3})_([0-9A-Za-z]{1,3})"
                         r"(?![0-9A-Za-z])", text):
        code, comp = m.group(1).upper(), m.group(2).upper()
        if any(ch.isalpha() for ch in code[1:]):
            pairs.setdefault(code, comp)
    return pairs


def astex_membership(L):
    hand = os.path.join(C4DIR, "astex_diverse_set.txt")
    if os.path.exists(hand):
        pairs = {}
        for line in open(hand, encoding="utf-8"):
            s = line.strip().upper()
            if not s or s.startswith("#"):
                continue
            bits = s.replace(",", " ").replace("_", " ").split()
            if bits:
                pairs.setdefault(bits[0][:4], bits[1][:3] if len(bits) > 1 else "")
        if len(pairs) != ASTEX_N:
            stop(f"{os.path.relpath(hand, ROOT)} holds {len(pairs)} distinct PDB codes, "
                 f"not the {ASTEX_N} the Hartshorn abstract states. Nothing is guessed: "
                 f"fix the file or delete it and let the script fetch the listings.")
        # Honest provenance: this script CANNOT tell whether a hand-placed file was
        # copied from Hartshorn's own table, from the CCDC distribution, or from a
        # second-hand listing. If a .source.txt sits beside it, its first line is
        # reported as the provenance; otherwise the file is reported as hand-placed
        # with the source unstated, and never as first-hand.
        side = hand + ".source.txt"
        note = open(side, encoding="utf-8").read().strip().split("\n")[0] if os.path.exists(side) else ""
        L(f"  Astex membership: {len(pairs)} codes from {os.path.relpath(hand, ROOT)} "
          f"(hand-placed; source as stated beside it: {note or 'NOT STATED'})")
        return sorted(pairs), (f"hand-placed file astex_diverse_set.txt, md5 {md5(hand)}"
                               + (f"; stated source: {note}" if note else
                                  "; source NOT STATED in a .source.txt beside it")), pairs
    got, srcs, grps = [], [], []
    for name, group, url, parser in ASTEX_SOURCES:
        dest = os.path.join(C4DIR, f"astex_{name}.txt")
        try:
            path, u, day = fetch(url, dest, L, binary=False)
        except Exception as e:
            L(f"    {name}: {url} -> {type(e).__name__}: {e}")
            continue
        txt = open(path, encoding="utf-8", errors="replace").read()
        pairs = globals()[parser](txt)
        L(f"    {name}: {len(pairs)} PDB code / component pairs parsed by {parser}")
        if len(pairs) == ASTEX_N:
            got.append(pairs); grps.append(group)
            srcs.append(f"{u} (read {day}, parsed by {parser})")
        else:
            L(f"      not used: {len(pairs)} pairs, and the Hartshorn abstract states {ASTEX_N}")
    for i in range(len(got)):
        for j in range(i + 1, len(got)):
            if grps[i] == grps[j]:
                L(f"    two listings from the same source group ({grps[i]}) are not two "
                  f"sources; not used as agreement")
                continue
            if got[i] == got[j]:
                L(f"  Astex membership: {ASTEX_N} codes, two machine-readable listings agree "
                  f"exactly, on the codes AND on the component paired with each")
                return sorted(got[i]), f"{srcs[i]} AND {srcs[j]}", got[i]
            diff = sorted(set(got[i]) ^ set(got[j]))
            bad = sorted(k for k in set(got[i]) & set(got[j]) if got[i][k] != got[j][k])
            L(f"    two listings of {ASTEX_N} do NOT agree: {len(diff)} code(s) in one only "
              f"{diff[:6]}, {len(bad)} component disagreement(s) {bad[:6]}")
    stop("could not establish the Astex Diverse Set membership.\n"
         f"  {len(got)} of the {len(ASTEX_SOURCES)} listings gave exactly {ASTEX_N} pairs, and no\n"
         "  two of them FROM DIFFERENT SOURCES agree exactly. NOTHING IS GUESSED and no PDB code is typed from\n"
         "  memory. Put the list by hand into\n"
         f"  {os.path.relpath(os.path.join(C4DIR, 'astex_diverse_set.txt'), ROOT)},\n"
         "  one line per entry, either '1G9V RQ3' or '1G9V', from Hartshorn 2007\n"
         "  (doi 10.1021/jm061277y) or from the CCDC distribution of the set, and rerun.\n"
         "  Write where it came from in astex_diverse_set.txt.source.txt beside it, because\n"
         "  this script cannot tell a first-hand list from a second-hand one.")


def pdb_codes_in(text):
    """Four-character PDB codes in free text: a digit 1-9 then three
    alphanumerics, bounded by non-alphanumerics. Checked against a planted
    string in section 1."""
    import re
    out = []
    for m in re.finditer(r"(?<![0-9A-Za-z])([1-9][0-9A-Za-z]{3})(?![0-9A-Za-z])", text):
        c = m.group(1).upper()
        if any(ch.isalpha() for ch in c[1:]):
            out.append(c)
    return out


# --------------------------------------------------------------------------
# Section 1: settings, the item-90 settlement, and planted-answer checks
# --------------------------------------------------------------------------
PLANTED_CIF = """data_PLANT
loop_
_entity.id
_entity.type
_entity.pdbx_description
1 polymer   'planted peptide'
2 non-polymer 'planted ligand'
3 water water
loop_
_entity_poly.entity_id
_entity_poly.type
1 'polypeptide(L)'
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.auth_seq_id
_atom_site.type_symbol
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
ATOM   1 CA  . ALA A 1 1 C 0.000 0.000 0.000
ATOM   2 CB  . ALA A 1 1 C 1.000 0.000 0.000
ATOM   3 N   . ALA A 1 1 N 2.000 0.000 0.000
ATOM   4 HA  . ALA A 1 1 H 3.000 0.000 0.000
ATOM   5 SG  A CYS A 1 2 S 4.000 0.000 0.000
ATOM   6 SG  B CYS A 1 2 S 9.000 0.000 0.000
HETATM 7 REDOCK  . PLM B 2 101 C 5.000 0.000 0.000
HETATM 8 O   . HOH C 3 201 O 6.000 0.000 0.000
_refine.ls_d_res_high 1.234
_exptl.method 'X-RAY DIFFRACTION'
"""


def section1():
    L = Log("pocket_control_section1_settings_and_planted_checks.txt")
    ok_all = []

    def check(name, got, want, tol=None, note=""):
        if tol is None:
            good = (got == want)
        else:
            good = (got is not None and want is not None
                    and abs(float(got) - float(want)) <= tol)
        ok_all.append(good)
        L(f"  {'PASS' if good else 'FAIL'}  {name}: got {got}, planted {want}"
          + (f" (tolerance {tol})" if tol is not None else "") + (f" | {note}" if note else ""))
        return good

    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')} | "
      f"Python {platform.python_version()} | {platform.platform()}")
    L(f"overall result: {LABEL_IN_FORCE} | every POCKETCTRL number is a {ROLE_LABEL} | {posthoc_LABEL}")

    # ---- the item-90 settlement, printed before anything is opened ----
    L(f"    POCKETCTRL PASSES if at least {FALLBACK_BENCH_MIN} of the {N_BENCH} benchmark entries AND at least "
      f"{FALLBACK_MATCHED_MIN} of the {N_MATCHED} matched-ligand")
    L(f"    entries put the TOP-RANKED pose within {PASS_A} A of the crystal pose.")


    # ---- what is reused from docking_setup_redock, checked and not assumed ----
    L("")
    L("REUSED CODE AND SETTINGS: docking_setup_redock is imported, not copied.")
    md5s = load_scripts()
    L(f"  lumen_profiles md5 {md5s['mod_lumen_profiles']} | ligand_shapes md5 {md5s['mod_ligand_shapes']}")
    L(f"  docking_setup_redock md5 {md5s['mod_docking_setup_redock']} | hydrophobic_predictor md5 {md5s['mod_hydrophobic_predictor']}")
    L(f"  crystal_guest_redocking md5 {md5s['mod_crystal_guest_redocking']}")
    import importlib.metadata as mdta
    for pkg in ("meeko", "pdbfixer", "rdkit", "gemmi", "openmm", "numpy"):
        try:
            L(f"  {pkg} {mdta.version(pkg)}")
        except Exception as e:
            L(f"  {pkg} version not readable: {type(e).__name__}")
    check("docking_setup_redock's REDOCK pass mark is still 2.0 A", mod_docking_setup_redock.REDOCK_PASS_A, PASS_A)
    check("docking_setup_redock's seed is still 20261031", mod_docking_setup_redock.SEED1, 20261031)
    check("docking_setup_redock's thread count is still 16", mod_docking_setup_redock.THREADS, 16)
    vina_there = os.path.exists(mod_docking_setup_redock.VINA_EXE)
    check("the Vina 1.2.7 program is where docking_setup_redock expects it", vina_there, True,
          note=os.path.relpath(mod_docking_setup_redock.VINA_EXE, ROOT))
    if vina_there:
        check("the Vina program's md5 is the one read", md5(mod_docking_setup_redock.VINA_EXE), mod_docking_setup_redock.VINA_MD5)
    import re as _re
    s7txt = open(os.path.join(ROOT, "scripts", "lumen_profiles.py"), encoding="utf-8").read()
    s7rad = {m.group(1): float(m.group(2)) for m in
             _re.finditer(r"^VDWR (\w)\?\?\? \?\?\? ([\d.]+)", s7txt, _re.M)}
    check("SIMPLE2 is identical in lumen_profiles and 08, by ligand_shapes's own comparison",
          all(s7rad.get(e) == v for e, v in mod_ligand_shapes.SIMPLE2.items()), True,
          note=f"ligand_shapes {mod_ligand_shapes.SIMPLE2}, lumen_profiles {s7rad}")
    check("the surface probe is's", mod_hydrophobic_predictor.PROBE, PROBE)
    check("the points per atom are's", mod_hydrophobic_predictor.NPTS, NPTS)
    check("crystal_guest_redocking's crystal-guest ligand builder is importable",
          callable(getattr(mod_crystal_guest_redocking, "build_guest_ligand", None)), True)

    # ---- (e): the citation, written from memory, checked against PubMed ----
    L("")
    L("THE CITATIONS, WRITTEN FROM MEMORY IN THE HEADER, CHECKED AGAINST PUBMED :")
    for tag, c in (("Astex Diverse Set", ASTEX_CITATION), ("Vina 1.2 release", VINA12_CITATION)):
        try:
            j = get_json(PUBMED_URL.format(PMID=c["pmid"]), timeout=60)
            rec = j["result"][c["pmid"]]
            got = {"journal": rec.get("source", ""), "year": (rec.get("pubdate", "") or "")[:4],
                   "volume": rec.get("volume", ""), "pages": rec.get("pages", ""),
                   "first_author": (rec.get("sortfirstauthor", "") or "").split()[0],
                   "doi": next((x.get("value", "") for x in rec.get("articleids", [])
                                if x.get("idtype") == "doi"), "")}
            for k in ("journal", "year", "volume", "pages", "first_author", "doi"):
                check(f"{tag}: {k}", got[k], c[k])
            if tag == "Astex Diverse Set":
                L(f"    title as PubMed has it: {rec.get('title', '')}")
        except Exception as e:
            ok_all.append(False)
            L(f"  FAIL  {tag}: PubMed could not be read ({type(e).__name__}: {e}). The citation "
              f"is NOT taken on trust: fix the internet and rerun, because (e) requires it "
              f"checked against the source before the set is used.")
    check("the entry count in the Hartshorn abstract, used as the membership check",
          ASTEX_CITATION["n_entries"], ASTEX_N)

    one = np.array([[0.0, 0.0, 0.0]])
    b0 = buriedness(one, ["C"], np.zeros((0, 3)), [])
    check("a lone ligand carbon with no protein is not buried at all", round(b0[0], 6), 0.0, 1e-6)
    # a fully enclosed atom: twelve carbons on an icosahedron at 3.0 A, which is
    # the planted answer for buriedness 1, and a chemically sensible cage. The
    # coincident-atom case is NOT used: at distance zero the probe points sit
    # exactly on the neighbour's surface, the comparison is a strict inequality,
    # and the answer is a floating-point artefact rather than a planted truth.
    ico = np.array([[0, s1, s2 * (1 + 5 ** 0.5) / 2] for s1 in (1, -1) for s2 in (1, -1)]
                   + [[s1, s2 * (1 + 5 ** 0.5) / 2, 0] for s1 in (1, -1) for s2 in (1, -1)]
                   + [[s2 * (1 + 5 ** 0.5) / 2, 0, s1] for s1 in (1, -1) for s2 in (1, -1)], float)
    ico = ico / np.linalg.norm(ico, axis=1)[:, None] * 3.0
    b1 = buriedness(one, ["C"], ico, ["C"] * len(ico))
    check("a carbon caged by twelve carbons at 3.0 A has no accessible surface left",
          round(b1[0], 6), 1.0, 1e-6, note=f"{len(ico)} cage atoms, free {b1[1]:.2f} A2, "
                                          f"complex {b1[2]:.2f} A2")
    b1f = buriedness(one, ["C"], ico / 3.0 * 9.0, ["C"] * len(ico))
    check("the same cage at 9.0 A occludes nothing, so the cage is not the answer",
          round(b1f[0], 6), 0.0, 1e-6)
    d = 3.0
    R = mod_ligand_shapes.SIMPLE2["C"] + PROBE
    cap = (R - (d * d) / (2 * d)) / (2 * R)            # spherical cap, equal radii
    b2 = buriedness(one, ["C"], np.array([[d, 0.0, 0.0]]), ["C"])
    check(f"a protein carbon {d} A away occludes the analytic spherical cap",
          round(b2[0], 5), round(cap, 5), 0.005,
          note=f"analytic {cap:.5f}, free {b2[1]:.2f} A2, complex {b2[2]:.2f} A2")
    blob = np.array([[0, 0, 0], [1.5, 0, 0], [3.0, 0, 0]], float)
    prot = np.array([[0, 4, 0], [1.5, 4, 0], [3, 4, 0], [0, -4, 0], [40, 40, 40]], float)
    bc = buriedness(blob, ["C"] * 3, prot, ["C"] * 5, cut=8.0)
    bn = buriedness(blob, ["C"] * 3, prot, ["C"] * 5, cut=1e6)
    check("the 8 A neighbour cut changes no buriedness value",
          round(bc[0], 9), round(bn[0], 9), 1e-9, note=f"{bc[3]} of 5 protein atoms used")
    bm = buriedness(one, ["FE"], np.zeros((0, 3)), [])
    check("an element with no SIMPLE2 radius is refused and not given one",
          bm[0] is None and "FE" in bm[1], True, note=str(bm[1]))

    X = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
    bx = pocket_box(X, ["C", "O"])
    wcom = (0 * MASS["C"] + 4 * MASS["O"]) / (MASS["C"] + MASS["O"])
    check("the box centre is the mass-weighted centre", bx["center"][0], round(wcom, 3), 1e-3)
    check("the centroid is reported beside it", bx["centroid"][0], 2.0, 1e-9)
    check("the x size is the coordinate extent plus 5.0 A, no radii added",
          bx["size"][0], 4.0 + BOX_MARGIN, 1e-9)
    check("a flat direction still gets the 5.0 A margin", bx["size"][1], BOX_MARGIN, 1e-9)
    check("REDOCK's box rule holds for this planted ligand", bx["all_inside"], True)
    far = np.array([[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0], [30.0, 0, 0]])
    bf = pocket_box(far, ["O", "O", "O", "C"])
    check("a ligand whose mass sits far from its middle breaks REDOCK's box rule and is reported",
          bf["all_inside"], False, note=f"{bf['n_inside']} of 4 atoms inside")

    # ---- planted answers: ordering and code finding ----
    L("")
    L("PLANTED ANSWERS, THE SELECTION ORDER.")
    items = [("3ABC", 2.1), ("1XYZ", 1.2), ("2DEF", 2.1), ("4GHI", None), ("5JKL", 0.9)]
    check("resolution order, best first, ties by code ascending, no-resolution last",
          order_by_resolution(items), ["5JKL", "1XYZ", "2DEF", "3ABC", "4GHI"])
    txt = "entries 1YWR_LI9 and 2BR1, not 0ABC, not ABCD, not 12345, and 1234 is not a code"
    check("four-character PDB codes are found in free text",
          sorted(set(pdb_codes_in(txt))), ["1YWR", "2BR1"])
    s5 = ("<h4>Astex Diverse set</h4><p>1G9V RQ3, 1GKC NFH, 1GM8 SOX</p>"
          "<h4>PoseBusters Benchmark set</h4><p>5SAK ZRY, 7CNQ G8X</p>")
    check("the S5 parser reads the pairs between the two headings and stops at the second",
          astex_pairs_from_selection(s5), {"1G9V": "RQ3", "1GKC": "NFH", "1GM8": "SOX"})
    check("the S5 parser ignores everything before the first heading",
          astex_pairs_from_selection("1ABC XYZ, 2DEF UVW " + s5),
          {"1G9V": "RQ3", "1GKC": "NFH", "1GM8": "SOX"})
    check("the identifier parser reads PDBCODE_LIGAND identifiers",
          astex_pairs_from_ids("id\n1G9V_RQ3\n1GKC_NFH\n1GM8_SOX\n"),
          {"1G9V": "RQ3", "1GKC": "NFH", "1GM8": "SOX"})
    check("ascending PDB code order is plain string order",
          sorted(["2BR1", "1YWR", "1G9V"]), ["1G9V", "1YWR", "2BR1"])

    os.makedirs(os.path.join(WORK, "planted"), exist_ok=True)
    pcif = os.path.join(WORK, "planted", "planted.cif")
    with open(pcif, "w", encoding="utf-8") as f:
        f.write(PLANTED_CIF)
    try:
        pxyz, pel, plab = polymer_atoms(pcif)
        check("only polypeptide atoms are kept: no ligand, no water", len(pxyz), 4,
              note=f"elements {''.join(pel)}")
        check("hydrogens are dropped", "H" not in pel, True)
        check("the second alternate position is dropped, the first is kept",
              float(pxyz[:, 0].max()), 4.0, 1e-9)
        check("the entry's own resolution is read from the file", cif_resolution(pcif), 1.234, 1e-9)
        check("the entry's own method is read from the file",
              "X-RAY" in cif_method(pcif).upper(), True)
        np_comp = [c for c in mod_crystal_guest_redocking.nonpolymer_components(pcif)]
        check("crystal_guest_redocking's component reader returns EVERY component with the file's own "
              "entity type, polymer residues included (its own docstring says so)",
              sorted((c["comp"], c["entity_type"]) for c in np_comp),
              [("ALA", "polymer"), ("CYS", "polymer"), ("HOH", "water"), ("PLM", "non-polymer")])
        check("filtering that reader to non-polymer leaves the ligand alone, which is what "
              "POCKETCTRL selects and counts on",
              sorted(c["comp"] for c in np_comp if c["entity_type"] == "non-polymer"), ["PLM"])
    except Exception as e:
        ok_all.append(False)
        L(f"  FAIL  the planted file could not be read: {type(e).__name__}: {e}")
        L(traceback.format_exc())

    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
        from meeko import MoleculePreparation, PDBQTWriterLegacy
        m = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        p = AllChem.ETKDGv3(); p.randomSeed = mod_docking_setup_redock.SEED1; p.numThreads = 1
        AllChem.EmbedMolecule(m, p)
        AllChem.MMFFOptimizeMolecule(m, mmffVariant="MMFF94s")
        q, okw, err = PDBQTWriterLegacy.write_string(MoleculePreparation().prepare(m)[0])
        if not okw:
            raise RuntimeError(f"Meeko could not write the planted molecule: {err}")
        rows = mod_docking_setup_redock.heavy_rows(q)
        mp = mod_docking_setup_redock.map_rows_to_mol(rows, m)
        hv = mod_docking_setup_redock.heavy_copy(Chem.Mol(m))
        ref = Chem.RemoveHs(Chem.Mol(m))
        P = np.array([x for _n, _t, x in rows])
        (r0, _c), nm = mod_docking_setup_redock.sym_rmsd(P, mp, hv, ref, [np.array(
            [list(ref.GetConformer().GetAtomPosition(i)) for i in range(ref.GetNumAtoms())])])
        # docking_setup_redock's own tolerance: "PDB coordinates carry 0.001 A". A PDBQT writes
        # three decimals, so a pose read back from the file cannot match the molecule's
        # own coordinates more closely than that. 1e-6 was the wrong planted answer.
        check("a pose compared with itself has RMSD zero to the 0.001 A a PDBQT carries",
              round(r0, 6), 0.0, 0.0011,
              note=f"{nm} graph automorphisms; docking_setup_redock allows the same 0.0011 A")
        shift = np.array([list(ref.GetConformer().GetAtomPosition(i))
                          for i in range(ref.GetNumAtoms())]) + np.array([1.0, 0, 0])
        (r1, _c), _n = mod_docking_setup_redock.sym_rmsd(P, mp, hv, ref, [shift])
        check("a pose 1.000 A away has RMSD 1.000", round(r1, 4), 1.0, 1e-3)
    except Exception as e:
        ok_all.append(False)
        L(f"  FAIL  the RMSD check could not run: {type(e).__name__}: {e}")
        L(traceback.format_exc())


    good = all(ok_all)
    L("")
    L(f"SECTION 1 RESULT: {sum(1 for x in ok_all if x)} of {len(ok_all)} checks passed -> "
      f"{'PASS' if good else 'FAIL'}")
    if not good:
        L("Section 1 FAILED, so no structure is opened and no entry is chosen.")
    L(f"full log: {os.path.relpath(L.path, ROOT)}")
    L("# ---- END OF SECTION 1 ----")
    L.close()
    return good


CHAIN_IDS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"


def get_structure(code, L):
    dest = os.path.join(RAWDIR, f"{code}-assembly1.cif.gz")
    path, url, day = fetch(ASSEMBLY_URL.format(CODE=code), dest, L)
    plain = path[:-3] if path.endswith(".gz") else path
    if not os.path.exists(plain):
        with gzip.open(path, "rb") as fi, open(plain, "wb") as fo:
            fo.write(fi.read())
    return plain, url, day


def choose_ligand_copy(path, comp, prot_xyz, prot_el, L):
    copies = [c for c in mod_crystal_guest_redocking.nonpolymer_components(path)
              if c["comp"] == comp and c["entity_type"] == "non-polymer"]
    out = []
    for c in sorted(copies, key=lambda c: c["asym"]):
        b = buriedness(c["xyz"], c["elements"], prot_xyz, prot_el)
        rec = {"asym": c["asym"], "n_heavy": c["n_heavy"], "xyz": c["xyz"],
               "elements": c["elements"], "entity_type": c["entity_type"]}
        if b[0] is None:
            rec.update({"buriedness": None, "why": b[1]})
        else:
            rec.update({"buriedness": float(b[0]), "sasa_free_A2": b[1],
                        "sasa_complex_A2": b[2], "protein_atoms_used": b[3], "why": ""})
        out.append(rec)
        L(f"      copy {c['asym']}: {c['n_heavy']} heavy atoms, buriedness "
          + (f"{rec['buriedness']:.4f}" if rec["buriedness"] is not None else f"not computable ({rec['why']})"))
    have = [r for r in out if r["buriedness"] is not None]
    if not have:
        return None, out
    best = max(have, key=lambda r: (r["buriedness"], [-ord(ch) for ch in r["asym"]]))
    return best, out


def write_pocket_pdb(prot_xyz, prot_el, prot_lab, L):
    chains, lines, serial = {}, [], 0
    for (asym, num, resname, atom) in prot_lab:
        if asym not in chains:
            if len(chains) >= len(CHAIN_IDS):
                raise RuntimeError(f"the assembly has more than {len(CHAIN_IDS)} polymer chains")
            chains[asym] = CHAIN_IDS[len(chains)]
    keys = set()
    prev = None
    for xyz, el, (asym, num, resname, atom) in zip(prot_xyz, prot_el, prot_lab):
        ch = chains[asym]
        try:
            n = int(num)
        except ValueError:
            raise RuntimeError(f"residue number {num!r} in chain {asym} is not a whole number")
        k = (ch, n, atom)
        if k in keys:
            raise RuntimeError(f"two atoms share chain {ch}, residue {n} and name {atom}; an "
                               f"insertion code or a numbering clash this route cannot carry")
        keys.add(k)
        if prev is not None and ch != prev:
            lines.append("TER")
        prev = ch
        serial += 1
        lines.append(mod_docking_setup_redock.pdb_line(serial, atom, resname, ch, n, xyz, el))
    lines += ["TER", "END"]
    return "\n".join(lines) + "\n", chains


def prepare_pocket_receptor(code, prot_xyz, prot_el, prot_lab, lig_xyz, outdir, L):
    import openmm
    from openmm import app, unit
    from pdbfixer import PDBFixer
    from meeko import Polymer, ResidueChemTemplates, MoleculePreparation, PDBQTWriterLegacy
    os.makedirs(outdir, exist_ok=True)
    info = {}
    in_pdb, chainmap = write_pocket_pdb(prot_xyz, prot_el, prot_lab, L)
    fn_in = os.path.join(outdir, f"{code}_input.pdb")
    with open(fn_in, "w", encoding="utf-8", newline="\n") as f:
        f.write(in_pdb)
    A_in = mod_docking_setup_redock.read_pdb_atoms(in_pdb)
    info["heavy_atoms_in"] = len(A_in)
    info["polymer_chains"] = len(chainmap)
    platform_cpu = openmm.Platform.getPlatformByName("CPU")
    fx = PDBFixer(filename=fn_in, platform=platform_cpu)
    fx.missingResidues = {}
    fx.findNonstandardResidues()
    nonstd = list(getattr(fx, "nonstandardResidues", []) or [])
    info["nonstandard_residues"] = len(nonstd)
    info["nonstandard_named"] = " ".join(sorted({r[0].name for r in nonstd}))[:120]
    near = 0
    if nonstd and len(lig_xyz):
        # measured on the DEPOSITED coordinates, by residue key, before any repair
        want = {(r[0].chain.id, int(r[0].id)) for r in nonstd}
        for xyz, (asym, num, resname, atom) in zip(prot_xyz, prot_lab):
            ch = chainmap[asym]
            try:
                n = int(num)
            except ValueError:
                continue
            if (ch, n) in want and np.min(np.linalg.norm(lig_xyz - xyz, axis=1)) <= 5.0:
                want.discard((ch, n))
                near += 1
    info["nonstandard_within_5A_of_ligand"] = near
    if nonstd:
        fx.replaceNonstandardResidues()
        L(f"      {len(nonstd)} non-standard residue(s) replaced by PDBFixer "
          f"({info['nonstandard_named']}), {near} of them within 5.0 A of the crystal ligand")
    fx.findMissingAtoms()
    fx.addMissingAtoms(seed=mod_docking_setup_redock.SEED1)
    fx.addMissingHydrogens(7.4)
    top = fx.topology
    atoms_t = list(top.atoms())
    key_of = lambda a: (a.residue.chain.id, int(a.residue.id), a.name)
    is_h = [a.element is not None and a.element.symbol in ("H", "D") for a in atoms_t]
    present = {key_of(a) for a in atoms_t}
    orig = [key_of(a) in A_in for a in atoms_t]
    dropped = [k for k in A_in if k not in present]
    info["heavy_atoms_dropped_by_pdbfixer"] = len(dropped)
    if dropped and not nonstd:
        raise RuntimeError(f"PDBFixer dropped {len(dropped)} atoms, first {dropped[:3]}")
    ff = app.ForceField("amber14-all.xml", "implicit/gbn2.xml")
    system = ff.createSystem(top, nonbondedMethod=app.CutoffNonPeriodic,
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
    pos = np.asarray(sim.context.getState(getPositions=True)
                     .getPositions(asNumpy=True).value_in_unit(unit.angstrom))
    shifts = [float(np.linalg.norm(A_in[key_of(a)][2] - pos[a.index]))
              for a, o in zip(atoms_t, orig) if o]
    info["max_shift_existing_A"] = max(shifts) if shifts else 0.0
    if info["max_shift_existing_A"] > 0.0011:
        raise RuntimeError(f"an existing atom moved by {info['max_shift_existing_A']:.4f} A")
    added = [a.index for a, o, h in zip(atoms_t, orig, is_h)
             if not o and not h and a.name != "OXT"]
    info["heavy_atoms_added"] = len(added)
    out_lines, serial, prev = [], 0, None
    sym = {a.index: (a.element.symbol if a.element is not None else "") for a in atoms_t}
    for a, h in zip(atoms_t, is_h):
        if h or a.name == "OXT":
            continue
        ch = a.residue.chain.id
        if prev is not None and ch != prev:
            out_lines.append("TER")
        prev = ch
        serial += 1
        out_lines.append(mod_docking_setup_redock.pdb_line(serial, a.name, a.residue.name, ch, int(a.residue.id),
                                      pos[a.index], sym[a.index].upper()))
    out_lines += ["TER", "END"]
    fixed_pdb = "\n".join(out_lines) + "\n"
    fn_fix = os.path.join(outdir, f"{code}_fixed.pdb")
    with open(fn_fix, "w", encoding="utf-8", newline="\n") as f:
        f.write(fixed_pdb)
    polymer = Polymer.from_pdb_string(fixed_pdb, ResidueChemTemplates.create_from_defaults(),
                                      MoleculePreparation())
    valid = polymer.get_valid_monomers()
    if len(valid) != len(polymer.monomers):
        bad = [k for k in polymer.monomers if k not in valid]
        raise RuntimeError(f"Meeko could not match {len(polymer.monomers) - len(valid)} residue(s), "
                           f"first {bad[:3]}")
    rigid, flex = PDBQTWriterLegacy.write_from_polymer(polymer)
    if flex:
        raise RuntimeError("unexpected flexible residues")
    fn_q = os.path.join(outdir, f"{code}.pdbqt")
    with open(fn_q, "w", encoding="utf-8", newline="\n") as f:
        f.write(rigid)
    info.update({"residues": len(valid), "receptor_pdbqt": fn_q, "fixed_pdb": fn_fix,
                 "pdbqt_md5": md5(fn_q)})
    return info


def crystal_reference(code, comp, chosen, fixed_pdb, prot_lab, template_mol, L):
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdDetermineBonds
    xyz = np.asarray(chosen["xyz"], float)
    block = f"{len(xyz)}\n{code} {comp}\n" + "\n".join(
        f"{el.capitalize()} {x:.4f} {y:.4f} {z:.4f}" for el, (x, y, z) in zip(chosen["elements"], xyz))
    raw = Chem.MolFromXYZBlock(block)
    if raw is None:
        raise RuntimeError("RDKit could not read the crystal coordinates")
    rdDetermineBonds.DetermineConnectivity(raw)
    ref = AllChem.AssignBondOrdersFromTemplate(template_mol, raw)
    Chem.AssignStereochemistryFrom3D(ref)
    ca = mod_docking_setup_redock.ca_by_chain(fixed_pdb)
    near = collections.Counter()
    for ch, res in ca.items():
        for n, p in res.items():
            if np.min(np.linalg.norm(xyz - p, axis=1)) <= 10.0:
                near[ch] += 1
    base = near.most_common(1)[0][0] if near else sorted(ca)[0]
    copies, rms, used = [], [], []
    for ch in sorted(ca):
        a, b = mod_docking_setup_redock.fit_chains(ca, ca, base, ch)
        if len(a) < 10:                      # not the same entity: not a copy
            continue
        Rk, tk = mod_docking_setup_redock.kabsch(a, b)
        r = float(np.sqrt(np.mean(np.sum((a @ Rk.T + tk - b) ** 2, axis=1))))
        if r > 2.0 and ch != base:           # a different fold is not an equivalent copy
            continue
        copies.append(xyz @ Rk.T + tk); rms.append(r); used.append(ch)
    L(f"      equivalent copies: {len(copies)} (reference chain {base}, chains {' '.join(used)}), "
      f"CA fit RMSD of each turn {' '.join('%.2f' % r for r in rms)} A")
    return {"xyz": xyz, "copies": copies, "chains": used, "base_chain": base,
            "ref_heavy": Chem.RemoveHs(ref), "n_heavy": len(xyz)}


# --------------------------------------------------------------------------
# The selection table, written by sections 2 and 3, read by section 4.
# Every entry OPENED is a row, whatever happened to it .
# --------------------------------------------------------------------------
SEL_COLS = ["block", "order_opened", "pdb_code", "component", "component_name",
            "resolution_service_A", "resolution_file_A", "method_in_file",
            "copies_of_component", "copy_used", "buriedness", "buriedness_rule",
            "clears_threshold", "sasa_free_A2", "sasa_complex_A2", "protein_atoms_used",
            "all_copy_buriedness", "selected", "substituted_for",
            "polymer_chains", "residues", "heavy_atoms_in", "heavy_atoms_added",
            "nonstandard_residues", "nonstandard_named", "nonstandard_within_5A_of_ligand",
            "deleted_nonpolymer_within_5A", "deleted_nonpolymer_named",
            "max_shift_existing_A", "equivalent_copies", "reference_chain",
            "box_center", "box_size", "box_extent", "com_to_centroid_A",
            "crystal_atoms_in_box", "box_rule", "crosscheck_component",
            "crosscheck_heavy_atoms", "ligand_source", "ligand_formal_charge",
            "basic_nitrogens", "ligand_pdbqt_md5", "receptor_pdbqt_md5",
            "provenance", "listed_component", "role", "posthoc", "label_in_force",
            "seconds", "note", "error"]


def blank_sel(**kw):
    r = {c: "" for c in SEL_COLS}
    r.update({"role": ROLE_LABEL, "posthoc": posthoc_LABEL, "label_in_force": LABEL_IN_FORCE})
    r.update(kw)
    return r


def deleted_nonpolymer_near(path, comp, asym, lig_xyz, L):
    names, n, nwat = [], 0, 0
    for c in mod_crystal_guest_redocking.nonpolymer_components(path):
        if c["comp"] == comp and c["asym"] == asym:
            continue
        if not len(c["xyz"]) or c["entity_type"] == "polymer":
            continue
        d = np.min(np.linalg.norm(c["xyz"][:, None, :] - lig_xyz[None, :, :], axis=2))
        if d > 5.0:
            continue
        if c["entity_type"] == "water":
            nwat += 1
            continue
        n += 1
        names.append(f"{c['comp']}/{c['asym']}({c['entity_type']})@{d:.1f}A")
    txt = " ".join(names)
    if nwat:
        txt = (txt + f" | plus {nwat} water molecule(s), deleted as ordinary").strip(" |")
    return n, txt[:200]


def open_entry(block, code, comp, comp_name, res_service, order, outdir, L,
               template_from, substituted_for=""):
    from rdkit import Chem
    t0 = time.time()
    row = blank_sel(block=block, order_opened=order, pdb_code=code, component=comp,
                    component_name=comp_name, resolution_service_A=res_service,
                    substituted_for=substituted_for, buriedness_rule=f"max over copies, >= {BURIED_MIN}")
    try:
        path, url, day = get_structure(code, L)
        row["provenance"] = f"{url} (read {day})"
        row["resolution_file_A"] = cif_resolution(path)
        row["method_in_file"] = cif_method(path)
        prot_xyz, prot_el, prot_lab = polymer_atoms(path)
        row["polymer_chains"] = len({a[0] for a in prot_lab})
        if not len(prot_xyz):
            raise RuntimeError("the assembly holds no polypeptide entity")
        chosen, allc = choose_ligand_copy(path, comp, prot_xyz, prot_el, L)
        row["copies_of_component"] = len(allc)
        row["all_copy_buriedness"] = " ".join(
            f"{c['asym']}:" + (f"{c['buriedness']:.4f}" if c["buriedness"] is not None else "n/a")
            for c in allc)
        if not allc:
            raise RuntimeError(f"the assembly holds no copy of {comp}")
        if chosen is None:
            why = allc[0]["why"] if allc else "no copy"
            if block == "benchmark":
                chosen = allc[0]
                row["buriedness"] = ""
                row["clears_threshold"] = ""
                row["note"] = (f"buriedness not computable ({why}); copy {chosen['asym']} used, "
                               f"first by label_asym_id; buriedness is only a reported "
                               f"column in the benchmark block").strip()
                L(f"    {code} {comp}: buriedness not computable ({why}); copy "
                  f"{chosen['asym']} used, first by label_asym_id")
            else:
                row["buriedness"] = ""
                row["clears_threshold"] = False
                row["note"] = ("buriedness not computable: " + why + "; the threshold cannot "
                               "be evaluated, so this entry is NOT selected")
                raise RuntimeError(row["note"])
        else:
            row.update({"copy_used": chosen["asym"], "buriedness": float(chosen["buriedness"]),
                        "sasa_free_A2": chosen.get("sasa_free_A2"),
                        "sasa_complex_A2": chosen.get("sasa_complex_A2"),
                        "protein_atoms_used": chosen.get("protein_atoms_used"),
                        "clears_threshold": bool(chosen["buriedness"] >= BURIED_MIN)})
            L(f"    {code} {comp}: buriedness {chosen['buriedness']:.4f} on copy {chosen['asym']} "
              f"-> {'CLEARS' if row['clears_threshold'] else 'FAILS'} the {BURIED_MIN} threshold")
        row["copy_used"] = chosen["asym"]
        if block == "matched" and not row["clears_threshold"]:
            row["selected"] = False
            row["seconds"] = round(time.time() - t0, 1)
            return row, None
        nd, ndn = deleted_nonpolymer_near(path, comp, chosen["asym"], chosen["xyz"], L)
        row.update({"deleted_nonpolymer_within_5A": nd, "deleted_nonpolymer_named": ndn})
        if nd:
            L(f"      the stated cost: {nd} non-polymer component(s) within 5.0 A of the "
              f"crystal ligand are deleted from the receptor: {ndn}")
        box = pocket_box(chosen["xyz"], chosen["elements"])
        row.update({"box_center": " ".join("%.3f" % v for v in box["center"]),
                    "box_size": " ".join("%.3f" % v for v in box["size"]),
                    "box_extent": " ".join("%.3f" % v for v in box["extent"]),
                    "com_to_centroid_A": box["com_to_centroid_A"],
                    "crystal_atoms_in_box": box["n_inside"],
                    "box_rule": "PASS" if box["all_inside"] else "FAIL"})
        L(f"      box: centre {row['box_center']} | size {row['box_size']} | "
          f"REDOCK's box rule {row['box_rule']} ({box['n_inside']} of {chosen['n_heavy']} atoms inside)")
        info = prepare_pocket_receptor(code, prot_xyz, prot_el, prot_lab, chosen["xyz"], outdir, L)
        row.update({k: info[k] for k in ("polymer_chains", "residues", "heavy_atoms_in",
                                         "heavy_atoms_added", "nonstandard_residues",
                                         "nonstandard_named", "nonstandard_within_5A_of_ligand",
                                         "max_shift_existing_A") if k in info})
        row["receptor_pdbqt_md5"] = info["pdbqt_md5"]
        lig = template_from(comp, L)          # (pdbqt path, sdf mol, source text, charge, n_basic)
        tmpl = Chem.MolFromSmiles(Chem.MolToSmiles(Chem.RemoveHs(lig["mol"])))
        if tmpl is None:
            raise RuntimeError("could not make a bond-order template from the docked ligand")
        ref = crystal_reference(code, comp, chosen, info["fixed_pdb"], prot_lab, tmpl, L)
        row.update({"equivalent_copies": len(ref["copies"]), "reference_chain": ref["base_chain"],
                    "ligand_source": lig["source"], "ligand_formal_charge": lig["charge"],
                    "basic_nitrogens": lig["n_basic"], "ligand_pdbqt_md5": md5(lig["pdbqt"])})
        row["selected"] = True
        row["seconds"] = round(time.time() - t0, 1)
        bval = (float(chosen["buriedness"]) if chosen.get("buriedness") is not None
                else None)
        return row, {"code": code, "comp": comp, "block": block, "box": box, "ref": ref,
                     "lig": lig, "receptor": info["receptor_pdbqt"], "outdir": outdir,
                     "buriedness": bval, "copy": chosen["asym"]}
    except Exception as e:
        row["error"] = (str(e).splitlines()[0][:300] if str(e) else repr(e))
        row["selected"] = False
        row["seconds"] = round(time.time() - t0, 1)
        L(f"    {code} {comp} OPENED AND NOT PREPARED: {row['error']}")
        L(traceback.format_exc(), show=False)
        return row, None


def matched_ligand(comp, L):
    from rdkit import Chem
    stem = MATCHED_LIGFILE[comp]
    q = os.path.join(LIGDIR, f"{stem}.pdbqt")
    sdf = os.path.join(LIGDIR, f"{stem}_pH7.4.sdf")
    for p in (q, sdf):
        if not os.path.exists(p):
            raise RuntimeError(f"{os.path.relpath(p, ROOT)} is missing; it is built by "
                               f"docking_setup_redock section 3 and POCKETCTRL may not rebuild it")
    mol = Chem.MolFromMolFile(sdf, removeHs=False)
    if mol is None:
        raise RuntimeError(f"RDKit could not read {os.path.basename(sdf)}")
    return {"pdbqt": q, "mol": mol, "charge": Chem.GetFormalCharge(mol),
            "n_basic": n_basic_nitrogens(mol),
            "source": f"data\\docking_inputs\\ligands\\{stem}.pdbqt, REDOCK's own input, unchanged "
                      f"(md5 {md5(q)})"}


def benchmark_ligand(comp, L):
    g = mod_crystal_guest_redocking.build_guest_ligand(comp, L)
    if not isinstance(g, dict) or "pdbqt" not in g or not os.path.exists(g["pdbqt"]):
        raise RuntimeError("crystal_guest_redocking's build_guest_ligand did not return a PDBQT path")
    return {"pdbqt": g["pdbqt"], "mol": g["mol"], "charge": g["charge"],
            "n_basic": n_basic_nitrogens(g["mol"]),
            "source": f"CCD {comp} ({g.get('url', '')}, read {g.get('date', '')}) rebuilt by "
                      f"crystal_guest_redocking's build_guest_ligand, lowest energy of {g.get('nconf', '')} "
                      f"shapes, {g.get('h_removed', 0)} acidic hydrogen(s) removed, formal charge "
                      f"{g['charge']:+d}; {BENCH_CHARGE_NOTE} (md5 {md5(g['pdbqt'])})"}


def n_basic_nitrogens(mol):
    from rdkit import Chem
    patt = Chem.MolFromSmarts("[NX3;H0,H1,H2;!$(N[#6]=[O,N,S]);!$(N=*);!$(n)]")
    try:
        return len(mol.GetSubstructMatches(patt))
    except Exception:
        return ""


def save_state(rows, prepared, extra, L, clear_blocks=()):
    os.makedirs(WORK, exist_ok=True)
    st = json.load(open(STATE, encoding="utf-8")) if os.path.exists(STATE) else {}
    st.update(extra)
    if clear_blocks and "prepared" in st:
        drop = [k for k in st["prepared"] if k.split(":")[0] in clear_blocks]
        for k in drop:
            del st["prepared"][k]
        if drop:
            L(f"earlier prepared entr(y/ies) of this block dropped before rewriting: "
              f"{' '.join(drop)}")
    st.setdefault("sel_rows", {})
    for r in rows:
        st["sel_rows"][f"{r['block']}:{r['order_opened']}:{r['pdb_code']}"] = {
            k: (v if isinstance(v, (str, int, float, bool)) or v is None else str(v))
            for k, v in r.items()}
    st.setdefault("prepared", {})
    for p in prepared:
        st["prepared"][f"{p['block']}:{p['code']}:{p['comp']}"] = {
            "code": p["code"], "comp": p["comp"], "block": p["block"],
            "box": {k: p["box"][k] for k in ("center", "size")},
            "receptor": p["receptor"], "ligand_pdbqt": p["lig"]["pdbqt"],
            "ligand_sdf_dir": os.path.dirname(p["lig"]["pdbqt"]),
            "copy": p["copy"], "buriedness": p["buriedness"], "outdir": p["outdir"],
            "ref_chains": p["ref"]["chains"], "base_chain": p["ref"]["base_chain"]}
    with open(STATE, "w", encoding="utf-8") as f:
        json.dump(st, f, indent=1)
    L(f"state for section 4: {os.path.relpath(STATE, ROOT)} "
      f"({len(st['prepared'])} prepared entr(y/ies))")


def section2():
    L = Log("pocket_control_section2_benchmark_block.txt")
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')} | {posthoc_LABEL} | {ROLE_LABEL}")
    load_scripts()
    rows, prepared = [], []
    codes, prov, pairs = astex_membership(L)
    L(f"  provenance: {prov}")
    chosen = sorted(codes)[:N_BENCH]
    L("  the component each listing pairs with those five: "
      + " ".join(f"{c}:{pairs.get(c, '?')}" for c in chosen))
    L(f"  the {N_BENCH} entries, ascending PDB code order, no skipping: {' '.join(chosen)}")
    L(f"  (the full {len(codes)}-entry list is in {os.path.relpath(C4DIR, ROOT)})")
    L("")
    for i, code in enumerate(chosen, 1):
        L(f"  [{i} of {N_BENCH}] {code}")
        comp = benchmark_component(code, L, listed=pairs.get(code, ""))
        if comp is None:
            rows.append(blank_sel(block="benchmark", order_opened=i, pdb_code=code,
                                  provenance=prov, listed_component=pairs.get(code, ""),
                                  selected=False,
                                  error="the published pairing for this entry could not be "
                                        "used: either the listings name no component for it, "
                                        "or the deposited assembly holds no non-polymer "
                                        "component of that name. Nothing is guessed and the "
                                        "cross-check answer is NOT used in its place "
                                        ""))
            L(f"    {code}: the published ligand could not be used. Counted as NOT within "
              f"{PASS_A} A, not replaced.")
            continue
        row, prep = open_entry("benchmark", code, comp["comp"], comp["name"], comp.get("res", ""),
                               i, os.path.join(WORK, "benchmark", code), L,
                               template_from=benchmark_ligand)
        row["provenance"] = (row["provenance"] + " | list: " + prov)[:400]
        row["listed_component"] = pairs.get(code, "")
        row["note"] = (row["note"] + " " + comp.get("agree_note", "")).strip()
        row["crosscheck_component"] = comp.get("crosscheck_component", "")
        row["crosscheck_heavy_atoms"] = comp.get("crosscheck_heavy_atoms", "")
        rows.append(row)
        if prep:
            prepared.append(prep)
    write_csv(OUT_SEL, SEL_COLS, rows, L)
    save_state(rows, prepared, {"astex_list": sorted(codes), "astex_provenance": prov,
                                "astex_pairs": pairs, "benchmark_chosen": chosen}, L,
               clear_blocks=("benchmark",))
    L("")
    L(f"SECTION 2 RESULT: {len(prepared)} of {N_BENCH} benchmark entries prepared. "
      f"An entry not prepared counts as NOT within {PASS_A} A under the fallback rule and is NOT "
      f"replaced.")
    L("Nothing has been docked. Run section 3 next.")
    L(f"full log: {os.path.relpath(L.path, ROOT)}")
    L("# ---- END OF SECTION 2 ----")
    L.close()
    return rows, prepared


def benchmark_component(code, L, listed=""):
    """Which component is this entry's ligand of interest. Mechanical: of the
    entry's non-polymer components that are not water and not a common
    crystallisation additive, the one with the MOST heavy atoms; ties by
    label_comp_id ascending. The additive list is crystal_guest_redocking's own ADDITIVES,
    imported and not retyped. Reported, never guessed: if two components tie on
    atom count and name order cannot separate them, the entry is reported."""
    path = os.path.join(RAWDIR, f"{code}-assembly1.cif")
    if not os.path.exists(path):
        path, _u, _d = get_structure(code, L)
    adds = set(getattr(mod_crystal_guest_redocking, "ADDITIVES", {}) or {})
    cand, other_types = {}, set()
    for c in mod_crystal_guest_redocking.nonpolymer_components(path):
        # the reader returns polymer residues too (see deleted_nonpolymer_near);
        # a tryptophan has 14 heavy atoms and would otherwise outweigh a small
        # drug-like ligand, so only non-polymer entities are candidates.
        if c["entity_type"] != "non-polymer":
            if c["entity_type"] not in ("polymer", "water"):
                other_types.add(f"{c['comp']}({c['entity_type']})")
            continue
        if c["comp"] in adds:
            continue
        cand.setdefault(c["comp"], 0)
        cand[c["comp"]] = max(cand[c["comp"]], c["n_heavy"])
    if other_types:
        L(f"    NOT considered, entities that are neither polymer, water nor non-polymer: "
          f"{' '.join(sorted(other_types))}; reported, never silently used")
    if not cand:
        return None
    best = sorted(cand.items(), key=lambda kv: (-kv[1], kv[0]))
    L(f"    components in {code} after water and crystal_guest_redocking's additive list: "
      + ", ".join(f"{k}({v})" for k, v in best))
    big, n = best[0]
    L(f"    cross-check only, the largest non-additive component: {big}, {n} heavy atoms")
    if not listed:
        L(f"    NO LISTED COMPONENT for this entry, so there is nothing named as its "
          f"ligand; reported and counted as not within {PASS_A} A, never "
          f"replaced by the cross-check answer")
        return None
    if listed not in cand:
        L(f"    the listing pairs {listed} with this entry but the deposited assembly holds no "
          f"non-polymer component of that name; reported, not guessed")
        return None
    agree = (f"cross-check agrees: the largest non-additive component is also {listed}"
             if big == listed else
             f"cross-check DIFFERS: the largest non-additive component is {big} ({n} heavy "
             f"atoms), the published pairing is {listed} and the pairing decides")
    L(f"    ligand of interest: {listed}, as the published set pairs it with this entry "
      f"({cand[listed]} heavy atoms)")
    L(f"    {agree}")
    return {"comp": listed, "name": listed, "res": "", "agree_note": agree,
            "crosscheck_component": big, "crosscheck_heavy_atoms": n}


def which_matched_component(code, L):
    path = os.path.join(RAWDIR, f"{code}-assembly1.cif")
    if not os.path.exists(path):
        path, _u, _d = get_structure(code, L)
    present = sorted({c["comp"] for c in mod_crystal_guest_redocking.nonpolymer_components(path)
                      if c["comp"] in MATCHED_COMPS and c["entity_type"] == "non-polymer"})
    if not present:
        return None, (f"the PDB listed {code} as holding {' or '.join(sorted(MATCHED_COMPS))} "
                      f"but the deposited assembly file holds neither; reported, not guessed")
    if len(present) == 1:
        return present[0], f"holds {present[0]} only"
    prot_xyz, prot_el, _lab = polymer_atoms(path)
    best, vals = None, []
    for comp in present:
        ch, _all = choose_ligand_copy(path, comp, prot_xyz, prot_el, L)
        v = None if ch is None else float(ch["buriedness"])
        vals.append(f"{comp}:" + (f"{v:.4f}" if v is not None else "n/a"))
        if v is not None and (best is None or v > best[1]):
            best = (comp, v)
    if best is None:
        return None, f"holds {' and '.join(present)} but no buriedness was computable ({' '.join(vals)})"
    L(f"    holds both: {' '.join(vals)} -> {best[0]} used")
    return best[0], f"holds {' and '.join(present)}; {best[0]} used, more buried ({' '.join(vals)})"


def section3():
    L = Log("pocket_control_section3_matched_ligand_block.txt")
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')} | {posthoc_LABEL} | {ROLE_LABEL}")
    load_scripts()
    st = json.load(open(STATE, encoding="utf-8")) if os.path.exists(STATE) else {}
    if "benchmark_chosen" not in st:
        L("")
        L("STOP: section 2 has not run. entries are opened only in the declared order and the")
        L("selection table is written once for both blocks. Run section 2 first.")
        L("# ---- END OF SECTION 3 ----")
        L.close()
        return [], []
    rows, prepared = [], []
    L("")
    L(f"THE THRESHOLD: buriedness >= {BURIED_MIN}, the fraction of the crystal ligand's")

    codes, prov = entries_with_components(set(MATCHED_COMPS), L)
    taken, order, subs = 0, 0, ""
    for code in codes:
        if taken >= N_MATCHED:
            break
        order += 1
        L(f"  [opened {order}] {code}")
        comp, why = which_matched_component(code, L)
        if comp is None:
            rows.append(blank_sel(block="matched", order_opened=order, pdb_code=code,
                                  provenance=prov, selected=False, error=why))
            L(f"    {code}: {why}")
            continue
        row, prep = open_entry("matched", code, comp, MATCHED_COMPS[comp], "", order,
                               os.path.join(WORK, "matched", code), L,
                               template_from=matched_ligand, substituted_for=subs)
        row["provenance"] = (row["provenance"] + " | list: " + prov)[:400]
        row["note"] = (row["note"] + " " + why).strip()
        rows.append(row)
        subs = ""
        if prep:
            prepared.append(prep)
            taken += 1
            L(f"    SELECTED: {taken} of {N_MATCHED} matched pockets")
        elif row["clears_threshold"] is True:
            subs = f"{code} cleared {BURIED_MIN} but could not be prepared"
            L(f"      {subs}. The next entry in the resolution order is measured "
              f"in its place, and the substitution is named here and in the table.")
    L("")
    L(f"  {taken} of {N_MATCHED} matched pockets prepared after opening {order} entr(y/ies). "
      f"Every one of those {order} is a row, pass or fail.")

    # (d): the anchor, measured by the same code and reported beside the controls
    L("")
    L("THE ANCHOR: 6EIZ with farnesol, measured by this same buriedness code so the")
    L("pipeline's result can be read against how enclosed each site is.")
    arow = blank_sel(block="anchor", order_opened=0, pdb_code=ANCHOR[0], component=ANCHOR[1],
                     component_name=ANCHOR[2], buriedness_rule="max over copies, reported only",
                     note="the project's own REDOCK structure, measured for buriedness only; it is "
                          "NOT selected, NOT docked here, and its REDOCK result is unchanged")
    try:
        apath = os.path.join(ROOT, "data", "structures", "pdb_raw", f"{ANCHOR[0]}-assembly1.cif.gz")
        if not os.path.exists(apath):
            raise RuntimeError(f"{os.path.relpath(apath, ROOT)} is not on this laptop")
        pxyz, pel, plab = polymer_atoms(apath)
        chosen, allc = choose_ligand_copy(apath, ANCHOR[1], pxyz, pel, L)
        arow["copies_of_component"] = len(allc)
        arow["all_copy_buriedness"] = " ".join(
            f"{c['asym']}:" + (f"{c['buriedness']:.4f}" if c["buriedness"] is not None else "n/a")
            for c in allc)
        if chosen is not None:
            arow.update({"copy_used": chosen["asym"], "buriedness": float(chosen["buriedness"]),
                         "sasa_free_A2": chosen.get("sasa_free_A2"),
                         "sasa_complex_A2": chosen.get("sasa_complex_A2"),
                         "protein_atoms_used": chosen.get("protein_atoms_used"),
                         "clears_threshold": bool(chosen["buriedness"] >= BURIED_MIN),
                         "resolution_file_A": cif_resolution(apath),
                         "method_in_file": cif_method(apath)})
            L(f"    6EIZ farnesol buriedness {chosen['buriedness']:.4f} on copy {chosen['asym']} "
              f"-> {'above' if arow['clears_threshold'] else 'below'} the {BURIED_MIN} threshold "
              f"the pockets had to clear")
    except Exception as e:
        arow["error"] = str(e).splitlines()[0][:300]
        L(f"    the anchor could not be measured: {arow['error']}")
    rows.append(arow)

    earlier = [st["sel_rows"][k] for k in sorted(st.get("sel_rows", {}))]
    earlier = [r for r in earlier if r.get("block") == "benchmark"]   # section 3 rewrites its own
    allrows = earlier + rows
    write_csv(OUT_SEL, SEL_COLS, allrows, L)
    save_state(rows, prepared, {}, L, clear_blocks=("matched", "anchor"))
    L("")
    nb = sum(1 for r in allrows if r.get("block") == "benchmark" and r.get("selected") in (True, "True"))
    L(f"SECTION 3 RESULT: {len(prepared)} matched pockets prepared, {nb} benchmark entries "
      f"prepared, {len([r for r in allrows if r.get('block') != 'anchor'])} entries opened in all. "
      f"Every entry opened is a row in {os.path.relpath(OUT_SEL, ROOT)}, pass or fail.")
    L("Nothing has been docked. Run section 4 next.")
    L(f"full log: {os.path.relpath(L.path, ROOT)}")
    L("# ---- END OF SECTION 3 ----")
    L.close()
    return rows, prepared


DOCK_COLS = ["block", "pdb_code", "component", "copy_used", "buriedness", "run_id", "scoring",
             "exhaustiveness", "seed", "box", "top_score_kcal_mol", "rmsd_top_A", "copy_of_top",
             "first_rank_within_2A", "best_rmsd_any_pose_A", "n_poses", "all_scores",
             "graph_automorphisms", "within_2A", "used_for_pass", "ligand_source",
             "seconds", "out_md5", "role", "posthoc", "label_in_force", "note", "error"]

RUNS = [("primary", "vina",    EXHAUSTIVENESS, "SEED1", True),
        ("repeat",  "vina",    EXHAUSTIVENESS, "SEED1", False),
        ("seed2",   "vina",    EXHAUSTIVENESS, "SEED2", False),
        ("vinardo", "vinardo", EXHAUSTIVENESS, "SEED1", False)]


def dock_one(p, L, budget_note=""):
    from rdkit import Chem
    rows = []
    lig_pdbqt = p["lig"]["pdbqt"]
    lig_mol = p["lig"]["mol"]
    with open(lig_pdbqt, encoding="utf-8") as f:
        lig_txt = f.read()
    lig_rows = mod_docking_setup_redock.heavy_rows(lig_txt)
    lig_map = mod_docking_setup_redock.map_rows_to_mol(lig_rows, lig_mol)
    lig_heavy = mod_docking_setup_redock.heavy_copy(Chem.Mol(lig_mol))
    box = {"center": p["box"]["center"], "size": p["box"]["size"]}
    common = ["--num_modes", 9, "--energy_range", 3, "--spacing", SPACING,
              "--cpu", mod_docking_setup_redock.THREADS, "--verbosity", 1]
    for run_id, scoring, exh, seedname, used in RUNS:
        seed = mod_docking_setup_redock.SEED1 if seedname == "SEED1" else mod_docking_setup_redock.SEED2
        row = {c: "" for c in DOCK_COLS}
        row.update({"block": p["block"], "pdb_code": p["code"], "component": p["comp"],
                    "copy_used": p["copy"], "buriedness": p["buriedness"], "run_id": run_id,
                    "scoring": scoring, "exhaustiveness": exh, "seed": seed,
                    "box": "pocket box", "used_for_pass": used,
                    "ligand_source": p["lig"]["source"], "role": ROLE_LABEL,
                    "posthoc": posthoc_LABEL, "label_in_force": LABEL_IN_FORCE,
                    "note": budget_note})
        try:
            out = os.path.join(p["outdir"], f"{run_id}.pdbqt")
            args = ["--receptor", p["receptor"], "--ligand", lig_pdbqt, "--scoring", scoring,
                    *mod_docking_setup_redock.box_args(box), "--exhaustiveness", exh, "--seed", seed,
                    "--out", out, *common]
            _so, secs = mod_docking_setup_redock.run_vina(args, os.path.join(p["outdir"], f"{run_id}_stdout.txt"))
            with open(out, encoding="utf-8") as f:
                models = mod_docking_setup_redock.pdbqt_models(f.read())
            if not models:
                raise RuntimeError("no poses in the Vina output")
            rms, nmatch = [], 0
            for score, atoms_m in models:
                if [a[0] for a in atoms_m] != [a[0] for a in lig_rows]:
                    raise RuntimeError("atom order in the Vina output differs from the input ligand")
                P = np.array([a[2] for a in atoms_m])
                (r, ci), nmatch = mod_docking_setup_redock.sym_rmsd(P, lig_map, lig_heavy, p["ref"]["ref_heavy"],
                                               p["ref"]["copies"])
                rms.append((r, ci))
            within = [k + 1 for k, (r, _c) in enumerate(rms) if r <= PASS_A]
            r_top, ci_top = rms[0]
            row.update({"top_score_kcal_mol": "%.3f" % models[0][0], "rmsd_top_A": "%.3f" % r_top,
                        "copy_of_top": p["ref"]["chains"][ci_top] if ci_top < len(p["ref"]["chains"]) else "",
                        "first_rank_within_2A": within[0] if within else "none",
                        "best_rmsd_any_pose_A": "%.3f" % min(r for r, _c in rms),
                        "n_poses": len(models), "graph_automorphisms": nmatch,
                        "all_scores": " ".join("%.2f" % m[0] for m in models),
                        "within_2A": bool(r_top <= PASS_A), "seconds": "%.1f" % secs,
                        "out_md5": md5(out)})
            L(f"    {p['code']} {p['comp']} {run_id:8s} {scoring:7s} top {models[0][0]:+8.3f} "
              f"kcal/mol | RMSD {r_top:7.3f} A | first pose <= {PASS_A} A: "
              f"{row['first_rank_within_2A']} | best {min(r for r, _c in rms):7.3f} A | "
              f"{secs:6.1f} s" + ("  <- decides the pass" if used else ""))
        except Exception as e:
            row["error"] = (str(e).splitlines()[0][:300] if str(e) else repr(e))
            L(f"    {p['code']} {p['comp']} {run_id}: ERROR {row['error']}")
            L(traceback.format_exc(), show=False)
        rows.append(row)
    try:
        from rdkit import Chem as _C
        from meeko import MoleculePreparation, PDBQTWriterLegacy
        refH = _C.AddHs(p["ref"]["ref_heavy"], addCoords=True)
        q, okw, err = PDBQTWriterLegacy.write_string(MoleculePreparation().prepare(refH)[0])
        if not okw:
            raise RuntimeError(f"Meeko could not write the crystal pose: {err}")
        cp = os.path.join(p["outdir"], "crystal_pose.pdbqt")
        with open(cp, "w", encoding="utf-8", newline="\n") as f:
            f.write(q)
        row = {c: "" for c in DOCK_COLS}
        row.update({"block": p["block"], "pdb_code": p["code"], "component": p["comp"],
                    "copy_used": p["copy"], "buriedness": p["buriedness"],
                    "run_id": "crystal_score_only", "scoring": "vina", "box": "pocket box",
                    "used_for_pass": False, "role": ROLE_LABEL, "posthoc": posthoc_LABEL,
                    "label_in_force": LABEL_IN_FORCE,
                    "note": "the crystal pose scored where it sits, REDOCK's own reported-only check"})
        import re as _re
        args = ["--receptor", p["receptor"], "--ligand", cp, "--scoring", "vina",
                *mod_docking_setup_redock.box_args(box), "--score_only", "--cpu", mod_docking_setup_redock.THREADS, "--verbosity", 1]
        so, secs = mod_docking_setup_redock.run_vina(args, os.path.join(p["outdir"], "crystal_score_only_stdout.txt"))
        m = _re.search(r"Estimated Free Energy of Binding\s*:\s*(-?\d+\.\d+)", so)
        row.update({"top_score_kcal_mol": m.group(1) if m else "not found",
                    "seconds": "%.1f" % secs})
        L(f"    {p['code']} {p['comp']} crystal pose scored where it sits: "
          f"{row['top_score_kcal_mol']} kcal/mol")
        rows.append(row)
    except Exception as e:
        L(f"    {p['code']} {p['comp']} crystal score_only: ERROR {str(e).splitlines()[0][:200]}")
    return rows


def section4():
    L = Log("pocket_control_section4_docking_and_verdict.txt")
    L("# ---- SECTION 4: docking, the pass rule and the outcomes ----")
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')} | {posthoc_LABEL} | {ROLE_LABEL}")
    load_scripts()
    if md5(mod_docking_setup_redock.VINA_EXE) != mod_docking_setup_redock.VINA_MD5:
        raise SystemExit("the Vina program's md5 has changed since it was recorded; POCKETCTRL is not run")
    if not os.path.exists(STATE):
        pass; L.close(); return
    st = json.load(open(STATE, encoding="utf-8"))
    sel = [st["sel_rows"][k] for k in sorted(st.get("sel_rows", {}))]
    L(f"  Vina 1.2.7 on the Astex Diverse Set. POCKETCTRL PASSES if at least {FALLBACK_BENCH_MIN} of the "
      f"{N_BENCH} benchmark")
    L(f"  entries AND at least {FALLBACK_MATCHED_MIN} of the {N_MATCHED} matched-ligand entries put "
      f"the top-ranked pose")
    L(f"  within {PASS_A} A. The mark and the RMSD code are REDOCK's, unchanged.")
    L("")

    allowed = {(r.get("block"), r.get("pdb_code"), r.get("component"))
               for r in sel if str(r.get("selected")) == "True"}
    stale = [k for k, d in st.get("prepared", {}).items()
             if (d["block"], d["code"], d["comp"]) not in allowed]
    if stale:
        L(f"  REFUSED, not in the selection table as selected: {' '.join(stale)}")
    L(f"  the selection table selected {len(allowed)} entr(y/ies): "
      + " ".join(sorted(f"{b}:{c}:{m}" for b, c, m in allowed)))
    L("")

    # rebuild what sections 2 and 3 prepared
    prepared, missing = [], []
    for key, d in sorted(st.get("prepared", {}).items()):
        if (d["block"], d["code"], d["comp"]) not in allowed:
            continue
        try:
            p = rebuild_prepared(d, L)
            prepared.append(p)
        except Exception as e:
            missing.append((key, str(e).splitlines()[0][:200]))
            L(f"  {key}: could not be rebuilt for docking: {missing[-1][1]}")
    L(f"  {len(prepared)} prepared entr(y/ies) to dock"
      + (f", {len(missing)} that could not be rebuilt" if missing else ""))
    L("")

    rows, t0, done = [], time.time(), 0
    for p in prepared:
        L(f"  {p['block']} {p['code']} {p['comp']} (buriedness "
          + (f"{p['buriedness']:.4f})" if p["buriedness"] is not None else "not computable)"))
        note = ""
        rows += dock_one(p, L, note)
        done += 1
        if done == 1 and len(prepared) > 1:
            per = time.time() - t0
            proj = per * len(prepared) / 3600.0
            L(f"    the first entry took {per:.0f} s, so all {len(prepared)} project "
              f"to {proj:.2f} h against a budget of {BUDGET_HOURS} h")
            if proj > BUDGET_HOURS and "--over-budget" not in sys.argv:
                break
    write_csv(OUT_DCK, DOCK_COLS, rows, L)

    # ---- the pass rule applied, and nothing else ----
    prim = [r for r in rows if r["run_id"] == "primary"]
    def tally(block, n_declared):
        got = [r for r in prim if r["block"] == block]
        hit = [r for r in got if r["within_2A"] is True]
        return got, hit, n_declared
    bgot, bhit, _ = tally("benchmark", N_BENCH)
    mgot, mhit, _ = tally("matched", N_MATCHED)
    n_bench_declared, n_matched_declared = N_BENCH, N_MATCHED
    bench_ok = len(bhit) >= FALLBACK_BENCH_MIN
    matched_ok = len(mhit) >= FALLBACK_MATCHED_MIN
    passed = bench_ok and matched_ok
    L("")
    L("THE RESULT, AGAINST THE RULE FIXED IN ADVANCE:")
    L(f"  benchmark block: {len(bhit)} of {n_bench_declared} within {PASS_A} A "
      f"({len(bgot)} docked at the primary settings; an entry not prepared counts as not within "
      f"{PASS_A} A) -> needs {FALLBACK_BENCH_MIN} -> {'MET' if bench_ok else 'NOT MET'}")
    for r in sorted(bgot, key=lambda r: r["pdb_code"]):
        L(f"    {r['pdb_code']} {r['component']:4s} RMSD {r['rmsd_top_A'] or 'n/a':>7s} A | "
          f"{'within' if r['within_2A'] is True else 'outside'} {PASS_A} A")
    L(f"  matched-ligand block: {len(mhit)} of {n_matched_declared} within {PASS_A} A "
      f"({len(mgot)} docked) -> needs {FALLBACK_MATCHED_MIN} -> "
      f"{'MET' if matched_ok else 'NOT MET'}")
    for r in sorted(mgot, key=lambda r: r["pdb_code"]):
        L(f"    {r['pdb_code']} {r['component']:4s} buriedness {r['buriedness']} | RMSD "
          f"{r['rmsd_top_A'] or 'n/a':>7s} A | "
          f"{'within' if r['within_2A'] is True else 'outside'} {PASS_A} A")
    L("")
    L(f"  POCKETCTRL RESULT: {'PASS' if passed else 'FAIL'}")
    L("")

    if passed:
        L(f"  \"{LABEL_IN_FORCE}\" and every Vina number still carries \"failed pose control\".")
    else:
        pass

    anchor = next((r for r in sel if r.get("block") == "anchor"), {})
    summ = [{"item": "pass_rule_applied", "value": "fallback rule",
             "detail": f"no clean published rate for Vina 1.2.7 on the Astex Diverse Set "
                       f"(settled before any POCKETCTRL number "
                       f"existed); needs {FALLBACK_BENCH_MIN} of {N_BENCH} benchmark and "
                       f"{FALLBACK_MATCHED_MIN} of {N_MATCHED} matched"},
            {"item": "benchmark_within_2A", "value": f"{len(bhit)} of {n_bench_declared}",
             "detail": " ".join(f"{r['pdb_code']}:{r['rmsd_top_A']}" for r in bgot)},
            {"item": "matched_within_2A", "value": f"{len(mhit)} of {n_matched_declared}",
             "detail": " ".join(f"{r['pdb_code']}:{r['component']}:{r['rmsd_top_A']}" for r in mgot)},
            {"item": "pocket_control_result", "value": "PASS" if passed else "FAIL",
             "detail": "Outcome 1" if passed else "Outcome 2"},
            {"item": "anchor_6EIZ_farnesol_buriedness", "value": anchor.get("buriedness", ""),
             "detail": "measured by the same code and reported beside the controls; "
                       "changes no REDOCK number"},
            {"item": "label_in_force", "value": LABEL_IN_FORCE,
             "detail": "unchanged by POCKETCTRL whichever way it falls"},
            {"item": "role", "value": ROLE_LABEL,
             "detail": "every POCKETCTRL number is labelled a pipeline control and never a barrel result"},
            {"item": "posthoc", "value": posthoc_LABEL, "detail": ""}]
    write_csv(OUT_SUM, ["item", "value", "detail"], summ, L)
    L("")
    L(f"written: {os.path.relpath(OUT_DCK, ROOT)}, {os.path.relpath(OUT_SUM, ROOT)}")
    L(f"full log: {os.path.relpath(L.path, ROOT)}")
    L("# ---- END OF SECTION 4 ----")
    L.close()


def rebuild_prepared(d, L):
    """Sections 2 and 3 wrote the files; this reads them back so section 4 can
    run on its own. The reference pose is rebuilt by the same code from the
    same structure, and the receptor and ligand PDBQT files are used as they
    were written."""
    from rdkit import Chem
    code, comp = d["code"], d["comp"]
    path = os.path.join(RAWDIR, f"{code}-assembly1.cif")
    if not os.path.exists(path) and code == ANCHOR[0]:
        path = os.path.join(ROOT, "data", "structures", "pdb_raw", f"{code}-assembly1.cif.gz")
    if not os.path.exists(path):
        raise RuntimeError(f"{os.path.relpath(path, ROOT)} is missing")
    prot_xyz, prot_el, prot_lab = polymer_atoms(path)
    chosen, _all = choose_ligand_copy(path, comp, prot_xyz, prot_el, L)
    if chosen is None or chosen["asym"] != d["copy"]:
        # the copy is fixed by what sections 2 and 3 chose and is not re-chosen here
        cands = [c for c in mod_crystal_guest_redocking.nonpolymer_components(path)
                 if c["comp"] == comp and c["asym"] == d["copy"]
                 and c["entity_type"] == "non-polymer"]
        if not cands:
            raise RuntimeError(f"copy {d['copy']} of {comp} is no longer in the file")
        chosen = {"asym": d["copy"], "xyz": cands[0]["xyz"], "elements": cands[0]["elements"],
                  "n_heavy": cands[0]["n_heavy"], "buriedness": d["buriedness"]}
    lig = matched_ligand(comp, L) if d["block"] == "matched" else benchmark_ligand(comp, L)
    tmpl = Chem.MolFromSmiles(Chem.MolToSmiles(Chem.RemoveHs(lig["mol"])))
    fixed = os.path.join(d["outdir"], f"{code}_fixed.pdb")
    ref = crystal_reference(code, comp, chosen, fixed, prot_lab, tmpl, L)
    box = pocket_box(chosen["xyz"], chosen["elements"])
    return {"code": code, "comp": comp, "block": d["block"], "box": box, "ref": ref, "lig": lig,
            "receptor": d["receptor"], "outdir": d["outdir"], "copy": d["copy"],
            "buriedness": (float(d["buriedness"]) if d.get("buriedness") is not None else None)}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("1", "2", "3", "4"):
        sys.exit(2)
    k = int(sys.argv[1])
    os.makedirs(WORK, exist_ok=True)
    print(f"pocket_control, POCKETCTRL section {k}: {SEC_NAMES[k]}. {posthoc_LABEL}.")
    print(f"Every number is a {ROLE_LABEL}. The overall result stays \"{LABEL_IN_FORCE}\".\n")
    if k == 1:
        if not section1():
            raise SystemExit("STOP: section 1 did not pass, so no structure is opened.")
    elif k == 2:
        if not section1():
            raise SystemExit("STOP: section 1 did not pass, so no entry is selected.")
        section2()
    elif k == 3:
        section3()
    else:
        section4()


if __name__ == "__main__":
    main()
