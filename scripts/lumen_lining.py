"""Describe the residues lining each barrel lumen, layer by layer.

Run from the repository root:  python scripts/lumen_lining.py
"""
import os, sys, csv, re, hashlib, datetime, platform, traceback, importlib.util
sys.dont_write_bytecode = True
import numpy as np

ROOT     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGDIR   = os.path.join(ROOT, "results", "logs")
RESULTS  = os.path.join(ROOT, "results")
SUMMARY  = os.path.join(RESULTS, "lumen_summary.csv")
PROFILES = os.path.join(RESULTS, "lumen_profiles.csv")
BARRELS  = os.path.join(ROOT, "data", "barrels.csv")
RISE13   = os.path.join(RESULTS, "mechanism_rise.csv")
LOG13    = os.path.join(LOGDIR, "lumen_mechanism_checks_section1_periodicity.txt")
SCRIPT07 = os.path.join(ROOT, "scripts", "lumen_profiles.py")
SCRIPT13 = os.path.join(ROOT, "scripts", "lumen_mechanism_checks.py")

OUT_RES      = os.path.join(RESULTS, "lining_residues.csv")
OUT_LAY      = os.path.join(RESULTS, "lining_layers.csv")
OUT_BAR      = os.path.join(RESULTS, "lining_barrels.csv")
OUT_REG      = os.path.join(RESULTS, "lining_register_check.csv")
OUT_SUM      = os.path.join(RESULTS, "lining_summary.csv")
OUT_SIDE     = os.path.join(RESULTS, "lining_sidechecks.csv")
OUT_SIDE_RES = os.path.join(RESULTS, "lining_residues_sidechecks.csv")

LINING_TOL  = 2.0
LAYER_HALF  = 1.5
WINDOW_TOL  = 0.01        # A, frame check as lumen_mechanism_checks
N_PRIMARY   = 61
BACKBONE    = {"N", "CA", "C", "O", "OXT"}
HEPTAD      = "gabcdef"
MAX_OFFSET  = 300
                          # smallest that fits is kept. Was 40 in run 1, too small for 9F5A (numbered 102 on)

AA = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
      "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
      "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}
CLASS_OF = {}
for _a in "AGILMVPF":
    CLASS_OF[_a] = "hydrophobic"
for _a in "NQSTYWC":
    CLASS_OF[_a] = "polar"
for _a in "DEKRH":
    CLASS_OF[_a] = "charged"
CLASSES = ("hydrophobic", "polar", "charged", "other")
SHORT = {"hydrophobic": "H", "polar": "P", "charged": "C", "other": "X"}


# --------------------------------------------------------------------------
# Shared helpers (Log, keep_earlier, md5, load_script as in lumen_mechanism_checks)
# --------------------------------------------------------------------------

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
        self.path = os.path.join(LOGDIR, name)
        self.moved = keep_earlier(self.path)
        self.f = open(self.path, "w", encoding="utf-8")
    def __call__(self, *a, show=False):
        s = " ".join(str(x) for x in a)
        if show:
            print(s)
        self.f.write(s + "\n"); self.f.flush()
    def close(self):
        self.f.close()


def load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fmt(v, p=3):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.{p}f}"
    return str(v)


def write_csv(path, cols, rows, L):
    moved = keep_earlier(path)
    if moved:
        L(f"earlier {os.path.basename(path)} kept as {os.path.basename(moved)}", show=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(r.get(k)) for k in cols})
    L(f"written: {os.path.relpath(path, ROOT)} ({len(rows)} rows)", show=True)


def start(L, k, title):
    L(f"# ---- SECTION {k}: {title} ----", show=True)
    if L.moved:
        L(f"earlier log kept as {os.path.relpath(L.moved, ROOT)}", show=True)
    import gemmi
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')} | Python {platform.python_version()} | "
      f"numpy {np.__version__} | gemmi {gemmi.__version__}", show=True)


def finish(L, k, problems):
    L(f"SECTION {k} RAN " + ("WITHOUT ERRORS" if not problems else
                             f"WITH {len(problems)} problem(s): " + "; ".join(problems)), show=True)
    L(f"full log: {os.path.relpath(L.path, ROOT)}", show=True)
    L(f"# ---- END OF SECTION {k} ----", show=True)
    L.close()
    return not problems


# --------------------------------------------------------------------------
# Inputs, read once per run
# --------------------------------------------------------------------------

_CTX = {}

def ctx():
    if _CTX:
        return _CTX
    mod_lumen_profiles = load_script("mod_lumen_profiles", SCRIPT07)
    with open(SUMMARY, encoding="utf-8") as f:
        summ = list(csv.DictReader(f))
    prim = sorted([r for r in summ if r["role"] == "primary"], key=lambda x: x["barrel_id"])
    others = [r for r in summ if r["role"] != "primary"]
    ids = [r["barrel_id"] for r in prim]
    if len(prim) != N_PRIMARY or len(set(ids)) != N_PRIMARY:
        raise RuntimeError(f"expected {N_PRIMARY} unique primary barrels, found {len(prim)} rows, {len(set(ids))} ids")
    with open(BARRELS, encoding="utf-8-sig") as f:
        barrels = {r["barrel_id"]: r for r in csv.DictReader(f)}
    missing = [b for b in ids if b not in barrels]
    if missing:
        raise RuntimeError("primary barrels missing from data/barrels.csv: " + ", ".join(missing))
    prof = {}
    with open(PROFILES, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            prof.setdefault(r["structure_id"], []).append((float(r["s_A"]), float(r["radius_A"])))
    _CTX.update({"mod_lumen_profiles": mod_lumen_profiles, "summ": summ, "prim": prim, "others": others, "barrels": barrels, "prof": prof,
                 "by_sid": {r["structure_id"]: r for r in summ}})
    return _CTX


def log_inputs(L):
    for p in (SUMMARY, PROFILES, BARRELS, RISE13, LOG13, SCRIPT07, SCRIPT13):
        L(f"input {os.path.relpath(p, ROOT)} md5 {md5(p)}")


_MEAS = {}

def measure(srow):
    sid = srow["structure_id"]
    if sid in _MEAS:
        return _MEAS[sid]
    c = ctx()
    mod_lumen_profiles = c["mod_lumen_profiles"]
    pts = sorted(c["prof"][sid])
    prof_s = np.array([p[0] for p in pts]); prof_r = np.array([p[1] for p in pts])
    path = os.path.join(ROOT, *srow["file"].split("/"))
    g = mod_lumen_profiles.lumen_helices(path)
    ax = np.asarray(g["axis"], float)
    cp = np.asarray(g["cpoint"], float)
    w0, w1 = g["window"]
    st = mod_lumen_profiles.load_clean(path)                   # same loading as lumen_profiles; kept alive in this function
    ca_index = {}
    for ch in st[0]:
        for res in ch:
            a = res.find_atom("CA", "*")
            if a is not None:
                ca_index[tuple(np.round(a.pos.tolist(), 4))] = (ch.name, res)
    n_checked = n_gly = n_nosc = n_lining = 0
    lining_labels, records, helix_res = [], [], []
    for hi, (chn, _res, xyz) in enumerate(g["helices"]):
        hres = []
        for p in xyz:
            key = tuple(np.round(p, 4))
            if key not in ca_index:
                raise RuntimeError(f"a helix alpha-carbon of chain {chn} was not found on reloading")
            ch_name, res = ca_index[key]
            hres.append((ch_name, res.name, res.seqid.num))
            ca = np.array(res.find_atom("CA", "*").pos.tolist())
            if res.name == "GLY":
                cand = [("CA", ca)]; n_gly += 1
            else:
                cand = [(at.name, np.array(at.pos.tolist())) for at in res
                        if at.name not in BACKBONE and at.element.name not in ("H", "D")]
                if not cand:
                    n_nosc += 1
                    continue
            best = None
            for nm, q in cand:
                v = q - cp
                s = float(v @ ax)
                d = float(np.linalg.norm(v - s * ax))
                if best is None or d < best[0]:
                    best = (d, s, nm)
            d, s, nm = best
            if not (w0 <= s <= w1):
                continue
            n_checked += 1
            rh = float(np.interp(s, prof_s, prof_r))
            lining = abs(d - rh) <= LINING_TOL
            if lining:
                n_lining += 1
                lining_labels.append(f"{ch_name}{res.name}{res.seqid.num}")
            aa = AA.get(res.name, "X")
            records.append({"helix": hi, "chain": ch_name, "resname": res.name, "resnum": res.seqid.num,
                            "aa": aa, "class": CLASS_OF.get(aa, "other"), "glycine_ca": res.name == "GLY",
                            "atom": nm, "s_A": s, "d_axis_A": d, "r_hole_A": rh, "d_minus_r_A": d - rh,
                            "lining": lining, "label": f"{ch_name}{res.name}{res.seqid.num}",
                            "layer": None, "seq_pos": None, "heptad": None})
        helix_res.append(hres)
    m = {"sid": sid, "barrel_id": srow["barrel_id"], "role": srow["role"], "kind": srow["kind"],
         "helices": len(g["helices"]), "window": (w0, w1), "residues_checked": n_checked,
         "glycine_ca_used": n_gly, "residues_no_sidechain": n_nosc, "lining_residues": n_lining,
         "labels": lining_labels, "records": records, "helix_res": helix_res, "layers": None}
    _MEAS[sid] = m
    return m


def make_layers(m):
    if m["layers"] is not None:
        return m["layers"]
    lin = sorted([r for r in m["records"] if r["lining"]], key=lambda r: (r["s_A"], r["helix"], r["resnum"]))
    k = 0
    for r in lin:
        if r["layer"] is not None:
            continue
        k += 1
        seed = r["s_A"]
        for q in lin:
            if q["layer"] is None and abs(q["s_A"] - seed) <= LAYER_HALF:
                q["layer"] = k
    layers = []
    for j in range(1, k + 1):
        mem = [r for r in lin if r["layer"] == j]
        zs = [r["s_A"] for r in mem]
        hel = {r["helix"] for r in mem}
        cnt = {c: sum(1 for r in mem if r["class"] == c) for c in CLASSES}
        ids = {}
        for r in mem:
            ids[r["aa"]] = ids.get(r["aa"], 0) + 1
        layers.append({"layer": j, "z_centre_A": float(np.mean(zs)), "z_min_A": min(zs), "z_max_A": max(zs),
                       "z_range_A": max(zs) - min(zs), "residues": len(mem), "helices_in_layer": len(hel),
                       "helices_in_barrel": m["helices"],
                       "one_per_helix": int(len(mem) == m["helices"] and len(hel) == len(mem)),
                       **{f"n_{c}": cnt[c] for c in CLASSES},
                       "identities": " ".join(f"{a}:{ids[a]}" for a in sorted(ids)),
                       "composition": " ".join(f"{SHORT[c]}{cnt[c]}" for c in CLASSES if cnt[c]),
                       "members": " ".join(r["label"] for r in mem)})
    m["layers"] = layers
    return layers


def class_counts(records):
    lin = [r for r in records if r["lining"]]
    cnt = {c: sum(1 for r in lin if r["class"] == c) for c in CLASSES}
    ids = {}
    for r in lin:
        ids[r["aa"]] = ids.get(r["aa"], 0) + 1
    n = len(lin)
    frac = {c: (cnt[c] / n if n else None) for c in CLASSES}
    return n, cnt, frac, ids


TOKEN = re.compile(r"([ACDEFGHIKLMNPQRSTVWY])([a-g])")
GROUP = re.compile(r"[\(\[]([^\(\)\[\]]*)[\)\]](\d*)")
MUT   = re.compile(r"-([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])(?=$|[\s\-\(\)\[\]])")
DIFF  = re.compile(r"(\w{4}) \d+ difference\(s\) ([A-Z]\d+[A-Z](?:,[A-Z]\d+[A-Z])*)")


def parse_name(name):
    """None if the name carries no register; else blocks [(dict letter->aa, count or None)] and mutations."""
    if "CC-Type2" not in name:
        return None
    blocks = []
    for gm in GROUP.finditer(name):
        toks = TOKEN.findall(gm.group(1))
        if not toks:
            continue
        lab = {}
        for aa, letter in toks:
            if letter in lab and lab[letter] != aa:
                raise RuntimeError(f"name {name!r} gives two residues for position {letter}")
            lab[letter] = aa
        # heptad count: written after the group, (AgLaIdAe)4, or inside it, (SgLaId4)
        inner_n = re.search(r"(\d+)$", gm.group(1))
        cnt = int(gm.group(2)) if gm.group(2) else (int(inner_n.group(1)) if inner_n else None)
        blocks.append((lab, cnt))
    if not blocks:
        return None
    if len(blocks) > 1 and any(b[1] is None for b in blocks):
        raise RuntimeError(f"name {name!r} has several blocks but not every block gives its heptad count")
    muts = [(x, int(n), y) for x, n, y in MUT.findall(name)]
    return {"name": name, "blocks": blocks, "mutations": muts}


def letter_at(i, g0):
    return HEPTAD[(i - g0) % 7]


def expected_at(i, g0, blocks):
    """Residue the name puts at position i under the register with its first g at g0, or None.
    Heptads are counted from the g position. Where the name gives the number of heptads, only those
    heptads are labelled, so caps outside them (the terminal glycines) are not part of the fit."""
    letter = letter_at(i, g0)
    h = (i - g0) // 7
    total = None if any(cnt is None for _, cnt in blocks) else sum(cnt for _, cnt in blocks)
    if total is not None and (h < 0 or h >= total):
        return None
    if len(blocks) == 1:
        return blocks[0][0].get(letter)
    acc = 0
    for lab, cnt in blocks:
        acc += cnt
        if h < acc:
            return lab.get(letter)
    return None


def fit_register(seq, parsed):
    skip = {n for _, n, _ in parsed["mutations"]}
    fits, detail = [], []
    for g0 in range(1, 8):
        tot = mis = 0
        for i in range(1, len(seq) + 1):
            if i in skip:
                continue
            e = expected_at(i, g0, parsed["blocks"])
            if e is None:
                continue
            tot += 1
            if seq[i - 1] != e:
                mis += 1
        detail.append((g0, tot, mis))
        if tot and mis == 0:
            fits.append(g0)
    return fits, detail


_REG = {}

def register_of(bid):
    if bid in _REG:
        return _REG[bid]
    brow = ctx()["barrels"][bid]
    seq = brow["canonical_sequence"].strip()
    names = [n.strip() for n in brow["names"].split("|") if n.strip()]
    out = {"status": None, "g0": None, "names_used": [], "notes": [], "mutations": [], "seq": seq}
    parsed = []
    for n in names:
        try:
            p = parse_name(n)
        except RuntimeError as e:
            out["status"] = f"name could not be read ({e})"
            _REG[bid] = out
            return out
        if p is not None:
            parsed.append(p)
    if not parsed:
        out["status"] = "no published register"
        _REG[bid] = out
        return out
    regs = set()
    for p in parsed:
        fits, detail = fit_register(seq, p)
        out["names_used"].append(p["name"])
        best = min(detail, key=lambda t: t[2])
        out["notes"].append(f"{p['name']}: fits {fits if fits else 'none'} (labelled positions {best[1]}, "
                            f"fewest mismatches {best[2]} at g={best[0]})")
        if len(fits) != 1:
            out["status"] = "no register fits" if not fits else "more than one register fits"
            out["status"] += f" ({p['name']})"
            _REG[bid] = out
            return out
        regs.add(fits[0])
    if len(regs) != 1:
        out["status"] = "names disagree on the register"
        _REG[bid] = out
        return out
    g0 = regs.pop()
    out["g0"] = g0
    out["status"] = "checked"
    seen = set()
    for p in parsed:
        for x, n, y in p["mutations"]:
            if (x, n, y) in seen:
                continue
            seen.add((x, n, y))
            have = seq[n - 1] if 1 <= n <= len(seq) else "?"
            letter = letter_at(n, g0)
            exp = expected_at(n, g0, p["blocks"])
            ok_new = have == y
            ok_old = exp == x
            out["mutations"].append(f"{x}{n}{y}: canonical {n} is {have} ({'OK' if ok_new else 'DIFFERENT'}); "
                                    f"position {letter}, name gives {exp if exp else 'nothing'} "
                                    f"({'OK' if ok_old else 'DIFFERENT'})")
    _REG[bid] = out
    return out


def allowed_diffs(bid, sid):
    out = {}
    for mm in DIFF.finditer(ctx()["barrels"][bid]["checks"]):
        if mm.group(1) == sid:
            for t in mm.group(2).split(","):
                out[int(t[1:-1])] = (t[0], t[-1])
    return out


def align(m, seq, allowed):
    offs, used, nonstd, failed = [], [], [], []
    for hi, hres in enumerate(m["helix_res"]):
        nums = [(num, AA.get(rn)) for _, rn, num in hres]
        for ch, rn, num in hres:
            if rn not in AA:
                nonstd.append(f"{ch}{rn}{num}")
        found = None
        for k in sorted(range(-MAX_OFFSET, MAX_OFFSET + 1), key=lambda t: (abs(t), t)):
            ok, u = True, []
            for num, a in nums:
                if a is None:
                    continue
                i = num + k
                if i < 1 or i > len(seq):
                    ok = False; break
                if seq[i - 1] == a:
                    continue
                if allowed.get(i) == (seq[i - 1], a):
                    u.append(f"{seq[i - 1]}{i}{a}")
                    continue
                ok = False; break
            if ok:
                found = k; used += u
                break
        offs.append(found)
        if found is None:
            failed.append(f"helix {hi} (chain {hres[0][0] if hres else '?'})")
    return offs, sorted(set(used)), nonstd, failed


def apply_positions(m, offs, g0):
    for r in m["records"]:
        k = offs[r["helix"]]
        if k is None:
            continue
        r["seq_pos"] = r["resnum"] + k
        if g0 is not None:
            r["heptad"] = letter_at(r["seq_pos"], g0)


def read_axis_labels():
    labels, cur = {}, None
    with open(LOG13, encoding="utf-8") as f:
        for line in f:
            mm = re.match(r"^  (\S+) \(([^,]+), (\w+), (\w+)\) ", line)
            if mm:
                cur = mm.group(1)
                continue
            if cur and line.startswith("      lining residues:"):
                labels[cur] = line.split(":", 1)[1].split()
                cur = None
    return labels


def section1():
    L = Log("lumen_lining_section1_checks.txt")
    problems = []
    try:
        start(L, 1, "checks against the stored run")
        c = ctx(); log_inputs(L)
        L(f"settings: lining tolerance {LINING_TOL} A | layer band +/- {LAYER_HALF} A | window tolerance "
          f"{WINDOW_TOL} A", show=True)
        with open(RISE13, encoding="utf-8") as f:
            rise = {r["structure_id"]: r for r in csv.DictReader(f)}
        m1 = read_axis_labels()
        todo = c["prim"] + [r for r in c["others"] if r["structure_id"] == "6EIZ"]
        if len(todo) != N_PRIMARY + 1:
            raise RuntimeError("6EIZ not found once in lumen_summary.csv")
        L(f"the stored run references: {len(rise)} rows in mechanism_rise.csv, {len(m1)} label lists in the lumen_mechanism_checks log",
          show=True)
        n_ok = 0
        for r in todo:
            sid = r["structure_id"]
            try:
                m = measure(r)
                dlo = abs(m["window"][0] - float(r["window_lo_A"])); dhi = abs(m["window"][1] - float(r["window_hi_A"]))
                bad = []
                if dlo > WINDOW_TOL or dhi > WINDOW_TOL:
                    bad.append(f"window differs by {dlo:.3f} / {dhi:.3f} A")
                if m["helices"] != int(r["helices_found"]):
                    bad.append(f"helices {m['helices']} against lumen_summary {r['helices_found']}")
                ref = rise.get(sid)
                if ref is None:
                    bad.append("no row in mechanism_rise.csv")
                else:
                    for k in ("helices", "residues_checked", "glycine_ca_used", "residues_no_sidechain",
                              "lining_residues"):
                        if int(ref[k]) != m[k]:
                            bad.append(f"{k} {m[k]} against the stored run {ref[k]}")
                if sid not in m1:
                    bad.append("no lining label list in the lumen_mechanism_checks log")
                elif m1[sid] != m["labels"]:
                    a, b = m1[sid], m["labels"]
                    only_m1 = [x for x in a if x not in b]; only_16 = [x for x in b if x not in a]
                    bad.append(f"lining labels differ (the stored run only: {' '.join(only_m1) or 'none'}; lumen_lining only: "
                               f"{' '.join(only_16) or 'none'}; same set, other order: {sorted(a) == sorted(b)})")
                L(f"  {sid:52s} helices {m['helices']} | checked {m['residues_checked']} | glycine {m['glycine_ca_used']}"
                  f" | no side chain {m['residues_no_sidechain']} | lining {m['lining_residues']} | window "
                  f"{dlo:.3f}/{dhi:.3f} A -> {'MATCH' if not bad else 'DIFFERENT: ' + '; '.join(bad)}")
                if bad:
                    problems.append(f"{sid}: " + "; ".join(bad))
                    L(f"  {sid}: DIFFERENT: " + "; ".join(bad), show=True)
                else:
                    n_ok += 1
            except Exception as e:
                problems.append(f"{sid}: {e}")
                L(f"  {sid}: ERROR {e}", show=True)
                L(traceback.format_exc())
        L(f"reproduced the stored run exactly: {n_ok} of {len(todo)} structures (61 primary barrels and 6EIZ)", show=True)
    except Exception as e:
        problems.append(str(e))
        L("ERROR in section 1: " + str(e), show=True)
        L(traceback.format_exc())
    return finish(L, 1, problems)


# --------------------------------------------------------------------------
# Section 2: lining residues and layers
# --------------------------------------------------------------------------

RES_COLS = ["structure_id", "barrel_id", "role", "kind", "helix", "chain", "resname", "resnum", "aa", "class",
            "glycine_ca", "atom", "s_A", "d_axis_A", "r_hole_A", "d_minus_r_A", "lining", "layer", "seq_pos",
            "heptad"]
LAY_COLS = ["structure_id", "barrel_id", "kind", "layer", "z_centre_A", "z_min_A", "z_max_A", "z_range_A",
            "residues", "helices_in_layer", "helices_in_barrel", "one_per_helix", "n_hydrophobic", "n_polar",
            "n_charged", "n_other", "composition", "identities", "members"]


def positions_for(m):
    bid = m["barrel_id"]
    reg = register_of(bid)
    if reg["status"] != "checked":
        return None
    offs, used, nonstd, failed = align(m, reg["seq"], allowed_diffs(bid, m["sid"]))
    if failed:
        return {"failed": failed, "offsets": offs, "used": used, "nonstd": nonstd}
    apply_positions(m, offs, reg["g0"])
    return {"failed": [], "offsets": offs, "used": used, "nonstd": nonstd}


def res_rows(m):
    out = []
    for r in m["records"]:
        out.append({"structure_id": m["sid"], "barrel_id": m["barrel_id"], "role": m["role"], "kind": m["kind"],
                    **{k: r[k] for k in ("helix", "chain", "resname", "resnum", "aa", "class", "atom", "s_A",
                                         "d_axis_A", "r_hole_A", "d_minus_r_A", "layer", "seq_pos", "heptad")},
                    "glycine_ca": int(r["glycine_ca"]), "lining": int(r["lining"])})
    return out


def section2():
    L = Log("lumen_lining_section2_residues_layers.txt")
    problems = []
    try:
        start(L, 2, "lining residues and layers")
        c = ctx(); log_inputs(L)
        rrows, lrows = [], []
        tot_chk = tot_lin = tot_lay = tot_flag = 0
        for r in c["prim"]:
            m = measure(r)
            lay = make_layers(m)
            positions_for(m)
            rrows += res_rows(m)
            for ly in lay:
                lrows.append({"structure_id": m["sid"], "barrel_id": m["barrel_id"], "kind": m["kind"], **ly})
            nflag = sum(1 for ly in lay if not ly["one_per_helix"])
            tot_chk += m["residues_checked"]; tot_lin += m["lining_residues"]; tot_lay += len(lay); tot_flag += nflag
            L(f"  {m['barrel_id']} ({m['kind']}, {m['helices']} helices): checked {m['residues_checked']}, lining "
              f"{m['lining_residues']}, layers {len(lay)}, flagged {nflag}")
            for ly in lay:
                L(f"      layer {ly['layer']}: z {ly['z_centre_A']:+.2f} A (range {ly['z_range_A']:.2f}) | "
                  f"{ly['residues']} residues on {ly['helices_in_layer']} of {ly['helices_in_barrel']} helices"
                  f"{'' if ly['one_per_helix'] else ' FLAGGED'} | {ly['composition']} | {ly['identities']}")
        L(f"61 barrels: {tot_chk} residues checked, {tot_lin} lining, {tot_lay} layers, {tot_lay - tot_flag} with "
          f"exactly one residue per helix, {tot_flag} flagged", show=True)
        miss = sum(1 for ly in lrows if not ly["one_per_helix"] and ly["helices_in_layer"] < ly["helices_in_barrel"]
                   and ly["residues"] == ly["helices_in_layer"])
        dbl = sum(1 for ly in lrows if not ly["one_per_helix"] and ly["residues"] > ly["helices_in_layer"]
                  and ly["helices_in_layer"] == ly["helices_in_barrel"])
        both = sum(1 for ly in lrows if not ly["one_per_helix"] and ly["residues"] > ly["helices_in_layer"]
                   and ly["helices_in_layer"] < ly["helices_in_barrel"])
        L(f"flagged layers by reason: some helices missing, at most one residue per helix {miss} | every helix "
          f"present, two residues from one helix {dbl} | both {both}", show=True)
        for kind in ("crystal", "model"):
            for des in ("peptide", "single_chain_protein"):
                sub = [ly for ly in lrows if ly["kind"] == kind and c["barrels"][ly["barrel_id"]]["kind"] == des]
                if sub:
                    ok = sum(ly["one_per_helix"] for ly in sub)
                    zr = [ly["z_range_A"] for ly in sub]
                    hf = [ly["helices_in_layer"] / ly["helices_in_barrel"] for ly in sub]
                    L(f"  {kind} {des}: layers {len(sub)}, one per helix {ok}, median z range {np.median(zr):.2f} A, "
                      f"median share of helices in a layer {np.median(hf):.2f}", show=True)
        write_csv(OUT_RES, RES_COLS, rrows, L)
        write_csv(OUT_LAY, LAY_COLS, lrows, L)
    except Exception as e:
        problems.append(str(e))
        L("ERROR in section 2: " + str(e), show=True)
        L(traceback.format_exc())
    return finish(L, 2, problems)


# --------------------------------------------------------------------------
# Section 3: classes, one row per barrel
# --------------------------------------------------------------------------

BAR_COLS = ["barrel_id", "structure_id", "kind", "design", "helices", "window_len_A", "residues_checked",
            "lining_residues", "n_hydrophobic", "n_polar", "n_charged", "n_other", "frac_hydrophobic",
            "frac_polar", "frac_charged", "frac_other", "identities", "layers", "layers_one_per_helix",
            "layers_flagged", "layer_compositions", "polar_or_charged_lining", "lining_labels"]


def barrel_row(m):
    brow = ctx()["barrels"][m["barrel_id"]]
    n, cnt, frac, ids = class_counts(m["records"])
    lay = make_layers(m)
    pc = [r["label"] for r in m["records"] if r["lining"] and r["class"] in ("polar", "charged", "other")]
    return {"barrel_id": m["barrel_id"], "structure_id": m["sid"], "kind": m["kind"], "design": brow["kind"],
            "helices": m["helices"], "window_len_A": m["window"][1] - m["window"][0],
            "residues_checked": m["residues_checked"], "lining_residues": n,
            **{f"n_{k}": cnt[k] for k in CLASSES}, **{f"frac_{k}": frac[k] for k in CLASSES},
            "identities": " ".join(f"{a}:{ids[a]}" for a in sorted(ids)), "layers": len(lay),
            "layers_one_per_helix": sum(ly["one_per_helix"] for ly in lay),
            "layers_flagged": sum(1 for ly in lay if not ly["one_per_helix"]),
            "layer_compositions": " | ".join(f"L{ly['layer']} {ly['z_centre_A']:+.1f}: {ly['composition']}" for ly in lay),
            "polar_or_charged_lining": " ".join(pc), "lining_labels": " ".join(m["labels"])}


def section3():
    L = Log("lumen_lining_section3_barrel_classes.txt")
    problems = []
    try:
        start(L, 3, "classes, one row per barrel")
        c = ctx(); log_inputs(L)
        rows = [barrel_row(measure(r)) for r in c["prim"]]
        for b in rows:
            L(f"  {b['barrel_id']:52s} lining {b['lining_residues']:3d} | H {b['n_hydrophobic']} P {b['n_polar']} "
              f"C {b['n_charged']} X {b['n_other']} | hydrophobic {b['frac_hydrophobic']:.3f} | {b['identities']}"
              + (f" | polar/charged: {b['polar_or_charged_lining']}" if b['polar_or_charged_lining'] else ""))
        allh = sum(1 for b in rows if b["n_polar"] == 0 and b["n_charged"] == 0 and b["n_other"] == 0)
        L(f"barrels whose lining is all hydrophobic: {allh} of {len(rows)} | with a polar lining residue: "
          f"{sum(1 for b in rows if b['n_polar'])} | with a charged one: {sum(1 for b in rows if b['n_charged'])} | "
          f"with a non-standard one: {sum(1 for b in rows if b['n_other'])}", show=True)
        write_csv(OUT_BAR, BAR_COLS, rows, L)
    except Exception as e:
        problems.append(str(e))
        L("ERROR in section 3: " + str(e), show=True)
        L(traceback.format_exc())
    return finish(L, 3, problems)


# --------------------------------------------------------------------------
# Section 4: the published a and d check
# --------------------------------------------------------------------------

REG_COLS = ["barrel_id", "structure_id", "kind", "status", "names_used", "fit_notes", "g_position", "a_positions",
            "d_positions", "mutations", "helix_offsets", "recorded_differences_used", "nonstandard_residues",
            "ad_residues_in_helices", "ad_checked", "ad_not_checked", "ad_lining", "ad_not_lining",
            "ad_not_lining_list", "lining_total", "lining_not_ad", "lining_not_ad_list", "per_position"]


def section4():
    L = Log("lumen_lining_section4_register_check.txt")
    problems = []
    try:
        start(L, 4, "the published a and d check")
        c = ctx(); log_inputs(L)
        rows, fails = [], []
        for r in c["prim"]:
            m = measure(r)
            reg = register_of(m["barrel_id"])
            row = {"barrel_id": m["barrel_id"], "structure_id": m["sid"], "kind": m["kind"], "status": reg["status"],
                   "names_used": " | ".join(reg["names_used"]), "fit_notes": " || ".join(reg["notes"]),
                   "mutations": " || ".join(reg["mutations"])}
            if reg["status"] != "checked":
                rows.append(row)
                continue
            pos = positions_for(m)
            if pos["failed"]:
                fails.append(f"{m['barrel_id']}: {', '.join(pos['failed'])} did not align")
                continue
            seq, g0 = reg["seq"], reg["g0"]
            apos = [i for i in range(1, len(seq) + 1) if letter_at(i, g0) == "a"]
            dpos = [i for i in range(1, len(seq) + 1) if letter_at(i, g0) == "d"]
            checked = {(rr["helix"], rr["seq_pos"]): rr for rr in m["records"]}
            n_in_hel = n_chk = n_notchk = n_lin = 0
            not_lin, per = [], {}
            for hi, hres in enumerate(m["helix_res"]):
                k = pos["offsets"][hi]
                for ch, rn, num in hres:
                    i = num + k
                    if letter_at(i, g0) not in ("a", "d"):
                        continue
                    n_in_hel += 1
                    key = f"{letter_at(i, g0)}{i}"
                    per.setdefault(key, [0, 0])
                    rr = checked.get((hi, i))
                    if rr is None:
                        n_notchk += 1
                        continue
                    n_chk += 1
                    per[key][1] += 1
                    if rr["lining"]:
                        n_lin += 1; per[key][0] += 1
                    else:
                        not_lin.append(f"{rr['label']}({key}, d-r {rr['d_minus_r_A']:+.2f})")
            lin_not = [f"{rr['label']}({rr['heptad']}{rr['seq_pos']})" for rr in m["records"]
                       if rr["lining"] and rr["heptad"] not in ("a", "d")]
            keys = sorted(per, key=lambda t: int(t[1:]))
            row.update({"g_position": g0, "a_positions": " ".join(map(str, apos)),
                        "d_positions": " ".join(map(str, dpos)),
                        "helix_offsets": " ".join(str(k) for k in pos["offsets"]),
                        "recorded_differences_used": " ".join(pos["used"]),
                        "nonstandard_residues": " ".join(pos["nonstd"]),
                        "ad_residues_in_helices": n_in_hel, "ad_checked": n_chk, "ad_not_checked": n_notchk,
                        "ad_lining": n_lin, "ad_not_lining": n_chk - n_lin, "ad_not_lining_list": " ".join(not_lin),
                        "lining_total": m["lining_residues"], "lining_not_ad": len(lin_not),
                        "lining_not_ad_list": " ".join(lin_not),
                        "per_position": " ".join(f"{t}:{per[t][0]}/{per[t][1]}" for t in keys)})
            rows.append(row)
        if fails:
            for f_ in fails:
                L("  ALIGNMENT FAILED " + f_, show=True)
            raise RuntimeError(f"{len(fails)} checked barrel(s) did not align to the canonical sequence; "
                               ": the check stops and writes nothing")
        stat = {}
        for row in rows:
            stat[row["status"]] = stat.get(row["status"], 0) + 1
        L("status: " + " | ".join(f"{k} {v}" for k, v in sorted(stat.items())), show=True)
        chk = [row for row in rows if row["status"] == "checked"]
        for row in rows:
            L(f"  {row['barrel_id']:52s} {row['status']}")
            if row["fit_notes"]:
                L(f"      names: {row['fit_notes']}")
            if row["status"] == "checked":
                L(f"      g at {row['g_position']} | a {row['a_positions']} | d {row['d_positions']} | offsets "
                  f"{row['helix_offsets']}" + (f" | recorded differences used {row['recorded_differences_used']}"
                                               if row['recorded_differences_used'] else "")
                  + (f" | non-standard {row['nonstandard_residues']}" if row['nonstandard_residues'] else ""))
                L(f"      a/d in helices {row['ad_residues_in_helices']}, checked {row['ad_checked']}, lining "
                  f"{row['ad_lining']}, not lining {row['ad_not_lining']} | lining {row['lining_total']}, at "
                  f"neither a nor d {row['lining_not_ad']}")
                L(f"      per position (lining/checked): {row['per_position']}")
                if row["ad_not_lining_list"]:
                    L(f"      a/d not lining: {row['ad_not_lining_list']}")
                if row["lining_not_ad_list"]:
                    L(f"      lining at neither a nor d: {row['lining_not_ad_list']}")
            if row["mutations"]:
                L(f"      mutations: {row['mutations']}")
        if chk:
            a_chk = sum(r_["ad_checked"] for r_ in chk); a_lin = sum(r_["ad_lining"] for r_ in chk)
            l_tot = sum(r_["lining_total"] for r_ in chk); l_not = sum(r_["lining_not_ad"] for r_ in chk)
            other = {}
            for r_ in chk:
                for t in r_["lining_not_ad_list"].split():
                    hp = re.search(r"\(([a-g])\d+\)$", t).group(1)
                    other[hp] = other.get(hp, 0) + 1
            L(f"checked barrels {len(chk)}: a/d residues inside the window {a_chk}, lining {a_lin} "
              f"({a_lin / max(a_chk, 1):.3f}); lining residues {l_tot}, at a or d {l_tot - l_not} "
              f"({(l_tot - l_not) / max(l_tot, 1):.3f}), elsewhere {l_not}"
              + (" (" + ", ".join(f"{k} {other[k]}" for k in sorted(other)) + ")" if other else ""), show=True)
            L(f"barrels with every checked a/d residue lining: {sum(1 for r_ in chk if r_['ad_not_lining'] == 0)} "
              f"of {len(chk)} | with every lining residue at a or d: "
              f"{sum(1 for r_ in chk if r_['lining_not_ad'] == 0)} of {len(chk)}", show=True)
        mut_bad = [f"{row['barrel_id']}: {row['mutations']}" for row in rows if "DIFFERENT" in row["mutations"]]
        n_mut = sum(len(row["mutations"].split(" || ")) for row in rows if row["mutations"])
        L(f"named mutations checked: {n_mut}, with a difference: {len(mut_bad)}", show=True)
        for t in mut_bad:
            L("  MUTATION " + t, show=True)
        write_csv(OUT_REG, REG_COLS, rows, L)
    except Exception as e:
        problems.append(str(e))
        L("ERROR in section 4: " + str(e), show=True)
        L(traceback.format_exc())
    return finish(L, 4, problems)


# --------------------------------------------------------------------------
# Section 5: the summary across the 61 barrels
# --------------------------------------------------------------------------

def section5():
    L = Log("lumen_lining_section5_summary.txt")
    problems = []
    try:
        start(L, 5, "the summary across the 61 barrels")
        c = ctx(); log_inputs(L)
        brs = [barrel_row(measure(r)) for r in c["prim"]]
        groups = [("all", brs), ("crystal", [b for b in brs if b["kind"] == "crystal"]),
                  ("model", [b for b in brs if b["kind"] == "model"]),
                  ("peptide", [b for b in brs if b["design"] == "peptide"]),
                  ("single_chain", [b for b in brs if b["design"] == "single_chain_protein"])]
        out = []
        def add(table, group, item, value, note=""):
            out.append({"table": table, "group": group, "item": item, "value": value, "note": note})
        for gname, gb in groups:
            if not gb:
                continue
            hf = np.array([b["frac_hydrophobic"] for b in gb], float)
            nl = np.array([b["lining_residues"] for b in gb], float)
            pooled = {k: sum(b[f"n_{k}"] for b in gb) for k in CLASSES}
            tot = sum(pooled.values())
            allh = [b["barrel_id"] for b in gb if b["n_polar"] == 0 and b["n_charged"] == 0 and b["n_other"] == 0]
            wp = [b["barrel_id"] for b in gb if b["n_polar"]]
            wc = [b["barrel_id"] for b in gb if b["n_charged"]]
            wo = [b["barrel_id"] for b in gb if b["n_other"]]
            lay = sum(b["layers"] for b in gb); lok = sum(b["layers_one_per_helix"] for b in gb)
            add("by_group", gname, "barrels", len(gb))
            add("by_group", gname, "lining_residues_total", int(nl.sum()))
            add("by_group", gname, "lining_per_barrel_median", float(np.median(nl)))
            add("by_group", gname, "lining_per_barrel_min", int(nl.min()))
            add("by_group", gname, "lining_per_barrel_max", int(nl.max()))
            add("by_group", gname, "hydrophobic_fraction_mean", float(hf.mean()))
            add("by_group", gname, "hydrophobic_fraction_sd", float(hf.std(ddof=1)) if len(hf) > 1 else None)
            add("by_group", gname, "hydrophobic_fraction_min", float(hf.min()))
            add("by_group", gname, "hydrophobic_fraction_max", float(hf.max()))
            add("by_group", gname, "barrels_all_hydrophobic", len(allh), " ".join(allh))
            add("by_group", gname, "barrels_with_polar_lining", len(wp), " ".join(wp))
            add("by_group", gname, "barrels_with_charged_lining", len(wc), " ".join(wc))
            add("by_group", gname, "barrels_with_nonstandard_lining", len(wo), " ".join(wo))
            for k in CLASSES:
                add("by_group", gname, f"pooled_{k}_fraction", pooled[k] / tot if tot else None, f"{pooled[k]} of {tot}")
            add("by_group", gname, "layers_total", lay)
            add("by_group", gname, "layers_one_per_helix", lok)
            add("by_group", gname, "layers_flagged", lay - lok)
            L(f"  {gname:12s} barrels {len(gb):2d} | lining {int(nl.sum())} (median {np.median(nl):.0f} per barrel, "
              f"{int(nl.min())} to {int(nl.max())}) | hydrophobic fraction mean {hf.mean():.3f}"
              + (f" SD {hf.std(ddof=1):.3f}" if len(hf) > 1 else "") + f", range {hf.min():.3f} to {hf.max():.3f}"
              f" | all hydrophobic {len(allh)} | polar {len(wp)} | charged {len(wc)} | pooled H "
              f"{pooled['hydrophobic'] / tot:.3f} P {pooled['polar'] / tot:.3f} C {pooled['charged'] / tot:.3f}"
              + (f" X {pooled['other'] / tot:.3f}" if pooled['other'] else "")
              + f" | layers {lay}, one per helix {lok}", show=True)
        ids, nb = {}, {}
        for b in brs:
            for t in b["identities"].split():
                a, n = t.split(":")
                ids[a] = ids.get(a, 0) + int(n); nb[a] = nb.get(a, 0) + 1
        tot = sum(ids.values())
        L("pooled lining residue types, 61 barrels (count, fraction, barrels it lines):", show=True)
        for a in sorted(ids, key=lambda t: (-ids[t], t)):
            add("identity", "all", a, ids[a], f"class {CLASS_OF.get(a, 'other')}; fraction {ids[a] / tot:.4f}; "
                                              f"lines in {nb[a]} barrels")
            L(f"  {a} ({CLASS_OF.get(a, 'other')}): {ids[a]}, {ids[a] / tot:.3f}, {nb[a]} barrels", show=True)
        L("barrels with a polar, charged or non-standard lining residue:", show=True)
        for b in brs:
            if b["polar_or_charged_lining"]:
                add("polar_or_charged", "all", b["barrel_id"], b["n_polar"] + b["n_charged"] + b["n_other"],
                    b["polar_or_charged_lining"])
                L(f"  {b['barrel_id']}: {b['polar_or_charged_lining']}", show=True)
        write_csv(OUT_SUM, ["table", "group", "item", "value", "note"], out, L)
    except Exception as e:
        problems.append(str(e))
        L("ERROR in section 5: " + str(e), show=True)
        L(traceback.format_exc())
    return finish(L, 5, problems)


# --------------------------------------------------------------------------
# Section 6: side checks and controls
# --------------------------------------------------------------------------

SIDE_COLS = ["structure_id", "barrel_id", "role", "kind", "partner_structure", "helices", "partner_helices",
             "lining_residues", "partner_lining_residues", "n_hydrophobic", "n_polar", "n_charged", "n_other",
             "partner_n_hydrophobic", "partner_n_polar", "partner_n_charged", "partner_n_other",
             "frac_hydrophobic", "partner_frac_hydrophobic", "aligned", "positions_lining_half",
             "partner_positions_lining_half", "only_here", "only_partner", "same_positions", "identities",
             "partner_identities", "layers", "partner_layers"]


def half_positions(m, seq, allowed):
    offs, used, nonstd, failed = align(m, seq, allowed)
    if failed:
        return None
    cnt = {}
    for r in m["records"]:
        if r["lining"]:
            i = r["resnum"] + offs[r["helix"]]
            cnt[i] = cnt.get(i, 0) + 1
    return sorted(i for i, n in cnt.items() if n >= m["helices"] / 2)


def section6():
    L = Log("lumen_lining_section6_sidechecks.txt")
    problems = []
    try:
        start(L, 6, "side checks and controls")
        c = ctx(); log_inputs(L)
        prim_by_bid = {r["barrel_id"]: r for r in c["prim"]}
        if len(c["others"]) != 6:
            raise RuntimeError(f"expected 6 side-check and control structures, found {len(c['others'])}")
        rows, rrows = [], []
        for r in c["others"]:
            m = measure(r)
            pr = prim_by_bid.get(r["barrel_id"])
            if pr is None:
                raise RuntimeError(f"{r['structure_id']}: no primary structure for barrel {r['barrel_id']}")
            p = measure(pr)
            make_layers(m); make_layers(p)
            n, cnt, frac, ids = class_counts(m["records"])
            pn, pcnt, pfrac, pids = class_counts(p["records"])
            seq = c["barrels"][r["barrel_id"]]["canonical_sequence"].strip()
            here = half_positions(m, seq, allowed_diffs(r["barrel_id"], m["sid"]))
            there = half_positions(p, seq, allowed_diffs(r["barrel_id"], p["sid"]))
            aligned = here is not None and there is not None
            row = {"structure_id": m["sid"], "barrel_id": m["barrel_id"], "role": m["role"], "kind": m["kind"],
                   "partner_structure": p["sid"], "helices": m["helices"], "partner_helices": p["helices"],
                   "lining_residues": n, "partner_lining_residues": pn,
                   **{f"n_{k}": cnt[k] for k in CLASSES}, **{f"partner_n_{k}": pcnt[k] for k in CLASSES},
                   "frac_hydrophobic": frac["hydrophobic"], "partner_frac_hydrophobic": pfrac["hydrophobic"],
                   "aligned": int(aligned),
                   "identities": " ".join(f"{a}:{ids[a]}" for a in sorted(ids)),
                   "partner_identities": " ".join(f"{a}:{pids[a]}" for a in sorted(pids)),
                   "layers": len(m["layers"]), "partner_layers": len(p["layers"])}
            if aligned:
                row.update({"positions_lining_half": " ".join(map(str, here)),
                            "partner_positions_lining_half": " ".join(map(str, there)),
                            "only_here": " ".join(str(i) for i in here if i not in there),
                            "only_partner": " ".join(str(i) for i in there if i not in here),
                            "same_positions": int(here == there)})
            rows.append(row)
            rrows += res_rows(m)
            L(f"  {m['sid']} ({m['role']}, {m['kind']}) against {p['sid']}: lining {n} against {pn} | hydrophobic "
              f"{frac['hydrophobic']:.3f} against {pfrac['hydrophobic']:.3f} | {row['identities']} against "
              f"{row['partner_identities']} | "
              + (f"positions lining on half the helices {row['positions_lining_half'] or 'none'} against "
                 f"{row['partner_positions_lining_half'] or 'none'} -> {'SAME' if row['same_positions'] else 'DIFFER'}"
                 if aligned else "not aligned, positions not compared"), show=True)
        write_csv(OUT_SIDE, SIDE_COLS, rows, L)
        write_csv(OUT_SIDE_RES, RES_COLS, rrows, L)
    except Exception as e:
        problems.append(str(e))
        L("ERROR in section 6: " + str(e), show=True)
        L(traceback.format_exc())
    return finish(L, 6, problems)


# --------------------------------------------------------------------------

SECTIONS = {1: section1, 2: section2, 3: section3, 4: section4, 5: section5, 6: section6}

if __name__ == "__main__":
    args = sys.argv[1:] or ["1", "2", "3", "4", "5", "6"]
    try:
        want = sorted({int(a) for a in args})
    except ValueError:
        want = []
    if not want or any(k not in SECTIONS for k in want):
        print("usage: python scripts\\lumen_lining.py [section numbers 1 to 6]")
        sys.exit(2)
    if 1 not in want:
        pass
    done = {}
    for k in want:
        done[k] = SECTIONS[k]()
        print()
        if k == 1 and not done[k]:
            break
    print("SCRIPT 16 FINISHED | " + " | ".join(f"section {k} {'ok' if v else 'PROBLEM'}" for k, v in done.items()))
