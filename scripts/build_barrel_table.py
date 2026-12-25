"""Collect the barrel crystal structures, give every case one barrel identity, and build template models for barrels without a crystal.

Run from the repository root:  python scripts/build_barrel_table.py
"""
import os, sys, glob, hashlib, datetime, csv, re, time, difflib, traceback
import gemmi
import numpy as np

ROOT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW    = os.path.join(ROOT, "data", "structures", "pdb_raw")
STRUCT = os.path.join(ROOT, "data", "structures")
LOGDIR = os.path.join(ROOT, "results", "logs")
os.makedirs(LOGDIR, exist_ok=True)

EXPECTED = ["3R4A","4DZL","4PN8","4PN9","4PNA","4PNB","6EIK","6EIZ","6G65","6G66",
            "6G67","7A1T","7BAS","7BAT","7BAU","7BAW","7BIM","7NFF","7NFG","7NFI",
            "7NFJ","7NFM","8QAA","8QAB","8QAC","8QAD","8QAE","8QAF","8QAG","8QAH",
            "8QAI","8QKD","9F5A"]

STD = {"ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE","LEU","LYS",
       "MET","PHE","PRO","SER","THR","TRP","TYR","VAL"}

class Log:
    def __init__(self, name):
        self.path = os.path.join(LOGDIR, name)
        self.f = open(self.path, "a", encoding="utf-8")
    def say(self, *a):
        s = " ".join(str(x) for x in a)
        print(s); self.f.write(s + "\n"); self.f.flush()
    def close(self):
        self.f.close()

def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def helices_of_chain(cas):
    """cas: list of (resseq, xyz) in chain order, standard residues with CA.
    Corrected 2026-11-01 (run 1 joined helices across short GD turns).
    Residue k is helical only if all three windows centred on it look helical:
    CA(k-1)-CA(k+2) < 6.0, CA(k-2)-CA(k+1) < 6.0, CA(k-2)-CA(k+2) < 7.0 A,
    with no chain break (consecutive CA > 4.2 A) inside k-2..k+2.
    A run is then split wherever the local axis (mean of CA k..k+3 minus mean of
    CA k-4..k-1) turns by more than 60 degrees. Runs of 10 or more residues
    count as one helix. Returns list of CA arrays."""
    if len(cas) < 10:
        return []
    xyz = np.array([c[1] for c in cas])
    n = len(xyz)
    brk = np.r_[np.linalg.norm(xyz[1:] - xyz[:-1], axis=1) > 4.2, True]
    d = lambda i, j: np.linalg.norm(xyz[j] - xyz[i])
    hel = np.zeros(n, bool)
    for k in range(2, n - 2):
        if brk[k-2:k+2].any():
            continue
        hel[k] = d(k-1, k+2) < 6.0 and d(k-2, k+1) < 6.0 and d(k-2, k+2) < 7.0
    runs, i = [], 0
    while i < n:
        if hel[i]:
            j = i
            while j + 1 < n and hel[j+1] and not brk[j]:
                j += 1
            runs.append((i, j)); i = j + 1
        else:
            i += 1
    out = []
    for i, j in runs:
        cuts, prev = [i], None
        for k in range(i + 4, j - 2):
            v = xyz[k:k+4].mean(0) - xyz[k-4:k].mean(0)
            v /= np.linalg.norm(v)
            if prev is not None and np.dot(v, prev) < 0.5:
                cuts.append(k); prev = None
                continue
            prev = v
        cuts.append(j + 1)
        for a, b in zip(cuts[:-1], cuts[1:]):
            if b - a >= 10:
                out.append(xyz[a:b])
    return out

def section1():
    log = Log("build_barrel_table_section1_crystal_inventory.txt")
    try:
        log.say("# ---- SECTION 1: crystal file inventory ----")
        log.say("run at", datetime.datetime.now().isoformat(timespec="seconds"),
                "| python", sys.version.split()[0], "| gemmi", gemmi.__version__,
                "| numpy", np.__version__)
        files = sorted(glob.glob(os.path.join(RAW, "*-assembly1.cif*")))
        codes = [os.path.basename(f).split("-")[0].upper() for f in files]
        log.say("files found:", len(files))
        log.say("missing from expected:", sorted(set(EXPECTED) - set(codes)) or "none")
        log.say("not in expected list:", sorted(set(codes) - set(EXPECTED)) or "none")
        rows = []
        for path, code in zip(files, codes):
            log.say("")
            log.say("==", code, "|", os.path.basename(path))
            m = md5(path)
            doc = gemmi.cif.read(path)
            blk = doc.sole_block()
            title = gemmi.cif.as_string(blk.find_value("_struct.title") or "")
            log.say("   md5", m, "| title:", title)
            tab = blk.find("_entity_poly.", ["entity_id", "pdbx_seq_one_letter_code",
                                              "pdbx_seq_one_letter_code_can"])
            ents = []
            for r in tab:
                raw = gemmi.cif.as_string(r[1]).replace("\n", "").replace(" ", "")
                can = gemmi.cif.as_string(r[2]).replace("\n", "").replace(" ", "")
                ents.append((r[0], raw, can))
                log.say("   entity", r[0], "seq:", raw)
                if raw != can:
                    log.say("   entity", r[0], "canonical:", can)
            st = gemmi.read_structure(path)
            st.setup_entities()
            model = st[0]
            chain_info, nonstd_poly, ligands, helices = [], {}, {}, []
            for ch in model:
                cas = []
                for res in ch:
                    if res.name == "HOH":
                        continue
                    if res.entity_type == gemmi.EntityType.Polymer:
                        # any chain residue with a CA counts for helix finding,
                        # incl. modified residues such as 4BF (corrected, run 3)
                        a = res.find_atom("CA", "*")
                        if a is not None:
                            cas.append((res.seqid.num, np.array(a.pos.tolist())))
                        if res.name not in STD:
                            nonstd_poly[res.name] = nonstd_poly.get(res.name, 0) + 1
                    else:
                        ligands[res.name] = ligands.get(res.name, 0) + 1
                if not cas:
                    continue
                hs = helices_of_chain(cas)
                chain_info.append((ch.name, len(cas), len(hs)))
                for h in hs:
                    helices.append((ch.name, h))
            log.say("   polymer chains:", len(chain_info), "|",
                    " ".join("%s:%dres/%dhx" % c for c in chain_info))
            log.say("   non-standard polymer residues:", nonstd_poly or "none")
            log.say("   non-polymer residues (water excluded):", ligands or "none")
            # barrel axis = first principal axis of all helical CA atoms
            allxyz = np.vstack([h for _, h in helices]) if helices else None
            if allxyz is None:
                log.say("   NO HELICES FOUND")
                continue
            # barrel axis = main eigenvector of the helix-direction tensor
            # (sum of d d^T over helix unit vectors); sign-free, so it works for
            # parallel and antiparallel barrels (corrected, run 3)
            cen = allxyz.mean(0)
            T = np.zeros((3, 3))
            for _, h in helices:
                dv = h[-4:].mean(0) - h[:4].mean(0); dv /= np.linalg.norm(dv)
                T += np.outer(dv, dv)
            w, v = np.linalg.eigh(T)
            axis = v[:, -1]
            log.say("   axis tensor eigenvalues (largest near n helices = well defined):",
                    " ".join("%.2f" % x for x in w))
            proj, cosv = [], []
            for chn, h in helices:
                d = h[-4:].mean(0) - h[:4].mean(0)
                cosv.append(float(np.dot(d / np.linalg.norm(d), axis)))
                proj.append(float(np.dot(h.mean(0) - cen, axis)))
            order = np.argsort(proj)
            rings, cur = [], [order[0]]
            for a, b in zip(order[:-1], order[1:]):
                if proj[b] - proj[a] > 20.0:
                    rings.append(cur); cur = []
                cur.append(b)
            rings.append(cur)
            log.say("   helices:", len(helices), "| rings along axis (gap > 20 A):", len(rings))
            for k, rg in enumerate(rings):
                chs = sorted({helices[i][0] for i in rg})
                up = sum(1 for i in rg if cosv[i] > 0)
                tilt = [abs(cosv[i]) for i in rg]
                log.say("     ring %d: %d helices (%d up, %d down), |cos to axis| %.2f-%.2f, chains %s"
                        % (k + 1, len(rg), up, len(rg) - up, min(tilt), max(tilt), ",".join(chs)))
            first_chain = chain_info[0][0]
            keep = [k for k, rg in enumerate(rings) if any(helices[i][0] == first_chain for i in rg)][0]
            kept = rings[keep]
            kept_chains = sorted({helices[i][0] for i in kept})
            # inner (lumen-lining) vs outer helices: split at the largest gap in
            # helix-centroid distance from the axis, if that gap exceeds 3 A
            # (4 A in runs 1-3; 8QAG and 8QKD outer rings sit 3.3-3.4 A out).
            # Used only to count the helices that line the lumen.
            # two passes: second pass recentres the axis line on the inner helices
            c0 = np.vstack([helices[i][1] for i in kept]).mean(0)
            for _pass in range(2):
                rad = []
                for i in kept:
                    c = helices[i][1].mean(0) - c0
                    rad.append(float(np.linalg.norm(c - np.dot(c, axis) * axis)))
                rs = sorted(rad); gaps = [b - a for a, b in zip(rs[:-1], rs[1:])]
                inner = list(kept)
                if gaps and max(gaps) > 3.0:
                    cut = rs[int(np.argmax(gaps))]
                    cand = [i for i, r in zip(kept, rad) if r <= cut]
                    outer = [i for i in kept if i not in cand]
                    # a real outer layer (return helices of the single-chain
                    # designs) points one way only; a collapsed bundle does not
                    # (rule added run 5, after 8QAC split wrongly in run 4)
                    if len({cosv[i] > 0 for i in outer}) == 1:
                        inner = cand
                c0 = np.vstack([helices[i][1] for i in inner]).mean(0)
            iup = sum(1 for i in inner if cosv[i] > 0)
            log.say("   inner helices: %d (%d up, %d down) | outer helices: %d"
                    % (len(inner), iup, len(inner) - iup, len(kept) - len(inner)))
            up = sum(1 for i in kept if cosv[i] > 0)
            log.say("   kept: ring %d (holds first chain %s): %d helices, %d chains"
                    % (keep + 1, first_chain, len(kept), len(kept_chains)))
            rows.append({
                "pdb_code": code, "file": os.path.basename(path), "md5": m,
                "title": title, "n_entities": len(ents),
                "entity_seqs": " | ".join(e[1] for e in ents),
                "n_polymer_chains_file": len(chain_info), "n_rings": len(rings),
                "kept_ring_chains": " ".join(kept_chains),
                "kept_ring_helices": len(kept),
                "inner_helices": len(inner),
                "outer_helices": len(kept) - len(inner),
                "inner_orientation": "parallel" if iup in (0, len(inner)) else "antiparallel %d/%d" % (iup, len(inner) - iup),
                "nonstd_polymer_residues": ";".join("%s:%d" % kv for kv in sorted(nonstd_poly.items())),
                "nonpolymer_residues": ";".join("%s:%d" % kv for kv in sorted(ligands.items())),
            })
        out = os.path.join(STRUCT, "crystal_inventory.csv")
        with open(out, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader(); wr.writerows(rows)
        log.say("")
        log.say("inventory written:", os.path.relpath(out, ROOT), "|", len(rows), "rows")
        log.say("SUMMARY code | rings | inner helices | outer | inner orientation | nonstd | ligands")
        for r in rows:
            log.say("  %s | %d | %d | %d | %s | %s | %s" % (r["pdb_code"], r["n_rings"], r["inner_helices"],
                    r["outer_helices"], r["inner_orientation"], r["nonstd_polymer_residues"] or "-",
                    r["nonpolymer_residues"] or "-"))
    except Exception:
        log.say("ERROR in section 1:")
        log.say(traceback.format_exc())
    finally:
        log.say("# ---- END OF SECTION 1 ----")
        log.close()

CSV_CASES = os.path.join(ROOT, "data", "barrel_ligand_cases.csv")


PAPERS = os.path.join(ROOT, "Papers")
ALB = os.path.join(PAPERS, "41589_2024_1642_MOESM1_ESM.pdf")
AA1 = set("ACDEFGHIKLMNPQRSTVWY")
AVG = dict(A=71.0788, R=156.1875, N=114.1038, D=115.0886, C=103.1388, E=129.1155,
           Q=128.1307, G=57.0519, H=137.1411, I=113.1594, L=113.1594, K=128.1741,
           M=131.1926, F=147.1766, P=97.1167, S=87.0782, T=101.1051, W=186.2132,
           Y=163.1760, V=99.1326)
H2O, ACETYL, AMIDE = 18.0153, 42.0367, -0.9847

# Peptide sequences as printed in the supplementary tables, typed in from the
# rendered pages (Thomas Supp Table 2, Dawson Table S2, Petrenas Supp Table 1).
# Marked as hand-entered; every one is checked below against a crystal file,
# a printed mass, or its own variant name, and disagreements are printed.
THOMAS = {
    "CC-Pent":      "GKIEQILQKIEKILQKIEWILQKIEQILQG",
    "CC-Hex2":      "GEIAKSLKEIAKSLKEIAWSLKEIAKSLKG",
    "CC-Hept":      "GEIAQALKEIAKALKEIAWALKEIAQALKG",
    "CC-Hept-I24K": "GEIAQALREIAKALREIAWALREKAQALRG",
    "CC-Hept-I24E": "GEIAKALREIAKALREIAWALREEAKALRG",
}
DAWSON = {
    "CC-Type2-(TgLaId)4": "GEIAQTLKEIAKTLKEIAWTLKEIAQTLKG",
    "CC-Type2-(TgIaId)4": "GEIAQTIKEIAKTIKEIAWTIKEIAQTIKG",
    "CC-Type2-(SgLaId)4": "GEIAKSLKEIAKSLKEIAWSLKEIAKSLKG",
    "CC-Type2-(SgIaId)4": "GEIAQSIKEIAKSIKEIAWSIKEIAQSIKG",
    "CC-Type2-(AgLaId)4": "GEIAQALKEIAKALKEIAWALKEIAQALKG",
    "CC-Type2-(AgIaId)4": "GEIAQAIKEIAKAIKEIAWAIKEIAQAIKG",
    "CC-Type2-(GgLaId)4": "GEIAQGLKEIAKGLKEIAWGLKEIAQGLKG",
    "CC-Type2-(GgIaId)4": "GEIAQGIKEIAKGIKEIAWGIKEIAQGIKG",
}
PETRENAS = {                                     # keyed by the SI table number
    1:  ("CC-Type2-[IaVd]",             "GEVAQAIKEVAKAIKEVAWAIKEVAQAIKG"),
    2:  ("CC-Type2-[IaId]-I17V-I21F",   "GEIAQAIKEIAKAIKEVAWAFKEIAQAIKG"),
    3:  ("CC-Type2-[IaId]-I17V-I21Y",   "GEIAQAIKEIAKAIKEVAWAYKEIAQAIKG"),
    4:  ("CC-Type2-[SgLaId]",           "GEIAKSLKEIAKSLKEIAWSLKEIAKSLKG"),
    5:  ("CC-Type2-[SgIaId]",           "GEIAKSIKEIAKSIKEIAWILKEIAKILKG"),
    6:  ("CC-Type2-[VaVd]",             "GEVAQAVKEVAKAVKEVAWAVKEVAQAVKG"),
    7:  ("CC-Type2-[LaId]",             "GEIAQALKEIAKALKEIAWALKEIAQALKG"),
    8:  ("CC-Type2-[LaId]-L28Y",        "GEIAQALKEIAKALKEIAWALKEIAQAYKG"),
    9:  ("CC-Type2-[LaId]-L14A",        "GEIAQALKEIAKAAKEIAWALKEIAQALKG"),
    10: ("CC-Type2-[LaId]-I24A",        "GEIAQALKEIAKALKEIAWALKEAAQALKG"),
    11: ("CC-Type2-[LaId]-I17H",        "GEIAQALKEIAKALKEHAWALKEIAQALKG"),
    12: ("CC-Type2-[LaId]-L21S-I24Y",   "GEIAKALREIAKALREIAWASREYAKALRG"),
    13: ("CC-Type2-[LaId]-I24Y",        "GEIAQALKEIAKALKEIAWALKEYAQALKG"),
    14: ("CC-Type2-[LaId]-L7Y",         "GEIAQAYKEIAKALKEIAWALKEIAQALKG"),
    15: ("CC-Type2-[LaId]-L21K",        "GEIAKALKEIAKALKEIAWAKKEIAKALKG"),
    16: ("Trimer",                      "GEIAAIKQEIAAIKKEIAAIKWEIAAIKQG"),
}
# Variant name -> (parent key, [(position, from, to), ...]). Positions are
# 1-based over the 30-residue mature peptide. Used as an independent check.
VARIANT = {
    "CC-Hept-I24E":              ("CC-Hept", [(24, "I", "E")]),
    "CC-Hept-I24K":              ("CC-Hept", [(24, "I", "K")]),
    "CC-Type2-[LaId]-L28Y":      ("CC-Type2-[LaId]", [(28, "L", "Y")]),
    "CC-Type2-[LaId]-L14A":      ("CC-Type2-[LaId]", [(14, "L", "A")]),
    "CC-Type2-[LaId]-I24A":      ("CC-Type2-[LaId]", [(24, "I", "A")]),
    "CC-Type2-[LaId]-I17H":      ("CC-Type2-[LaId]", [(17, "I", "H")]),
    "CC-Type2-[LaId]-I24Y":      ("CC-Type2-[LaId]", [(24, "I", "Y")]),
    "CC-Type2-[LaId]-L7Y":       ("CC-Type2-[LaId]", [(7, "L", "Y")]),
    "CC-Type2-[LaId]-L21K":      ("CC-Type2-[LaId]", [(21, "L", "K")]),
    "CC-Type2-[LaId]-L21S-I24Y": ("CC-Type2-[LaId]", [(21, "L", "S"), (24, "I", "Y")]),
    "CC-Type2-[IaId]-I17V-I21Y": ("CC-Type2-[IaId]-I17V-I21F", [(21, "F", "Y")]),
}

def avg_mass(seq, ac=False, nh2=False):
    return sum(AVG[c] for c in seq) + H2O + (ACETYL if ac else 0) + (AMIDE if nh2 else 0)

def pdf_page(pdf, p):
    import subprocess
    return subprocess.run(["pdftotext", "-f", str(p), "-l", str(p), "-layout", pdf, "-"],
                          capture_output=True, text=True).stdout.splitlines()

def parse_albanese_peptides(log):
    """Supplementary Table 1, page 15: short code (gade) -> mature sequence."""
    out = {}
    for ln in pdf_page(ALB, 15):
        if "Ac-G" not in ln or "G-NH2" not in ln:
            continue
        left, right = ln.split("Ac-G", 1)
        code = left.split()[-1] if left.split() else None
        mid = []
        for t in right.split():
            if t.startswith("G-NH2"):
                break
            if set(t) <= AA1:
                mid.append(t)
        m = re.search(r"(\d{4}\.\d\d)", right)
        seq = "G" + "".join(mid) + "G"
        if code and len(seq) == 30:
            out[code] = (seq, float(m.group(1)) if m else None)
    log.say("Albanese Supp Table 1 parsed:", len(out), "peptides")
    return out

def parse_albanese_proteins(log):
    """Single-chain designs. Returns {label: (sequence, printed kDa)} for the
    tables on pages 19, 22, 25, 27, 28, 29."""
    out = {}
    for p in (19, 22, 25, 27, 28, 29):
        lines = pdf_page(ALB, p)
        col = min(ln.index("MGSSHHHHHH") for ln in lines if "MGSSHHHHHH" in ln)
        cur = None
        for ln in lines:
            left, right = ln[:col], ln[col:]
            if "Supplementary" in ln or "Evaluated" in ln:
                if cur:
                    out["p%d:%s" % (p, " ".join(cur["lab"]))] = (cur["seq"], cur["mass"]); cur = None
                continue
            if right.strip().startswith("MGSSHHHHHH"):
                if cur:
                    out["p%d:%s" % (p, " ".join(cur["lab"]))] = (cur["seq"], cur["mass"])
                cur = {"lab": [], "seq": "", "mass": None, "page": p}
            if cur is None:
                continue
            if left.strip():
                cur["lab"].append(left.strip())
            cur["seq"] += "".join(t for t in right.split() if set(t) <= AA1)
            m = re.search(r"\b(\d\d\.\d{1,2})\b", right)
            if m and cur["mass"] is None:
                cur["mass"] = float(m.group(1))
        if cur:
            out["p%d:%s" % (p, " ".join(cur["lab"]))] = (cur["seq"], cur["mass"])
    log.say("Albanese single-chain tables parsed:", len(out), "proteins")
    return out

def norm_crystal(seq):
    """mmCIF one-letter sequence -> standard letters. (ACE)/(NH2) dropped;
    (4BF) 4-bromo-Phe and (PHI) 4-iodo-Phe are the Trp analogues, so -> W."""
    s = seq.replace("(ACE)", "").replace("(NH2)", "")
    s = s.replace("(4BF)", "W").replace("(PHI)", "W")
    return re.sub(r"\([A-Z0-9]{2,3}\)", "X", s)

# CSV barrel_name -> where its sequence comes from. ("T"/"D" table key,
# "P" Petrenas table number, "Ap" Albanese peptide gade code, "An" Albanese
# single-chain label, "X" crystal only.)
SRC = {"8b00225": "thomas", "4c16633": "petrenas", "d1sc00460c": "dawson", "01642-0": "albanese"}
MAP = {
 ("thomas", "CC-Pent"): ("T", "CC-Pent"), ("thomas", "CC-Hex2"): ("T", "CC-Hex2"),
 ("thomas", "CC-Hept"): ("T", "CC-Hept"),
 ("thomas", "CC-Hept-I24K"): ("T", "CC-Hept-I24K"),
 ("thomas", "CC-Hept-I24E"): ("T", "CC-Hept-I24E"),
 ("thomas", "CC-Tri"): ("P", 16), ("thomas", "CC-Tet"): ("X", "3R4A"),
 ("petrenas", "CC-Type2-[IaVd] (heptamer)"): ("P", 1),
 ("petrenas", "CC-Type2-[IaId]-I17V-I21F (octamer)"): ("P", 2),
 ("petrenas", "CC-Type2-[IaId]-I17V-I21Y"): ("P", 3),
 ("petrenas", "CC-Type2-[SgLaId] (hexamer)"): ("P", 4),
 ("petrenas", "CC-Type2-[SgIaId]"): ("P", 5),
 ("petrenas", "CC-Type2-[VaVd]"): ("P", 6),
 ("petrenas", "CC-Type2-[LaId]"): ("P", 7),
 ("petrenas", "CC-Type2-[LaId]-L28Y"): ("P", 8),
 ("petrenas", "CC-Type2-[LaId]-L14A"): ("P", 9),
 ("petrenas", "CC-Type2-[LaId]-I24A"): ("P", 10),
 ("petrenas", "CC-Type2-[LaId]-I17H"): ("P", 11),
 ("petrenas", "CC-Type2-[LaId]-L21S-I24Y"): ("P", 12),
 ("petrenas", "CC-Type2-[LaId]-I24Y"): ("P", 13),
 ("petrenas", "CC-Type2-[LaId]-L7Y"): ("P", 14),
 ("petrenas", "CC-Type2-[LaId]-L21K"): ("P", 15),
 ("petrenas", "Trimer (CC-Tri)"): ("P", 16),
 ("albanese", "CC-Tri"): ("P", 16),
 ("albanese", "apCC-Hex (peptide)"): ("Ap", "LLIA"),
 ("albanese", "sc-apCC-6-LLIA"): ("An", "p19:sc-apCC-6- LLIA master"),
 ("albanese", "sc-apCC-6-ALLA (lit loops)"): ("An", "p19:sc-apCC-6- ALLA lit loops"),
 ("albanese", "sc-apCC-6-MIIA (inpainting)"): ("An", "p19:sc-apCC-6- MIIA inpainting"),
 ("albanese", "sc-apCC-6-SIIA (inpainting)"): ("An", "p19:sc-apCC-6- SIIA inpainting"),
 ("albanese", "sc-apCC-6-SLLA (master)"): ("An", "p19:sc-apCC-6- SLLA master"),
 ("albanese", "sc-CC-7-LI"): ("An", "p22:LI"), ("albanese", "sc-CC-7-IV"): ("An", "p22:IV"),
 ("albanese", "sc-CC-7-80"): ("An", "p22:80"),
 ("albanese", "sc-apCC-8-AIIA (master mpnn_1)"): ("An", "p25:sc-apCC-8- AIIA master mpnn_1"),
 ("albanese", "sc-apCC-8-G(IL)2(LI)2A (master mpnn_2)"): ("An", "p25:sc-apCC-8- G(IL)2(LI)2A master mpnn_2"),
 ("albanese", "sc-CC-5-17"): ("An", "p27:17"), ("albanese", "sc-CC-5-24"): ("An", "p27:24"),
 ("albanese", "sc-CC-5-77"): ("An", "p27:77"), ("albanese", "sc-CC-6-67"): ("An", "p28:67"),
 ("albanese", "sc-CC-6-90"): ("An", "p28:90"), ("albanese", "sc-CC-6-95"): ("An", "p28:95"),
 ("albanese", "sc-CC-8-22"): ("An", "p29:22"), ("albanese", "sc-CC-8-58"): ("An", "p29:58"),
 ("albanese", "sc-CC-8-84"): ("An", "p29:84"),
}
for _n, _k in [("TgLaId", "T"), ("TgIaId", "T"), ("SgLaId", "S"), ("SgIaId", "S"),
               ("AgLaId", "A"), ("AgIaId", "A"), ("GgLaId", "G"), ("GgIaId", "G")]:
    MAP[("dawson", "CC-Type2-(%s4)" % _n)] = ("D", "CC-Type2-(%s)4" % _n)

def section2():
    log = Log("build_barrel_table_section2_barrel_identity.txt")
    try:
        log.say("# ---- SECTION 2: canonical barrel identity ----")
        log.say("run at", datetime.datetime.now().isoformat(timespec="seconds"))
        inv = {r["pdb_code"]: r for r in csv.DictReader(
            open(os.path.join(STRUCT, "crystal_inventory.csv"), encoding="utf-8"))}
        log.say("crystal inventory rows:", len(inv))
        apep = parse_albanese_peptides(log)
        aprot = parse_albanese_proteins(log)
        for k in sorted(aprot):
            log.say("   protein label |", k, "| len", len(aprot[k][0]), "| printed", aprot[k][1])

        # -- sequence for every CSV barrel -------------------------------------
        rows = list(csv.DictReader(open(CSV_CASES, encoding="utf-8-sig")))
        barrels = {}            # key (source, barrel_name) -> dict
        for r in rows:
            src = next((v for k, v in SRC.items() if k in r["source_doi"]), None)
            key = (src, r["barrel_name"])
            if key in barrels:
                barrels[key]["n_rows"] += 1
                if r["pdb_id"]:
                    barrels[key]["csv_pdb"].add(r["pdb_id"].upper())
                barrels[key]["notes"].append(r["notes"])
                continue
            if key in MAP:
                kind, ref = MAP[key]
            else:
                # Albanese screen peptides carry their gade short code in
                # brackets, e.g. "CC-Type2-EEKK-(AgIaIdAe)4 [AIIA]"
                m = re.search(r"\[([^\]]+)\]$", r["barrel_name"])
                assert src == "albanese" and m and m.group(1) in apep, \
                    "no sequence source for %s" % (key,)
                kind, ref = "Ap", m.group(1)
            mass_pr, note = None, ""
            if kind == "T":
                seq = THOMAS[ref]
            elif kind == "D":
                seq = DAWSON[ref]
            elif kind == "P":
                seq = PETRENAS[ref][1]
                if ref == 5:
                    seq = DAWSON["CC-Type2-(SgIaId)4"]
                    note = ("A: Petrenas Supp Table 1 #5 prints "
                            + PETRENAS[5][1] + ", which contradicts its own name and the "
                            "crystal it cites (4pnb). Treated as the 4pnb barrel.")
            elif kind == "Ap":
                seq, mass_pr = apep[ref]
            elif kind == "An":
                seq, mass_pr = aprot[ref]
            else:
                seq = norm_crystal(inv[ref]["entity_seqs"].split(" | ")[0]).strip("X")
                note = "sequence taken from the crystal file; no SI table sequence used"
            barrels[key] = dict(src=src, name=r["barrel_name"], seq=seq, kind=kind, ref=ref,
                                mass_printed=mass_pr, n_rows=1, notes=[r["notes"]],
                                csv_pdb={r["pdb_id"].upper()} if r["pdb_id"] else set(),
                                olig=r["oligomer_state"], note=note, checks=[], flags=[])
        log.say("")
        log.say("distinct (source, barrel_name) entries:", len(barrels))

        # -- check 1, printed mass --------------------------------------------
        TAGS = ("MGSSHHHHHHSSGLVPRGSHMM", "MGSSHHHHHHSSGLVPRGSHM")
        for b in barrels.values():
            if b["mass_printed"] is None:
                b["checks"].append("mass:none printed"); continue
            s = b["seq"]
            if b["kind"] == "Ap":
                got = avg_mass(s, ac=True, nh2=True)
                ok = abs(got - b["mass_printed"]) < 1.0
                b["checks"].append("mass:%s %.2f vs %.2f Da" % ("OK" if ok else "DIFF", got, b["mass_printed"]))
            else:
                cands = {"full": avg_mass(s) / 1000}
                for t in TAGS:
                    if s.startswith(t):
                        cands["minus tag"] = avg_mass(s[len(t):]) / 1000
                        break
                hit = [k for k, v in cands.items() if abs(v - b["mass_printed"]) < 0.15]
                b["checks"].append("mass:%s %.2f kDa printed (%s)" % (
                    "OK " + hit[0] if hit else "DIFF", b["mass_printed"],
                    " ".join("%s %.2f" % kv for kv in cands.items())))
            if "DIFF" in b["checks"][-1]:
                b["flags"].append("the printed mass disagrees with the printed sequence")

        # -- check 2, variant name --------------------------------------------
        byname = {}
        for b in barrels.values():
            byname.setdefault(b["name"].split(" (")[0], b["seq"])
        for b in barrels.values():
            nm = b["name"].split(" (")[0]
            if nm not in VARIANT:
                continue
            par, muts = VARIANT[nm]
            if par not in byname:
                b["checks"].append("variant:parent %s not in dataset" % par); continue
            ps, vs = byname[par], b["seq"]
            diff = [(i + 1, ps[i], vs[i]) for i in range(min(len(ps), len(vs))) if ps[i] != vs[i]]
            named = set(muts)
            extra = [d for d in diff if d not in named]
            missing = [m for m in muts if m not in diff]
            kr = extra and all(f == "K" and t == "R" for _, f, t in extra)
            b["checks"].append("variant:%s vs %s | named %s | unexplained %s%s | missing %s" % (
                "OK" if not extra and not missing else ("K->R only" if kr and not missing else "CHECK"), par,
                ",".join("%s%d%s" % (f, i, t) for i, f, t in muts),
                ",".join("%s%d%s" % (f, i, t) for i, f, t in extra) or "none",
                " (every unexplained change is Lys->Arg)" if kr else "",
                ",".join("%s%d%s" % (f, i, t) for i, f, t in missing) or "none"))
            if missing or (extra and not kr):
                b["flags"].append("variant name does not fully explain the sequence")
            elif kr:
                b["note"] = (b["note"] + " " if b["note"] else "") + \
                    "every change beyond the named mutation is Lys->Arg."

        # -- check 3, crystal files -------------------------------------------
        # Each crystal is assigned to its best-matching barrel, not the other way
        # round, so that a point variant cannot claim its parent's crystal.
        cseq = {c: norm_crystal(r["entity_seqs"].split(" | ")[0]).strip("X") for c, r in inv.items()}
        for b in barrels.values():
            b["crystals"] = []; b["cnotes"] = []
        seqgroups = {}
        for key, b in barrels.items():
            seqgroups.setdefault(b["seq"], []).append(key)
        for c, s_ in sorted(cseq.items()):
            cand = []                       # (sequence, rank, how)
            for t, keys in seqgroups.items():
                if (len(s_) > 60) != (len(t) > 60):
                    continue
                if s_ in t or t in s_:
                    cand.append((t, 2.0, "substring" if len(s_) != len(t) else "exact"))
                elif len(s_) > 60 and s_[:40] in t:
                    cand.append((t, 0.5, "partial: the crystal holds part of the chain"))
                elif len(s_) == len(t):
                    d = [(i + 1, t[i], s_[i]) for i in range(len(t)) if s_[i] != t[i]]
                    if len(d) <= 2:
                        cand.append((t, 1.0 - 0.1 * len(d), "%d difference(s) %s" % (len(d),
                            ",".join("%s%d%s" % (f, i, g) for i, f, g in d))))
            cited = [x for x in cand if any(c in barrels[k]["csv_pdb"] for k in seqgroups[x[0]])]
            pool, bycode = (cited, True) if cited else (cand, False)
            if pool:
                top = max(x[1] for x in pool)
                win = [x for x in pool if x[1] == top]
            else:
                win = []
            how = win[0][2] if win else "no barrel matched"
            clean = how in ("exact", "substring")
            if bycode:
                how += " [the source paper's own PDB code for this barrel]"
            log.say("   crystal %s -> %s | %s" % (c, ", ".join(
                barrels[seqgroups[x[0]][0]]["name"] for x in win) or "NOTHING", how))
            for x in win:
                for k in seqgroups[x[0]]:
                    barrels[k]["crystals"].append(c)
                    barrels[k]["cnotes"].append("%s %s" % (c, how))
                    if not clean:
                        barrels[k]["flags"].append("crystal %s: %s" % (c, how))
        for b in barrels.values():
            b["crystals"] = sorted(set(b["crystals"]))
            b["checks"].append("crystal:" + ("; ".join(b["cnotes"]) or "none matched"))
            stated = b["csv_pdb"]
            if stated and not stated <= set(b["crystals"]):
                b["flags"].append("CSV pdb_id %s not confirmed by sequence" % ",".join(sorted(stated)))

        # -- canonical grouping by sequence ------------------------------------
        groups = {}
        for key, b in barrels.items():
            groups.setdefault(b["seq"], []).append(b)
        log.say("")
        log.say("canonical barrels (grouped by sequence):", len(groups))

        def auc_of(members):
            vals = []
            for b in members:
                txt = b["olig"] + " " + " ".join(b["notes"])
                for m in re.finditer(r"S[VE]\s+(\d+\.\d+)", txt):
                    vals.append(float(m.group(1)))
            return round(sum(vals) / len(vals), 2) if vals else None

        def target_olig(members, auc):
            for b in members:
                try:
                    return int(b["olig"])
                except ValueError:
                    pass
            return int(round(auc)) if auc else None

        out = []
        for seq, members in groups.items():
            crystals = sorted({c for b in members for c in b["crystals"]})
            auc = auc_of(members)
            tgt = target_olig(members, auc)
            flags = sorted({f for b in members for f in b["flags"]})
            note = "; ".join(sorted({b["note"] for b in members if b["note"]}))
            primary, how = "", ""
            if crystals:
                ref = auc if auc is not None else tgt
                # Crystallisation additives are not ligands. Anything else in
                # the channel is, so a ligand-free crystal is preferred when two
                # crystals are equally close to the AUC value.
                SOLVENT = {"GOL", "EPE", "PEG", "PG4", "ACT", "MRD", "TRS", "IPA",
                           "POL", "FMT", "CD", "12P", "P5R", "P8R", "HOH"}
                def score(c):
                    n = int(inv[c]["inner_helices"])
                    lig = len([x for x in inv[c]["nonpolymer_residues"].split(";")
                               if x and x.split(":")[0] not in SOLVENT])
                    return (abs(n - ref) if ref else 0, lig, c)
                primary = min(crystals, key=score)
                how = "crystal, A (AUC %s, inner helices %s%s)" % (
                    auc if auc is not None else "n/a",
                    "/".join("%s=%s" % (c, inv[c]["inner_helices"]) for c in crystals),
                    "; tie broken towards the ligand-free crystal" if len(crystals) > 1
                    and len({abs(int(inv[c]["inner_helices"]) - (ref or 0)) for c in crystals}) == 1
                    else "")
                if len(crystals) > 1:
                    flags.append("more than one crystal: " + ",".join(crystals))
            else:
                how = "model, A"
            out.append(dict(seq=seq, members=members, crystals=crystals, auc=auc,
                            target=tgt, primary=primary, how=how, flags=flags, note=note))

        COLLAPSED = {"8QAA", "8QAC", "7A1T"}
        def anti(name_or_seq):
            return "apCC" in name_or_seq or "EEKK" in name_or_seq
        for g in out:
            if g["primary"]:
                g["parent"] = ""; continue
            scp = len(g["seq"]) > 60
            want_anti = any(anti(b["name"]) for b in g["members"])
            cand = []
            for c in inv:
                if (len(cseq[c]) > 60) != scp:
                    continue
                if ("antiparallel" in inv[c]["inner_orientation"]) != want_anti:
                    continue
                cand.append(c)
            best = None
            for c in cand:
                n = int(inv[c]["inner_helices"])
                ident = difflib.SequenceMatcher(None, cseq[c], g["seq"], autojunk=False).ratio()
                sc = (abs(n - (g["target"] or 0)), c in COLLAPSED, -ident)
                if best is None or sc < best[0]:
                    best = (sc, c, n, ident)
            if best is None:
                g["parent"] = "(no template of the right orientation)"
                g["flags"].append("no crystal template of the right orientation")
            else:
                g["parent"] = "%s (inner %d, identity %.3f)" % (best[1], best[2], best[3])
                if best[2] != (g["target"] or best[2]):
                    g["flags"].append("template has %d helices, barrel wants %s"
                                      % (best[2], g["target"]))
                if best[1] in COLLAPSED:
                    g["flags"].append("template %s has a collapsed lumen" % best[1])
            g["orientation"] = "antiparallel" if want_anti else "parallel"

        # barrel_id, then write the table
        used = set(); fieldnames = ["barrel_id", "canonical_sequence", "length", "kind",
            "names", "sources", "csv_rows", "crystals", "primary_structure",
            "primary_basis", "model_parent", "orientation", "auc_oligomer", "target_oligomer",
            "inner_helices", "flags", "checks", "note"]
        table = []
        for g in out:
            if "orientation" not in g:
                g["orientation"] = ("antiparallel" if "antiparallel" in
                                    inv[g["primary"]]["inner_orientation"] else "parallel")
        for g in sorted(out, key=lambda g: (not g["crystals"], g["primary"] or g["members"][0]["name"])):
            if g["primary"]:
                bid = g["primary"]
            else:
                short = re.sub(r"[^A-Za-z0-9]+", "-", g["members"][0]["name"]).strip("-")
                bid = "model_" + short
            assert bid not in used, bid
            used.add(bid)
            table.append(dict(
                barrel_id=bid, canonical_sequence=g["seq"], length=len(g["seq"]),
                kind="single_chain_protein" if len(g["seq"]) > 60 else "peptide",
                names=" | ".join(sorted({b["name"] for b in g["members"]})),
                sources=" | ".join(sorted({b["src"] for b in g["members"]})),
                csv_rows=sum(b["n_rows"] for b in g["members"]),
                crystals=",".join(g["crystals"]),
                primary_structure=g["primary"] or "(to be built)",
                primary_basis=g["how"], model_parent=g["parent"],
                orientation=g["orientation"],
                auc_oligomer=g["auc"] if g["auc"] is not None else "",
                target_oligomer=g["target"] or "",
                inner_helices=inv[g["primary"]]["inner_helices"] if g["primary"] else "",
                flags="; ".join(g["flags"]), note=g["note"],
                checks=" || ".join(sorted({c for b in g["members"] for c in b["checks"]}))))
        outp = os.path.join(ROOT, "data", "barrels.csv")
        with open(outp, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=fieldnames); wr.writeheader(); wr.writerows(table)
        log.say("")
        log.say("written:", os.path.relpath(outp, ROOT), "|", len(table), "canonical barrels")
        log.say("  with a crystal:", sum(1 for t in table if t["crystals"]),
                "| to be built:", sum(1 for t in table if not t["crystals"]))
        log.say("  CSV rows covered:", sum(t["csv_rows"] for t in table), "of", len(rows))
        log.say("")
        log.say("MERGED NAMES (one barrel, more than one name):")
        for t in table:
            if " | " in t["names"]:
                log.say("  %-14s %s" % (t["barrel_id"], t["names"]))
        log.say("")
        log.say("EVERY CHECK THAT IS NOT CLEAN:")
        for t in table:
            bad = [c for c in t["checks"].split(" || ")
                   if "DIFF" in c or "CHECK" in c
                   or ("none matched" in c and t["crystals"])]
            if bad or t["flags"]:
                log.say("  %-14s %s" % (t["barrel_id"], t["names"][:60]))
                for c in bad:
                    log.say("        ", c)
                if t["flags"]:
                    log.say("         flags:", t["flags"])
    except Exception:
        log.say("ERROR in section 2:"); log.say(traceback.format_exc())
    finally:
        log.say("# ---- END OF SECTION 2 ----"); log.close()


MODELS = os.path.join(STRUCT, "models")
AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
       "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
       "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}
A3 = {v: k for k, v in AA3.items()}
GAMMA = ["CG", "CG1", "OG", "OG1", "SG", "CG2"]
CONTROLS = [("control_4PN9_from_4PNB", "4PN9", "4PNB"),
            ("control_7NFI_from_7NFF", "7NFI", "7NFF"),
            ("control_8QAE_from_8QAD", "8QAE", "8QAD")]

def kabsch(P, Q):
    pc, qc = P.mean(0), Q.mean(0)
    U, S, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, qc - R @ pc

def read_clean(code):
    st = gemmi.read_structure(os.path.join(RAW, "%s-assembly1.cif.gz" % code))
    st.setup_entities(); st.remove_alternative_conformations()
    st.remove_ligands_and_waters(); st.remove_hydrogens()
    return st

def ca_list(chain):
    out = []
    for r in chain:
        a = r.find_atom("CA", "*")
        if a is not None:
            out.append((r, np.array(a.pos.tolist())))
    return out

def helix_runs(xyz):
    """Index ranges of helical stretches, same rule as section 1."""
    n = len(xyz)
    if n < 10:
        return []
    brk = np.r_[np.linalg.norm(xyz[1:] - xyz[:-1], axis=1) > 4.2, True]
    d = lambda i, j: np.linalg.norm(xyz[j] - xyz[i])
    hel = np.zeros(n, bool)
    for k in range(2, n - 2):
        if brk[k-2:k+2].any():
            continue
        hel[k] = d(k-1, k+2) < 6.0 and d(k-2, k+1) < 6.0 and d(k-2, k+2) < 7.0
    runs, i = [], 0
    while i < n:
        if hel[i]:
            j = i
            while j + 1 < n and hel[j+1] and not brk[j]:
                j += 1
            runs.append((i, j)); i = j + 1
        else:
            i += 1
    out = []
    for i, j in runs:
        cuts, prev = [i], None
        for k in range(i + 4, j - 2):
            v = xyz[k:k+4].mean(0) - xyz[k-4:k].mean(0); v /= np.linalg.norm(v)
            if prev is not None and np.dot(v, prev) < 0.5:
                cuts.append(k); prev = None; continue
            prev = v
        cuts.append(j + 1)
        out += [(a, b - 1) for a, b in zip(cuts[:-1], cuts[1:]) if b - a >= 10]
    return out

def template_chain_residues(code):
    """Every residue of the single-chain template, in chain order."""
    st = read_clean(code)
    chains = [c for c in st[0] if sum(1 for r in c if r.name in AA3) >= 10]
    c = max(chains, key=lambda c: sum(1 for r in c if r.name in AA3))
    return [r for r in c]

def template_units(code, log):
    """[(label, [residues])] for the barrel the template provides. A peptide
    template gives whole chains, rebuilt from its most complete chain so every
    chain is identical. A single-chain template gives its lumen-lining helices."""
    st = read_clean(code)
    chains = [c for c in st[0] if sum(1 for r in c if r.name in AA3) >= 10]
    peptide = max(sum(1 for r in c if r.name in AA3) for c in chains) <= 60
    if peptide:
        def score(c):
            return (sum(1 for r in c if r.name in AA3), any(r.name == "ACE" for r in c))
        ref = max(chains, key=score)
        rref = {r.seqid.num: r for r in ref}
        units = []
        for c in chains:
            pairs = []
            for r in c:
                q = rref.get(r.seqid.num)
                if q is None or q.name != r.name:
                    continue
                a1, a2 = q.find_atom("CA", "*"), r.find_atom("CA", "*")
                if a1 and a2:
                    pairs.append((a1.pos.tolist(), a2.pos.tolist()))
            if len(pairs) < 8:
                continue
            R, t = kabsch(np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs]))
            # Each chain keeps its own coordinates. Only residues this chain is
            # missing are filled in from the most complete chain, moved onto
            # this position. Those filled residues are marked, so they are
            # rebuilt and left free to move later.
            # The whole ring is rebuilt from the most complete chain, moved onto
            # each position. Mixing a chain's own coordinates with filled-in
            # ones was tried and rejected: it leaves bad junctions where the two
            # meet. Residues this chain did not itself provide are marked, so
            # they are given a fresh rotamer and left free to move.
            own = {r.seqid.num for r in c if r.name == (ref[[x.seqid.num for x in ref].index(r.seqid.num)].name
                   if r.seqid.num in [x.seqid.num for x in ref] else None)}
            copy, filled = [], set()
            for r in ref:
                nr = gemmi.Residue(); nr.name = r.name; nr.seqid = r.seqid; nr.het_flag = "A"
                for a in r:
                    na = gemmi.Atom(); na.name = a.name; na.element = a.element; na.occ = 1.0
                    v = R @ np.array(a.pos.tolist()) + t
                    na.pos = gemmi.Position(*v); nr.add_atom(na)
                copy.append(nr)
                if r.seqid.num not in own:
                    filled.add(r.seqid.num)
            units.append((c.name, copy, filled))
        nfill = sum(len(u[2]) for u in units)
        log.say("      template %s: ring of %d rebuilt from chain %s, %d residues that "
                "the other chains did not provide themselves"
                % (code, len(units), ref.name, nfill))
        return units
    allh = []
    for c in chains:
        cas = ca_list(c)
        xyz = np.array([p[1] for p in cas])
        for a, b in helix_runs(xyz):
            allh.append((c.name, [cas[i][0] for i in range(a, b + 1)], xyz[a:b + 1]))
    T = np.zeros((3, 3))
    for _, _, h in allh:
        dv = h[-4:].mean(0) - h[:4].mean(0); dv /= np.linalg.norm(dv); T += np.outer(dv, dv)
    axis = np.linalg.eigh(T)[1][:, -1]
    c0 = np.vstack([h for _, _, h in allh]).mean(0)
    cosv = []
    for _, _, h in allh:
        dv = h[-4:].mean(0) - h[:4].mean(0); dv /= np.linalg.norm(dv)
        cosv.append(float(np.dot(dv, axis)))
    inner = list(range(len(allh)))
    for _ in range(2):
        rad = []
        for i in range(len(allh)):
            cc = allh[i][2].mean(0) - c0
            rad.append(float(np.linalg.norm(cc - np.dot(cc, axis) * axis)))
        rs = sorted(rad); gaps = [b - a for a, b in zip(rs[:-1], rs[1:])]
        if gaps and max(gaps) > 3.0:
            cut = rs[int(np.argmax(gaps))]
            cand = [i for i, r in enumerate(rad) if r <= cut]
            outer = [i for i in range(len(allh)) if i not in cand]
            if len({cosv[i] > 0 for i in outer}) == 1:
                inner = cand
        c0 = np.vstack([allh[i][2] for i in inner]).mean(0)
    units = [(allh[i][0] + str(i), allh[i][1], set()) for i in sorted(inner)]
    log.say("      template %s: single chain, %d of %d helices line the lumen (%s residues)"
            % (code, len(units), len(allh), ",".join(str(len(u[1])) for u in units)))
    return units

def nw_align(a, b, match=2.0, mismatch=-1.0, gap=-2.0):
    """Needleman-Wunsch. Returns a list the length of a, holding for each
    position in a the aligned index in b, or None where a is aligned to a gap.
    Used to place a template chain's residues on a design sequence, which the
    earlier greedy window search did badly when helix lengths differ."""
    n, m = len(a), len(b)
    S = np.zeros((n + 1, m + 1)); P = np.zeros((n + 1, m + 1), dtype=np.int8)
    S[0, 1:] = gap * np.arange(1, m + 1); P[0, 1:] = 2
    S[1:, 0] = gap * np.arange(1, n + 1); P[1:, 0] = 1
    bb = np.frombuffer(b.encode(), dtype=np.uint8)
    for i in range(1, n + 1):
        sc = np.where(bb == ord(a[i - 1]), match, mismatch)
        for j in range(1, m + 1):
            d = S[i - 1, j - 1] + sc[j - 1]
            u = S[i - 1, j] + gap
            l = S[i, j - 1] + gap
            if d >= u and d >= l:
                S[i, j] = d; P[i, j] = 0
            elif u >= l:
                S[i, j] = u; P[i, j] = 1
            else:
                S[i, j] = l; P[i, j] = 2
    out = [None] * n
    i, j = n, m
    while i > 0 or j > 0:
        p = P[i, j]
        if p == 0:
            out[i - 1] = j - 1; i -= 1; j -= 1
        elif p == 1:
            i -= 1
        else:
            j -= 1
    return out

def best_window(target, probe, start):
    """Highest-identity window of len(probe) in target, at or after start."""
    best = (-1, start)
    for i in range(start, max(start + 1, len(target) - len(probe) + 1)):
        ident = sum(1 for a, b in zip(target[i:i + len(probe)], probe) if a == b)
        if ident > best[0]:
            best = (ident, i)
    return best[1], best[0] / len(probe)

def dihedral(p0, p1, p2, p3):
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1n) * b1n
    w = b2 - np.dot(b2, b1n) * b1n
    return np.degrees(np.arctan2(np.dot(np.cross(b1n, v), w), np.dot(v, w)))

def set_chi1(topology, pos, targets, rng):
    """Turn every rebuilt side chain to a randomly chosen staggered chi1."""
    changed = 0
    for res in topology.residues():
        if (res.chain.id, res.id) not in targets:
            continue
        at = {a.name: a.index for a in res.atoms()}
        g = next((n for n in GAMMA if n in at), None)
        if g is None or not {"CB", "N", "CA"} <= set(at):
            continue
        N, CA, CB, G = (pos[at[x]] for x in ("N", "CA", "CB", g))
        ang = np.radians(float(rng.choice([-60.0, 180.0, 60.0])) - dihedral(N, CA, CB, G))
        k = (CB - CA) / np.linalg.norm(CB - CA)
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        R = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)
        for a in res.atoms():
            if a.name in ("N", "CA", "C", "O", "OXT", "CB") or a.element.symbol == "H":
                continue
            pos[a.index] = R @ (pos[a.index] - CB) + CB
        changed += 1
    return changed

def openmm_vec(p):
    from openmm import Vec3
    return Vec3(float(p[0]), float(p[1]), float(p[2]))

def build_one(bid, target_seq, template, kind, log, seeds=(1, 2, 3)):
    """Build one barrel. Returns a report dict, or None if it could not be built."""
    import tempfile
    from pdbfixer import PDBFixer
    from openmm import app, unit, Platform, LangevinMiddleIntegrator
    t_start = time.time()
    units = template_units(template, log)
    if not units:
        log.say("      FAILED: no template units"); return None
    chain_ids = [chr(ord("A") + i) for i in range(len(units))]
    plans, idents = [], []
    if kind == "peptide":
        tseq = "".join(AA3[r.name] for r in units[0][1] if r.name in AA3)
        # a template chain can be short of a residue or two at either end, so
        # the template is aligned into the target sequence instead of assumed
        # to start at residue 1
        off, ident = best_window(target_seq, tseq, 0)
        if len(tseq) > len(target_seq) or ident < 0.5:
            log.say("      FAILED: template %d residues, target %d, identity %.0f%%"
                    % (len(tseq), len(target_seq), ident * 100))
            return None
        if len(tseq) != len(target_seq):
            log.say("      template covers residues %d-%d of the %d-residue peptide"
                    % (off + 1, off + len(tseq), len(target_seq)))
        for _ in units:
            plans.append((tseq, target_seq[off:off + len(tseq)], off))
            idents.append(ident)
    else:
        # the whole template chain is aligned to the design sequence once, and
        # each lumen-lining helix is then read off that alignment
        chain_res = template_chain_residues(template)
        full = "".join(AA3[r.name] for r in chain_res if r.name in AA3)
        amap = nw_align(full, target_seq)
        index_of = {r.seqid.num: k for k, r in enumerate([r for r in chain_res if r.name in AA3])}
        for lbl, res, _f in units:
            tseq, qseq, first = "", "", None
            for r in res:
                if r.name not in AA3:
                    continue
                k = index_of.get(r.seqid.num)
                j = amap[k] if k is not None else None
                tseq += AA3[r.name]
                qseq += target_seq[j] if j is not None else AA3[r.name]
                if first is None and j is not None:
                    first = j
            plans.append((tseq, qseq, first if first is not None else 0))
            idents.append(sum(1 for x, y in zip(tseq, qseq) if x == y) / max(1, len(tseq)))
        log.say("      helix mapping: " + ", ".join(
            "%s->%d (%.0f%%)" % (u[0], p[2] + 1, i * 100) for u, p, i in zip(units, plans, idents)))
        if min(idents) < 0.45:
            log.say("      WARNING: a helix matched the design sequence poorly (%.0f%%)"
                    % (min(idents) * 100))
    st = gemmi.Structure(); st.add_model(gemmi.Model("1")); mo = st[0]
    filled_by_chain = {}
    for cid, (lbl, res, filled) in zip(chain_ids, units):
        ch = gemmi.Chain(cid); n = 0
        filled_by_chain[cid] = set()
        for r in res:
            # The acetyl and amide caps are dropped. They sit at the mouth of
            # the channel, they are present on only some chains of some
            # crystals, and keeping them makes the chain ends inconsistent
            # between templates. Every model therefore has free termini.
            if r.name not in AA3:
                continue
            nr = gemmi.Residue(); nr.name = r.name
            n += 1
            if r.seqid.num in filled:
                filled_by_chain[cid].add(str(n))
            nr.seqid = gemmi.SeqId(n, " ")
            nr.het_flag = "A"
            for a in r:
                na = gemmi.Atom(); na.name = a.name; na.element = a.element
                na.pos = a.pos; na.occ = 1.0; nr.add_atom(na)
            ch.add_residue(nr)
        mo.add_chain(ch)
    st.setup_entities()
    tmp = tempfile.NamedTemporaryFile(suffix=".pdb", delete=False)
    st.write_pdb(tmp.name)
    muts, targets = {}, set()
    for cid, (tseq, qseq, _) in zip(chain_ids, plans):
        muts[cid] = ["%s-%d-%s" % (A3[a], i + 1, A3[b])
                     for i, (a, b) in enumerate(zip(tseq, qseq)) if a != b]
        for i, (a, b) in enumerate(zip(tseq, qseq)):
            if a != b:
                targets.add((cid, str(i + 1)))
    nmut = sum(len(v) for v in muts.values())
    log.say("      %d chains, %d mutations, mean identity %.0f%%"
            % (len(units), nmut, 100 * sum(idents) / len(idents)))
    results, sim = [], None
    for seed in seeds:
        fx = PDBFixer(tmp.name)
        for cid in chain_ids:
            if muts[cid]:
                fx.applyMutations(muts[cid], cid)
        fx.findMissingResidues(); fx.missingResidues = {}
        fx.findMissingAtoms()
        # Crystal chains carry disordered side chains with atoms missing. Those
        # atoms are rebuilt here too, so they are treated exactly like a mutated
        # side chain: given a random chi1 and left free to move.
        rebuilt = set(targets) | {(r.chain.id, r.id) for r in fx.missingAtoms} \
            | {(cid, rn) for cid, rns in filled_by_chain.items() for rn in rns}
        fx.addMissingAtoms(seed=seed)
        pos = np.array([[v.x, v.y, v.z] for v in fx.positions.value_in_unit(unit.nanometer)])
        nrot = set_chi1(fx.topology, pos, rebuilt, np.random.default_rng(seed))
        fx.positions = unit.Quantity([openmm_vec(p) for p in pos], unit.nanometer)
        fx.addMissingHydrogens(7.4)
        if sim is None or sim.topology.getNumAtoms() != fx.topology.getNumAtoms():
            ff = app.ForceField("amber14-all.xml", "implicit/gbn2.xml")
            system = ff.createSystem(fx.topology, nonbondedMethod=app.CutoffNonPeriodic,
                                     nonbondedCutoff=1.2 * unit.nanometer, constraints=None)
            # Everything the crystal already provides is held fixed. Only the
            # side chains this script rebuilt are free to move, so the model
            # keeps the crystal's own packing wherever the sequence is unchanged
            # and the minimisation has few degrees of freedom to settle.
            mobile = set()
            for res in fx.topology.residues():
                if (res.chain.id, res.id) not in rebuilt:
                    continue
                for a in res.atoms():
                    if a.name not in ("N", "CA", "C", "O", "OXT"):
                        mobile.add(a.index)
            for a in fx.topology.atoms():
                if a.index not in mobile:
                    system.setParticleMass(a.index, 0.0)
            log.say("      %d of %d atoms free to move" % (len(mobile), fx.topology.getNumAtoms()))
            sim = app.Simulation(fx.topology, system,
                                 LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond,
                                                          0.002 * unit.picoseconds),
                                 Platform.getPlatformByName("CPU"), {"Threads": "2"})
        sim.context.setPositions(fx.positions)
        sim.minimizeEnergy(tolerance=5 * unit.kilojoule_per_mole / unit.nanometer,
                           maxIterations=600)
        state = sim.context.getState(getEnergy=True, getPositions=True)
        e = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        results.append((e, seed, state.getPositions(), fx.topology, nrot))
        log.say("      seed %d: %d rebuilt side chains turned, E = %.0f kJ/mol (%.0f s so far)"
                % (seed, nrot, e, time.time() - t_start))
    results.sort(key=lambda r: r[0])
    e, seed, positions, topo, _ = results[0]
    os.makedirs(MODELS, exist_ok=True)
    outp = os.path.join(MODELS, bid + ".pdb")
    with open(outp, "w") as f:
        app.PDBFile.writeFile(topo, positions, f, keepIds=True)
    os.unlink(tmp.name)
    spread = max(r[0] for r in results) - min(r[0] for r in results)
    log.say("      kept seed %d, E = %.0f kJ/mol, spread over seeds %.0f kJ/mol -> %s"
            % (seed, e, spread, os.path.basename(outp)))
    return dict(barrel_id=bid, template=template, kind=kind, chains=len(units),
                mutations=nmut, mean_identity=round(sum(idents) / len(idents), 3),
                kept_seed=seed, energy_kJ_per_mol=round(e, 1),
                energy_spread_kJ_per_mol=round(spread, 1),
                energies=" ".join("%d:%.0f" % (r[1], r[0]) for r in sorted(results, key=lambda r: r[1])),
                seconds=round(time.time() - t_start), file=os.path.basename(outp))

def section3(limit=None):
    log = Log("build_barrel_table_section3_models.txt")
    try:
        log.say("")
        log.say("# ---- SECTION 3: build the missing barrels ----")
        log.say("run at", datetime.datetime.now().isoformat(timespec="seconds"))
        import openmm
        log.say("openmm", openmm.__version__, "| gemmi", gemmi.__version__,
                "| numpy", np.__version__)
        table = list(csv.DictReader(open(os.path.join(ROOT, "data", "barrels.csv"), encoding="utf-8")))
        bysid = {t["barrel_id"]: t for t in table}
        jobs = [(t["barrel_id"], t["canonical_sequence"], t["model_parent"].split()[0],
                 "peptide" if t["kind"] == "peptide" else "core", t["names"])
                for t in table if not t["crystals"]]
        for bid, tgt, tmpl in CONTROLS:
            t = bysid[tgt]
            jobs.append((bid, t["canonical_sequence"], tmpl,
                         "peptide" if t["kind"] == "peptide" else "core",
                         "CONTROL: " + t["names"]))
        os.makedirs(MODELS, exist_ok=True)
        done = {f[:-4] for f in os.listdir(MODELS) if f.endswith(".pdb")}
        todo = [j for j in jobs if j[0] not in done]
        log.say("barrels to build: %d | already built: %d | this run: %s"
                % (len(todo), len(done), limit or "all"))
        repp = os.path.join(STRUCT, "model_report.csv")
        rows = list(csv.DictReader(open(repp, encoding="utf-8"))) if os.path.exists(repp) else []
        for k, (bid, seq, tmpl, kind, names) in enumerate(todo):
            if limit and k >= limit:
                break
            log.say("")
            log.say("[%d/%d] %s  <- %s  (%s)" % (k + 1, len(todo), bid, tmpl, names[:50]))
            try:
                rep = build_one(bid, seq, tmpl, kind, log)
            except Exception:
                log.say("      ERROR:"); log.say(traceback.format_exc()); rep = None
            if rep:
                rows = [r for r in rows if r["barrel_id"] != bid] + [rep]
                with open(repp, "w", newline="", encoding="utf-8") as f:
                    wr = csv.DictWriter(f, fieldnames=list(rep.keys()))
                    wr.writeheader(); wr.writerows(rows)
        log.say("")
        log.say("models now in %s: %d" % (os.path.relpath(MODELS, ROOT),
                len([f for f in os.listdir(MODELS) if f.endswith('.pdb')])))
    except Exception:
        log.say("ERROR in section 3:"); log.say(traceback.format_exc())
    finally:
        log.say("# ---- END OF SECTION 3 ----"); log.close()


# ===========================================================================
# Section 4  Repair pass over the built models.
# Added 2026-11-01, before any lumen radius or docking score was computed.
# Reason: a rebuilt side chain can land in a rotamer that local minimisation
# cannot leave, which showed up as tyrosine rings 1.9 A from a backbone
# carbonyl. This pass finds every rebuilt side chain still in a close contact,
# scans its chi1 and chi2 angles, keeps the best by energy, and minimises
# again. It changes no backbone atom and no crystal side chain.
# ===========================================================================

CLASH = 2.35          # heavy-atom separation (A) counted as a close contact
CHI1 = [-60.0, 180.0, 60.0]
CHI2 = [-90.0, -30.0, 30.0, 90.0, 180.0]

def _adjacency(topology):
    adj = {}
    for b in topology.bonds():
        adj.setdefault(b[0].index, set()).add(b[1].index)
        adj.setdefault(b[1].index, set()).add(b[0].index)
    return adj

def _subtree(adj, keep, move):
    """Atom indices reachable from `move` without passing back through `keep`."""
    seen, stack = {keep, move}, [move]
    out = {move}
    while stack:
        x = stack.pop()
        for y in adj.get(x, ()):
            if y not in seen:
                seen.add(y); out.add(y); stack.append(y)
    out.discard(keep)
    return out

def _rotate(pos, idx, p, q, angle_deg):
    ang = np.radians(angle_deg)
    k = pos[q] - pos[p]; k /= np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)
    for i in idx:
        pos[i] = R @ (pos[i] - pos[q]) + pos[q]

def _close_contacts(pos, atoms, adj, cutoff=CLASH):
    from scipy.spatial import cKDTree
    heavy = [a.index for a in atoms if a.element.symbol != "H"]
    P = pos[heavy] * 10.0
    tree = cKDTree(P)
    out = []
    for i, j in tree.query_pairs(cutoff):
        a, b = heavy[i], heavy[j]
        seen, front = {a}, {a}
        near = False
        for _ in range(3):
            front = {y for x in front for y in adj.get(x, ())} - seen
            if b in front:
                near = True; break
            seen |= front
        if not near:
            out.append((float(np.linalg.norm(P[i] - P[j])), a, b))
    return sorted(out)

def section4():
    log = Log("build_barrel_table_section4_repair.txt")
    try:
        from openmm import app, unit, Platform, LangevinMiddleIntegrator
        log.say("")
        log.say("# ---- SECTION 4: repair clashing rebuilt side chains ----")
        log.say("run at", datetime.datetime.now().isoformat(timespec="seconds"))
        ff = app.ForceField("amber14-all.xml", "implicit/gbn2.xml")
        rows = []
        for f in sorted(glob.glob(os.path.join(MODELS, "*.pdb"))):
            name = os.path.basename(f)[:-4]
            pdb = app.PDBFile(f)
            topo = pdb.topology
            atoms = list(topo.atoms())
            adj = _adjacency(topo)
            pos = np.array([[v.x, v.y, v.z] for v in pdb.positions.value_in_unit(unit.nanometer)])
            before = _close_contacts(pos, atoms, adj)
            if not before:
                log.say("%-48s clean" % name)
                rows.append(dict(barrel_id=name, contacts_before=0, contacts_after=0,
                                 worst_before="", worst_after="", residues_repaired=0))
                continue
            system = ff.createSystem(topo, nonbondedMethod=app.CutoffNonPeriodic,
                                     nonbondedCutoff=1.2 * unit.nanometer, constraints=None)
            sim = app.Simulation(topo, system,
                                 LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond,
                                                          0.002 * unit.picoseconds),
                                 Platform.getPlatformByName("CPU"), {"Threads": "2"})
            def energy(p):
                sim.context.setPositions(unit.Quantity([openmm_vec(x) for x in p], unit.nanometer))
                return sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(
                    unit.kilojoule_per_mole)
            log.say("%-48s %d contacts under %.2f A, worst %.2f"
                    % (name, len(before), CLASH, before[0][0]))
            repaired = set()
            for rnd in range(3):
                contacts = _close_contacts(pos, atoms, adj)
                if not contacts:
                    break
                bad = []
                for d, a, b in contacts:
                    for x in (a, b):
                        res = atoms[x].residue
                        if atoms[x].name not in ("N", "CA", "C", "O", "OXT") and res not in bad:
                            bad.append(res)
                for res in bad:
                    at = {a.name: a.index for a in res.atoms()}
                    if "CB" not in at or "CA" not in at:
                        continue
                    g = next((n for n in GAMMA if n in at), None)
                    if g is None:
                        continue
                    sc1 = _subtree(adj, at["CA"], at["CB"]) - {at["CB"]}
                    sc2 = _subtree(adj, at["CB"], at[g]) - {at[g]}
                    best = (energy(pos), pos.copy())
                    for a1 in CHI1:
                        p1 = pos.copy(); _rotate(p1, sc1, at["CA"], at["CB"], a1)
                        for a2 in ([0.0] + CHI2 if len(sc2) > 1 else [0.0]):
                            p2 = p1.copy()
                            if a2:
                                _rotate(p2, sc2, at["CB"], at[g], a2)
                            e = energy(p2)
                            if e < best[0]:
                                best = (e, p2)
                    if not np.allclose(best[1], pos):
                        pos = best[1]; repaired.add((res.chain.id, res.id, res.name))
                mobile = set()
                for res in bad:
                    for a in res.atoms():
                        if a.name not in ("N", "CA", "C", "O", "OXT"):
                            mobile.add(a.index)
                sys2 = ff.createSystem(topo, nonbondedMethod=app.CutoffNonPeriodic,
                                       nonbondedCutoff=1.2 * unit.nanometer, constraints=None)
                for a in atoms:
                    if a.index not in mobile:
                        sys2.setParticleMass(a.index, 0.0)
                s2 = app.Simulation(topo, sys2,
                                    LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond,
                                                             0.002 * unit.picoseconds),
                                    Platform.getPlatformByName("CPU"), {"Threads": "2"})
                s2.context.setPositions(unit.Quantity([openmm_vec(x) for x in pos], unit.nanometer))
                s2.minimizeEnergy(tolerance=5 * unit.kilojoule_per_mole / unit.nanometer,
                                  maxIterations=400)
                pos = np.array([[v.x, v.y, v.z] for v in s2.context.getState(
                    getPositions=True).getPositions().value_in_unit(unit.nanometer)])
                log.say("      round %d: %d side chains looked at, worst contact now %.2f A"
                        % (rnd + 1, len(bad),
                           (_close_contacts(pos, atoms, adj) or [(9.99,)])[0][0]))
            after = _close_contacts(pos, atoms, adj)
            with open(f, "w") as fh:
                app.PDBFile.writeFile(topo, unit.Quantity(
                    [openmm_vec(x) for x in pos], unit.nanometer), fh, keepIds=True)
            log.say("      repaired %d side chains | contacts %d -> %d | worst %.2f -> %.2f A"
                    % (len(repaired), len(before), len(after), before[0][0],
                       after[0][0] if after else 9.99))
            rows.append(dict(barrel_id=name, contacts_before=len(before), contacts_after=len(after),
                             worst_before=round(before[0][0], 2),
                             worst_after=round(after[0][0], 2) if after else "",
                             residues_repaired=len(repaired)))
        outp = os.path.join(STRUCT, "model_repair_report.csv")
        with open(outp, "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
        worst = max((r["worst_after"] for r in rows if r["worst_after"]), default="")
        log.say("")
        log.say("repair report written: %s" % os.path.relpath(outp, ROOT))
        log.say("models still holding a contact under %.2f A: %d of %d"
                % (CLASH, sum(1 for r in rows if r["contacts_after"]), len(rows)))
    except Exception:
        log.say("ERROR in section 4:"); log.say(traceback.format_exc())
    finally:
        log.say("# ---- END OF SECTION 4 ----"); log.close()


def section5():
    log = Log("build_barrel_table_section5_barrel_id.txt")
    try:
        import shutil
        log.say("")
        log.say("# ---- SECTION 5: barrel_id into the case table ----")
        log.say("run at", datetime.datetime.now().isoformat(timespec="seconds"))
        table = list(csv.DictReader(open(os.path.join(ROOT, "data", "barrels.csv"),
                                         encoding="utf-8")))
        byname = {}
        for t in table:
            for nm in t["names"].split(" | "):
                if nm in byname and byname[nm] != t["barrel_id"]:
                    raise SystemExit("name %r maps to %s and %s" % (nm, byname[nm], t["barrel_id"]))
                byname[nm] = t["barrel_id"]
        log.say("barrels: %d | distinct names: %d" % (len(table), len(byname)))
        raw = open(CSV_CASES, "rb").read()
        crlf = b"\r\n" in raw
        bom = raw.startswith(b"\xef\xbb\xbf")
        log.say("case table: CRLF %s | byte order mark %s" % (crlf, bom))
        bak = CSV_CASES.replace(".csv", "_backup_preB1_%s.csv"
                                % datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
        shutil.copy2(CSV_CASES, bak)
        log.say("backup written:", os.path.basename(bak))
        with open(CSV_CASES, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
        header = rows[0]
        if "barrel_id" in header:
            log.say("barrel_id column already present, nothing to do"); return
        at = header.index("pdb_id") + 1
        header.insert(at, "barrel_id")
        missing = []
        for r in rows[1:]:
            bid = byname.get(r[0])
            if bid is None:
                missing.append(r[0])
                bid = ""
            r.insert(at, bid)
        if missing:
            raise SystemExit("no barrel_id for: %s" % sorted(set(missing)))
        with open(CSV_CASES, "w", newline="", encoding="utf-8-sig" if bom else "utf-8") as f:
            csv.writer(f, lineterminator="\r\n" if crlf else "\n").writerows(rows)
        log.say("rows written: %d (excluding the header)" % (len(rows) - 1))
        from collections import Counter
        c = Counter(r[at] for r in rows[1:])
        log.say("distinct barrel_id values in the case table: %d" % len(c))
        log.say("the ten barrels carrying the most rows:")
        for bid, n in c.most_common(10):
            nm = next(t["names"] for t in table if t["barrel_id"] == bid)
            log.say("   %-14s %2d rows   %s" % (bid, n, nm[:60]))
        built = sum(1 for t in table if not t["crystals"])
        log.say("")
        log.say("barrels with a crystal: %d | built as models: %d"
                % (len(table) - built, built))
    except Exception:
        log.say("ERROR in section 5:"); log.say(traceback.format_exc())
    finally:
        log.say("# ---- END OF SECTION 5 ----"); log.close()


if __name__ == "__main__":
    # usage: 06_barrel_structures.py [1] [2] [3] [--limit N]
    args = sys.argv[1:]
    limit = None
    if "--limit" in args:
        i = args.index("--limit"); limit = int(args[i + 1]); args = args[:i] + args[i + 2:]
    which = args or ["1", "2"]
    if "1" in which:
        section1()
    if "2" in which:
        section2()
    if "3" in which:
        section3(limit=limit)
    if "4" in which:
        section4()
    if "5" in which:
        section5()
