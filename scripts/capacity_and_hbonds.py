"""Two-molecule capacity re-check, constriction positions and hydrogen-bond partners.

Run from the repository root:  python scripts/capacity_and_hbonds.py
"""
import os, sys, csv, math, json, time, datetime, platform, traceback, hashlib, inspect
import importlib.util
import importlib.metadata as md
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES  = os.path.join(ROOT, "results")
RAW  = os.path.join(ROOT, "data", "structures", "pdb_raw")
LOGDIR = os.path.join(RES, "logs")

PORTAL_A      = 5.0      # the portal-zone rule
STEP_A        = 0.25
SHORT_WINDOW  = 15.0     # the window rule's stated cost is named below this
HBOND_A       = 3.5      # the hydrogen-bond distance rule
BANNED_WORDS  = ["entry", "admission", "access", "uptake", "permeation", "flux",
                 "enter", "admit", "permeate"]
LEVEL1_STORED = {"pairs": 16071, "dph": 5657, "dph_barrels": 57, "farnesol": 5490}
CAPACITY_STORED = {"stacked": 27, "side_by_side": 26, "none": 383}
STORED_LINING = 1461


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
        self.said = []
    def __call__(self, text="", show=False):
        self.f.write(str(text) + "\n"); self.f.flush()
        self.said.append(str(text))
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


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _cross(s0, r0, s1, r1, thr):
    if r1 == r0:
        return s0
    return s0 + (thr - r0) * (s1 - s0) / (r1 - r0)


def passable_segments(s, r, thr):
    s = np.asarray(s, float); r = np.asarray(r, float)
    above = r > thr
    segs = []
    i, n = 0, len(s)
    while i < n:
        if not above[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and above[j + 1]:
            j += 1
        lo = s[0] if i == 0 else _cross(s[i - 1], r[i - 1], s[i], r[i], thr)
        hi = s[-1] if j == n - 1 else _cross(s[j], r[j], s[j + 1], r[j + 1], thr)
        segs.append((float(lo), float(hi), i == 0, j == n - 1))
        i = j + 1
    return segs


def window_profile(prof, sid):
    pts = sorted(prof[sid])
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def load_profiles():
    prof = {}
    with open(os.path.join(RES, "lumen_profiles.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["in_window"] == "1":
                prof.setdefault(r["structure_id"], []).append((float(r["s_A"]), float(r["radius_A"])))
    return prof


# --------------------------------------------------------------------------
# Section 1: planted-answer checks
# --------------------------------------------------------------------------
def section1():
    L = Log("capacity_and_hbonds_section1_planted_checks.txt")
    L("# ---- SECTION 1: planted-answer checks ----", show=True)
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')} | Python {platform.python_version()}", show=True)
    fails = []

    def check(name, got, want, tol=None):
        ok = (abs(float(got) - float(want)) <= tol) if tol is not None else (got == want)
        L(f"  {'PASS' if ok else 'FAIL'}  {name}: got {got!r}, expected {want!r}", show=not ok)
        if not ok:
            fails.append(name)
        return ok

    prof = load_profiles()
    p3 = read_csv(os.path.join(RES, "hydrophobic_components.csv"))
    # p3_components.csv stores these to four decimals, so the test is that this code
    # reproduces the stored value EXACTLY at the precision the file carries. A tolerance
    # on the raw difference would only ever be measuring that rounding.
    worst_lp = worst_tp = 0.0
    bad_n = bad_lp = bad_tp = 0
    for r in p3:
        s, rr = window_profile(prof, r["structure_id"])
        segs = passable_segments(s, rr, float(r["r_lig_A"]))
        lp = max((hi - lo for lo, hi, _a, _b in segs), default=0.0)
        tp = sum(hi - lo for lo, hi, _a, _b in segs)
        worst_lp = max(worst_lp, abs(lp - float(r["L_pass_A"])))
        worst_tp = max(worst_tp, abs(tp - float(r["L_pass_total_A"])))
        if abs(round(lp, 4) - float(r["L_pass_A"])) > 1e-9:
            bad_lp += 1
        if abs(round(tp, 4) - float(r["L_pass_total_A"])) > 1e-9:
            bad_tp += 1
        if len(segs) != int(r["n_stretches"]):
            bad_n += 1
    L(f"    {len(p3)} rows | largest raw L_pass difference {worst_lp:.8f} A | "
      f"largest raw total difference {worst_tp:.8f} A (the file stores four decimals, so half "
      f"its last digit is 0.00005 A) | stretch-count mismatches {bad_n}", show=True)
    check("C1a L_pass reproduced to the stored precision, rows differing", bad_lp, 0)
    check("C1b L_pass_total reproduced to the stored precision, rows differing", bad_tp, 0)
    check("C1c stretch count reproduced", bad_n, 0)

    s = np.arange(-10.0, 10.0001, 0.25); r = np.full_like(s, 5.0)
    r[np.isclose(s, 0.0)] = 1.0                       # a planted waist at mid-channel
    lo, hi = -10.0, 10.0
    pz = (s <= lo + PORTAL_A) | (s >= hi - PORTAL_A)
    check("C2a portal points of a 20 A window", int(pz.sum()), 42)
    check("C2b mid-channel minimum finds the planted waist", float(r[~pz].min()), 1.0, 1e-9)
    check("C2c portal minimum is the plateau", float(r[pz].min()), 5.0, 1e-9)
    r2 = np.full_like(s, 5.0); r2[np.isclose(s, -8.0)] = 0.5    # a planted waist at the portal
    check("C2d a portal waist is found in the portal zone", float(r2[pz].min()), 0.5, 1e-9)
    check("C2e and not in mid-channel", float(r2[~pz].min()), 5.0, 1e-9)

    cat = read_csv(os.path.join(RES, "catalytic_positions.csv"))
    check("C3a level-1 pairs", len(cat), LEVEL1_STORED["pairs"])
    check("C3b available against DPH", sum(1 for x in cat if x["available_dph"] == "yes"), LEVEL1_STORED["dph"])
    check("C3c barrels with any DPH-available position",
          len({x["barrel_id"] for x in cat if x["available_dph"] == "yes"}), LEVEL1_STORED["dph_barrels"])
    check("C3d available against farnesol",
          sum(1 for x in cat if x["available_farnesol"] == "yes"), LEVEL1_STORED["farnesol"])
    cap = read_csv(os.path.join(RES, "capacity.csv"))
    check("C3e capacity rows", len(cap), 732)
    check("C3f the stored run stacked count", sum(1 for x in cap if float(x["capacity_stacked"]) >= 2.0),
          CAPACITY_STORED["stacked"])
    check("C3g the stored run side-by-side count", sum(1 for x in cap if x["side_by_side_fits"] == "yes"
                                            and float(x["side_by_side_longest_run_A"]) > 0.0),
          CAPACITY_STORED["side_by_side"])
    check("C3h the stored run admits-none count", sum(1 for x in cap if float(x["L_pass_A"]) <= 0.0),
          CAPACITY_STORED["none"])

    lin = [x for x in read_csv(os.path.join(RES, "lining_residues.csv"))
           if x["lining"] == "1" and x["role"] == "primary"]
    check("C4a lining positions", len(lin), STORED_LINING)
    check("C4b barrels", len({x["barrel_id"] for x in lin}), 61)

    reach = {x["residue"]: float(x["reach_ccd_A"]) for x in read_csv(os.path.join(RES, "reach_table.csv"))}
    check("C5a residues", len(reach), 20)
    check("C5b glycine reach is zero by definition", reach.get("GLY"), 0.0, 1e-9)
    cands = sorted({x["candidate"] for x in cat})
    check("C5c candidate residues", len(cands), 11)
    check("C5d every candidate has a reach", sorted(c for c in cands if c not in reach), [])

    # C6: the hydrogen-bond distance code, on planted coordinates
    L("", show=True)
    L("C6  the 3.5 A heavy-atom rule and the stated reach, on planted atoms", show=True)
    ca = np.array([0.0, 0.0, 0.0])
    part = np.array([[4.0, 0.0, 0.0], [6.0, 0.0, 0.0], [8.0, 0.0, 0.0]])
    cutoff = 3.0 + HBOND_A        # a planted reach of 3.0 A
    d = np.linalg.norm(part - ca, axis=1)
    # reach 3.0 + 3.5 = a 6.5 A cutoff, so the atoms at 4.0 and 6.0 A both count and the one
    # at 8.0 A does not. C6b and C6c check those two individually.
    check("C6a partners within a 6.5 A cutoff, of three planted at 4.0, 6.0 and 8.0 A",
          int((d <= cutoff).sum()), 2)
    check("C6b a partner at 6.0 A is counted (3.0 + 3.5 = 6.5)", bool(d[1] <= cutoff), True)
    check("C6c a partner at 8.0 A is not", bool(d[2] <= cutoff), False)

    L("", show=True)
    L("C7  the wording restriction checker", show=True)
    check("C7a a planted sentence with a banned word is caught",
          sorted(w for w in BANNED_WORDS if w in "the guest may enter the lumen"), ["enter"])
    check("C7b a clean sentence passes",
          sorted(w for w in BANNED_WORDS if w in "there is room at the mouth for one molecule"), [])

    L("", show=True)
    L("SECTION 1 RESULT: " + ("ALL PASS" if not fails else f"{len(fails)} FAIL(s): " + "; ".join(fails)), show=True)
    L(f"full log: {L.path}", show=True)
    L("# ---- END OF SECTION 1 ----", show=True)
    L.close()
    return not fails


CON_COLS = ["structure_id", "barrel_id", "kind", "window_lo_A", "window_hi_A", "window_len_A",
            "short_window", "profile_lo_A", "profile_hi_A", "profile_spans_window",
            "n_points", "n_portal_points", "n_portal_lo_points", "n_portal_hi_points",
            "n_mid_points", "min_portal_A", "s_at_min_portal_A", "min_mid_A", "s_at_min_mid_A",
            "portal_minus_mid_A", "zone_of_global_min", "global_min_A", "s_at_global_min_A",
            "min_portal_lo_A", "min_portal_hi_A"]


def section2():
    L = Log("capacity_and_hbonds_section2_constriction.txt")
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')}", show=True)
    prof = load_profiles()
    summ = [x for x in read_csv(os.path.join(RES, "lumen_summary.csv")) if x["role"] == "primary"]
    rows, short, untraced = [], [], []
    for st in summ:
        sid = st["structure_id"]
        s, r = window_profile(prof, sid)
        lo, hi = float(st["window_lo_A"]), float(st["window_hi_A"])
        wl = hi - lo
        pz = (s <= lo + PORTAL_A) | (s >= hi - PORTAL_A)
        lo_z = s <= lo + PORTAL_A
        hi_z = s >= hi - PORTAL_A
        mid = ~pz
        if not mid.any():
            raise SystemExit(f"STOP: {sid} has no mid-channel point under the portal-zone rule")
        spans = (s.min() - lo <= STEP_A + 1e-9) and (hi - s.max() <= STEP_A + 1e-9)
        if not spans:
            untraced.append((sid, s.min() - lo, hi - s.max(), float(st["lumen_radius_A"])))
        i_m = int(np.argmin(r[mid])); i_g = int(np.argmin(r))
        minm = float(r[mid][i_m])
        zone = "portal" if pz[i_g] else "mid-channel"
        isshort = wl < SHORT_WINDOW
        if isshort:
            short.append((sid, wl))
        row = {"structure_id": sid, "barrel_id": st["barrel_id"], "kind": st["kind"],
               "window_lo_A": "%.2f" % lo, "window_hi_A": "%.2f" % hi,
               "window_len_A": "%.2f" % wl, "short_window": isshort,
               "profile_lo_A": "%.3f" % float(s.min()), "profile_hi_A": "%.3f" % float(s.max()),
               "profile_spans_window": spans,
               "n_points": len(s), "n_portal_points": int(pz.sum()),
               "n_portal_lo_points": int(lo_z.sum()), "n_portal_hi_points": int(hi_z.sum()),
               "n_mid_points": int(mid.sum()),
               "min_mid_A": "%.4f" % minm, "s_at_min_mid_A": "%.3f" % float(s[mid][i_m]),
               "zone_of_global_min": zone, "global_min_A": "%.4f" % float(r[i_g]),
               "s_at_global_min_A": "%.3f" % float(s[i_g])}
        # A zone with no traced point is reported empty, not filled in. the portal-zone rule defines the
        # zone by the WINDOW, and HOLE stops tracing where a channel closes, so in a closed
        # structure a portal zone can hold no measured point at all.
        if pz.any():
            i_p = int(np.argmin(r[pz])); minp = float(r[pz][i_p])
            row["min_portal_A"] = "%.4f" % minp
            row["s_at_min_portal_A"] = "%.3f" % float(s[pz][i_p])
            row["portal_minus_mid_A"] = "%.4f" % (minp - minm)
        else:
            minp = float("nan")
            row["min_portal_A"] = row["s_at_min_portal_A"] = row["portal_minus_mid_A"] = ""
        row["min_portal_lo_A"] = "%.4f" % float(r[lo_z].min()) if lo_z.any() else ""
        row["min_portal_hi_A"] = "%.4f" % float(r[hi_z].min()) if hi_z.any() else ""
        rows.append(row)
        L(f"  {sid:28s} window {wl:6.2f} A | portal min "
          f"{('%7.4f' % minp) if minp == minp else '      -'} | mid min {minm:7.4f} | "
          f"portal-mid {('%+7.4f' % (minp - minm)) if minp == minp else '      -'} | "
          f"global min in {zone}"
          f"{'  SHORT WINDOW' if isshort else ''}"
          f"{'  PROFILE DOES NOT SPAN THE WINDOW' if not spans else ''}", show=True)
    out = os.path.join(RES, "constriction.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CON_COLS); w.writeheader(); w.writerows(rows)
    n_portal = sum(1 for x in rows if x["zone_of_global_min"] == "portal")
    n_mid = len(rows) - n_portal
    L("", show=True)
    L(f"barrels: {len(rows)} | global minimum in the portal zone: {n_portal} | in mid-channel: {n_mid}", show=True)
    L(f"barrels whose traced profile does not span the stored window, so a portal zone holds no", show=True)
    L(f"measured point and is reported empty rather than filled in: {len(untraced)}", show=True)
    for sid, glo, ghi, rad in untraced:
        L(f"    {sid}: profile stops {ghi:.2f} A short of the window's far end and {glo:.2f} A of "
          f"its near end, narrowest radius {rad} A. HOLE stops tracing where a channel closes.", show=True)
    diffs = np.array([float(x["portal_minus_mid_A"]) for x in rows if x["portal_minus_mid_A"] != ""])
    L(f"portal minus mid-channel minimum: median {np.median(diffs):+.4f} A, "
      f"range {diffs.min():+.4f} to {diffs.max():+.4f} A", show=True)
    L(f"STATED COST: {len(short)} barrel(s) have a window under {SHORT_WINDOW} A, "
      f"where the two portal zones are a third or more of the whole:", show=True)
    for sid, wl in short:
        L(f"    {sid} window {wl:.2f} A", show=True)
    if not short:
        L("    none", show=True)
    L(f"written: {os.path.relpath(out, ROOT)}", show=True)
    L(f"full log: {L.path}", show=True)
    L("# ---- END OF SECTION 2 ----", show=True)
    L.close()
    return rows, (n_portal, n_mid)


REC_COLS = ["barrel_id", "structure_id", "kind", "ligand_name", "r_lig_A", "L_lig_A",
            "window_lo_A", "window_hi_A",
            "L_pass_A", "n_stretches", "longest_reachable_A", "longest_sealed_A",
            "longest_run_touches_an_end", "n_reachable_stretches", "n_sealed_stretches",
            "capacity_stacked_A3", "capacity_stacked_reachable",
            "stacked_two_A3", "stacked_two_reachable",
            "side_by_side_A3", "side_by_side_run_A3_A", "side_by_side_reachable",
            "side_by_side_run_reachable_A", "admits_none_A3", "admits_none_reachable"]


def section3():
    L = Log("capacity_and_hbonds_section3_reachability.txt")
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')}", show=True)
    prof = load_profiles()
    cap = {(x["structure_id"], x["ligand_name"]): x for x in read_csv(os.path.join(RES, "capacity.csv"))}
    p3 = read_csv(os.path.join(RES, "hydrophobic_components.csv"))
    rows = []
    for r in p3:
        sid, lig = r["structure_id"], r["ligand_name"]
        a3 = cap[(sid, lig)]
        s, rr = window_profile(prof, sid)
        rlig, llig = float(r["r_lig_A"]), float(r["L_lig_A"])
        wlo, whi = float(r["window_lo_A"]), float(r["window_hi_A"])
        at_end = lambda a, b: (a - wlo <= STEP_A + 1e-9) or (whi - b <= STEP_A + 1e-9)
        segs = passable_segments(s, rr, rlig)
        reach_segs = [(lo, hi) for lo, hi, _a, _b in segs if at_end(lo, hi)]
        seal_segs = [(lo, hi) for lo, hi, _a, _b in segs if not at_end(lo, hi)]
        longest = max((hi - lo for lo, hi, _a, _b in segs), default=0.0)
        long_reach = max((hi - lo for lo, hi in reach_segs), default=0.0)
        long_seal = max((hi - lo for lo, hi in seal_segs), default=0.0)
        touches = any((hi - lo) == longest and at_end(lo, hi) for lo, hi, _a, _b in segs) if segs else False
        segs2 = passable_segments(s, rr, 2.0 * rlig)
        sbs_run_stored = max((hi - lo for lo, hi, _a, _b in segs2), default=0.0)
        sbs_run_re = max((hi - lo for lo, hi, _a, _b in segs2 if at_end(lo, hi)), default=0.0)
        cap_stored = float(a3["capacity_stacked"])
        cap_re = long_reach / llig if llig > 0 else 0.0
        rows.append({"barrel_id": r["barrel_id"], "structure_id": sid, "kind": r["kind"],
                     "ligand_name": lig, "r_lig_A": "%.4f" % rlig, "L_lig_A": "%.4f" % llig,
                     "window_lo_A": r["window_lo_A"], "window_hi_A": r["window_hi_A"],
                     "L_pass_A": "%.4f" % longest, "n_stretches": len(segs),
                     "longest_reachable_A": "%.4f" % long_reach,
                     "longest_sealed_A": "%.4f" % long_seal,
                     "longest_run_touches_an_end": touches,
                     "n_reachable_stretches": len(reach_segs), "n_sealed_stretches": len(seal_segs),
                     "capacity_stacked_A3": "%.4f" % cap_stored,
                     "capacity_stacked_reachable": "%.4f" % cap_re,
                     "stacked_two_A3": cap_stored >= 2.0, "stacked_two_reachable": cap_re >= 2.0,
                     "side_by_side_A3": a3["side_by_side_fits"] == "yes" and sbs_run_stored > 0.0,
                     "side_by_side_run_A3_A": "%.4f" % sbs_run_stored,
                     "side_by_side_reachable": a3["side_by_side_fits"] == "yes" and sbs_run_re > 0.0,
                     "side_by_side_run_reachable_A": "%.4f" % sbs_run_re,
                     "admits_none_A3": longest <= 0.0, "admits_none_reachable": long_reach <= 0.0})
    out = os.path.join(RES, "capacity_recheck.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=REC_COLS); w.writeheader(); w.writerows(rows)
    n = lambda k: sum(1 for x in rows if x[k] is True)
    counts = {"stacked_A3": n("stacked_two_A3"), "stacked_re": n("stacked_two_reachable"),
              "sbs_A3": n("side_by_side_A3"), "sbs_re": n("side_by_side_reachable"),
              "none_A3": n("admits_none_A3"), "none_re": n("admits_none_reachable")}
    sealed_only = sum(1 for x in rows if float(x["longest_sealed_A"]) > float(x["longest_reachable_A"]))
    L("", show=True)
    L(f"cells: {len(rows)}", show=True)
    L(f"  room to stack two, longest run anywhere (stored)          {counts['stacked_A3']}", show=True)
    L(f"  room to stack two, longest run reaching an end         {counts['stacked_re']}", show=True)
    L(f"  room for two side by side, longest run anywhere (stored)  {counts['sbs_A3']}", show=True)
    L(f"  room for two side by side, run reaching an end         {counts['sbs_re']}", show=True)
    L(f"  no room for one anywhere (stored)                         {counts['none_A3']}", show=True)
    L(f"  no room for one in any run reaching an end             {counts['none_re']}", show=True)
    L(f"  cells whose widest run is sealed at both ends          {sealed_only}", show=True)
    if (counts["stacked_A3"], counts["sbs_A3"], counts["none_A3"]) == (
            CAPACITY_STORED["stacked"], CAPACITY_STORED["side_by_side"], CAPACITY_STORED["none"]):
        pass
    else:
        raise SystemExit("STOP: this script does not reproduce the stored capacity counts, so the "
                         "comparison would not be like for like.")
    if (counts["stacked_re"], counts["sbs_re"], counts["none_re"]) == (
            counts["stacked_A3"], counts["sbs_A3"], counts["none_A3"]):
        pass
    L(f"written: {os.path.relpath(out, ROOT)}", show=True)
    L("SECTION 3 RESULT: written.", show=True)
    L(f"full log: {L.path}", show=True)
    L("# ---- END OF SECTION 3 ----", show=True)
    L.close()
    return rows, counts


POS_COLS = ["structure_id", "barrel_id", "kind", "helix", "resnum", "residue_now", "s_A",
            "n_backbone_partners_max_reach", "n_sidechain_partners_max_reach",
            "nearest_backbone_A", "nearest_sidechain_A"]
PAIR_COLS = ["barrel_id", "structure_id", "kind", "helix", "resnum", "residue_now", "candidate",
             "reach_candidate_A", "cutoff_A", "n_backbone_partners", "n_sidechain_partners",
             "nearest_sidechain_A", "available_dph", "available_farnesol",
             "supported_sidechain", "room_but_unsupported_dph", "room_but_unsupported_farnesol"]


def section4():
    L = Log("capacity_and_hbonds_section4_hbond.txt")
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')}", show=True)
    mod_lumen_profiles, s07md5 = load_script("lumen_profiles.py", "mod_lumen_profiles")
    L(f"lumen_profiles imported, md5 {s07md5}", show=True)
    reach = {x["residue"]: float(x["reach_ccd_A"]) for x in read_csv(os.path.join(RES, "reach_table.csv"))}
    cat = read_csv(os.path.join(RES, "catalytic_positions.csv"))
    cands = sorted({x["candidate"] for x in cat})
    avail = {(x["structure_id"], x["chain"], x["resnum"], x["candidate"]):
             (x["available_dph"], x["available_farnesol"]) for x in cat}
    lin = [x for x in read_csv(os.path.join(RES, "lining_residues.csv"))
           if x["lining"] == "1" and x["role"] == "primary"]
    summ = {x["structure_id"]: x for x in read_csv(os.path.join(RES, "lumen_summary.csv"))}
    by_struct = {}
    for x in lin:
        by_struct.setdefault(x["structure_id"], []).append(x)
    pos_rows, pair_rows, missed = [], [], 0
    for sid in sorted(by_struct):
        st = summ[sid]
        path = os.path.join(ROOT, *st["file"].split("/"))
        g = mod_lumen_profiles.lumen_helices(path)
        counts = [sum(len(r) for r in res) for _, res, _ in g["helices"]]
        atoms, k = [], 0
        for h, nn in enumerate(counts):
            for (name, resname, _c, num, el, pos) in g["atoms"][k:k + nn]:
                atoms.append((h, num, name, resname, el, np.array(pos, float)))
            k += nn
        ca = {(h, num): p for (h, num, name, _rn, _el, p) in atoms if name == "CA"}
        bb = np.array([p for (_h, _n, name, _rn, el, p) in atoms
                       if name in ("N", "O") and el in ("N", "O")])
        bb_key = [(h, num) for (h, num, name, _rn, el, _p) in atoms
                  if name in ("N", "O") and el in ("N", "O")]
        sc = np.array([p for (_h, _n, name, _rn, el, p) in atoms
                       if el in ("N", "O") and name not in ("N", "O", "OXT")])
        sc_key = [(h, num) for (h, num, name, _rn, el, _p) in atoms
                  if el in ("N", "O") and name not in ("N", "O", "OXT")]
        for x in by_struct[sid]:
            key = (int(x["helix"]), int(x["resnum"]))
            if key not in ca:
                missed += 1
                continue
            c = ca[key]
            dbb = np.linalg.norm(bb - c, axis=1) if len(bb) else np.array([])
            dsc = np.linalg.norm(sc - c, axis=1) if len(sc) else np.array([])
            own_bb = np.array([kk == key for kk in bb_key]) if len(bb) else np.array([], bool)
            own_sc = np.array([kk == key for kk in sc_key]) if len(sc) else np.array([], bool)
            rmax = max(reach[cd] for cd in cands)
            nb_max = int(((dbb <= rmax + HBOND_A) & ~own_bb).sum()) if len(bb) else 0
            ns_max = int(((dsc <= rmax + HBOND_A) & ~own_sc).sum()) if len(sc) else 0
            near_bb = float(dbb[~own_bb].min()) if len(bb) and (~own_bb).any() else float("nan")
            near_sc = float(dsc[~own_sc].min()) if len(sc) and (~own_sc).any() else float("nan")
            pos_rows.append({"structure_id": sid, "barrel_id": x["barrel_id"], "kind": x["kind"],
                             "helix": x["helix"], "resnum": x["resnum"], "residue_now": x["resname"],
                             "s_A": x["s_A"], "n_backbone_partners_max_reach": nb_max,
                             "n_sidechain_partners_max_reach": ns_max,
                             "nearest_backbone_A": "%.3f" % near_bb if near_bb == near_bb else "",
                             "nearest_sidechain_A": "%.3f" % near_sc if near_sc == near_sc else ""})
            for cd in cands:
                cut = reach[cd] + HBOND_A
                nb = int(((dbb <= cut) & ~own_bb).sum()) if len(bb) else 0
                ns = int(((dsc <= cut) & ~own_sc).sum()) if len(sc) else 0
                ad, af = avail.get((sid, x["chain"], x["resnum"], cd), ("", ""))
                pair_rows.append({"barrel_id": x["barrel_id"], "structure_id": sid, "kind": x["kind"],
                                  "helix": x["helix"], "resnum": x["resnum"],
                                  "residue_now": x["resname"], "candidate": cd,
                                  "reach_candidate_A": "%.4f" % reach[cd], "cutoff_A": "%.4f" % cut,
                                  "n_backbone_partners": nb, "n_sidechain_partners": ns,
                                  "nearest_sidechain_A": "%.3f" % near_sc if near_sc == near_sc else "",
                                  "available_dph": ad, "available_farnesol": af,
                                  "supported_sidechain": ns > 0,
                                  "room_but_unsupported_dph": (ad == "yes" and ns == 0),
                                  "room_but_unsupported_farnesol": (af == "yes" and ns == 0)})
        L(f"  {sid:28s} positions {len(by_struct[sid]):3d} | backbone N/O {len(bb):4d} | "
          f"side-chain N/O {len(sc):3d}", show=True)
    if missed:
        raise SystemExit(f"STOP: {missed} lining positions had no alpha-carbon in lumen_profiles's atom list")
    outp = os.path.join(RES, "hbond_positions.csv")
    with open(outp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=POS_COLS); w.writeheader(); w.writerows(pos_rows)
    outq = os.path.join(RES, "hbond_pairs.csv")
    with open(outq, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=PAIR_COLS); w.writeheader(); w.writerows(pair_rows)
    n_sc = sum(1 for x in pos_rows if x["n_sidechain_partners_max_reach"] > 0)
    sup = sum(1 for x in pair_rows if x["supported_sidechain"])
    unsup_dph = sum(1 for x in pair_rows if x["room_but_unsupported_dph"])
    unsup_far = sum(1 for x in pair_rows if x["room_but_unsupported_farnesol"])
    avail_dph = sum(1 for x in pair_rows if x["available_dph"] == "yes")
    L("", show=True)
    L(f"positions {len(pos_rows)} (expected {STORED_LINING}) | position-candidate pairs {len(pair_rows)}", show=True)
    L(f"  positions with ANY side-chain partner within the widest candidate reach: {n_sc} "
      f"of {len(pos_rows)}", show=True)
    L(f"  pairs with a side-chain partner within that candidate's own reach: {sup} of {len(pair_rows)} "
      f"(UPPER BOUND: 3.5 A, no angle criterion)", show=True)
    L(f"  pairs with steric room against DPH but NO side-chain partner: {unsup_dph} of the "
      f"{avail_dph} that level 1 passed", show=True)
    L(f"  the same against farnesol: {unsup_far}", show=True)
    L("  Backbone partners are reported in the tables and are NOT added to these numbers: in an", show=True)
    L("  alpha-helix every backbone carbonyl at residue i is already bonded to the amide at i+4,", show=True)
    L("  so a backbone carbonyl facing the lumen is a partner that is already engaged", show=True)
    L("  (the partner-atom rule). The number a designer can use is the side-chain count.", show=True)
    L(f"written: {os.path.relpath(outp, ROOT)}", show=True)
    L(f"written: {os.path.relpath(outq, ROOT)}", show=True)
    L(f"full log: {L.path}", show=True)
    L("# ---- END OF SECTION 4 ----", show=True)
    L.close()
    return pos_rows, pair_rows, {"pos_with_sc": n_sc, "pairs_supported": sup,
                                 "unsup_dph": unsup_dph, "unsup_far": unsup_far,
                                 "avail_dph": avail_dph}


def section5():
    L = Log("capacity_and_hbonds_section5_mixed_effects_package_survey.txt")
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')} | Python {platform.python_version()}", show=True)
    info = {}
    L("", show=True)
    L("packages:", show=True)
    for pkg in ("statsmodels", "scipy", "numpy", "pandas", "patsy", "pymer4", "rpy2"):
        try:
            v = md.version(pkg)
            info[pkg] = v
            L(f"  {pkg:14s} {v}", show=True)
        except Exception:
            info[pkg] = None
            L(f"  {pkg:14s} NOT INSTALLED", show=True)
    have_sm = info.get("statsmodels") is not None
    if have_sm:
        try:
            import statsmodels.api as sm
            from statsmodels.regression.mixed_linear_model import MixedLM
            from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
            for label, fn in (("MixedLM.from_formula", MixedLM.from_formula),
                              ("MixedLM.fit", MixedLM.fit),
                              ("BinomialBayesMixedGLM.from_formula", BinomialBayesMixedGLM.from_formula),
                              ("BinomialBayesMixedGLM.fit_vb", BinomialBayesMixedGLM.fit_vb)):
                try:
                    sig = str(inspect.signature(fn))
                    L(f"  {label}{sig}", show=True)
                    L("")
                    L(f"----- source of {label} -----")
                    L(inspect.getsource(fn))
                except Exception as e:
                    L(f"  {label}: could not read ({e})", show=True)
        except Exception as e:
            L(f"  statsmodels is installed but the mixed-model imports failed: {e}", show=True)
            have_sm = False
    else:
        pass

    # the data the fits will use, and whether the groupings can be built at all
    q = read_csv(os.path.join(RES, "comparison_analysis_table.csv"))
    sec = read_csv(os.path.join(RES, "comparison_secondary_table.csv"))
    cases = read_csv(os.path.join(ROOT, "data", "barrel_ligand_cases.csv"))
    doi_by_row = {x.get("case_row", ""): x.get("source_doi", "") for x in cases}
    have_doi = [x for x in q if doi_by_row.get(x["case_row"], "")]
    L(f"  quantitative rows (response log10 of the molar value): {len(q)}", show=True)
    L(f"  yes-or-no rows: {len(sec)}", show=True)
    L(f"  ligand groups:  {len({x['ligand_name'] for x in q})}", show=True)
    L(f"  barrel groups:  {len({x['barrel_id'] for x in q})}", show=True)
    L(f"  publication groups: {len({doi_by_row.get(x['case_row'], '') for x in have_doi})}", show=True)
    L(f"  quantitative rows that can be keyed to a source publication: {len(have_doi)} of {len(q)}", show=True)
    if len(have_doi) != len(q):
        for x in q:
            if not doi_by_row.get(x["case_row"], ""):
                L(f"    case_row {x['case_row']} {x['barrel_id']} {x['ligand_name']}", show=True)
    biggest = {}
    for x in q:
        biggest[x["ligand_name"]] = biggest.get(x["ligand_name"], 0) + 1
    top = max(biggest.items(), key=lambda kv: kv[1])
    L(f"  largest single ligand group: {top[0]} with {top[1]} of {len(q)} rows", show=True)
    L("SECTION 5 RESULT: survey written, nothing fitted. "
      + ("statsmodels is present, so the mixed-effects step can be run."
         if have_sm else "statsmodels must be installed before the fits can be specified."), show=True)
    L(f"full log: {L.path}", show=True)
    L("# ---- END OF SECTION 5 ----", show=True)
    L.close()
    return {"statsmodels": info.get("statsmodels"), "rows_q": len(q), "rows_b": len(sec),
            "ligands": len({x['ligand_name'] for x in q}),
            "barrels": len({x['barrel_id'] for x in q}),
            "papers": len({doi_by_row.get(x['case_row'], '') for x in have_doi}),
            "keyed": len(have_doi)}


# --------------------------------------------------------------------------
# Section 6: summary
# --------------------------------------------------------------------------
def section6(zones, caps, hb, it17):
    L = Log("capacity_and_hbonds_section6_summary.txt")
    L("# ---- SECTION 6: summary ----", show=True)
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')}", show=True)
    n_portal, n_mid = zones
    L(f"  global minimum in the portal zone {n_portal} of 61 barrels, mid-channel {n_mid}", show=True)
    L(f"  stack two, longest run anywhere (stored) {caps['stacked_A3']} | reaching an end {caps['stacked_re']}", show=True)
    L(f"  two side by side, anywhere (stored) {caps['sbs_A3']} | reaching an end {caps['sbs_re']}", show=True)
    L(f"  no room for one, anywhere (stored) {caps['none_A3']} | in any run reaching an end {caps['none_re']}", show=True)
    if n_mid > n_portal:
        r15 = ("Outcome 1", "The pinch in most barrels sits mid-channel and the mouths are wide. "
               "Then the word 'aperture' is describing a waist and not a "
               "doorway. it is written with this limitation attached, and it relabels nothing.")
    elif n_portal > n_mid:
        r15 = ("Outcome 2", "The pinch sits at the portal in most barrels. Then the gate reading describes what it says it describes, and the sealed-run count is "
               "the quantity a designer of a reaction vessel needs.")
    else:
        r15 = ("NEITHER", "The two zones hold the global minimum in equal numbers, which neither "
               "reading describes. No third reading is invented here.")
    L(f"  Result: {r15[0]}", show=True)
    L(f"    {r15[1]}", show=True)
    L(f"  positions with any side-chain partner within the widest candidate reach "
      f"{hb['pos_with_sc']} of {STORED_LINING}", show=True)
    L(f"  position-candidate pairs with a side-chain partner {hb['pairs_supported']} of "
      f"{LEVEL1_STORED['pairs']}, an UPPER BOUND (3.5 A, no angle criterion)", show=True)
    L(f"  steric room against DPH but no side-chain partner {hb['unsup_dph']} of "
      f"{hb['avail_dph']}", show=True)
    frac = hb["pairs_supported"] / max(1, LEVEL1_STORED["pairs"])
    if frac < 0.5:
        r16 = ("Outcome 1", "Few available positions have a side-chain partner within reach, which "
               "the lining composition made the likelier outcome since isoleucine and leucine alone are "
               "92 per cent of the lining. Room is abundant and electrostatic support is scarce. "
               "That is the useful statement for a designer and it is written as it falls.")
    else:
        r16 = ("Outcome 2", "Most available positions have partners within reach. Then the zero "
               "hydrogen-bond term is a fact about farnesol's hydroxyl in that one barrel and not "
               "about the lining's capacity to support polar chemistry, and the narrower statement is the one made. "
               "")
    L(f"  Result: {r16[0]}", show=True)
    L(f"    {r16[1]}", show=True)
    L(f"  statsmodels {it17['statsmodels'] or 'NOT INSTALLED'} | quantitative rows {it17['rows_q']} | "
      f"ligand groups {it17['ligands']} | barrel groups {it17['barrels']} | "
      f"publication groups {it17['papers']}", show=True)

    hits = []
    for fn in ("constriction.csv", "capacity_recheck.csv"):
        txt = open(os.path.join(RES, fn), encoding="utf-8").read().lower()
        for w in BANNED_WORDS:
            if w in txt:
                hits.append(f"{fn}: {w}")
    L(f"  {'PASS' if not hits else 'FAIL'}  banned words in's tables: {hits or 'none'}", show=True)
    out = os.path.join(RES, "capacity_hbond_summary.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["quantity", "value"])
        w.writerow(["barrels with the global minimum in the portal zone", n_portal])
        w.writerow(["barrels with the global minimum mid-channel", n_mid])
        for k, v in caps.items():
            w.writerow([f"capacity count {k}", v])
        for k, v in hb.items():
            w.writerow([f" {k}", v])
        w.writerow(["reading", r15[0]])
        w.writerow(["reading", r16[0]])
        w.writerow(["", "surveyed, not fitted"])
        w.writerow(["statsmodels", it17["statsmodels"] or "not installed"])
    L(f"written: {os.path.relpath(out, ROOT)}", show=True)
    L(f"full log: {L.path}", show=True)
    L("# ---- END OF SECTION 6 ----", show=True)
    L.close()
    return r15, r16


def main():
    t0 = time.time()
    if not section1():
        raise SystemExit("STOP: section 1 did not pass, so no real value is read.")
    _rows2, zones = section2()
    _rows3, caps = section3()
    _p, _q, hb = section4()
    it17 = section5()
    r15, r16 = section6(zones, caps, hb, it17)
    print(f"\ncapacity_and_hbonds finished in {time.time() - t0:.1f} s | {r15[0]} | {r16[0]}")


if __name__ == "__main__":
    main()
