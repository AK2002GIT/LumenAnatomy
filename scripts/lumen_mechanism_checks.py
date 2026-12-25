"""Lumen periodicity, docked-pose lattice and axial score profile checks.

Run from the repository root:  python scripts/lumen_mechanism_checks.py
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
LOG07    = os.path.join(LOGDIR, "lumen_profiles_section1_hole_checks.txt")
OUT_RISE = os.path.join(RESULTS, "mechanism_rise.csv")
OUT_PER  = os.path.join(RESULTS, "mechanism_periodicity.csv")

SAMPLE      = 0.25
SEED        = 20261031
N_SCRAMBLE  = 100
NPAD        = 8192
PMIN, PMAX  = 3.0, 20.0
TOL_FULL    = 1.5
TOL_HALF    = 1.0
ELIG_FACTOR = 2.5
LINING_TOL  = 2.0
HEPTAD      = 7
GATE_MORE_THAN = 30
GATE_RATE   = 0.05
N_PRIMARY   = 61
COLLAPSED   = {"7A1T"}
BACKBONE    = {"N", "CA", "C", "O", "OXT"}
WINDOW_TOL  = 0.01        # A, recomputed window against lumen_summary.csv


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


def load_script(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", fn))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def analyse(r_win, rise):
    """Detrend, autocorrelation (reported), zero-padded DFT dominant period, classification."""
    r_win = np.asarray(r_win, float)
    n = len(r_win)
    x = np.arange(n) * SAMPLE
    a, b = np.polyfit(x, r_win, 1)
    y = r_win - (a * x + b)
    out = {"acf_first_max_lag_A": None, "acf_value": None}
    den = float(np.dot(y, y))
    if den > 0:
        kmax = n // 2
        acf = np.array([np.dot(y[:n - k], y[k:]) / den for k in range(kmax + 1)])
        for k in range(1, kmax):
            if k * SAMPLE > 2.0 and acf[k] > acf[k - 1] and acf[k] >= acf[k + 1]:
                out["acf_first_max_lag_A"], out["acf_value"] = k * SAMPLE, float(acf[k])
                break
    X = np.abs(np.fft.rfft(y, n=NPAD))
    fr = np.fft.rfftfreq(NPAD, d=SAMPLE)
    per = np.full_like(fr, np.inf)
    per[fr > 0] = 1.0 / fr[fr > 0]
    band = (per >= PMIN) & (per <= PMAX)
    k = int(np.argmax(np.where(band, X, -1.0)))
    P = float(per[k])
    out.update({"dominant_period_A": P, "peak_amplitude_A": float(2.0 * X[k] / n),
                "detrended_sd_A": float(np.std(y)), "flat": den == 0})
    if rise is not None:
        out["period_minus_rise_A"] = P - rise
        out["period_minus_half_A"] = P - rise / 2
        out["periodic_full"] = abs(P - rise) <= TOL_FULL
        out["periodic_half"] = abs(P - rise / 2) <= TOL_HALF
    else:
        out.update({"period_minus_rise_A": None, "period_minus_half_A": None,
                    "periodic_full": False, "periodic_half": False})
    return out


def measure_rise(path, mod_lumen_profiles, prof_s, prof_r, L):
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
    rises, helix_means, helices_with_pairs = [], [], 0
    lining_labels = []
    for chn, _res, xyz in g["helices"]:
        recs = {}
        for p in xyz:
            key = tuple(np.round(p, 4))
            if key not in ca_index:
                raise RuntimeError(f"a helix alpha-carbon of chain {chn} was not found on reloading")
            ch_name, res = ca_index[key]
            ca = np.array(res.find_atom("CA", "*").pos.tolist())
            s_ca = float((ca - cp) @ ax)
            if res.name == "GLY":
                cand = [ca]; n_gly += 1
            else:
                cand = [np.array(at.pos.tolist()) for at in res
                        if at.name not in BACKBONE and at.element.name not in ("H", "D")]
                if not cand:
                    n_nosc += 1
                    continue
            best = None
            for q in cand:
                v = q - cp
                s = float(v @ ax)
                d = float(np.linalg.norm(v - s * ax))
                if best is None or d < best[0]:
                    best = (d, s)
            d, s = best
            if not (w0 <= s <= w1):
                continue
            n_checked += 1
            rh = float(np.interp(s, prof_s, prof_r))
            lining = abs(d - rh) <= LINING_TOL
            if lining:
                n_lining += 1
                lining_labels.append(f"{ch_name}{res.name}{res.seqid.num}")
            recs[res.seqid.num] = (lining, s_ca)
        hr = [abs(recs[i + HEPTAD][1] - recs[i][1]) for i in sorted(recs)
              if recs[i][0] and (i + HEPTAD) in recs and recs[i + HEPTAD][0]]
        if hr:
            helices_with_pairs += 1
            helix_means.append(float(np.mean(hr)))
            rises += hr
    row = {"helices": len(g["helices"]), "residues_checked": n_checked, "glycine_ca_used": n_gly,
           "residues_no_sidechain": n_nosc, "lining_residues": n_lining, "pairs": len(rises),
           "helices_with_pairs": helices_with_pairs}
    if rises:
        row.update({"rise_mean_A": float(np.mean(rises)), "rise_sd_A": float(np.std(rises, ddof=1)) if len(rises) > 1 else 0.0,
                    "rise_min_A": float(min(rises)), "rise_max_A": float(max(rises)),
                    "helix_mean_sd_A": float(np.std(helix_means, ddof=1)) if len(helix_means) > 1 else 0.0})
    else:
        row.update(dict.fromkeys(["rise_mean_A", "rise_sd_A", "rise_min_A", "rise_max_A", "helix_mean_sd_A"], None))
    L(f"      lining residues: {' '.join(lining_labels)}")
    return row, g


def on_axis_profile(pts, zs, rc):
    P = np.asarray(pts, float)
    rho2 = P[:, 0] ** 2 + P[:, 1] ** 2
    d = np.sqrt(rho2[None, :] + (P[None, :, 2] - np.asarray(zs)[:, None]) ** 2)
    return d.min(axis=1) - rc


def fmt(v, p=3):
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (float, np.floating)):
        return f"{v:.{p}f}"
    return str(v)


def section1():
    L = Log("lumen_mechanism_checks_section1_periodicity.txt")
    if L.moved:
        L(f"earlier log kept as {os.path.relpath(L.moved, ROOT)}", show=True)
    problems = []
    try:
        import gemmi
        L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')} | Python {platform.python_version()} | "
          f"numpy {np.__version__} | gemmi {gemmi.__version__}", show=True)
        mod_lumen_profiles = load_script("mod_lumen_profiles", "lumen_profiles.py")
        for p in (SUMMARY, PROFILES, BARRELS, LOG07, os.path.join(ROOT, "scripts", "lumen_profiles.py")):
            L(f"input {os.path.relpath(p, ROOT)} md5 {md5(p)}", show=True)
        rc = float(re.search(r"^VDWR C\?\?\? \?\?\? ([0-9.]+)", mod_lumen_profiles.rad_text(), re.M).group(1))
        L(f"settings: sample {SAMPLE} A | DFT padded to {NPAD} | band {PMIN}-{PMAX} A | full-rise tolerance "
          f"{TOL_FULL} A | half-rise tolerance {TOL_HALF} A | window >= {ELIG_FACTOR} x rise | lining tolerance "
          f"{LINING_TOL} A | pairs {HEPTAD} residues apart | {N_SCRAMBLE} scrambles, seed {SEED} | carbon radius "
          f"{rc} A (lumen_profiles)", show=True)

        # ---- inputs ----
        with open(SUMMARY, encoding="utf-8") as f:
            summ = list(csv.DictReader(f))
        prim = [r for r in summ if r["role"] == "primary"]
        side = [r for r in summ if r["structure_id"] == "6EIZ"]
        ids = [r["barrel_id"] for r in prim]
        if len(prim) != N_PRIMARY or len(set(ids)) != N_PRIMARY:
            raise RuntimeError(f"expected {N_PRIMARY} unique primary barrels, found {len(prim)} rows, {len(set(ids))} ids")
        if len(side) != 1:
            raise RuntimeError("6EIZ not found once in lumen_summary.csv")
        with open(BARRELS, encoding="utf-8-sig") as f:
            bflags = {r["barrel_id"]: r["flags"] for r in csv.DictReader(f)}
        for b in COLLAPSED:
            L(f"collapsed barrel {b}: data/barrels.csv flags contain 'collapsed': "
              f"{'collapsed' in bflags.get(b, '').lower()}", show=True)
        prof = {}
        with open(PROFILES, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["in_window"] not in ("0", "1"):
                    raise RuntimeError(f"in_window value {r['in_window']!r} in lumen_profiles.csv")
                prof.setdefault(r["structure_id"], []).append((float(r["s_A"]), float(r["radius_A"]), r["in_window"] == "1"))

        # ---- rise and periodicity, structure by structure ----
        L("", show=True)
        L("Per structure (full lines in the log):", show=True)
        rise_rows, per_rows, profiles_kept = [], [], {}
        for r in sorted(prim, key=lambda x: x["barrel_id"]) + side:
            sid, bid = r["structure_id"], r["barrel_id"]
            gate = r["role"] == "primary"
            try:
                pts = sorted(prof[sid])
                ps = np.array([p[0] for p in pts]); pr = np.array([p[1] for p in pts])
                win = np.array([p[2] for p in pts])
                sw, rw = ps[win], pr[win]
                if len(sw) < 8 or not np.allclose(np.diff(sw), SAMPLE, atol=1e-3):
                    raise RuntimeError("window points are not a contiguous 0.25 A run")
                path = os.path.join(ROOT, *r["file"].split("/"))
                L(f"  {sid} ({bid}, {r['role']}, {r['kind']}) {r['file']}")
                rr, g = measure_rise(path, mod_lumen_profiles, ps, pr, L)
                dlo = abs(g["window"][0] - float(r["window_lo_A"])); dhi = abs(g["window"][1] - float(r["window_hi_A"]))
                if dlo > WINDOW_TOL or dhi > WINDOW_TOL or rr["helices"] != int(r["helices_found"]):
                    raise RuntimeError(f"frame check failed: window differs by {dlo:.3f} / {dhi:.3f} A, "
                                       f"helices {rr['helices']} against {r['helices_found']}")
                rise = rr["rise_mean_A"]
                rise_rows.append({"structure_id": sid, "barrel_id": bid, "role": r["role"], "kind": r["kind"], **rr})
                wlen = float(r["window_len_A"])
                an = analyse(rw, rise)
                reason = ""
                if bid in COLLAPSED and gate:
                    reason = "collapsed crystal"
                elif rise is None:
                    reason = "no lumen-lining pair 7 residues apart, no rise measured"
                elif wlen < ELIG_FACTOR * rise:
                    reason = f"window {wlen:.2f} A shorter than {ELIG_FACTOR} x rise ({ELIG_FACTOR * rise:.2f} A)"
                elig = reason == ""
                counted = elig and (an["periodic_full"] or an["periodic_half"])
                per_rows.append({"barrel_id": bid, "structure_id": sid, "role": r["role"], "kind": r["kind"],
                                 "gate_member": gate, "window_len_A": wlen, "window_points": len(rw),
                                 "window_span_points_A": float(sw[-1] - sw[0]), "rise_A": rise,
                                 "half_rise_A": rise / 2 if rise is not None else None, "eligible": elig,
                                 "reason_not_eligible": reason, **an, "periodic_counted": counted})
                if elig and gate:
                    profiles_kept[bid] = (rw, rise)
                L(f"      helices {rr['helices']} | residues checked {rr['residues_checked']} | lining {rr['lining_residues']}"
                  f" | glycine CA used {rr['glycine_ca_used']} | no side chain {rr['residues_no_sidechain']}"
                  f" | pairs {rr['pairs']} on {rr['helices_with_pairs']} helices | rise {fmt(rise, 2)} +/- "
                  f"{fmt(rr['rise_sd_A'], 2)} A | window {wlen:.2f} A, {len(rw)} points | frame check "
                  f"{dlo:.4f}/{dhi:.4f} A")
                L(f"      dominant period {an['dominant_period_A']:.2f} A (amplitude {an['peak_amplitude_A']:.3f} A)"
                  f" | minus rise {fmt(an['period_minus_rise_A'], 2)} | minus half rise {fmt(an['period_minus_half_A'], 2)}"
                  f" | ACF first max {fmt(an['acf_first_max_lag_A'], 2)} A ({fmt(an['acf_value'], 2)})"
                  f" | eligible {elig} {('(' + reason + ')') if reason else ''} | counted periodic {counted}")
            except Exception as e:
                problems.append(f"{sid}: {e}")
                L(f"  {sid} ERROR: {e}", show=True)
                L(traceback.format_exc())

        # ---- rise across barrels ----
        rp = [x["rise_mean_A"] for x in rise_rows if x["role"] == "primary" and x["rise_mean_A"] is not None]
        mean_rise = float(np.mean(rp)) if rp else None
        L("", show=True)
        L(f"Heptad rise across primary barrels: measured in {len(rp)} of {N_PRIMARY} | mean {fmt(mean_rise, 2)} A | "
          f"SD {fmt(float(np.std(rp, ddof=1)) if len(rp) > 1 else None, 2)} A | range "
          f"{fmt(min(rp) if rp else None, 2)} to {fmt(max(rp) if rp else None, 2)} A", show=True)
        x6 = [x for x in rise_rows if x["structure_id"] == "6EIZ"]
        if x6:
            L(f"6EIZ (for section 2): rise {fmt(x6[0]['rise_mean_A'], 2)} +/- {fmt(x6[0]['rise_sd_A'], 2)} A over "
              f"{x6[0]['pairs']} pairs", show=True)

        rng = np.random.default_rng(SEED)
        tot = {"full": 0, "half": 0, "either": 0}
        n_scr = 0
        for bid in sorted(profiles_kept):
            rw, rise = profiles_kept[bid]
            c = {"full": 0, "half": 0, "either": 0}
            for _ in range(N_SCRAMBLE):
                a = analyse(rng.permutation(rw), rise)
                c["full"] += a["periodic_full"]; c["half"] += a["periodic_half"]
                c["either"] += a["periodic_full"] or a["periodic_half"]
            for k in tot:
                tot[k] += c[k]
            n_scr += N_SCRAMBLE
            for row in per_rows:
                if row["barrel_id"] == bid and row["gate_member"]:
                    row.update({"scramble_n": N_SCRAMBLE, "scramble_periodic_full": c["full"],
                                "scramble_periodic_half": c["half"], "scramble_periodic_either": c["either"]})
        rate = tot["either"] / n_scr if n_scr else None

        logtxt = open(LOG07, encoding="utf-8").read()
        t1 = {float(m.group(1)): [float(m.group(i)) for i in (3, 4, 5)] for m in re.finditer(
            r"wall R ([\d.]+) \| expected ([\d.]+) \| narrowest ([\d.]+) \| median ([\d.]+) \| max ([\d.]+)", logtxt)}
        m2 = re.search(r"expected ([\d.]+) at z ([-\d.]+) \| narrowest ([\d.]+) at z ([-\d.]+)", logtxt)
        if sorted(t1) != [4.0, 6.0, 9.0] or not m2:
            raise RuntimeError("could not read the T1 and T2 lines of the stored HOLE log")
        syn = {}
        zs_v = np.arange(-32, 33) * SAMPLE
        for R in (4.0, 6.0, 9.0):
            pts = mod_lumen_profiles.cylinder(R)
            rv = on_axis_profile(pts, zs_v, rc)
            m = np.abs(zs_v) <= 8.0
            got = [float(rv[m].min()), float(np.median(rv[m])), float(rv[m].max())]
            ok = all(abs(a - b) <= 0.01 for a, b in zip(got, t1[R]))
            L(f"  wall R {R}: narrowest/median/max {got[0]:.3f}/{got[1]:.3f}/{got[2]:.3f} against HOLE "
              f"{t1[R][0]:.3f}/{t1[R][1]:.3f}/{t1[R][2]:.3f} -> {'MATCH' if ok else 'DIFFERENT'}", show=True)
            if not ok:
                raise RuntimeError(f"rebuilt wall R {R} does not match the stored HOLE values within 0.01 A")
            syn[f"synthetic_wall_R{R:.1f}"] = pts
        pts2 = mod_lumen_profiles.cylinder(7.0) + mod_lumen_profiles.ring_atoms(4.0, 0.0, 0.7)
        zs2 = 0.3 + np.arange(-60, 61) * SAMPLE
        rv2 = on_axis_profile(pts2, zs2, rc)
        m = np.abs(zs2 - 0.3) <= 8.0
        i = int(np.argmin(np.where(m, rv2, np.inf)))
        ok = abs(rv2[i] - float(m2.group(3))) <= 0.01 and abs(zs2[i] - float(m2.group(4))) <= 0.3
        L(f"  planted ring: narrowest {rv2[i]:.3f} at z {zs2[i]:.2f} against HOLE {float(m2.group(3)):.3f} at z "
          f"{float(m2.group(4)):.2f} -> {'MATCH' if ok else 'DIFFERENT'}", show=True)
        if not ok:
            raise RuntimeError("rebuilt planted ring does not match the stored HOLE value within 0.01 A")
        syn["synthetic_planted_ring"] = pts2
        for name, pts in syn.items():
            zw = np.array([q[2] for q in mod_lumen_profiles.cylinder(7.0 if name == "synthetic_planted_ring" else
                                                       float(name.split("_R")[1]))])
            zlo, zhi = float(zw.min()), float(zw.max())          # the full wall (lumen_profiles puts the top ring at 14.4)
            zs_a = zlo + np.arange(int(np.floor((zhi - zlo) / SAMPLE + 1e-9)) + 1) * SAMPLE
            L(f"  {name}: wall from z {zlo:.2f} to {zhi:.2f} A, window {zs_a[0]:.2f} to {zs_a[-1]:.2f} A")
            rv = on_axis_profile(pts, zs_a, rc)
            an = analyse(rv, mean_rise)
            wlen = float(zs_a[-1] - zs_a[0])
            elig = mean_rise is not None and wlen >= ELIG_FACTOR * mean_rise
            per_rows.append({"barrel_id": name, "structure_id": name, "role": "negative_reference", "kind": "synthetic",
                             "gate_member": False, "window_len_A": wlen, "window_points": len(rv),
                             "window_span_points_A": wlen, "rise_A": mean_rise,
                             "half_rise_A": mean_rise / 2 if mean_rise else None, "eligible": elig,
                             "reason_not_eligible": "" if elig else "window shorter than 2.5 x mean rise (reported anyway)",
                             **an, "periodic_counted": False})
            L(f"  {name:24s} dominant period {an['dominant_period_A']:.2f} A, amplitude {an['peak_amplitude_A']:.4f} A, "
              f"detrended SD {an['detrended_sd_A']:.4f} A | full {an['periodic_full']} half {an['periodic_half']}"
              f"{' | window ineligible, reported anyway' if not elig else ''}", show=True)

        # ---- write the tables ----
        rcols = ["structure_id", "barrel_id", "role", "kind", "helices", "residues_checked", "glycine_ca_used",
                 "residues_no_sidechain", "lining_residues", "pairs", "helices_with_pairs", "rise_mean_A",
                 "rise_sd_A", "rise_min_A", "rise_max_A", "helix_mean_sd_A"]
        pcols = ["barrel_id", "structure_id", "role", "kind", "gate_member", "window_len_A", "window_points",
                 "window_span_points_A", "rise_A", "half_rise_A", "eligible", "reason_not_eligible",
                 "dominant_period_A", "peak_amplitude_A", "detrended_sd_A", "period_minus_rise_A",
                 "period_minus_half_A", "periodic_full", "periodic_half", "periodic_counted",
                 "acf_first_max_lag_A", "acf_value", "scramble_n", "scramble_periodic_full",
                 "scramble_periodic_half", "scramble_periodic_either"]
        for fn, cols, rows in ((OUT_RISE, rcols, rise_rows), (OUT_PER, pcols, per_rows)):
            moved = keep_earlier(fn)
            if moved:
                L(f"earlier {os.path.basename(fn)} kept as {os.path.basename(moved)}", show=True)
            with open(fn, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
                w.writeheader()
                for row in rows:
                    w.writerow({k: fmt(row.get(k)) for k in cols})
            L(f"written: {os.path.relpath(fn, ROOT)} ({len(rows)} rows)", show=True)

        # ---- counts and the gate ----
        g_rows = [x for x in per_rows if x["gate_member"]]
        elig_rows = [x for x in g_rows if x["eligible"]]
        n_full = sum(1 for x in elig_rows if x["periodic_full"])
        n_half = sum(1 for x in elig_rows if x["periodic_half"])
        n_cnt = sum(1 for x in g_rows if x["periodic_counted"])
        L("", show=True)
        L(f"Primary barrels analysed: {len(g_rows)} of {N_PRIMARY} | eligible {len(elig_rows)}", show=True)
        for x in g_rows:
            if not x["eligible"]:
                L(f"  not eligible, counted not periodic: {x['barrel_id']} - {x['reason_not_eligible']}", show=True)
        for kind in ("crystal", "model"):
            ek = [x for x in elig_rows if x["kind"] == kind]
            L(f"  {kind}: eligible {len(ek)} | periodic at full rise {sum(1 for x in ek if x['periodic_full'])} | "
              f"at half rise {sum(1 for x in ek if x['periodic_half'])}", show=True)
        L(f"Periodic at the full rise: {n_full} | at half the rise: {n_half} | counted once (m 1): {n_cnt} of {N_PRIMARY}",
          show=True)
        if n_scr:
            L(f"Scrambles: {n_scr} ({N_SCRAMBLE} for each of {len(profiles_kept)} eligible barrels) | periodic at full rise "
              f"{tot['full']} | at half rise {tot['half']} | either {tot['either']} | false-positive rate {rate:.4f}",
              show=True)
        if problems:
            L(f"GATE NOT READ: {len(problems)} structure(s) stopped with an error, see above.", show=True)
        else:
            ok_n, ok_r = n_cnt > GATE_MORE_THAN, rate is not None and rate < GATE_RATE
            L(f"GATE: periodic {n_cnt} of {N_PRIMARY} (needs more than {GATE_MORE_THAN}: "
              f"{'met' if ok_n else 'not met'}) | scramble rate {fmt(rate, 4)} (needs below {GATE_RATE}: "
              f"{'met' if ok_r else 'not met'})", show=True)
            L("SYMMETRY ACCOUNT: " + ("TAKEN UP as the paper's stated mechanism" if ok_n and ok_r else
                                     "DROPPED IN FULL, reported as tested and not supported"), show=True)
    except Exception as e:
        problems.append(str(e))
        L("ERROR in section 1: " + str(e), show=True)
        L(traceback.format_exc())
    L("SECTION 1 RAN " + ("WITHOUT ERRORS" if not problems else f"WITH {len(problems)} problem(s): " + "; ".join(problems)),
      show=True)
    L(f"full log: {os.path.relpath(L.path, ROOT)}", show=True)
    L("# ---- END OF SECTION 1 ----", show=True)
    L.close()


REDOCK_DIR    = os.path.join(RESULTS, "docking_work", "REDOCK")
C1AD4_DIR = os.path.join(RESULTS, "docking_work", "redock_ad4")
REC_DIR   = os.path.join(ROOT, "data", "docking_inputs", "receptors")
OUT_POSE  = os.path.join(RESULTS, "mechanism_pose_lattice.csv")
OUT_RAY   = os.path.join(RESULTS, "mechanism_pose_lattice_rayleigh.csv")
SEARCH_RUNS = [("vina", REDOCK_DIR, r) for r in ("primary", "seed2", "exh8", "exh64", "vinardo", "whole_box", "crossdock_4PN9")] + \
              [("ad4", C1AD4_DIR, r) for r in ("primary", "seed2", "exh8", "exh64", "whole_box", "crossdock_4PN9")]
LOCAL_ONLY = [("vina", REDOCK_DIR, "crystal_local_only_vina"), ("vinardo", REDOCK_DIR, "crystal_local_only_vinardo"),
              ("ad4", C1AD4_DIR, "crystal_local_only_ad4")]
N_FARNESOL_HEAVY = 16


def rayleigh(theta):
    """Rayleigh test for uniformity. p from Zar (Biostatistical Analysis), the approximation
    exp(sqrt(1 + 4n + 4(n^2 - R^2)) - (1 + 2n)), R = n * mean resultant length."""
    theta = np.asarray(theta, float)
    n = len(theta)
    C, S = float(np.cos(theta).sum()), float(np.sin(theta).sum())
    R = float(np.hypot(C, S))
    rbar = R / n
    p = float(np.exp(np.sqrt(1 + 4 * n + 4 * (n * n - R * R)) - (1 + 2 * n)))
    return {"n": n, "mean_resultant_length": rbar, "Z": R * R / n, "p": min(1.0, max(0.0, p)),
            "mean_angle": float(np.arctan2(S, C))}


def fit_4pn9_onto_6eiz(mod_docking_setup_redock):
    import math
    ca6 = mod_docking_setup_redock.ca_by_chain(os.path.join(REC_DIR, "6EIZ_fixed.pdb"))
    ca9 = mod_docking_setup_redock.ca_by_chain(os.path.join(REC_DIR, "4PN9_fixed.pdb"))
    ang = lambda cas, ch: math.atan2(np.mean([v[1] for v in cas[ch].values()]), np.mean([v[0] for v in cas[ch].values()]))
    o9 = sorted(ca9, key=lambda k: ang(ca9, k)); o6 = sorted(ca6, key=lambda k: ang(ca6, k))
    best9 = None
    for s in range(len(o6)):
        A_, B_ = [], []
        for i, c9 in enumerate(o9):
            a, b = mod_docking_setup_redock.fit_chains(ca9, ca6, c9, o6[(i + s) % len(o6)])
            A_.append(a); B_.append(b)
        A_, B_ = np.vstack(A_), np.vstack(B_)
        R9, t9 = mod_docking_setup_redock.kabsch(A_, B_)
        r = float(np.sqrt(np.mean(np.sum((A_ @ R9.T + t9 - B_) ** 2, axis=1))))
        if best9 is None or r < best9[0]:
            best9 = (r, R9, t9, s, len(A_))
    return best9


def section2():
    L = Log("lumen_mechanism_checks_section2_pose_lattice.txt")
    if L.moved:
        L(f"earlier log kept as {os.path.relpath(L.moved, ROOT)}", show=True)
    problems = []
    try:
        L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')} | Python {platform.python_version()} | "
          f"numpy {np.__version__}", show=True)
        mod_docking_setup_redock = load_script("mod_docking_setup_redock", "docking_setup_redock.py")
        L(f"input scripts/docking_setup_redock.py md5 {md5(os.path.join(ROOT, 'scripts', 'docking_setup_redock.py'))} (helpers imported, not changed)",
          show=True)

        # ---- Rayleigh self-test on angles with a known answer ----
        t_uni = rayleigh(np.arange(12) * 2 * np.pi / 12)
        t_one = rayleigh(np.full(10, 0.7))
        ok = t_uni["mean_resultant_length"] < 1e-9 and t_uni["p"] > 0.99 and abs(t_one["mean_resultant_length"] - 1) < 1e-12 \
            and t_one["p"] < 1e-5 and abs(t_one["mean_angle"] - 0.7) < 1e-12
        L(f"Rayleigh self-test: 12 evenly spread angles R {t_uni['mean_resultant_length']:.2e} p {t_uni['p']:.3f} | "
          f"10 equal angles R {t_one['mean_resultant_length']:.3f} p {t_one['p']:.2e} -> {'PASS' if ok else 'FAIL'}", show=True)
        if not ok:
            raise RuntimeError("Rayleigh self-test failed")

        # ---- rise of 6EIZ from section 1 ----
        with open(OUT_RISE, encoding="utf-8") as f:
            r6 = [r for r in csv.DictReader(f) if r["structure_id"] == "6EIZ"]
        if len(r6) != 1 or not r6[0]["rise_mean_A"]:
            raise RuntimeError("6EIZ rise not found in results/mechanism_rise.csv; run section 1 first")
        rise = float(r6[0]["rise_mean_A"])
        L(f"rise used: 6EIZ {rise:.3f} A (results/mechanism_rise.csv), half {rise / 2:.3f} A", show=True)

        # ---- the crystal farnesol and the repeat check ----
        cpaths = [os.path.join(d, "crystal_farnesol_6EIZframe.pdbqt") for d in (REDOCK_DIR, C1AD4_DIR)]
        same_c = md5(cpaths[0]) == md5(cpaths[1])
        L(f"crystal farnesol pose files in REDOCK and REDOCK_ad4 identical: {same_c} (md5 {md5(cpaths[0])})", show=True)
        with open(cpaths[0], encoding="utf-8") as f:
            cr = mod_docking_setup_redock.heavy_rows(f.read())
        if len(cr) != N_FARNESOL_HEAVY:
            raise RuntimeError(f"crystal farnesol pose has {len(cr)} heavy atoms")
        cc = np.mean([a[2] for a in cr], axis=0)
        L(f"crystal farnesol centroid (6EIZ frame): x {cc[0]:.3f} y {cc[1]:.3f} z {cc[2]:.3f} A, "
          f"{np.hypot(cc[0], cc[1]):.3f} A from the axis", show=True)
        for d, tag in ((REDOCK_DIR, "Vina"), (C1AD4_DIR, "AutoDock4")):
            a, b = md5(os.path.join(d, "primary.pdbqt")), md5(os.path.join(d, "repeat.pdbqt"))
            L(f"{tag} repeat run identical to primary (left out, m 6): {a == b}", show=True)
            if a != b:
                raise RuntimeError(f"{tag} repeat run is not an exact copy of the primary run")

        best9 = fit_4pn9_onto_6eiz(mod_docking_setup_redock)
        m = re.search(r"4PN9 onto 6EIZ: CA RMSD ([\d.]+) A over (\d+) CA atoms \(ring offset (\d+)\)",
                      open(os.path.join(LOGDIR, "docking_setup_redock_section4_REDOCK.txt"), encoding="utf-8").read())
        ok = m and f"{best9[0]:.2f}" == m.group(1) and best9[4] == int(m.group(2)) and best9[3] == int(m.group(3))
        L(f"4PN9 onto 6EIZ: CA RMSD {best9[0]:.2f} A over {best9[4]} CA atoms (ring offset {best9[3]}); "
          f"REDOCK log {m.group(0) if m else 'line not found'} -> {'SAME' if ok else 'DIFFERENT'}", show=True)
        if not ok:
            raise RuntimeError("the 4PN9 fit does not reproduce the REDOCK log")

        # ---- every pose of every search run ----
        rows = []
        L("", show=True)
        L("Per run: offsets of the 9 poses from the crystal centroid along z (A), rank order", show=True)
        for method, d, run in SEARCH_RUNS:
            with open(os.path.join(d, f"{run}.pdbqt"), encoding="utf-8") as f:
                models = mod_docking_setup_redock.pdbqt_models(f.read())
            if not models:
                raise RuntimeError(f"no poses in {method} {run}")
            offs = []
            for k, (score, atoms) in enumerate(models, 1):
                if len(atoms) != N_FARNESOL_HEAVY:
                    raise RuntimeError(f"{method} {run} pose {k} has {len(atoms)} heavy atoms")
                P = np.array([a[2] for a in atoms])
                if run.startswith("crossdock"):
                    P = P @ best9[1].T + best9[2]
                c = P.mean(0)
                off = float(c[2] - cc[2])
                offs.append(off)
                rows.append({"method": method, "run_id": run, "rank": k, "score_kcal_mol": score,
                             "frame": "6EIZ (moved from 4PN9)" if run.startswith("crossdock") else "6EIZ",
                             "centroid_x_A": float(c[0]), "centroid_y_A": float(c[1]), "centroid_z_A": float(c[2]),
                             "centroid_from_axis_A": float(np.hypot(c[0], c[1])), "offset_z_A": off,
                             "offset_over_rise": off / rise, "offset_over_half_rise": off / (rise / 2)})
            L(f"  {method:4s} {run:15s} " + " ".join(f"{o:+6.2f}" for o in offs), show=True)

        # ---- crystal local-only poses, reported separately ----
        L("", show=True)
        L("Crystal pose after local-only optimisation (reported separately, not in the test):", show=True)
        for method, d, run in LOCAL_ONLY:
            with open(os.path.join(d, f"{run}.pdbqt"), encoding="utf-8") as f:
                txt = f.read()
            ms = mod_docking_setup_redock.pdbqt_models(txt)
            hv = ms[0][1] if ms else mod_docking_setup_redock.heavy_rows(txt)
            c = np.mean([a[2] for a in hv], axis=0)
            off = float(c[2] - cc[2])
            rows.append({"method": method, "run_id": run, "rank": 1, "score_kcal_mol": ms[0][0] if ms else None,
                         "frame": "6EIZ", "centroid_x_A": float(c[0]), "centroid_y_A": float(c[1]),
                         "centroid_z_A": float(c[2]), "centroid_from_axis_A": float(np.hypot(c[0], c[1])),
                         "offset_z_A": off, "offset_over_rise": off / rise, "offset_over_half_rise": off / (rise / 2)})
            L(f"  {run:27s} centroid moved {off:+.2f} A along z, {np.linalg.norm(c - cc):.2f} A in all", show=True)

        # ---- Rayleigh tests ----
        L("", show=True)
        L("Rayleigh test on 2*pi*offset/period (search poses only):", show=True)
        search = [r for r in rows if r["run_id"] not in {x[2] for x in LOCAL_ONLY}]
        ray = []
        for grp, sel in (("all", search), ("vina", [r for r in search if r["method"] == "vina"]),
                         ("ad4", [r for r in search if r["method"] == "ad4"])):
            offs = np.array([r["offset_z_A"] for r in sel])
            for label, period in (("rise", rise), ("half_rise", rise / 2)):
                t_ = rayleigh(2 * np.pi * offs / period)
                mean_off = t_["mean_angle"] / (2 * np.pi) * period
                ray.append({"group": grp, "period": label, "period_A": period, **t_, "mean_offset_mod_period_A": mean_off})
                L(f"  {grp:4s} | {label:9s} {period:6.3f} A | n {t_['n']:3d} | mean resultant length "
                  f"{t_['mean_resultant_length']:.3f} | Z {t_['Z']:.2f} | p {t_['p']:.3g} | mean phase at "
                  f"{mean_off:+.2f} A", show=True)

        for fn, cols, data in (
                (OUT_POSE, ["method", "run_id", "rank", "score_kcal_mol", "frame", "centroid_x_A", "centroid_y_A",
                            "centroid_z_A", "centroid_from_axis_A", "offset_z_A", "offset_over_rise",
                            "offset_over_half_rise"], rows),
                (OUT_RAY, ["group", "period", "period_A", "n", "mean_resultant_length", "Z", "p", "mean_angle",
                           "mean_offset_mod_period_A"], ray)):
            moved = keep_earlier(fn)
            if moved:
                L(f"earlier {os.path.basename(fn)} kept as {os.path.basename(moved)}", show=True)
            with open(fn, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
                w.writeheader()
                for r in data:
                    w.writerow({k: (f"{r[k]:.4g}" if k == "p" else fmt(r.get(k))) for k in cols})
            L(f"written: {os.path.relpath(fn, ROOT)} ({len(data)} rows)", show=True)
    except Exception as e:
        problems.append(str(e))
        L("ERROR in section 2: " + str(e), show=True)
        L(traceback.format_exc())
    L("SECTION 2 RAN " + ("WITHOUT ERRORS" if not problems else f"WITH {len(problems)} problem(s): " + "; ".join(problems)),
      show=True)
    L(f"full log: {os.path.relpath(L.path, ROOT)}", show=True)
    L("# ---- END OF SECTION 2 ----", show=True)
    L.close()


OUT_AXIS   = os.path.join(RESULTS, "mechanism_axis_profile.csv")
AXIS_WORK  = os.path.join(RESULTS, "mechanism_work", "axis_profile")
OFFSETS    = [round(-15.0 + 0.5 * k, 1) for k in range(61)]
CONTACT_MIN = 2.0
KT_300     = 0.596                                              # kcal/mol at 300 K, for the flatness summary (reported only)
SCORINGS   = ("vina", "vinardo", "ad4")
MODES      = ("score_only", "local_only")


def set_coords(pdbqt_text, fn):
    """Apply fn(xyz) -> xyz to every ATOM/HETATM line, keeping every other column."""
    out = []
    for line in pdbqt_text.splitlines():
        if line.startswith(("ATOM", "HETATM")):
            x = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            y = fn(x)
            line = line[:30] + "%8.3f%8.3f%8.3f" % tuple(y) + line[54:]
        out.append(line)
    return "\n".join(out) + "\n"


def all_rows_xyz(pdbqt_text, heavy_only=False):
    xyz = []
    for l in pdbqt_text.splitlines():
        if l.startswith(("ATOM", "HETATM")):
            if heavy_only and l[77:79].strip() in ("H", "HD"):
                continue
            xyz.append([float(l[30:38]), float(l[38:46]), float(l[46:54])])
    return np.array(xyz)


def local_minima_of(offs, vals):
    """Offsets whose value is lower than both neighbours, on a run of consecutive included offsets."""
    out = []
    for i in range(1, len(offs) - 1):
        if abs(offs[i] - offs[i - 1] - 0.5) < 1e-6 and abs(offs[i + 1] - offs[i] - 0.5) < 1e-6 \
                and vals[i] < vals[i - 1] and vals[i] < vals[i + 1]:
            out.append(offs[i])
    return out


def section3():
    import json, time
    L = Log("lumen_mechanism_checks_section3_axis_profile.txt")
    if L.moved:
        L(f"earlier log kept as {os.path.relpath(L.moved, ROOT)}", show=True)
    problems = []
    try:
        mod_docking_setup_redock = load_script("mod_docking_setup_redock", "docking_setup_redock.py")
        L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')} | Python {platform.python_version()} | "
          f"Vina md5 {md5(mod_docking_setup_redock.VINA_EXE)} | threads {mod_docking_setup_redock.THREADS}", show=True)
        if md5(mod_docking_setup_redock.VINA_EXE) != mod_docking_setup_redock.VINA_MD5:
            raise RuntimeError("Vina program md5 has changed since it was recorded")
        os.makedirs(AXIS_WORK, exist_ok=True)
        n_reused = n_run = 0

        # ---- inputs ----
        cryst_path = os.path.join(REDOCK_DIR, "crystal_farnesol_6EIZframe.pdbqt")
        with open(cryst_path, encoding="utf-8") as f:
            cryst = f.read()
        L(f"ligand: {os.path.relpath(cryst_path, ROOT)} md5 {md5(cryst_path)}", show=True)
        best9 = fit_4pn9_onto_6eiz(mod_docking_setup_redock)
        L(f"4PN9 onto 6EIZ: CA RMSD {best9[0]:.2f} A over {best9[4]} CA atoms (inverse used to carry the pose into 4PN9)",
          show=True)
        R9, t9 = best9[1], best9[2]
        start = {"6EIZ": cryst, "4PN9": set_coords(cryst, lambda x: R9.T @ (x - t9))}
        with open(OUT_RISE, encoding="utf-8") as f:
            rise_of = {r["structure_id"]: float(r["rise_mean_A"]) for r in csv.DictReader(f) if r["rise_mean_A"]}
        with open(os.path.join(RESULTS, "redock.csv"), encoding="utf-8") as f:
            ref = {r["run_id"]: float(r["top_score_kcal_mol"]) for r in csv.DictReader(f) if r["run_id"].startswith("crystal_")}
        with open(os.path.join(RESULTS, "redock_ad4.csv"), encoding="utf-8") as f:
            ref.update({r["run_id"]: float(r["top_score_kcal_mol"]) for r in csv.DictReader(f) if r["run_id"].startswith("crystal_")})
        setup = {}
        for sid in ("6EIZ", "4PN9"):
            with open(os.path.join(REC_DIR, f"{sid}_box.json"), encoding="utf-8") as f:
                box = json.load(f)["primary_box"]
            rec = os.path.join(REC_DIR, f"{sid}.pdbqt")
            with open(rec, encoding="utf-8") as f:
                rec_heavy = all_rows_xyz(f.read(), heavy_only=True)
            mdir = os.path.join(C1AD4_DIR, "maps", f"{sid}_primary")
            gpf = [x for x in os.listdir(mdir) if x.endswith(".gpf")]
            if len(gpf) != 1:
                raise RuntimeError(f"expected one grid parameter file in {mdir}")
            prefix = os.path.join(mdir, gpf[0][:-4])
            setup[sid] = (box, rec, rec_heavy, prefix)
            L(f"{sid}: receptor {os.path.relpath(rec, ROOT)} md5 {md5(rec)}, {len(rec_heavy)} heavy atoms | primary box "
              f"centre {box['center']} size {box['size']} | AD4 maps {os.path.relpath(prefix, ROOT)} (read only) | rise "
              f"{rise_of.get(sid, float('nan')):.3f} A", show=True)

        # ---- the scan ----
        rows = []
        t_all = time.time()
        for sid in ("6EIZ", "4PN9"):
            box, rec, rec_heavy, prefix = setup[sid]
            wd = os.path.join(AXIS_WORK, sid)
            os.makedirs(wd, exist_ok=True)
            L("", show=True)
            L(f"{sid}: scanning {len(OFFSETS)} offsets ...", show=True)
            for off in OFFSETS:
                tag = f"{off:+05.1f}"
                lig_txt = set_coords(start[sid], lambda x, o=off: x + np.array([0.0, 0.0, o]))
                lig = os.path.join(wd, f"lig_{tag}.pdbqt")
                if os.path.exists(lig):
                    with open(lig, encoding="utf-8") as f:
                        if f.read() != lig_txt:
                            raise RuntimeError(f"{os.path.relpath(lig, ROOT)} differs from the ligand this run would write")
                else:
                    with open(lig, "w", encoding="utf-8", newline="\n") as f:
                        f.write(lig_txt)
                xyz = all_rows_xyz(lig_txt)
                hv = all_rows_xyz(lig_txt, heavy_only=True)
                n_out = int((~mod_docking_setup_redock.inside(xyz, box)).sum())
                dmin = float(np.min(np.linalg.norm(hv[:, None, :] - rec_heavy[None, :, :], axis=2)))
                c0 = hv.mean(0)
                row = {"structure": sid, "offset_A": off, "atoms_outside_box": n_out, "min_contact_A": dmin}
                if n_out:
                    row["status"] = "not scored: ligand leaves the primary box"
                else:
                    row["status"] = "excluded: contact under 2.0 A (scored)" if dmin < CONTACT_MIN else "included"
                    for sc in SCORINGS:
                        for mode in MODES:
                            key = f"{sc}_{mode}"
                            try:
                                if sc == "ad4":
                                    args = ["--ligand", lig, "--maps", prefix, "--scoring", "ad4"]
                                else:
                                    args = ["--receptor", rec, "--ligand", lig, "--scoring", sc, *mod_docking_setup_redock.box_args(box)]
                                args += [f"--{mode}", "--cpu", mod_docking_setup_redock.THREADS, "--verbosity", 1]
                                out = None
                                if mode == "local_only":
                                    out = os.path.join(wd, f"{key}_{tag}.pdbqt")
                                    args += ["--out", out]
                                sop = os.path.join(wd, f"{key}_{tag}_stdout.txt")
                                so = None
                                if os.path.exists(sop):                     # resume: reuse a finished run only
                                    with open(sop, encoding="utf-8", errors="replace") as f:
                                        prev = f.read()
                                    good = re.search(r"Estimated Free Energy of Binding\s*:\s*(-?\d+\.\d+)", prev) is not None
                                    if good and out:
                                        good = os.path.exists(out)
                                        if good:
                                            with open(out, encoding="utf-8", errors="replace") as f:
                                                ot = f.read()
                                            ms_ = mod_docking_setup_redock.pdbqt_models(ot)
                                            nh = len(ms_[0][1]) if ms_ else len(all_rows_xyz(ot, heavy_only=True))
                                            good = nh == N_FARNESOL_HEAVY
                                    if good:
                                        so = prev; n_reused += 1
                                if so is None:
                                    so, _secs = mod_docking_setup_redock.run_vina(args, sop); n_run += 1
                                m = re.search(r"Estimated Free Energy of Binding\s*:\s*(-?\d+\.\d+)", so)
                                if not m:
                                    raise RuntimeError("no score in the Vina output")
                                row[key] = float(m.group(1))
                                if out:
                                    with open(out, encoding="utf-8") as f:
                                        txt = f.read()
                                    ms = mod_docking_setup_redock.pdbqt_models(txt)
                                    P = np.array([a[2] for a in ms[0][1]]) if ms else all_rows_xyz(txt, heavy_only=True)
                                    c1 = P.mean(0)
                                    row[f"{key}_centroid_shift_z_A"] = float(c1[2] - c0[2])
                                    row[f"{key}_centroid_shift_A"] = float(np.linalg.norm(c1 - c0))
                            except Exception as e:
                                row[key] = None
                                row.setdefault("errors", []).append(f"{key}: {e}")
                                problems.append(f"{sid} {tag} {key}: {e}")
                rows.append(row)
                L(f"  {sid} {tag} | {row['status'][:12]:12s} | contact {dmin:5.2f} A | " + " ".join(
                    f"{k[:-5] if k.endswith('_only') else k} {fmt(row.get(k), 3):>7s}" for k in
                    [f"{s}_{m}" for s in SCORINGS for m in MODES]))
                if abs(off) % 5 < 1e-9:
                    print(f"  {sid} offset {tag} done ({time.time() - t_all:.0f} s so far)")
        L(f"scan time {time.time() - t_all:.0f} s | Vina results reused from the earlier run {n_reused} | run now {n_run}",
          show=True)

        z0 = [r for r in rows if r["structure"] == "6EIZ" and r["offset_A"] == 0.0][0]
        L("", show=True)
        allok = True
        for sc in SCORINGS:
            for mode in MODES:
                key = f"{sc}_{mode}"; rid = f"crystal_{mode}_{sc}"
                got = z0.get(key)
                ok = got is not None and abs(got - ref[rid]) <= 0.002
                allok &= ok
                L(f"check offset 0 in 6EIZ, {key:20s}: {fmt(got)} against REDOCK {ref[rid]:.3f} -> {'SAME' if ok else 'DIFFERENT'}",
                  show=True)
        if not allok:
            problems.append("offset 0 in 6EIZ does not reproduce the REDOCK crystal scores")

        # ---- summaries (included offsets only) ----
        L("", show=True)
        L("Summary over included offsets (excluded and unscored offsets left out, m 7):", show=True)
        for sid in ("6EIZ", "4PN9"):
            rs = [r for r in rows if r["structure"] == sid]
            inc = [r for r in rs if r["status"] == "included"]
            nb = sum(1 for r in rs if r["status"].startswith("not scored"))
            nc = sum(1 for r in rs if r["status"].startswith("excluded"))
            L(f"{sid}: {len(inc)} included, {nc} excluded for contact, {nb} not scored (outside box) | included range "
              f"{fmt(min(r['offset_A'] for r in inc), 1) if inc else ''} to {fmt(max(r['offset_A'] for r in inc), 1) if inc else ''} A"
              f" | rise {rise_of.get(sid, float('nan')):.2f} A, half {rise_of.get(sid, float('nan')) / 2:.2f} A", show=True)
            for r in rs:
                if r["status"] != "included":
                    L(f"    {sid} {r['offset_A']:+05.1f}: {r['status']} (atoms outside {r['atoms_outside_box']}, "
                      f"closest contact {r['min_contact_A']:.2f} A)")
            for sc in SCORINGS:
                for mode in MODES:
                    key = f"{sc}_{mode}"
                    pts = [(r["offset_A"], r[key]) for r in inc if r.get(key) is not None]
                    if not pts:
                        continue
                    o = [a for a, _b in pts]; v = [b for _a, b in pts]
                    i = int(np.argmin(v))
                    at0 = [b for a, b in pts if a == 0.0]
                    mins = local_minima_of(o, v)
                    sp = [b - a for a, b in zip(mins[:-1], mins[1:])]
                    within = sum(1 for x in v if x - v[i] <= KT_300)
                    L(f"  {sid} {key:20s} lowest {v[i]:7.3f} at {o[i]:+5.1f} A | at 0: {fmt(at0[0] if at0 else None)} | "
                      f"range {max(v) - v[i]:6.3f} | within kT (0.6) of lowest: {within} of {len(v)} offsets", show=True)
                    L(f"      local minima at {' '.join('%+.1f' % x for x in mins) or 'none'} | spacings "
                      f"{' '.join('%.1f' % x for x in sp) or 'none'}", show=True)
                    if mode == "local_only":
                        sh = [r.get(f"{key}_centroid_shift_z_A") for r in inc if r.get(f"{key}_centroid_shift_z_A") is not None]
                        if sh:
                            L(f"      local-only centroid shift along z: median {np.median(np.abs(sh)):.2f} A, "
                              f"largest {max(sh, key=abs):+.2f} A", show=True)

        cols = ["structure", "offset_A", "status", "atoms_outside_box", "min_contact_A"] + \
               [f"{s}_{m}" for s in SCORINGS for m in MODES] + \
               [f"{s}_local_only_centroid_shift_z_A" for s in SCORINGS] + [f"{s}_local_only_centroid_shift_A" for s in SCORINGS]
        moved = keep_earlier(OUT_AXIS)
        if moved:
            L(f"earlier {os.path.basename(OUT_AXIS)} kept as {os.path.basename(moved)}", show=True)
        with open(OUT_AXIS, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow({k: fmt(r.get(k)) for k in cols})
        L(f"written: {os.path.relpath(OUT_AXIS, ROOT)} ({len(rows)} rows) and {os.path.relpath(AXIS_WORK, ROOT)}", show=True)
    except Exception as e:
        problems.append(str(e))
        L("ERROR in section 3: " + str(e), show=True)
        L(traceback.format_exc())
    L("SECTION 3 RAN " + ("WITHOUT ERRORS" if not problems else f"WITH {len(problems)} problem(s): " + "; ".join(problems[:10])),
      show=True)
    L(f"full log: {os.path.relpath(L.path, ROOT)}", show=True)
    L("# ---- END OF SECTION 3 ----", show=True)
    L.close()


CASES    = os.path.join(ROOT, "data", "barrel_ligand_cases.csv")
OUT_DPH  = os.path.join(RESULTS, "mechanism_dph_spread.csv")
DPH_NAME = "DPH"
EXPECTED_DPH_QUANT = 45
SPAN_RULE = 1.0


def spread(v):
    v = np.asarray(v, float)
    if len(v) == 0:
        return {"n": 0}
    q1, q3 = np.percentile(v, [25, 75])
    return {"n": len(v), "min": float(v.min()), "max": float(v.max()), "range": float(v.max() - v.min()),
            "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, "iqr": float(q3 - q1), "median": float(np.median(v))}


def section4():
    L = Log("lumen_mechanism_checks_section4_dph_spread.txt")
    if L.moved:
        L(f"earlier log kept as {os.path.relpath(L.moved, ROOT)}", show=True)
    problems = []
    try:
        L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')} | Python {platform.python_version()} | "
          f"numpy {np.__version__}", show=True)
        for pth in (CASES, SUMMARY, BARRELS):
            L(f"input {os.path.relpath(pth, ROOT)} md5 {md5(pth)}", show=True)
        sel = []
        with open(CASES, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                sel.append((r["ligand_name"], r["outcome"], r["barrel_id"]))      # the only three columns used
        L("Columns used from data/barrel_ligand_cases.csv: ligand_name, outcome, barrel_id (no measured value)", show=True)
        dph = [b for lig, out, b in sel if lig == DPH_NAME and out == "quantitative"]
        L(f"rows with ligand DPH and outcome quantitative: {len(dph)} (expected {EXPECTED_DPH_QUANT} unique "
          f"cases; a DUPLICATE row cannot be told apart without the notes column, which is not read)", show=True)
        if len(dph) < EXPECTED_DPH_QUANT:
            raise RuntimeError(f"fewer DPH quantitative rows than the {EXPECTED_DPH_QUANT}")
        with open(SUMMARY, encoding="utf-8") as f:
            lum = {r["barrel_id"]: r for r in csv.DictReader(f) if r["role"] == "primary"}
        with open(BARRELS, encoding="utf-8-sig") as f:
            bflags = {r["barrel_id"]: r["flags"] for r in csv.DictReader(f)}
        counts = {}
        for b in dph:
            counts[b] = counts.get(b, 0) + 1
        missing = [b for b in counts if b not in lum]
        if missing:
            raise RuntimeError(f"barrels with no primary lumen radius: {missing}")
        rows = []
        for b in sorted(counts, key=lambda x: (lum[x]["kind"], float(lum[x]["lumen_radius_A"]), x)):
            rows.append({"barrel_id": b, "kind": lum[b]["kind"], "structure_id": lum[b]["structure_id"],
                         "lumen_radius_A": float(lum[b]["lumen_radius_A"]), "dph_quantitative_rows": counts[b],
                         "flags": bflags.get(b, "")})
        L("", show=True)
        L(f"Barrels carrying a quantitative DPH row: {len(rows)}", show=True)
        for r in rows:
            L(f"  {r['kind']:7s} {r['barrel_id']:34s} lumen radius {r['lumen_radius_A']:6.3f} A | DPH rows "
              f"{r['dph_quantitative_rows']}" + (f" | flags: {r['flags']}" if r["flags"] else ""), show=True)
        L("", show=True)
        out_sum = []
        for grp in ("crystal", "model", "all"):
            v = [r["lumen_radius_A"] for r in rows if grp == "all" or r["kind"] == grp]
            s = spread(v)
            out_sum.append((grp, s))
            if s["n"]:
                L(f"{grp:7s}: {s['n']:2d} barrels | {s['min']:.3f} to {s['max']:.3f} A, range {s['range']:.3f} A | SD "
                  f"{s['sd']:.3f} A | IQR {s['iqr']:.3f} A | median {s['median']:.3f} A", show=True)
            else:
                L(f"{grp:7s}: no barrels", show=True)
            vv = [round(x, 2) for x in v]
            dup = {x: vv.count(x) for x in set(vv) if vv.count(x) > 1}
            if dup:
                L(f"         repeated values (to 0.01 A): " + ", ".join(f"{k:.2f} A x{n}" for k, n in sorted(dup.items())),
                  show=True)
        cr = dict(out_sum)["crystal"]
        head = cr["n"] > 1 and cr["range"] >= SPAN_RULE
        L("", show=True)
        L(f"RULE: crystal-derived range {fmt(cr.get('range'))} A, needs at least {SPAN_RULE} A -> "
          + ("DPH slice reported as a HEADLINE slice" if head else
             "DPH slice reported, with the finding that it carries NO USABLE PREDICTOR VARIANCE"), show=True)
        moved = keep_earlier(OUT_DPH)
        if moved:
            L(f"earlier {os.path.basename(OUT_DPH)} kept as {os.path.basename(moved)}", show=True)
        cols = ["barrel_id", "kind", "structure_id", "lumen_radius_A", "dph_quantitative_rows", "flags"]
        with open(OUT_DPH, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow({k: fmt(r[k]) for k in cols})
        L(f"written: {os.path.relpath(OUT_DPH, ROOT)} ({len(rows)} rows)", show=True)
    except Exception as e:
        problems.append(str(e))
        L("ERROR in section 4: " + str(e), show=True)
        L(traceback.format_exc())
    L("SECTION 4 RAN " + ("WITHOUT ERRORS" if not problems else f"WITH {len(problems)} problem(s): " + "; ".join(problems)),
      show=True)
    L(f"full log: {os.path.relpath(L.path, ROOT)}", show=True)
    L("# ---- END OF SECTION 4 ----", show=True)
    L.close()


if __name__ == "__main__":
    which = sys.argv[1:] or ["1"]
    if "1" in which:
        section1()
    if "2" in which:
        section2()
    if "3" in which:
        section3()
    if "4" in which:
        section4()
