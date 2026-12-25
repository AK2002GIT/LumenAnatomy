"""Free-energy profile of farnesol along the 6EIZ lumen axis (umbrella sampling and MBAR).

Run from the repository root:  python scripts/axial_free_energy.py
"""
import os, sys, json, math, time, hashlib, platform, datetime, traceback
import numpy as np

ROOT     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGDIR   = os.path.join(ROOT, "results", "logs")
REDOCK_IN    = os.path.join(ROOT, "data", "md_inputs", "REDOCK")
SYS_DIR  = os.path.join(REDOCK_IN, "6EIZ_crystal")
PMF_IN   = os.path.join(ROOT, "data", "md_inputs", "PMF")
WORK     = os.path.join(ROOT, "results", "md_work", "PMF")
PLAN     = os.path.join(PMF_IN, "plan.json")
OK_FILE  = os.path.join(PMF_IN, "section1_ok.json")
CHECK    = os.path.join(PMF_IN, "section3_check.json")

TEMP_K, FRICTION, DT_PS = 300.0, 1.0, 0.002
K_UMB         = 1000.0
RESTRAINT_K   = 1000.0          # kJ/mol/nm^2, warm-up of the first window only
UMB_GROUP     = 30
CHUNK_STEPS   = 25000           # 50 ps per save
SAMPLE_STEPS  = 500             # 1 ps per sample
FRAME_EVERY   = 10              # positions every 10 samples = 10 ps
WARM_CHUNKS   = 2               # 100 ps, first window only
SETTLE_CHUNKS = 10              # 0.5 ns discarded
KEEP_CHUNKS   = 80              # 4.0 ns kept
CENTRES       = list(range(-14, 15))
FIRST         = -4
SEED          = 20261031
KB_KJ         = 0.0083144626    # kJ/mol/K
KT_KCAL       = 0.0019872043 * TEMP_K            # 0.596 kcal/mol
EDGES         = np.round(np.arange(-14.5, 14.5 + 1e-9, 0.5), 3)
MIN_BIN_N     = 20
N_BOOT        = 200
OVERLAP_MIN   = 0.03
MAX_INSERT    = 5
CRYSTAL_EXPECTED_A = -3.60      # an earlier script pilot


class Log:
    """Everything goes to the log file; console gets lines marked show=True.
    append=False renames an earlier log (never overwritten); append=True adds to it (section 2)."""
    def __init__(self, name, append=False):
        os.makedirs(LOGDIR, exist_ok=True)
        self.path = os.path.join(LOGDIR, name)
        if os.path.exists(self.path) and not append:
            k = 1
            while os.path.exists(self.path.replace(".txt", f"_previous_run{k}.txt")):
                k += 1
            os.rename(self.path, self.path.replace(".txt", f"_previous_run{k}.txt"))
        self.f = open(self.path, "a" if append else "w", encoding="utf-8")
    def __call__(self, text="", show=True):
        self.f.write(str(text) + "\n"); self.f.flush()
        if show:
            print(text, flush=True)
    def close(self):
        self.f.close()


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_atomic(path, data, binary=False):
    """Write to path.tmp, then rename: a power cut can never leave a half-written file."""
    tmp = path + ".tmp"
    with open(tmp, "wb" if binary else "w", **({} if binary else {"encoding": "utf-8"})) as f:
        f.write(data)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def keep_awake(on=True):
    """Ask Windows not to sleep while MD runs (does not stop a lid close or a power cut)."""
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))
        return True
    except Exception:
        return False


# --------------------------------------------------------------------------
# PMF helpers
# --------------------------------------------------------------------------
UMB_EXPR = ("0.5*k_umb*(s-s0)^2; "
            "s=((x4-x3)*(x2-x1)+(y4-y3)*(y2-y1)+(z4-z3)*(z2-z1))/sqrt((x2-x1)^2+(y2-y1)^2+(z2-z1)^2)")


def add_umbrella(system, g, s0_nm):
    """Groups: 1 lower CA half, 2 upper CA half, 3 all CA, 4 farnesol heavy atoms; equal weights."""
    import openmm
    f = openmm.CustomCentroidBondForce(4, UMB_EXPR)
    f.addGlobalParameter("k_umb", K_UMB)
    f.addGlobalParameter("s0", float(s0_nm))
    for key in ("bottom", "top", "ca", "lig"):
        idx = [int(i) for i in g[key]]
        f.addGroup(idx, [1.0] * len(idx))
    f.addBond([0, 1, 2, 3], [])
    f.setForceGroup(UMB_GROUP)
    system.addForce(f)
    return f


def cv_values(P, g):
    """P in nm. Returns s, box-z separation, tilt (deg), distance from axis, OH projection; lengths in A."""
    c1 = P[g["bottom"]].mean(0); c2 = P[g["top"]].mean(0)
    c3 = P[g["ca"]].mean(0);     c4 = P[g["lig"]].mean(0)
    a = c2 - c1; a = a / np.linalg.norm(a)
    d = c4 - c3
    s = float(d @ a)
    tilt = math.degrees(math.acos(min(1.0, abs(float(a[2])))))
    radial = float(np.linalg.norm(d - s * a))
    oh = float((P[g["o_idx"]] - c4) @ a)
    return [s * 10, float(d[2]) * 10, tilt, radial * 10, oh * 10]


def win_name(c):
    return f"w{c:+05.1f}"             # e.g. w-04.0, w+14.0, w+07.5


def win_dir(c):
    return os.path.join(WORK, win_name(c))


def target_chunks(w, plan):
    return (WARM_CHUNKS if w["n"] == 1 else 0) + SETTLE_CHUNKS + plan["kept_chunks"]


def first_kept(w):
    return (WARM_CHUNKS if w["n"] == 1 else 0) + SETTLE_CHUNKS


def progress_of(c):
    p = os.path.join(win_dir(c), "progress.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {"chunks_done": 0, "resumes": []}


def load_json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------
# Section 1: checks, timing, plan
# --------------------------------------------------------------------------
def section1():
    L = Log("axial_free_energy_section1_checks.txt")
    L("# ---- SECTION 1: CHECKS, TIMING, PLAN " + datetime.datetime.now().isoformat(timespec="seconds") + " ----")
    fails = []
    def check(label, ok, detail=""):
        L(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f" | {detail}" if detail else ""))
        if not ok:
            fails.append(label)
    try:
        import openmm
        from openmm import unit
    except Exception as e:
        L("STOPPED: OpenMM not importable. Activate the simulation environment. " + str(e)); L.close(); return
    try:
        import pymbar, scipy
        from pymbar import timeseries
        pv = pymbar.__version__
    except Exception as e:
        L("then run section 1 again. (" + str(e).splitlines()[0] + ")"); L.close(); return
    L(f"Python {platform.python_version()} | OpenMM {openmm.__version__} | numpy {np.__version__} | "
      f"pymbar {pv} | scipy {scipy.__version__}")
    check("pymbar is version 4 or later", int(str(pv).split(".")[0]) >= 4, pv)
    check("md_mmgbsa_redock section 1 had passed (C1 section1_ok.json)", os.path.exists(os.path.join(REDOCK_IN, "section1_ok.json")))

    man = load_json(os.path.join(REDOCK_IN, "manifest.json"))
    meta = man["starts"]["6EIZ_crystal"]
    sys_xml, st_xml = os.path.join(SYS_DIR, "system.xml"), os.path.join(SYS_DIR, "minimised_state.xml")
    md5s = {"system.xml": md5(sys_xml), "minimised_state.xml": md5(st_xml)}
    L(f"system: {os.path.relpath(SYS_DIR, ROOT)} | system.xml md5 {md5s['system.xml']} | "
      f"minimised_state.xml md5 {md5s['minimised_state.xml']}")
    system = openmm.XmlSerializer.deserialize(open(sys_xml, encoding="utf-8").read())
    st = openmm.XmlSerializer.deserialize(open(st_xml, encoding="utf-8").read())
    pos = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    check("atom count matches the manifest", system.getNumParticles() == meta["n_atoms"],
          f"{system.getNumParticles()} atoms")

    ca = [int(i) for i in meta["ca_idx"]]
    lig = [int(i) for i in meta["lig_heavy_idx"]]
    zc = pos[ca, 2].mean()
    bottom = [i for i in ca if pos[i, 2] < zc]
    top = [i for i in ca if pos[i, 2] >= zc]
    o_idx = [i for i in lig if system.getParticleMass(i).value_in_unit(unit.dalton) > 15.0]
    check("151 barrel CA and 16 farnesol heavy atoms", len(ca) == 151 and len(lig) == 16, f"{len(ca)} CA, {len(lig)} heavy")
    check("CA halves are balanced", min(len(bottom), len(top)) >= 70, f"lower {len(bottom)}, upper {len(top)}")
    check("exactly one farnesol O atom", len(o_idx) == 1, f"{len(o_idx)} found")
    g = {"ca": ca, "lig": lig, "bottom": bottom, "top": top, "o_idx": o_idx[0] if o_idx else lig[0]}

    s0, zlab, tilt, rad, oh = cv_values(pos, g)
    L(f"start: s {s0:+.3f} A, box-z separation {zlab:+.3f} A, axis tilt {tilt:.2f} deg, "
      f"farnesol centre {rad:.2f} A from the axis, OH end {oh:+.2f} A along the axis "
      f"({'up' if oh > 0 else 'down'})")
    check("s at the start is the crystal value", abs(s0 - CRYSTAL_EXPECTED_A) < 0.15,
          f"{s0:+.3f} A against {CRYSTAL_EXPECTED_A:+.2f} A from the pilot")
    check("s and the box-z separation agree at the start", abs(s0 - zlab) < 0.10, f"difference {abs(s0 - zlab):.3f} A")
    check("barrel axis lies along box z at the start", tilt < 3.0, f"{tilt:.2f} deg")

    # umbrella force against a hand calculation
    plat = openmm.Platform.getPlatformByName("OpenCL")
    add_umbrella(system, g, s0 / 10.0)
    integ = openmm.LangevinMiddleIntegrator(TEMP_K * unit.kelvin, FRICTION / unit.picosecond, DT_PS * unit.picoseconds)
    integ.setRandomNumberSeed(SEED)
    ctx = openmm.Context(system, integ, plat, {"Precision": "mixed"})
    ctx.setPeriodicBoxVectors(*st.getPeriodicBoxVectors()); ctx.setPositions(st.getPositions())
    ctx.setParameter("k_restr", 0.0)
    def eumb():
        return ctx.getState(getEnergy=True, groups={UMB_GROUP}).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    e_at = eumb()
    ctx.setParameter("s0", s0 / 10.0 + 0.05)
    e_off = eumb()
    check("umbrella energy is 0 at its own centre", abs(e_at) < 1e-3, f"{e_at:.2e} kJ/mol")
    check("umbrella energy 0.05 nm away is 1.25 kJ/mol", abs(e_off - 1.25) < 1e-2, f"{e_off:.4f} kJ/mol")
    GEOM = pos.copy(); GEOM[lig, 2] += 0.01
    ctx.setPositions(GEOM * unit.nanometer)
    e_move = eumb()
    check("moving farnesol towards the centre lowers the energy (sign of s)", e_move < e_off,
          f"{e_off:.4f} -> {e_move:.4f} kJ/mol")
    del ctx

    # 1-minute timing, same pattern as section 2
    system = openmm.XmlSerializer.deserialize(open(sys_xml, encoding="utf-8").read())
    add_umbrella(system, g, FIRST / 10.0)
    integ = openmm.LangevinMiddleIntegrator(TEMP_K * unit.kelvin, FRICTION / unit.picosecond, DT_PS * unit.picoseconds)
    integ.setRandomNumberSeed(SEED)
    ctx = openmm.Context(system, integ, plat, {"Precision": "mixed"})
    ctx.setPeriodicBoxVectors(*st.getPeriodicBoxVectors()); ctx.setPositions(st.getPositions())
    ctx.setVelocitiesToTemperature(TEMP_K * unit.kelvin, SEED)
    ctx.setParameter("k_restr", 0.0)
    L(f"device: {plat.getPropertyValue(ctx, 'DeviceName')}")
    integ.step(1000); ctx.getState(getEnergy=True)
    n, svals, t0 = 0, [], time.time()
    while time.time() - t0 < 60.0:
        integ.step(SAMPLE_STEPS); n += 1
        P = ctx.getState(getPositions=True, enforcePeriodicBox=False).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        svals.append(cv_values(P, g)[0])
    el = time.time() - t0
    nsday = n * SAMPLE_STEPS * DT_PS / 1000 / el * 86400
    sv = np.array(svals)
    del ctx
    total_chunks = WARM_CHUNKS + len(CENTRES) * (SETTLE_CHUNKS + KEEP_CHUNKS)
    total_ns = total_chunks * CHUNK_STEPS * DT_PS / 1000
    hours = total_ns / nsday * 24
    L(f"speed with the umbrella on and s read every 1 ps: {nsday:.0f} ns/day "
      f"({n * SAMPLE_STEPS * DT_PS:.0f} ps in {el:.0f} s); s {sv.mean():+.2f} +/- {sv.std():.2f} A "
      f"(centre {FIRST:+.1f} A; reported only)")
    L(f"plan: {len(CENTRES)} windows, {total_ns:.1f} ns in all, about {hours:.1f} h of running "
      f"(disk about {total_chunks * 5 * meta['n_dry'] * 12 / 1e6:.0f} MB of frames)")

    order = [FIRST] + [c for c in CENTRES if c > FIRST] + [c for c in reversed(CENTRES) if c < FIRST]
    windows = []
    for k, c in enumerate(order, 1):
        if c == FIRST:
            src = "minimised"
        else:
            src = float(c - 1) if c > FIRST else float(c + 1)
        windows.append({"n": k, "centre_A": float(c), "start_from": src, "added": False})
    L("run order: " + " ".join(f"{w['centre_A']:+.0f}" for w in windows))

    started = os.path.isdir(WORK) and any(os.path.exists(os.path.join(WORK, d, "progress.json")) for d in os.listdir(WORK))
    if fails:
        L(f"\nSECTION 1: {len(fails)} check(s) FAILED - nothing written. Paste this log back.")
    elif started:
        L("\nSECTION 1: all checks PASS. Section 2 has already started, so the existing plan.json is kept unchanged.")
    else:
        os.makedirs(PMF_IN, exist_ok=True)
        plan = {"made": datetime.datetime.now().isoformat(timespec="seconds"), "design": "1",
                "groups": g, "n_dry": meta["n_dry"], "s_start_A": s0, "md5": md5s,
                "kept_chunks": KEEP_CHUNKS, "extended": False, "added": 0, "windows": windows}
        write_atomic(PLAN, json.dumps(plan, indent=1))
        write_atomic(OK_FILE, json.dumps({"time": plan["made"], "ns_per_day": nsday, "pymbar": pv,
                                          "openmm": openmm.__version__}, indent=1))
        L(f"\nSECTION 1: all checks PASS. Written {os.path.relpath(PLAN, ROOT)} and section1_ok.json.")
    L(f"log: {L.path}")
    L("# ---- END OF SECTION 1 ----")
    L.close()


# --------------------------------------------------------------------------
# Section 2: umbrella MD
# --------------------------------------------------------------------------
def section2(extend=False):
    import openmm
    from openmm import unit
    L = Log("axial_free_energy_section2_pmf_md.txt", append=True)
    L("\n# ---- SECTION 2: UMBRELLA MD " + datetime.datetime.now().isoformat(timespec="seconds") +
      (" (EXTENSION)" if extend else "") + " ----")
    if not os.path.exists(OK_FILE) or not os.path.exists(PLAN):
        L("STOPPED: section 1 has not passed (data/md_inputs/PMF/section1_ok.json missing)."); L.close(); return
    plan = load_json(PLAN)
    if extend:
        chk = load_json(CHECK) if os.path.exists(CHECK) else {}
        if chk.get("converged") is not False:
            pass; L.close(); return
        if plan["extended"]:
            L("STOPPED: the windows have already been extended once; there is no second extension."); L.close(); return
        plan["kept_chunks"] = 2 * KEEP_CHUNKS
        plan["extended"] = True
        plan["extended_at"] = datetime.datetime.now().isoformat(timespec="seconds")
        write_atomic(PLAN, json.dumps(plan, indent=1))
        L(f"EXTENSION recorded at {plan['extended_at']}: every window now keeps 8.0 ns.")
    g = plan["groups"]
    n_dry = plan["n_dry"]
    sys_text = open(os.path.join(SYS_DIR, "system.xml"), encoding="utf-8").read()
    plat = openmm.Platform.getPlatformByName("OpenCL")
    remaining = sum(max(0, target_chunks(w, plan) - progress_of(w["centre_A"])["chunks_done"]) for w in plan["windows"])
    speed = load_json(OK_FILE).get("ns_per_day", 120.0)
    L(f"{len(plan['windows'])} windows, {remaining} chunks of 50 ps still to do "
      f"(~{remaining * 50 / 1000 / speed * 24:.1f} h at the section 1 speed). Ctrl+C stops safely; "
      f"the same command resumes.")
    L(f"keep-awake request to Windows: {'on' if keep_awake(True) else 'not available'}")
    session_steps, session_t0 = 0, time.time()
    try:
        for w in plan["windows"]:
            c = w["centre_A"]
            d = win_dir(c); os.makedirs(d, exist_ok=True)
            prog = progress_of(c)
            target = target_chunks(w, plan)
            if prog["chunks_done"] >= target:
                continue
            start_chunk = prog["chunks_done"]
            seed_w = SEED + w["n"]
            system = openmm.XmlSerializer.deserialize(sys_text)
            add_umbrella(system, g, c / 10.0)
            for fo in system.getForces():
                if isinstance(fo, openmm.MonteCarloBarostat):
                    fo.setRandomNumberSeed((seed_w + start_chunk) % 2147483647)
            integ = openmm.LangevinMiddleIntegrator(TEMP_K * unit.kelvin, FRICTION / unit.picosecond, DT_PS * unit.picoseconds)
            integ.setRandomNumberSeed((seed_w + start_chunk) % 2147483647)
            ctx = openmm.Context(system, integ, plat, {"Precision": "mixed"})
            if start_chunk == 0:
                if w["start_from"] == "minimised":
                    st = openmm.XmlSerializer.deserialize(open(os.path.join(SYS_DIR, "minimised_state.xml"), encoding="utf-8").read())
                    ctx.setPeriodicBoxVectors(*st.getPeriodicBoxVectors())
                    ctx.setPositions(st.getPositions())
                    ctx.setVelocitiesToTemperature(TEMP_K * unit.kelvin, seed_w)
                    how = "from the minimised crystal state"
                else:
                    src = os.path.join(win_dir(w["start_from"]), "end_state.xml")
                    if not os.path.exists(src):
                        raise RuntimeError(f"window {c:+.1f}: its start {src} does not exist yet")
                    ctx.setState(openmm.XmlSerializer.deserialize(open(src, encoding="utf-8").read()))
                    how = f"from the end of window {w['start_from']:+.1f}"
                L(f"[window {w['n']}/{len(plan['windows'])}] centre {c:+.1f} A: new, {how}, on "
                  f"{plat.getPropertyValue(ctx, 'DeviceName')}")
            else:
                with open(os.path.join(d, f"state_{start_chunk:03d}.xml"), encoding="utf-8") as f:
                    ctx.setState(openmm.XmlSerializer.deserialize(f.read()))
                prog["resumes"].append({"time": datetime.datetime.now().isoformat(timespec="seconds"),
                                        "from_chunk": start_chunk})
                L(f"[window {w['n']}/{len(plan['windows'])}] centre {c:+.1f} A: RESUMED after chunk "
                  f"{start_chunk} of {target} (new thermostat seed {(seed_w + start_chunk) % 2147483647})")
            ctx.setParameter("s0", c / 10.0)            # a loaded state carries its neighbour's centre
            ctx.setParameter("k_umb", K_UMB)
            n_warm = WARM_CHUNKS if w["n"] == 1 else 0
            first_full = n_warm + SETTLE_CHUNKS + KEEP_CHUNKS
            for k in range(start_chunk, target):
                ctx.setParameter("k_restr", RESTRAINT_K if k < n_warm else 0.0)
                samples, frames, rgs = [], [], []
                for j in range(CHUNK_STEPS // SAMPLE_STEPS):
                    integ.step(SAMPLE_STEPS)
                    P = ctx.getState(getPositions=True, enforcePeriodicBox=False).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
                    t_ps = (k * CHUNK_STEPS + (j + 1) * SAMPLE_STEPS) * DT_PS
                    samples.append([t_ps] + cv_values(P, g))
                    cxyz = P[g["ca"]]
                    rgs.append(float(np.sqrt(((cxyz - cxyz.mean(0)) ** 2).sum(1).mean())))
                    if (j + 1) % FRAME_EVERY == 0:
                        frames.append(P[:n_dry].astype(np.float32))
                e = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
                if not math.isfinite(e):
                    raise RuntimeError(f"window {c:+.1f}: energy not finite at chunk {k + 1}")
                arr = np.array(samples, dtype=np.float64)
                if (not np.all(np.isfinite(arr))) or min(rgs) < 1.30 or max(rgs) > 1.60 or np.any(arr[:, 4] < 1e-6):
                    raise RuntimeError(f"window {c:+.1f}: the system broke during chunk {k + 1} (barrel CA radius of "
                                       f"gyration {min(rgs):.3f} to {max(rgs):.3f} nm, expected 1.30 to 1.60; "
                                       f"smallest farnesol distance from the axis {np.nanmin(arr[:, 4]):.3f} A). "
                                       f"This chunk was NOT saved.")
                import io
                b1 = io.BytesIO(); np.save(b1, np.array(samples, dtype=np.float64))
                write_atomic(os.path.join(d, f"cv_{k + 1:03d}.npy"), b1.getvalue(), binary=True)
                b2 = io.BytesIO(); np.save(b2, np.stack(frames))
                write_atomic(os.path.join(d, f"frames_{k + 1:03d}.npy"), b2.getvalue(), binary=True)
                full = ctx.getState(getPositions=True, getVelocities=True, getParameters=True, enforcePeriodicBox=False)
                xml = openmm.XmlSerializer.serialize(full)
                write_atomic(os.path.join(d, f"state_{k + 1:03d}.xml"), xml)
                if k + 1 == first_full and not os.path.exists(os.path.join(d, "end_state.xml")):
                    write_atomic(os.path.join(d, "end_state.xml"), xml)
                prog["chunks_done"] = k + 1
                write_atomic(os.path.join(d, "progress.json"), json.dumps(prog, indent=1))
                old = os.path.join(d, f"state_{k - 1:03d}.xml")      # keep the last two saves only
                if os.path.exists(old):
                    os.remove(old)
                session_steps += CHUNK_STEPS; remaining -= 1
                rate = session_steps / max(time.time() - session_t0, 1e-9)
                eta_h = remaining * CHUNK_STEPS / rate / 3600
                if k < n_warm:
                    phase = "warm-up"
                elif k < n_warm + SETTLE_CHUNKS:
                    phase = "settling"
                else:
                    phase = f"kept {(k + 1 - n_warm - SETTLE_CHUNKS) * 50 / 1000:.2f} ns"
                sv = np.array(samples)[:, 1]
                L(f"   {c:+5.1f} A: chunk {k + 1}/{target} ({phase}) | s {sv.mean():+6.2f} +/- {sv.std():.2f} A | "
                  f"{rate * DT_PS / 1000 * 86400:.0f} ns/day | all windows done in ~{eta_h:.1f} h")
            L(f"   {c:+5.1f} A: FINISHED")
            del ctx
    except KeyboardInterrupt:
        L("STOPPED by you (Ctrl+C). Everything up to the last saved chunk is kept. "
          "Run the same command (python scripts\\axial_free_energy.py 2) to continue.")
    except Exception as e:
        L("ERROR in section 2: " + (str(e).splitlines()[0] if str(e) else repr(e)))
        L(traceback.format_exc(), show=False)
    finally:
        keep_awake(False)
    left = [w for w in plan["windows"] if progress_of(w["centre_A"])["chunks_done"] < target_chunks(w, plan)]
    L("SECTION 2 STATUS: " + ("ALL WINDOWS FINISHED - ready for section 3" if not left
                             else f"{len(left)} window(s) not finished yet; run the same command again"))
    L("# ---- END OF SECTION 2 (this session) ----")
    L.close()


# --------------------------------------------------------------------------
# Section 3: MBAR profile, errors, checks
# --------------------------------------------------------------------------
def section3():
    L = Log("axial_free_energy_section3_pmf.txt")
    L("# ---- SECTION 3: PMF " + datetime.datetime.now().isoformat(timespec="seconds") + " ----")
    import pymbar
    from pymbar import timeseries
    from scipy.special import logsumexp
    if not os.path.exists(PLAN):
        L("STOPPED: no plan.json; run section 1."); L.close(); return
    plan = load_json(PLAN)
    left = [w for w in plan["windows"] if progress_of(w["centre_A"])["chunks_done"] < target_chunks(w, plan)]
    if left:
        L(f"STOPPED: {len(left)} window(s) not finished: " + " ".join(f"{w['centre_A']:+.1f}" for w in left) +
          ". Run section 2 first."); L.close(); return
    L(f"pymbar {pymbar.__version__} | windows {len(plan['windows'])} | kept per window "
      f"{plan['kept_chunks'] * 50 / 1000:.1f} ns | extended: {plan['extended']} | added windows: {plan['added']}")
    s_cry = plan["s_start_A"]
    beta = 1.0 / (KB_KJ * TEMP_K)
    wins = sorted(plan["windows"], key=lambda w: w["centre_A"])
    centres = np.array([w["centre_A"] for w in wins])

    # kept samples
    data = []
    for w in wins:
        d = win_dir(w["centre_A"])
        arr = np.concatenate([np.load(os.path.join(d, f"cv_{k:03d}.npy"))
                              for k in range(first_kept(w) + 1, target_chunks(w, plan) + 1)])
        data.append(arr)

    def thin(x):
        gi = float(timeseries.statistical_inefficiency(x))
        idx = timeseries.subsample_correlated_data(x, g=gi)
        return np.asarray(x)[np.asarray(idx, dtype=int)], gi

    def profile(xs):
        """xs: list of thinned s arrays (A), one per window in centre order. Returns F (kcal/mol, bins), counts, mbar."""
        N_k = np.array([len(x) for x in xs], dtype=int)
        x_n = np.concatenate(xs)
        u_kn = beta * 0.5 * K_UMB * ((x_n[None, :] - centres[:, None]) / 10.0) ** 2
        mbar = pymbar.MBAR(u_kn, N_k, verbose=False)
        f_k = np.asarray(mbar.f_k)
        log_w = -logsumexp(np.log(N_k)[:, None] + f_k[:, None] - u_kn, axis=0)
        b = np.digitize(x_n, EDGES) - 1
        nb = len(EDGES) - 1
        F = np.full(nb, np.nan); cnt = np.zeros(nb, dtype=int)
        for i in range(nb):
            m = b == i
            cnt[i] = int(m.sum())
            if cnt[i] > 0:
                F[i] = -logsumexp(log_w[m]) * KT_KCAL
        return F, cnt, mbar

    thinned, gs = [], []
    for x in data:
        t, gi = thin(x[:, 1]); thinned.append(t); gs.append(gi)
    F, cnt, mbar = profile(thinned)
    mids = 0.5 * (EDGES[:-1] + EDGES[1:])
    inc = cnt >= MIN_BIN_N
    F = F - np.nanmin(F[inc])

    O = np.asarray(mbar.compute_overlap()["matrix"])
    nbr = np.array([O[i, i + 1] for i in range(len(wins) - 1)])
    L(f"\nOVERLAP between neighbouring windows: lowest {nbr.min():.3f} (between {centres[nbr.argmin()]:+.1f} and "
      f"{centres[nbr.argmin() + 1]:+.1f} A); rule 0.03 or more")
    bad = [i for i in np.argsort(nbr) if nbr[i] < OVERLAP_MIN]
    if bad:
        room = MAX_INSERT - plan["added"]
        if room > 0:
            new = []
            for i in bad[:room]:
                lo, hi = centres[i], centres[i + 1]
                mid = 0.5 * (lo + hi)
                src = lo if abs(lo - FIRST) <= abs(hi - FIRST) else hi
                new.append({"n": len(plan["windows"]) + len(new) + 1, "centre_A": float(mid),
                            "start_from": float(src), "added": True})
            plan["windows"].extend(new); plan["added"] += len(new)
            write_atomic(PLAN, json.dumps(plan, indent=1))
            write_atomic(CHECK, json.dumps({"time": datetime.datetime.now().isoformat(timespec="seconds"),
                                            "status": "windows_added", "min_overlap": float(nbr.min())}, indent=1))
            L("OVERLAP CHECK: windows ADDED at " + " ".join(f"{w['centre_A']:+.1f}" for w in new) +
              f" A ({plan['added']} of {MAX_INSERT} allowed). Run section 2 again, then section 3 again.")
            L("# ---- END OF SECTION 3 ----"); L.close(); return
        L(f"OVERLAP CHECK: {len(bad)} pair(s) below 0.03 and no added windows left; reported as a limitation.")
    else:
        L("OVERLAP CHECK: met for every neighbouring pair.")

    rng = np.random.default_rng(SEED)
    boots = []
    for _b in range(N_BOOT):
        xs = [x[rng.integers(0, len(x), len(x))] for x in thinned]
        Fb, cb, _m = profile(xs)
        Fb = Fb - np.nanmin(Fb[inc])
        boots.append(Fb)
    SD = np.nanstd(np.array(boots), axis=0)

    hF, hc = [], []
    for part in (0, 1):
        xs = []
        for x in data:
            h = len(x) // 2
            seg = x[:h, 1] if part == 0 else x[h:, 1]
            xs.append(thin(seg)[0])
        Fh, ch, _m = profile(xs)
        hF.append(Fh); hc.append(ch)
    share = (hc[0] >= MIN_BIN_N) & (hc[1] >= MIN_BIN_N) & (mids >= -14.0) & (mids <= 14.0)
    a0 = hF[0] - np.mean(hF[0][share]); a1 = hF[1] - np.mean(hF[1][share])
    diff = np.abs(a0 - a1)
    maxdiff = float(np.max(diff[share]))
    converged = maxdiff <= KT_KCAL
    L(f"\nHALVES CHECK: largest difference {maxdiff:.3f} kcal/mol at s {mids[share][np.argmax(diff[share])]:+.2f} A, "
      f"over {int(share.sum())} shared bins; kT = {KT_KCAL:.3f}. "
      + ("CONVERGED." if converged else "NOT CONVERGED to within kT."))

    L("\nPER WINDOW (kept data):")
    L(f"  {'centre':>7s} {'kept':>6s} {'g ps':>6s} {'thin':>5s} {'mean s':>7s} {'sd s':>5s} {'tilt':>5s} "
      f"{'tiltmax':>7s} {'axis d':>6s} {'OH up':>6s} {'overlap->next':>13s}")
    wrows = []
    for i, (w, x) in enumerate(zip(wins, data)):
        up = float(np.mean(x[:, 5] > 0))
        ov = nbr[i] if i < len(nbr) else float("nan")
        L(f"  {w['centre_A']:+7.1f} {len(x):6d} {gs[i]:6.1f} {len(thinned[i]):5d} {x[:, 1].mean():+7.2f} {x[:, 1].std():5.2f} "
          f"{x[:, 3].mean():5.1f} {x[:, 3].max():7.1f} {x[:, 4].mean():6.2f} {up:6.2f} {ov:13.3f}")
        wrows.append({"centre_A": w["centre_A"], "run_order": w["n"], "start_from": w["start_from"], "added": w["added"],
                      "n_kept": len(x), "stat_ineff_ps": round(gs[i], 2), "n_thinned": len(thinned[i]),
                      "mean_s_A": round(float(x[:, 1].mean()), 3), "sd_s_A": round(float(x[:, 1].std()), 3),
                      "mean_boxz_A": round(float(x[:, 2].mean()), 3), "tilt_mean_deg": round(float(x[:, 3].mean()), 2),
                      "tilt_max_deg": round(float(x[:, 3].max()), 2), "axis_dist_mean_A": round(float(x[:, 4].mean()), 3),
                      "frac_OH_up": round(up, 3), "overlap_to_next": (round(float(ov), 4) if i < len(nbr) else "")})
    ups = np.array([r["frac_OH_up"] for r in wrows])
    turned = bool(np.any((ups > 0.05) & (ups < 0.95))) or (ups.min() < 0.5 < ups.max())
    L(f"ORIENTATION: OH end up in {ups.min():.2f} to {ups.max():.2f} of samples across windows; "
      + ("farnesol turned over in at least one window." if turned else
         "farnesol did not turn over; the profile belongs to the crystal orientation."))

    Fi = np.where(inc, F, np.nan)
    rng_F = float(np.nanmax(Fi))
    n_kt = int(np.sum(Fi <= KT_KCAL))
    lo = int(np.nanargmin(Fi))
    cb = int(np.digitize([s_cry], EDGES)[0] - 1)
    L("\nPROFILE SUMMARY (included bins only; zero at the lowest; offsets from the crystal value "
      f"s = {s_cry:+.2f} A):")
    L(f"  bins included {int(inc.sum())} of {len(mids)} (left out, fewer than {MIN_BIN_N} thinned samples: "
      + (" ".join(f"{m:+.2f}" for m in mids[~inc]) if (~inc).any() else "none") + ")")
    L(f"  range across the lumen {rng_F:.2f} kcal/mol; bins within kT of the lowest {n_kt} of {int(inc.sum())}")
    L(f"  lowest at s {mids[lo]:+.2f} A (offset {mids[lo] - s_cry:+.2f} A)")
    if 0 <= cb < len(mids) and inc[cb]:
        L(f"  crystal-position bin s {mids[cb]:+.2f} A: {F[cb]:.2f} +/- {SD[cb]:.2f} kcal/mol above the lowest")
    else:
        L("  crystal-position bin not included")
    mins = [i for i in range(1, len(mids) - 1) if inc[i] and inc[i - 1] and inc[i + 1]
            and F[i] < F[i - 1] and F[i] < F[i + 1]]
    L("  local minima at s " + (" ".join(f"{mids[i]:+.2f}" for i in mins) if mins else "none") +
      ("; spacings " + " ".join(f"{b - a:.2f}" for a, b in zip(mids[mins][:-1], mids[mins][1:])) + " A" if len(mins) > 1 else ""))
    L(f"  bootstrap error per bin: median {np.nanmedian(SD[inc]):.2f}, largest {np.nanmax(SD[inc]):.2f} kcal/mol")
    L("\nPROFILE (kcal/mol):")
    L(f"  {'s A':>7s} {'offset':>7s} {'PMF':>6s} {'+/-':>5s} {'n thin':>6s} {'half 1':>7s} {'half 2':>7s}")
    prow = []
    for i, m in enumerate(mids):
        L(f"  {m:+7.2f} {m - s_cry:+7.2f} " + (f"{F[i]:6.2f} {SD[i]:5.2f}" if inc[i] else f"{'-':>6s} {'-':>5s}") +
          f" {cnt[i]:6d} " + (f"{a0[i]:+7.2f} {a1[i]:+7.2f}" if share[i] else f"{'-':>7s} {'-':>7s}"))
        prow.append({"s_A": round(float(m), 3), "offset_from_crystal_A": round(float(m - s_cry), 3),
                     "pmf_kcal": (round(float(F[i]), 4) if inc[i] else ""), "sd_kcal": (round(float(SD[i]), 4) if inc[i] else ""),
                     "n_thinned": int(cnt[i]), "included": bool(inc[i]),
                     "half1_aligned_kcal": (round(float(a0[i]), 4) if share[i] else ""),
                     "half2_aligned_kcal": (round(float(a1[i]), 4) if share[i] else "")})

    import csv
    for name, rows in (("pmf_6EIZ_farnesol.csv", prow), ("pmf_6EIZ_windows.csv", wrows)):
        with open(os.path.join(ROOT, "results", name), "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    write_atomic(CHECK, json.dumps({"time": datetime.datetime.now().isoformat(timespec="seconds"),
                                    "status": "analysed", "converged": bool(converged), "halves_max_kcal": maxdiff,
                                    "min_overlap": float(nbr.min()), "extended": plan["extended"]}, indent=1))
    L("\nwritten: results/pmf_6EIZ_farnesol.csv, results/pmf_6EIZ_windows.csv, data/md_inputs/PMF/section3_check.json")
    if not converged and not plan["extended"]:
        hrs = len(plan["windows"]) * KEEP_CHUNKS * 50 / 1000 / load_json(OK_FILE).get("ns_per_day", 120.0) * 24
        L(f"NOT CONVERGED: one extension is allowed, about {hrs:.0f} h: "
          "python scripts\\axial_free_energy.py 2 extend then section 3 again.")
    L("# ---- END OF SECTION 3 ----")
    L.close()


if __name__ == "__main__":
    sec = sys.argv[1] if len(sys.argv) > 1 else ""
    if sec == "1":
        section1()
    elif sec == "2":
        section2(extend=(len(sys.argv) > 2 and sys.argv[2] == "extend"))
    elif sec == "3":
        section3()
    else:
        print("usage: python scripts\\axial_free_energy.py 1 | 2 | 2 extend | 3")
