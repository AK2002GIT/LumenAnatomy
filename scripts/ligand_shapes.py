"""Build ligand 3D shapes, measure each ligand radius, and tabulate the geometric predictor and the size and radius baselines.

Run from the repository root:  python scripts/ligand_shapes.py
"""
import os, sys, csv, json, math, time, hashlib, datetime, platform, re, shutil
import numpy as np
from concurrent.futures import ProcessPoolExecutor

ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASES   = os.path.join(ROOT, "data", "barrel_ligand_cases.csv")
LUMEN   = os.path.join(ROOT, "results", "lumen_summary.csv")
SCRIPT7 = os.path.join(ROOT, "scripts", "lumen_profiles.py")
LIGDIR  = os.path.join(ROOT, "data", "ligands")
WORK    = os.path.join(ROOT, "results", "ligand_work")
LOGS    = os.path.join(ROOT, "results", "logs")
OUT_SHAPES = os.path.join(ROOT, "results", "ligand_shapes.csv")
OUT_PRED   = os.path.join(ROOT, "results", "geometry_predictors.csv")
OUT_POST   = os.path.join(ROOT, "results", "geometry_predictors_pooled.csv")

SEED1, SEED2 = 20261031, 20261107
NCONF, NCONF_BIG, NFIRST = 300, 1000, 200
WIN, WIN2, CONV_TOL = 10.0, 5.0, 0.05      # kcal/mol, kcal/mol, A
NDIR, NREFINE = 4000, 10
TOL_CHECK = 0.01
WORKERS = max(1, (os.cpu_count() or 2) - 1)

# SIMPLE2 radii, copied from lumen_profiles (SIMPLE2_RAD, mdahole2 0.5.0).
# Section 1 re-reads lumen_profiles and stops if any value differs.
SIMPLE2 = {"C": 1.85, "N": 1.75, "O": 1.65, "S": 2.00, "P": 2.10, "H": 1.00}

EZ_SET = {
    "DPH": "C1=CC=C(C=C1)/C=C/C=C/C=C/C2=CC=CC=C2",
    "Methyl orange": "CN(C)C1=CC=C(C=C1)/N=N/C2=CC=C(C=C2)S(=O)(=O)[O-]",
}
# Allowed leftover: the FPP phosphorus is flagged by RDKit as a possible
# stereocentre only because =O and -OH are written apart; it is not real.
ALLOWED_UNSPEC = {"Farnesyl diphosphate (FPP)": [("Atom_Tetrahedral", "P")]}

SEC_NAMES = {1: "shape_checks", 2: "ligand_forms", 3: "shapes_seed1",
             4: "repeat_seed2_hydrogens", 5: "ligand_shapes_csv",
             6: "geometry_predictors"}

# ----------------------------------------------------------------- logging
class Tee:
    def __init__(self, path):
        if os.path.exists(path):
            n = 1
            while os.path.exists(path[:-4] + f"_previous_run{n}.txt"):
                n += 1
            os.rename(path, path[:-4] + f"_previous_run{n}.txt")
        self.f = open(path, "w", encoding="utf-8")
    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n"); self.f.flush()

def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")

# ------------------------------------------------- r_lig: the measuring code
FIB = None
def fib_hemisphere(n):
    i = np.arange(n) + 0.5
    z = i / n
    rr = np.sqrt(1.0 - z * z)
    phi = i * math.pi * (3.0 - math.sqrt(5.0))
    return np.stack([rr * np.cos(phi), rr * np.sin(phi), z], 1)

def frame(U):
    a = np.where(np.abs(U[:, [0]]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    e1 = np.cross(U, a); e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(U, e1)
    return e1, e2

def project(X, U):
    e1, e2 = frame(U)
    return np.stack([e1 @ X.T, e2 @ X.T], -1)          # (B, n, 2)

TSTEPS = np.array([1.0, 0.5, 0.25, 0.1, 0.03, 0.01, 0.0])
BETAS_COARSE = (10.0, 100.0)
BETAS_FINE = (10.0, 100.0, 1000.0, 10000.0)
NEWTON_IT = 8

def _fbeta(c, P, r, beta):
    d = np.sqrt(((c[..., None, :] - P) ** 2).sum(-1)) + r
    m = d.max(-1)
    return m + np.log(np.exp(beta * (d - m[..., None])).sum(-1)) / beta

def circle_radius(P, r, betas=BETAS_FINE):
    """Smallest circle holding every disc (centre P[b,i], radius r[i]), for
    each of B projections at once. Smooth max (log-sum-exp) with Newton steps,
    beta raised in stages; the value returned is the TRUE max at the centre
    found, so it can only be at or above the exact answer."""
    B, n, _ = P.shape
    c = (P.min(1) + P.max(1)) / 2.0
    I = np.eye(2)
    ar = np.arange(B)
    for beta in betas:
        for _ in range(NEWTON_IT):
            D = c[:, None, :] - P
            d = np.maximum(np.sqrt((D ** 2).sum(-1)), 1e-9)
            u = D / d[..., None]
            g = d + r
            e = np.exp(beta * (g - g.max(1, keepdims=True)))
            w = e / e.sum(1, keepdims=True)
            grad = (w[..., None] * u).sum(1)
            uu = u[..., :, None] * u[..., None, :]
            H = ((w / d)[..., None, None] * (I - uu)).sum(1) \
                + beta * ((w[..., None, None] * uu).sum(1) - grad[:, :, None] * grad[:, None, :]) \
                + 1e-9 * I
            step = -np.linalg.solve(H, grad[..., None])[..., 0]
            sl = np.linalg.norm(step, axis=1, keepdims=True)
            step = step * np.minimum(1.0, 2.0 / np.maximum(sl, 1e-12))
            cand = c[None] + TSTEPS[:, None, None] * step[None]
            cnew = cand[_fbeta(cand, P, r, beta).argmin(0), ar]
            moved = np.abs(cnew - c).max()
            c = cnew
            if moved < 1e-10:
                break
    true = (np.sqrt(((c[:, None, :] - P) ** 2).sum(-1)) + r).max(1)
    return true, c

OFFS = np.array([(a, b) for a in (-1.0, 0.0, 1.0) for b in (-1.0, 0.0, 1.0)])

def rlig(X, r, fixed_dir=None):
    global FIB
    X = np.asarray(X, float); X = X - X.mean(0); r = np.asarray(r, float)
    if fixed_dir is not None:
        U = np.asarray(fixed_dir, float)[None]; U = U / np.linalg.norm(U)
        v, _ = circle_radius(project(X, U), r)
        return float(v[0]), U[0], _length(X, r, U[0])
    if FIB is None:
        FIB = fib_hemisphere(NDIR)
    coarse, _ = circle_radius(project(X, FIB), r, BETAS_COARSE)
    idx = np.argsort(coarse, kind="stable")[:NREFINE]
    U = FIB[idx].copy()
    cur, _ = circle_radius(project(X, U), r)
    delta = np.full(len(U), math.radians(2.5))
    ar = np.arange(len(U))
    for _ in range(60):
        if delta.max() < 1e-6:
            break
        e1, e2 = frame(U)
        cand = U[:, None, :] + delta[:, None, None] * (OFFS[None, :, [0]] * e1[:, None, :]
                                                       + OFFS[None, :, [1]] * e2[:, None, :])
        cand /= np.linalg.norm(cand, axis=2, keepdims=True)
        vals, _ = circle_radius(project(X, cand.reshape(-1, 3)), r)
        vals = vals.reshape(len(U), len(OFFS))
        j = vals.argmin(1)
        better = vals[ar, j] < cur - 1e-9
        U = np.where(better[:, None], cand[ar, j], U)
        cur = np.where(better, vals[ar, j], cur)
        delta = np.where(better, delta, delta / 2.0)
    k = int(np.argmin(cur))
    return float(cur[k]), U[k], _length(X, r, U[k])

def _rlig_job(xr):
    return rlig(xr[0], xr[1])

def rlig_many(items):
    """rlig for a list of (X, r), in parallel. Each shape is measured on its
    own, so the answers do not depend on the order or the number of workers."""
    if WORKERS == 1 or len(items) < 2:
        return [rlig(X, r) for X, r in items]
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        return list(ex.map(_rlig_job, items, chunksize=max(1, len(items) // (4 * WORKERS))))

def _length(X, r, u):
    s = X @ u
    return float((s + r).max() - (s - r).min())

# ------------------------------------------------------------ RDKit helpers
def rd():
    from rdkit import Chem, rdBase
    from rdkit.Chem import AllChem, Descriptors
    return Chem, AllChem, Descriptors, rdBase

def read_cases(cols):
    with open(CASES, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    head = rows[0]
    ix = [head.index(c) for c in cols]
    return [[row[i] for i in ix] for row in rows[1:]]

def ez_smiles(m):
    """Isomeric SMILES with tetrahedral marks cleared, E/Z kept."""
    Chem = rd()[0]
    m = Chem.Mol(m)
    for a in m.GetAtoms():
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    return Chem.MolToSmiles(m)

def ligand_forms(log=None):
    Chem, AllChem, Descriptors, _ = rd()
    out, order = {}, []
    for name, smi in read_cases(["ligand_name", "ligand_smiles"]):
        if name in out:
            if out[name]["csv_smiles"] != smi:
                raise SystemExit(f"STOP: {name} has two different SMILES in the CSV")
            continue
        order.append(name)
        m = Chem.MolFromSmiles(smi)
        frags = sorted(Chem.GetMolFrags(m, asMols=True), key=lambda x: -x.GetNumHeavyAtoms())
        parent, removed = frags[0], [Chem.MolToSmiles(x) for x in frags[1:]]
        changes = []
        if removed:
            changes.append("counter-ion removed: " + " ".join(removed))
        psmi = Chem.MolToSmiles(parent)
        if name in EZ_SET:
            new = Chem.MolFromSmiles(EZ_SET[name])
            a, b = Chem.Mol(parent), Chem.Mol(new)
            Chem.RemoveStereochemistry(a); Chem.RemoveStereochemistry(b)
            if Chem.MolToSmiles(a) != Chem.MolToSmiles(b):
                raise SystemExit(f"STOP: E/Z string for {name} is not the CSV molecule")
            parent = new
            changes.append("E/Z set")
        unspec = []
        for si in Chem.FindPotentialStereo(parent):
            if si.specified.name != "Specified":
                unspec.append((si.type.name, parent.GetAtomWithIdx(si.centeredOn).GetSymbol()
                               if si.type.name.startswith("Atom") else
                               parent.GetBondWithIdx(si.centeredOn).GetBeginAtom().GetSymbol()))
        allowed = ALLOWED_UNSPEC.get(name, [])
        if [u for u in unspec if u not in allowed]:
            raise SystemExit(f"STOP: {name} still has unset stereo: {unspec}")
        out[name] = dict(csv_smiles=smi, smiles=Chem.MolToSmiles(parent), mol=parent,
                         changes="; ".join(changes) or "none", unspec_allowed=unspec,
                         mw=Descriptors.MolWt(parent), heavy=parent.GetNumHeavyAtoms(),
                         charge=Chem.GetFormalCharge(parent),
                         elements="".join(sorted(set(a.GetSymbol() for a in parent.GetAtoms()))))
    return out, order

def build(mol, seed, nconf, log):
    Chem, AllChem, _, _ = rd()
    from rdkit.Chem import rdForceFieldHelpers
    mh = Chem.AddHs(mol)
    p = AllChem.ETKDGv3(); p.randomSeed = seed; p.numThreads = 1
    cids = list(AllChem.EmbedMultipleConfs(mh, numConfs=nconf, params=p))
    if not rdForceFieldHelpers.MMFFHasAllMoleculeParams(mh):
        raise SystemExit("STOP: MMFF94s has no parameters for this ligand")
    res = AllChem.MMFFOptimizeMoleculeConfs(mh, numThreads=1, maxIters=2000, mmffVariant="MMFF94s")
    ref = ez_smiles(mol)
    shapes = []
    for k, cid in enumerate(cids):
        m2 = Chem.Mol(mh, confId=cid)
        Chem.AssignStereochemistryFrom3D(m2)
        got = ez_smiles(Chem.RemoveHs(m2))
        ok = got == ref
        shapes.append(dict(cid=int(cid), energy=float(res[k][1]), notconv=int(res[k][0]), ez_ok=bool(ok),
                           ez_smiles=None if ok else got))
    allx = np.concatenate([mh.GetConformer(c).GetPositions() for c in cids])
    md5 = hashlib.md5(np.ascontiguousarray(allx).tobytes()).hexdigest()
    return mh, shapes, md5

def heavy_xr(mh, cid, with_h=False):
    X = mh.GetConformer(cid).GetPositions()
    el = [a.GetSymbol() for a in mh.GetAtoms()]
    keep = [i for i, e in enumerate(el) if with_h or e != "H"]
    return X[keep], np.array([SIMPLE2[el[i]] for i in keep])

def measure(mh, shapes, log, label):
    """r_lig for every shape within WIN of the lowest energy of the first
    NFIRST shapes (this covers the 10 and 5 kcal windows of all shapes and of
    the first-200 subset), then the window minima."""
    E = np.array([s["energy"] for s in shapes])
    ok = np.array([s["ez_ok"] for s in shapes])
    first = np.array([i < NFIRST for i in range(len(shapes))])
    cut = E[first & ok].min() + WIN
    t0 = time.time()
    todo = []
    for s in shapes:
        s["r"] = None
        if s["ez_ok"] and s["energy"] <= cut:
            todo.append(s)
    got = rlig_many([heavy_xr(mh, s["cid"]) for s in todo])
    for s, (v, u, L) in zip(todo, got):
        s["r"], s["dir"], s["len"] = v, [float(x) for x in u], L
    def wmin(mask, win):
        Em = E[mask].min()
        cand = [s for s, m in zip(shapes, mask) if m and s["energy"] - Em <= win + 1e-12]
        best = min(cand, key=lambda s: (s["r"], s["cid"]))
        return best, len(cand)
    b10, n10 = wmin(ok, WIN)
    b5, n5 = wmin(ok, WIN2)
    b200, _ = wmin(first & ok, WIN)
    low = min((s for s in shapes if s["ez_ok"]), key=lambda s: (s["energy"], s["cid"]))
    ezfail = [dict(cid=s["cid"], dE_kcal=round(s["energy"] - float(E[ok].min()), 2), became=s["ez_smiles"])
              for s in shapes if not s["ez_ok"]]
    return dict(r_lig=b10["r"], best_cid=b10["cid"], best_len=b10["len"], best_dir=b10["dir"],
                n_kept10=n10, n_kept5=n5, r5=b5["r"], r200=b200["r"],
                r_lowE=low["r"], low_cid=low["cid"], emin=float(E[ok].min()), ez_fail_list=ezfail,
                n_shapes=len(shapes), n_notconv=int(sum(s["notconv"] for s in shapes)),
                n_ez_fail=int(sum(not s["ez_ok"] for s in shapes)),
                seconds_measure=round(time.time() - t0, 1))

def run_ligand(name, form, seed, log, workdir):
    path = os.path.join(workdir, slug(name) + ".json")
    if os.path.exists(path):
        d = json.load(open(path, encoding="utf-8"))
        log(f"  {name}: already done in an earlier run, read from {os.path.relpath(path, ROOT)}")
        return d, None
    t0 = time.time()
    mh, shapes, md5 = build(form["mol"], seed, NCONF, log)
    res = measure(mh, shapes, log, name); res["nconf_used"] = NCONF; res["md5_300"] = md5
    res["conv_diff"] = abs(res["r200"] - res["r_lig"])
    res["r_lig_300"] = res["r_lig"]
    if res["conv_diff"] > CONV_TOL:
        log(f"  {name}: first-200 and 300 differ by {res['conv_diff']:.3f} A > {CONV_TOL}; rerun with {NCONF_BIG}")
        mh, shapes, md5 = build(form["mol"], seed, NCONF_BIG, log)
        r2 = measure(mh, shapes, log, name)
        r2.update(nconf_used=NCONF_BIG, md5_300=res["md5_300"], md5_big=md5,
                  conv_diff=res["conv_diff"], r_lig_300=res["r_lig_300"])
        res = r2
    res["seed"] = seed; res["seconds_total"] = round(time.time() - t0, 1)
    res["shapes"] = [{k: s[k] for k in ("cid", "energy", "notconv", "ez_ok", "r")} for s in shapes]
    os.makedirs(workdir, exist_ok=True)
    json.dump(res, open(path, "w", encoding="utf-8"), indent=1)
    return res, mh

# ================================================================= sections
def section1(log):
    from rdkit import rdBase
    import numpy
    log("Python", sys.version.split()[0], "|", platform.platform())
    log("numpy", numpy.__version__, "| rdkit", rdBase.rdkitVersion)
    # radii against lumen_profiles
    txt = open(SCRIPT7, encoding="utf-8").read()
    s7 = {m.group(1): float(m.group(2)) for m in re.finditer(r"^VDWR (\w)\?\?\? \?\?\? ([\d.]+)", txt, re.M)}
    log("SIMPLE2 in lumen_profiles:", s7)
    for e, v in SIMPLE2.items():
        if s7.get(e) != v:
            raise SystemExit(f"STOP: radius for {e} is {v} here and {s7.get(e)} in lumen_profiles")
    log("Radii match lumen_profiles: C N O S P H")
    rng = np.random.default_rng(SEED1)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    shift = np.array([5.0, -3.0, 7.0])
    rod = np.array([[0, 0, z] for z in np.arange(10) * 1.0])
    ring = np.array([[1.39 * math.cos(k * math.pi / 3), 1.39 * math.sin(k * math.pi / 3), 0] for k in range(6)])
    rC = lambda X: np.full(len(X), SIMPLE2["C"])
    want_ring = 1.39 * math.cos(math.pi / 6) + 1.85
    tests = [
        ("rod of 10 C, full search", rod, None, 1.85),
        ("rod, rotated and moved", rod @ Q.T + shift, None, 1.85),
        ("ring of 6 C, full search (edge-on)", ring, None, want_ring),
        ("ring, rotated and moved", ring @ Q.T + shift, None, want_ring),
        ("ring, face-on, direction fixed", ring, [0, 0, 1], 3.24),
        ("ring rotated, face-on, direction fixed", ring @ Q.T + shift, Q @ np.array([0, 0, 1.0]), 3.24),
    ]
    ok = True
    for lab, X, fd, want in tests:
        v, u, L = rlig(X, rC(X), fixed_dir=fd)
        d = v - want; ok &= abs(d) <= TOL_CHECK
        log(f"  {lab:42s} got {v:.4f}  planted {want:.4f}  diff {d:+.4f}  {'PASS' if abs(d) <= TOL_CHECK else 'FAIL'}")
    a = rlig(ring @ Q.T + shift, rC(ring))[0]; b = rlig(ring @ Q.T + shift, rC(ring))[0]
    log(f"  repeat run identical: {a == b} ({a!r} vs {b!r})"); ok &= (a == b)
    # circle step against a fine grid, 20 random disc sets
    worst = 0.0
    for t in range(20):
        P = rng.normal(scale=2.0, size=(1, 12, 2)); r = rng.choice([1.65, 1.75, 1.85, 2.0, 2.1], 12)
        v, c = circle_radius(P, r)
        g = np.linspace(-0.3, 0.3, 241)
        G = c[0] + np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
        gv = (np.sqrt(((G[:, None, :] - P[0]) ** 2).sum(-1)) + r).max(1).min()
        worst = max(worst, v[0] - gv)
    log(f"  circle step vs 0.0025 A grid, 20 random sets: worst excess {worst:+.5f} A "
        f"{'PASS' if worst <= 1e-3 else 'FAIL'}"); ok &= worst <= 1e-3
    # timing on a made-up 40-atom blob
    X = rng.uniform([-6, -2, -2], [6, 2, 2], size=(40, 3))
    t0 = time.time(); one = rlig(X, rC(X)); dt = time.time() - t0
    blobs = [rng.uniform([-6, -2, -2], [6, 2, 2], size=(40, 3)) for _ in range(4 * WORKERS)]
    blobs[0] = X
    t0 = time.time(); many = rlig_many([(B, rC(B)) for B in blobs]); dp = (time.time() - t0) / len(blobs)
    log(f"  parallel answer identical to single: {many[0][0] == one[0]}"); ok &= many[0][0] == one[0]
    log(f"  timing: one 40-atom shape {dt:.2f} s alone; {WORKERS} workers give {dp:.2f} s per shape."
        f" Section 3 measures up to about {12 * NCONF} shapes, so roughly {12 * NCONF * dp / 60:.0f} min;"
        f" section 4 about the same")
    log("SECTION 1 RESULT:", "ALL PASS" if ok else "FAILED - stop and report")

def section2(log):
    forms, order = ligand_forms(log)
    log("Columns read from the CSV: ligand_name, ligand_smiles")
    log(f"{len(order)} ligands")
    for n in order:
        f = forms[n]
        log(f"\n{n}\n  CSV SMILES   {f['csv_smiles']}\n used SMILES  {f['smiles']}"
            f"\n changes      {f['changes']}\n charge {f['charge']:+d}  heavy atoms {f['heavy']}"
            f"  elements {f['elements']}  MW (P0-L) {f['mw']:.3f}"
            f"\n stereo left unset (allowed): {f['unspec_allowed'] or 'none'}")
    bad = [n for n in order if set(forms[n]["elements"]) - set(SIMPLE2)]
    if bad:
        raise SystemExit(f"STOP: element with no SIMPLE2 radius in {bad}")
    log("\nEvery element has a SIMPLE2 radius. Every E/Z mark is set.")

def section3(log):
    forms, order = ligand_forms()
    wd = os.path.join(WORK, f"seed{SEED1}")
    os.makedirs(LIGDIR, exist_ok=True)
    Chem = rd()[0]
    for n in order:
        log(f"\n{n}")
        res, mh = run_ligand(n, forms[n], SEED1, log, wd)
        if mh is not None:
            low = res["low_cid"]
            m = Chem.Mol(mh, confId=low)
            m.SetProp("_Name", n)
            m.SetProp("source", f"ligand_shapes.py section 3, ETKDGv3 seed {SEED1}, MMFF94s, lowest energy of {res['nconf_used']}")
            m.SetProp("MMFF94s_energy_kcal_mol", f"{res['emin']:.4f}")
            m.SetProp("smiles_used", forms[n]["smiles"])
            w = Chem.SDWriter(os.path.join(LIGDIR, slug(n) + ".sdf")); w.write(m); w.close()
        log(f"  shapes {res['n_shapes']} | MMFF not converged {res['n_notconv']} | E/Z wrong {res['n_ez_fail']}"
            f" | kept 10 kcal {res['n_kept10']} | kept 5 kcal {res['n_kept5']}")
        log(f"  r_lig {res['r_lig']:.3f} A | 5 kcal {res['r5']:.3f} | lowest-energy shape {res['r_lowE']:.3f}"
            f" | first 200 {res['r200']:.3f} (diff {res['conv_diff']:.3f}) | shapes used {res['nconf_used']}"
            f" | length {res['best_len']:.2f} A | {res['seconds_total']} s")
        for x in res.get("ez_fail_list", []):
            log(f"  left out: shape {x['cid']}, {x['dE_kcal']} kcal/mol above the lowest, became {x['became']}")
        if res["n_ez_fail"] > 0.10 * res["n_shapes"]:
            raise SystemExit(f"STOP: {n} has more than 10 per cent of shapes with wrong E/Z")

def section4(log):
    forms, order = ligand_forms()
    w1 = os.path.join(WORK, f"seed{SEED1}")
    w2 = os.path.join(WORK, f"seed{SEED2}")
    out = {}
    for n in order:
        r1 = json.load(open(os.path.join(w1, slug(n) + ".json"), encoding="utf-8"))
        nc = r1["nconf_used"]
        mh, shapes, md5 = build(forms[n]["mol"], SEED1, nc, log)
        same = md5 == (r1["md5_big"] if nc == NCONF_BIG else r1["md5_300"])
        X, r = heavy_xr(mh, r1["best_cid"], with_h=True)
        rh = rlig(X, r)[0]
        Xh, rr = heavy_xr(mh, r1["best_cid"])
        again = rlig(Xh, rr)[0]
        log(f"\n{n}\n repeat seed {SEED1}: coordinates identical {same} | r_lig again {again:.3f} vs {r1['r_lig']:.3f}"
            f"\n with hydrogens (H 1.00 A), same shape: {rh:.3f} A")
        p2 = os.path.join(w2, slug(n) + ".json")
        if os.path.exists(p2):
            r2 = json.load(open(p2, encoding="utf-8"))
        else:
            mh2, sh2, md52 = build(forms[n]["mol"], SEED2, nc, log)
            r2 = measure(mh2, sh2, log, n); r2.update(seed=SEED2, nconf_used=nc, md5=md52)
            r2["shapes"] = [{k: s[k] for k in ("cid", "energy", "notconv", "ez_ok", "r")} for s in sh2]
            os.makedirs(w2, exist_ok=True); json.dump(r2, open(p2, "w", encoding="utf-8"), indent=1)
        log(f"  seed {SEED2}: r_lig {r2['r_lig']:.3f} (diff {r2['r_lig'] - r1['r_lig']:+.3f}) | E/Z wrong {r2['n_ez_fail']}")
        out[n] = dict(repeat_identical=same and again == r1["r_lig"], r_withH=rh,
                      r_seed2=r2["r_lig"], seed2_diff=r2["r_lig"] - r1["r_lig"])
    json.dump(out, open(os.path.join(WORK, "section4_checks.json"), "w", encoding="utf-8"), indent=1)

def section5(log):
    forms, order = ligand_forms()
    c4 = json.load(open(os.path.join(WORK, "section4_checks.json"), encoding="utf-8"))
    cols = ["ligand_name", "smiles_used", "changes", "formal_charge", "heavy_atoms", "MW_P0L",
            "shapes_used", "mmff_not_converged", "ez_wrong", "kept_10kcal", "kept_5kcal",
            "r_lig_A", "r_lig_5kcal_A", "r_lig_lowestE_A", "r_lig_first200_A", "first200_diff_A",
            "r_lig_seed2_A", "seed2_diff_A", "r_lig_withH_A", "length_along_axis_A",
            "repeat_identical", "sdf_file", "r_lig_pooled_A"]
    with open(OUT_SHAPES, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for n in order:
            r = json.load(open(os.path.join(WORK, f"seed{SEED1}", slug(n) + ".json"), encoding="utf-8"))
            k = c4[n]; fm = forms[n]
            w.writerow([n, fm["smiles"], fm["changes"], fm["charge"], fm["heavy"], f"{fm['mw']:.3f}",
                        r["nconf_used"], r["n_notconv"], r["n_ez_fail"], r["n_kept10"], r["n_kept5"],
                        f"{r['r_lig']:.3f}", f"{r['r5']:.3f}", f"{r['r_lowE']:.3f}", f"{r['r200']:.3f}",
                        f"{r['conv_diff']:.3f}", f"{k['r_seed2']:.3f}", f"{k['seed2_diff']:+.3f}",
                        f"{k['r_withH']:.3f}", f"{r['best_len']:.2f}", k["repeat_identical"],
                        "data/ligands/" + slug(n) + ".sdf", f"{min(r['r_lig'], k['r_seed2']):.3f}"])
            log(f"{n:28s} MW {fm['mw']:8.3f}  r_lig {r['r_lig']:.3f}  seed2 {k['r_seed2']:.3f}"
                f"  withH {k['r_withH']:.3f}  repeat {k['repeat_identical']}")
    log("written", os.path.relpath(OUT_SHAPES, ROOT))

def section6(log):
    lig = {r["ligand_name"]: r for r in csv.DictReader(open(OUT_SHAPES, encoding="utf-8"))}
    lum = {r["barrel_id"]: float(r["lumen_radius_A"]) for r in csv.DictReader(open(LUMEN, encoding="utf-8"))
           if r["role"] == "primary"}
    rows = read_cases(["barrel_id", "ligand_name"])
    log("Columns read from the CSV: barrel_id, ligand_name")
    missing = sorted({b for b, _ in rows if b not in lum} | {l for _, l in rows if l not in lig})
    if missing:
        raise SystemExit(f"STOP: no lumen radius or ligand radius for {missing}")
    with open(OUT_PRED, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_row", "barrel_id", "ligand_name", "r_lig_A", "r_lum_A", "P2_A", "P0_L_MW", "P0_B"])
        for i, (b, l) in enumerate(rows, 1):
            rl, rm = float(lig[l]["r_lig_A"]), lum[b]
            w.writerow([i, b, l, f"{rl:.3f}", f"{rm:.3f}", f"{rl - rm:.3f}", lig[l]["MW_P0L"], f"{-rm:.3f}"])
    with open(OUT_POST, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_row", "barrel_id", "ligand_name", "r_lig_pooled_A", "r_lum_A", "P2_pooled_A"])
        for i, (b, l) in enumerate(rows, 1):
            rp, rm = float(lig[l]["r_lig_pooled_A"]), lum[b]
            w.writerow([i, b, l, f"{rp:.3f}", f"{rm:.3f}", f"{rp - rm:.3f}"])
    log("written", os.path.relpath(OUT_POST, ROOT), "")
    log(f"{len(rows)} case rows, {len({b for b, _ in rows})} barrels, {len({l for _, l in rows})} ligands")
    log("written", os.path.relpath(OUT_PRED, ROOT), "(no outcome column read)")

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in "123456" or len(sys.argv[1]) != 1:
        raise SystemExit("usage: python scripts/ligand_shapes.py <section 1-6>")
    k = int(sys.argv[1])
    os.makedirs(LOGS, exist_ok=True)
    log = Tee(os.path.join(LOGS, f"ligand_shapes_section{k}_{SEC_NAMES[k]}.txt"))
    log(f"ligand_shapes.py section {k}  {datetime.datetime.now().isoformat(timespec='seconds')}")
    {1: section1, 2: section2, 3: section3, 4: section4, 5: section5, 6: section6}[k](log)
    log(f"# ---- END OF SECTION {k} ----")
