"""Re-docking control using molecular dynamics with MM/GBSA rescoring.

Run from the repository root:  python scripts/md_mmgbsa_redock.py
"""
import os, sys, io, re, json, csv, math, time, hashlib, platform, datetime, traceback, shutil
import numpy as np

ROOT     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGDIR   = os.path.join(ROOT, "results", "logs")
REC_DIR  = os.path.join(ROOT, "data", "docking_inputs", "receptors")
LIG_DIR  = os.path.join(ROOT, "data", "docking_inputs", "ligands")
REDOCK_DIR   = os.path.join(ROOT, "results", "docking_work", "REDOCK")
AD4_DIR  = os.path.join(ROOT, "results", "docking_work", "redock_ad4")
IN_DIR   = os.path.join(ROOT, "data", "md_inputs", "REDOCK")
WORK_DIR = os.path.join(ROOT, "results", "md_work", "REDOCK")
OK_FILE  = os.path.join(IN_DIR, "section1_ok.json")

FARNESOL_SMILES = "CC(C)=CCC/C(C)=C/CC/C(C)=C/CO"      # as docking_setup_redock
SEEDS = [20261031, 20261107, 20261109]
STARTS = [  # name, barrel, source of the pose
    ("6EIZ_crystal", "6EIZ", "crystal"),
    ("6EIZ_vina",    "6EIZ", os.path.join(REDOCK_DIR,  "primary.pdbqt")),
    ("6EIZ_ad4",     "6EIZ", os.path.join(AD4_DIR, "primary.pdbqt")),
    ("4PN9_crystal", "4PN9", "crystal"),
    ("4PN9_vina",    "4PN9", os.path.join(REDOCK_DIR,  "crossdock_4PN9.pdbqt")),
    ("4PN9_ad4",     "4PN9", os.path.join(AD4_DIR, "crossdock_4PN9.pdbqt")),
]
DOCK_CSV = {"6EIZ_vina": (os.path.join(ROOT, "results", "redock.csv"), "primary"),
            "6EIZ_ad4":  (os.path.join(ROOT, "results", "redock_ad4.csv"), "primary"),
            "4PN9_vina": (os.path.join(ROOT, "results", "redock.csv"), "crossdock_4PN9"),
            "4PN9_ad4":  (os.path.join(ROOT, "results", "redock_ad4.csv"), "crossdock_4PN9")}

TEMP_K, FRICTION, DT_PS, PRESSURE_BAR = 300.0, 1.0, 0.002, 1.0
RESTRAINT_K   = 1000.0          # kJ/mol/nm^2, warm-up only
CHUNK_STEPS   = 25000           # 50 ps per save
FRAME_STEPS   = 5000            # 10 ps per kept frame
WARM_CHUNKS   = 2               # 100 ps
PROD_CHUNKS   = 60              # 3 ns
KEEP_AFTER_PS = 1000.0          # first 1 ns of the free run discarded
PASS_RMSD_A   = 2.0
KCAL          = 4.184

GB_RADIUS = {"H": 1.2, "C": 1.7, "N": 1.55, "O": 1.5, "S": 1.8, "P": 1.85, "F": 1.5, "Cl": 1.7, "Na": 1.5}
GB_SCALE  = {"H": 0.85, "C": 0.72, "N": 0.79, "O": 0.85, "S": 0.96, "P": 0.86, "F": 0.88, "Cl": 0.80, "Na": 0.80}


# --------------------------------------------------------------------------
# small utilities
# --------------------------------------------------------------------------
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
# helpers as docking_setup_redock (copied unchanged)
# --------------------------------------------------------------------------
def read_pdb_atoms(text):
    """(chain, resnum, atom name) -> (resname, element, xyz) for ATOM/HETATM lines."""
    out = {}
    for line in text.splitlines():
        if line.startswith(("ATOM", "HETATM")):
            key = (line[21], int(line[22:26]), line[12:16].strip())
            out[key] = (line[17:20].strip(), line[76:78].strip().upper(),
                        np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])]))
    return out


def pdb_line(serial, name, resname, chain, resnum, xyz, element):
    nm = name if len(name) == 4 or len(element) == 2 else " " + name
    return ("ATOM  %5d %-4s %3s %1s%4d    %8.3f%8.3f%8.3f%6.2f%6.2f          %2s"
            % (serial, nm[:4], resname, chain, resnum, xyz[0], xyz[1], xyz[2], 1.0, 0.0, element.rjust(2)))


def kabsch(a, b):
    """R, t minimising |R a + t - b| over matched rows."""
    ca, cb = a.mean(0), b.mean(0)
    H = (a - ca).T @ (b - cb)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, cb - R @ ca


def ca_by_chain(fixed_pdb_path):
    with open(fixed_pdb_path, encoding="utf-8") as f:
        A = read_pdb_atoms(f.read())
    out = {}
    for (ch, num, name), (_rn, _el, xyz) in A.items():
        if name == "CA":
            out.setdefault(ch, {})[num] = xyz
    return out


def fit_chains(src, dst, cs, cd):
    common = sorted(set(src[cs]) & set(dst[cd]))
    return np.array([src[cs][n] for n in common]), np.array([dst[cd][n] for n in common])


def pdbqt_models(text):
    """List of (score, [(atom name, element type, xyz)]) for each MODEL, heavy atoms only."""
    models, cur, score = [], None, None
    for line in text.splitlines():
        if line.startswith("MODEL"):
            cur, score = [], None
        elif line.startswith("REMARK VINA RESULT:"):
            score = float(line.split()[3])
        elif line.startswith(("ATOM", "HETATM")) and cur is not None:
            ty = line[77:79].strip()
            if ty not in ("H", "HD"):
                cur.append((line[12:16].strip(), ty,
                            np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])))
        elif line.startswith("ENDMDL") and cur is not None:
            models.append((score, cur)); cur = None
    return models


def heavy_rows(pdbqt_text):
    return [(l[12:16].strip(), l[77:79].strip(), np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])]))
            for l in pdbqt_text.splitlines() if l.startswith(("ATOM", "HETATM")) and l[77:79].strip() not in ("H", "HD")]


def map_rows_to_mol(rows, mol):
    """PDBQT heavy-atom row k -> RDKit atom index, by coordinates."""
    xyz = np.array([list(mol.GetConformer().GetAtomPosition(i)) for i in range(mol.GetNumAtoms())])
    out = []
    for _n, _t, x in rows:
        d = np.linalg.norm(xyz - x, axis=1)
        i = int(np.argmin(d))
        if d[i] > 0.0011 or mol.GetAtomWithIdx(i).GetAtomicNum() == 1:
            raise RuntimeError("a PDBQT heavy atom has no partner in the molecule")
        out.append(i)
    if len(set(out)) != len(out):
        raise RuntimeError("two PDBQT atoms map to one molecule atom")
    return out


def sym_rmsd(pose_xyz, row_to_idx, lig_heavy, ref_mol, ref_copies):
    """Smallest in-place RMSD over graph automorphisms (molecule symmetry) and over the copies."""
    matches = ref_mol.GetSubstructMatches(lig_heavy, uniquify=False, useChirality=False, maxMatches=100000)
    if not matches:
        raise RuntimeError("ligand and crystal ligand graphs do not match")
    heavy_of = {a.GetIntProp("orig_idx"): a.GetIdx() for a in lig_heavy.GetAtoms()}
    P = np.zeros((lig_heavy.GetNumAtoms(), 3))
    for k, i in enumerate(row_to_idx):
        P[heavy_of[i]] = pose_xyz[k]
    best = (np.inf, None)
    for ci, C in enumerate(ref_copies):
        for m in matches:
            r = float(np.sqrt(np.mean(np.sum((P - C[list(m)]) ** 2, axis=1))))
            if r < best[0]:
                best = (r, ci)
    return best, len(matches)


def heavy_copy(mol):
    from rdkit import Chem
    for a in mol.GetAtoms():
        a.SetIntProp("orig_idx", a.GetIdx())
    return Chem.RemoveHs(mol)


def redock_reference(L):
    from rdkit import Chem
    c = {}
    with open(os.path.join(ROOT, "results", "ligand_shapes.csv"), encoding="utf-8") as f:
        smi = {r["ligand_name"]: r["smiles_used"] for r in csv.DictReader(f)}["Farnesol"]
    if smi != FARNESOL_SMILES:
        raise RuntimeError(f"farnesol SMILES in ligand_shapes.csv is {smi}")
    ref_path = os.path.join(REDOCK_DIR, "crystal_farnesol_6EIZframe.sdf")
    ref = Chem.MolFromMolFile(ref_path, removeHs=False)
    if ref is None or ref.GetNumAtoms() != 16:
        raise RuntimeError("crystal farnesol file missing or not 16 heavy atoms")
    # docking_setup_redock built this file from bare coordinates, so every heavy atom was saved as a radical with
    # no hydrogens. Clear that and let RDKit count the hydrogens from the bond orders (from the
    # SMILES template). Coordinates and atom order are not touched.
    for a in ref.GetAtoms():
        a.SetNumRadicalElectrons(0); a.SetNoImplicit(False); a.SetNumExplicitHs(0)
    Chem.SanitizeMol(ref)
    Chem.AssignStereochemistryFrom3D(ref)
    c["ref"] = ref
    c["ref_xyz"] = np.array(ref.GetConformer().GetPositions())
    c["autos"] = ref.GetSubstructMatches(ref, uniquify=False, useChirality=False, maxMatches=100000)
    L(f"crystal farnesol: {os.path.relpath(ref_path, ROOT)}, 16 heavy atoms, md5 {md5(ref_path)}, "
      f"{len(c['autos'])} symmetry matches")

    ca6 = ca_by_chain(os.path.join(REC_DIR, "6EIZ_fixed.pdb"))
    chains6 = sorted(ca6)
    copies = []
    for ch in chains6:
        a, b = fit_chains(ca6, ca6, chains6[0], ch)
        Rk, tk = kabsch(a, b)
        copies.append(c["ref_xyz"] @ Rk.T + tk)
    if len(copies) != 6:
        raise RuntimeError("expected six helices in 6EIZ")
    c["copies"], c["chains6"] = copies, chains6

    ca9 = ca_by_chain(os.path.join(REC_DIR, "4PN9_fixed.pdb"))
    ang = lambda cas, ch: math.atan2(np.mean([v[1] for v in cas[ch].values()]), np.mean([v[0] for v in cas[ch].values()]))
    o9 = sorted(ca9, key=lambda k: ang(ca9, k)); o6 = sorted(ca6, key=lambda k: ang(ca6, k))
    best9 = None
    for s in range(len(o6)):
        A_, B_ = [], []
        for i, c9 in enumerate(o9):
            a, b = fit_chains(ca9, ca6, c9, o6[(i + s) % len(o6)])
            A_.append(a); B_.append(b)
        A_, B_ = np.vstack(A_), np.vstack(B_)
        R9, t9 = kabsch(A_, B_)
        r = float(np.sqrt(np.mean(np.sum((A_ @ R9.T + t9 - B_) ** 2, axis=1))))
        if best9 is None or r < best9[0]:
            best9 = (r, R9, t9, s, len(A_))
    L(f"4PN9 onto 6EIZ: CA RMSD {best9[0]:.2f} A over {best9[4]} CA atoms (ring offset {best9[3]})")
    c["R9"], c["t9"] = best9[1], best9[2]
    return c


def rmsd_ref_order(P, c):
    """P: 16 x 3 farnesol heavy atoms in the crystal-file atom order, 6EIZ frame (A).
    Same quantity as docking_setup_redock's sym_rmsd: smallest over symmetry matches and the six helix copies."""
    best = np.inf
    for C in c["copies"]:
        for m in c["autos"]:
            r = float(np.sqrt(np.mean(np.sum((P - C[list(m)]) ** 2, axis=1))))
            best = min(best, r)
    return best


def to_6eiz(xyz, barrel, c):
    return xyz if barrel == "6EIZ" else xyz @ c["R9"].T + c["t9"]


# --------------------------------------------------------------------------
# receptor with ACE / NME caps
# --------------------------------------------------------------------------
def place(a, b, c, bond, angle_deg, tors_deg):
    """Atom d with |cd| = bond, angle bcd, torsion abcd (NeRF)."""
    bc = c - b; bc /= np.linalg.norm(bc)
    n = np.cross(b - a, bc); n /= np.linalg.norm(n)
    m = np.cross(n, bc)
    an, tn = math.radians(angle_deg), math.radians(tors_deg)
    d2 = np.array([-bond * math.cos(an), bond * math.sin(an) * math.cos(tn), bond * math.sin(an) * math.sin(tn)])
    return c + d2[0] * bc + d2[1] * m + d2[2] * n


def dihedral(p0, p1, p2, p3):
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1n) * b1n; w = b2 - np.dot(b2, b1n) * b1n
    return math.degrees(math.atan2(np.dot(np.cross(b1n, v), w), np.dot(v, w)))


def capped_pdb_text(fixed_pdb_path):
    """The docking_setup_redock receptor atoms, unchanged, with ACE before and NME after every chain."""
    chains = {}
    order = []
    with open(fixed_pdb_path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("ATOM"):
                ch, num = line[21], int(line[22:26])
                if ch not in chains:
                    chains[ch] = {}; order.append(ch)
                chains[ch].setdefault(num, []).append(
                    (line[12:16].strip(), line[17:20].strip(), line[76:78].strip(),
                     np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])))
    out, serial, ncap = [], 1, 0
    for ch in order:
        res = chains[ch]
        nums = sorted(res)
        first, last = res[nums[0]], res[nums[-1]]
        g = lambda r, nm: next(x[3] for x in r if x[0] == nm)
        N1, CA1, REDOCK = g(first, "N"), g(first, "CA"), g(first, "C")
        Cace = place(REDOCK, CA1, N1, 1.335, 121.7, -57.0)
        Oace = place(CA1, N1, Cace, 1.229, 122.5, 0.0)
        Mace = place(CA1, N1, Cace, 1.517, 116.4, 180.0)
        for nm, el, xyz in (("CH3", "C", Mace), ("C", "C", Cace), ("O", "O", Oace)):
            out.append(pdb_line(serial, nm, "ACE", ch, nums[0] - 1, xyz, el)); serial += 1
        for n in nums:
            for nm, rn, el, xyz in res[n]:
                out.append(pdb_line(serial, nm, rn, ch, n, xyz, el)); serial += 1
        NL, CAL, CL, OL = g(last, "N"), g(last, "CA"), g(last, "C"), g(last, "O")
        psi = dihedral(NL, CAL, CL, OL) + 180.0
        Nn = place(NL, CAL, CL, 1.335, 116.6, psi)
        Cn = place(CAL, CL, Nn, 1.458, 121.7, 180.0)
        for nm, el, xyz in (("N", "N", Nn), ("C", "C", Cn)):
            out.append(pdb_line(serial, nm, "NME", ch, nums[-1] + 1, xyz, el)); serial += 1
        out.append("TER")
        ncap += 2
    out.append("END")
    return "\n".join(out) + "\n", ncap


def add_gb(system, topology):
    import openmm
    nb = [f for f in system.getForces() if isinstance(f, openmm.NonbondedForce)][0]
    gb = openmm.GBSAOBCForce()
    gb.setNonbondedMethod(openmm.GBSAOBCForce.NoCutoff)
    gb.setSolventDielectric(78.5); gb.setSoluteDielectric(1.0)
    bonded_to = {a.index: [] for a in topology.atoms()}
    for b in topology.bonds():
        bonded_to[b[0].index].append(b[1]); bonded_to[b[1].index].append(b[0])
    for atom in topology.atoms():
        q = nb.getParticleParameters(atom.index)[0]
        el = atom.element.symbol
        r = GB_RADIUS.get(el, 1.5)
        if el == "H" and any(x.element.symbol == "N" for x in bonded_to[atom.index]):
            r = 1.3
        gb.addParticle(q, r / 10.0, GB_SCALE.get(el, 0.8))
    system.addForce(gb)
    return system


def gb_energy(context, xyz_nm):
    import openmm
    from openmm import unit
    context.setPositions(xyz_nm)
    return context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)


# --------------------------------------------------------------------------
# Section 1: build
# --------------------------------------------------------------------------
def section1():
    import openmm
    from openmm import app, unit
    from rdkit import Chem
    from rdkit import __version__ as rdkit_version
    import openff.toolkit, openff.interchange, openff.nagl, openmmforcefields
    from openff.toolkit import Molecule
    from openff.toolkit.typing.engines.smirnoff import get_available_force_fields
    from openff.toolkit.utils.nagl_wrapper import NAGLToolkitWrapper
    try:
        from openff.nagl_models import list_available_nagl_models
    except Exception:
        list_available_nagl_models = None
    from openmmforcefields.generators import SMIRNOFFTemplateGenerator
    from packaging.version import Version
    import importlib.metadata as imd

    L = Log("md_mmgbsa_redock_section1_build.txt")
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')} | Python {platform.python_version()} | {platform.platform()}")
    fails = []
    def check(label, ok, detail=""):
        L(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f" | {detail}" if detail else ""))
        if not ok:
            fails.append(label)
    try:
        if os.path.isdir(WORK_DIR) and any(os.scandir(WORK_DIR)):
            raise SystemExit("results/md_work/REDOCK already has MD runs; section 1 will not rebuild under them. "
                             "Move that folder away by hand first if a rebuild is really wanted.")
        if os.path.isdir(IN_DIR):
            k = 1
            while os.path.exists(IN_DIR + f"_previous_run{k}"):
                k += 1
            shutil.move(IN_DIR, IN_DIR + f"_previous_run{k}")
            L(f"earlier build kept as data/md_inputs/REDOCK_previous_run{k}")
        os.makedirs(IN_DIR)

        # ---- versions ----
        vers = {"python": platform.python_version(), "openmm": openmm.__version__,
                "openff-toolkit": openff.toolkit.__version__, "openff-interchange": openff.interchange.__version__,
                "openff-nagl": openff.nagl.__version__, "openmmforcefields": openmmforcefields.__version__,
                "rdkit": rdkit_version, "numpy": np.__version__}
        for pkg, dists in (("openff-nagl-models", ["openff-nagl-models"]),
                           ("openff-forcefields", ["openff-forcefields", "openforcefields"]),
                           ("pdbfixer", ["pdbfixer"])):
            vers[pkg] = "not found by importlib"
            for dn in dists:
                try:
                    vers[pkg] = imd.version(dn); break
                except Exception:
                    pass
        L("versions: " + ", ".join(f"{k} {v}" for k, v in vers.items()))
        plats = [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())]
        check("OpenCL platform present", "OpenCL" in plats, str(plats))

        ffs = sorted(get_available_force_fields())
        sage = [(Version(m.group(1)), n) for n in ffs for m in [re.match(r"^openff-(2\.\d+\.\d+)\.offxml$", n)] if m]
        L(f"installed OpenFF force fields: {', '.join(ffs)}", show=False)
        check("a Sage 2.x force field is installed", bool(sage))
        sage_name = max(sage)[1]
        try:
            models = [os.path.basename(str(p)) for p in list_available_nagl_models()]
        except Exception:
            import glob, openff.nagl_models as _nm
            models = [os.path.basename(p) for p in glob.glob(os.path.join(os.path.dirname(_nm.__file__), "**", "*.pt"),
                                                             recursive=True)]
        L(f"installed NAGL models: {', '.join(models)}")
        am1 = []
        for n in models:
            m = re.match(r"^openff-gnn-am1bcc-(.+)\.pt$", n)
            if m:
                try:
                    am1.append((Version(m.group(1)), n))
                except Exception:
                    pass
        check("a NAGL AM1-BCC model is installed", bool(am1))
        nagl_model = max(am1)[1]
        L(f"FIXED: force field {sage_name}; charge model {nagl_model}")

        # ---- reference and poses ----
        c = redock_reference(L)
        ref = c["ref"]
        lig_mol = Chem.MolFromMolFile(os.path.join(LIG_DIR, "farnesol_pH7.4.sdf"), removeHs=False)
        with open(os.path.join(LIG_DIR, "farnesol.pdbqt"), encoding="utf-8") as f:
            lig_rows = heavy_rows(f.read())
        lig_map = map_rows_to_mol(lig_rows, lig_mol)
        lig_heavy = heavy_copy(Chem.Mol(lig_mol))
        to_ref = ref.GetSubstructMatch(lig_heavy)            # lig_heavy atom j -> crystal-file atom
        check("docking ligand graph matches the crystal farnesol graph", len(to_ref) == 16)

        starts_xyz = {}
        L("\nstarts (farnesol heavy atoms, crystal-file order):")
        for name, barrel, src in STARTS:
            if src == "crystal":
                P6 = c["ref_xyz"].copy()
                P = P6 if barrel == "6EIZ" else (P6 - c["t9"]) @ c["R9"]     # into the 4PN9 frame
                r = rmsd_ref_order(to_6eiz(P, barrel, c), c)
                check(f"{name}: RMSD to crystal is 0", r < 0.001, f"{r:.4f} A")
            else:
                with open(src, encoding="utf-8") as f:
                    top = pdbqt_models(f.read())[0]
                if [a[0] for a in top[1]] != [a[0] for a in lig_rows]:
                    raise RuntimeError(f"{name}: atom order differs from the ligand file")
                pose = np.array([a[2] for a in top[1]])
                pos_by_mol = {lig_map[k]: pose[k] for k in range(len(lig_rows))}
                P = np.zeros((16, 3))
                for j, a in enumerate(lig_heavy.GetAtoms()):
                    P[to_ref[j]] = pos_by_mol[a.GetIntProp("orig_idx")]
                (r09, _ci), _nm = sym_rmsd(to_6eiz(pose, barrel, c), lig_map, lig_heavy, Chem.RemoveHs(ref), c["copies"])
                r = rmsd_ref_order(to_6eiz(P, barrel, c), c)
                path, run_id = DOCK_CSV[name]
                with open(path, encoding="utf-8") as f:
                    want = float({row["run_id"]: row for row in csv.DictReader(f)}[run_id]["rmsd_top_A"])
                check(f"{name}: RMSD reproduces {os.path.basename(path)} {run_id}",
                      abs(r - want) < 0.002 and abs(r09 - want) < 0.002,
                      f"this script {r:.3f} A, docking_setup_redock code {r09:.3f} A, CSV {want:.3f} A; "
                      f"pose score {top[0]} kcal/mol, md5 {md5(src)}")
            starts_xyz[name] = P

        # ---- farnesol with hydrogens, one molecule for all six starts ----
        def with_h(P):
            m = Chem.Mol(ref)
            conf = m.GetConformer()
            for i in range(16):
                conf.SetAtomPosition(i, P[i].tolist())
            return Chem.AddHs(m, addCoords=True)
        molH = {n: with_h(P) for n, P in starts_xyz.items()}
        elems = {n: [a.GetSymbol() for a in m.GetAtoms()] for n, m in molH.items()}
        check("same farnesol atom list in all six starts, 42 atoms",
              len({tuple(v) for v in elems.values()}) == 1 and len(elems["6EIZ_crystal"]) == 42,
              f"{len(elems['6EIZ_crystal'])} atoms")
        offmol = Molecule.from_rdkit(molH["6EIZ_crystal"], allow_undefined_stereo=True, hydrogens_are_explicit=True)
        check("farnesol formula C15H26O", offmol.hill_formula == "C15H26O", offmol.hill_formula)
        offmol.assign_partial_charges(nagl_model, toolkit_registry=NAGLToolkitWrapper())
        q = np.array(offmol.partial_charges.m_as("elementary_charge"))
        check("farnesol charges sum to 0", abs(q.sum()) < 1e-4,
              f"sum {q.sum():.6f}, O {q[[i for i, a in enumerate(offmol.atoms) if a.symbol == 'O'][0]]:+.3f}")
        write_atomic(os.path.join(IN_DIR, "farnesol_offmol.json"), offmol.to_json())
        write_atomic(os.path.join(IN_DIR, "farnesol_charges.txt"),
                     "\n".join(f"{i}\t{a.symbol}\t{q[i]:+.6f}" for i, a in enumerate(offmol.atoms)) + "\n")

        gen = SMIRNOFFTemplateGenerator(molecules=[offmol], forcefield=sage_name.replace(".offxml", ""))
        ff = app.ForceField("amber14-all.xml", "amber14/tip3pfb.xml")
        ff.registerTemplateGenerator(gen.generator)
        ff_gb = app.ForceField("amber14-all.xml")
        ff_gb.registerTemplateGenerator(SMIRNOFFTemplateGenerator(
            molecules=[offmol], forcefield=sage_name.replace(".offxml", "")).generator)
        lig_top = offmol.to_topology().to_openmm()
        for r in lig_top.residues():
            r.name = "FOF"
        plat = openmm.Platform.getPlatformByName("OpenCL")

        manifest = {"versions": vers, "forcefield": sage_name, "nagl_model": nagl_model, "starts": {}}
        L("\nbuilding:")
        for name, barrel, _src in STARTS:
            t0 = time.time()
            d = os.path.join(IN_DIR, name); os.makedirs(d)
            text, ncap = capped_pdb_text(os.path.join(REC_DIR, f"{barrel}_fixed.pdb"))
            write_atomic(os.path.join(d, "receptor_capped_noH.pdb"), text)
            pdb = app.PDBFile(io.StringIO(text))
            mod = app.Modeller(pdb.topology, pdb.positions)
            mod.addHydrogens(ff, pH=7.4)
            n_prot = mod.topology.getNumAtoms()
            res_names = sorted({r.name for r in mod.topology.residues()})
            xyz_l = np.array(molH[name].GetConformer().GetPositions()) / 10.0
            mod.add(lig_top, [openmm.Vec3(*x) for x in xyz_l] * unit.nanometer)
            n_dry = mod.topology.getNumAtoms()
            lig_idx = list(range(n_prot, n_dry))
            dry_top = mod.topology
            dry_pos = mod.positions

            # dry GB systems for MM/GBSA: complex, barrel, ligand
            m_rec = app.Modeller(dry_top, dry_pos)
            m_rec.delete([r for r in m_rec.topology.residues() if any(a.index >= n_prot for a in r.atoms())])
            for tag, top in (("complex", dry_top), ("receptor", m_rec.topology), ("ligand", lig_top)):
                s = ff_gb.createSystem(top, nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False)
                add_gb(s, top)
                write_atomic(os.path.join(d, f"gb_{tag}.xml"), openmm.XmlSerializer.serialize(s))

            # explicit-water system
            mod.addSolvent(ff, model="tip3p", padding=1.0 * unit.nanometer,
                           ionicStrength=0.15 * unit.molar, neutralize=True)
            system = ff.createSystem(mod.topology, nonbondedMethod=app.PME, nonbondedCutoff=1.0 * unit.nanometer,
                                     constraints=app.HBonds, rigidWater=True)
            system.addForce(openmm.MonteCarloBarostat(PRESSURE_BAR * unit.bar, TEMP_K * unit.kelvin, 25))
            nb = [f for f in system.getForces() if isinstance(f, openmm.NonbondedForce)][0]
            qtot = sum(nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
                       for i in range(system.getNumParticles()))
            qlig = np.array([nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge) for i in lig_idx])
            atoms = list(mod.topology.atoms())
            dry_ok = all(atoms[i].residue.name not in ("HOH", "NA", "CL") for i in range(n_dry)) and \
                     all(atoms[i].residue.name in ("HOH", "NA", "CL") for i in range(n_dry, len(atoms)))
            n_wat = sum(1 for r in mod.topology.residues() if r.name == "HOH")
            n_ion = sum(1 for r in mod.topology.residues() if r.name in ("NA", "CL"))

            # restraint on barrel and farnesol heavy atoms, anchored on the start pose. Switched on for the
            # minimisation and (by section 2) for the warm-up; stored with k = 0, so the free run is unrestrained.
            start_pos = np.array(mod.positions.value_in_unit(unit.nanometer))
            rest = openmm.CustomExternalForce("k_restr*periodicdistance(x, y, z, x0, y0, z0)^2")
            rest.addGlobalParameter("k_restr", 0.0)
            for p in ("x0", "y0", "z0"):
                rest.addPerParticleParameter(p)
            n_rest = 0
            for a in atoms[:n_dry]:
                if a.element.symbol != "H":
                    rest.addParticle(a.index, start_pos[a.index].tolist()); n_rest += 1
            system.addForce(rest)

            integ = openmm.LangevinMiddleIntegrator(TEMP_K * unit.kelvin, FRICTION / unit.picosecond, DT_PS * unit.picoseconds)
            ctx = openmm.Context(system, integ, plat, {"Precision": "mixed"})
            ctx.setPositions(mod.positions)
            box = mod.topology.getPeriodicBoxVectors()
            ctx.setPeriodicBoxVectors(*box)
            e0 = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            ctx.setParameter("k_restr", RESTRAINT_K)
            openmm.LocalEnergyMinimizer.minimize(ctx, 10.0, 5000)
            ctx.setParameter("k_restr", 0.0)
            st = ctx.getState(getEnergy=True, getPositions=True)
            e1 = st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            pos = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
            write_atomic(os.path.join(d, "system.xml"), openmm.XmlSerializer.serialize(system))
            write_atomic(os.path.join(d, "minimised_state.xml"), openmm.XmlSerializer.serialize(st))
            with open(os.path.join(d, "minimised.pdb"), "w", encoding="utf-8") as f:
                app.PDBFile.writeFile(mod.topology, st.getPositions(), f, keepIds=True)

            # checks on the minimised start
            ca_idx, ca_ref = [], []
            fixed_ca = ca_by_chain(os.path.join(REC_DIR, f"{barrel}_fixed.pdb"))
            for a in atoms[:n_prot]:
                if a.name == "CA" and a.residue.name not in ("ACE", "NME"):
                    ch, num = a.residue.chain.id, int(a.residue.id)
                    ca_idx.append(a.index); ca_ref.append(fixed_ca[ch][num].tolist())
            ca_ref = np.array(ca_ref)
            lig_heavy_idx = [lig_idx[i] for i in range(16)]           # heavy atoms first, crystal-file order
            Pmin = pos[lig_heavy_idx] * 10
            R, t = kabsch(pos[ca_idx] * 10, ca_ref)
            moved_ca = float(np.sqrt(np.mean(np.sum((pos[ca_idx] * 10 @ R.T + t - ca_ref) ** 2, axis=1))))
            r_start = rmsd_ref_order(to_6eiz(starts_xyz[name], barrel, c), c)
            Pfit = Pmin @ R.T + t
            r_min = rmsd_ref_order(to_6eiz(Pfit, barrel, c), c)
            moved_lig = float(np.sqrt(np.mean(np.sum((Pfit - starts_xyz[name]) ** 2, axis=1))))
            prot_heavy = [a.index for a in atoms[:n_prot] if a.element.symbol != "H"]
            dmin = float(np.min(np.linalg.norm(Pmin[:, None, :] - pos[prot_heavy][None, :, :] * 10, axis=2)))
            rad = np.sqrt(Pfit[:, 0] ** 2 + Pfit[:, 1] ** 2)

            # MM/GBSA of the minimised start (sanity number, reported only)
            cpu = openmm.Platform.getPlatformByName("CPU")
            def gbE(tag, xyz):
                s = openmm.XmlSerializer.deserialize(open(os.path.join(d, f"gb_{tag}.xml"), encoding="utf-8").read())
                cx = openmm.Context(s, openmm.VerletIntegrator(0.001), cpu)
                return gb_energy(cx, xyz)
            dG = (gbE("complex", pos[:n_dry]) - gbE("receptor", pos[:n_prot]) - gbE("ligand", pos[n_prot:n_dry])) / KCAL

            L(f"  {name}: {len(atoms)} atoms ({n_prot} barrel incl. {ncap} caps, {len(lig_idx)} farnesol, "
              f"{n_wat} water, {n_ion} ions), box {box[0][0].value_in_unit(unit.nanometer):.2f} nm, "
              f"{time.time()-t0:.0f} s")
            L(f"      residues: {' '.join(res_names)}", show=False)
            L(f"      energy {e0:.0f} -> {e1:.0f} kJ/mol after restrained minimisation; barrel CA moved {moved_ca:.2f} A; "
              f"farnesol RMSD to crystal {r_start:.2f} A at start, {r_min:.2f} A after minimisation "
              f"(moved {moved_lig:.2f} A); "
              f"closest farnesol-barrel heavy atoms {dmin:.2f} A; farnesol max distance from axis {rad.max():.2f} A; "
              f"MM/GBSA of the minimised start {dG:.2f} kcal/mol")
            check(f"{name}: total charge 0", abs(qtot) < 1e-3, f"{qtot:+.4f}")
            check(f"{name}: farnesol charges are the NAGL charges", float(np.max(np.abs(qlig - q))) < 1e-5,
                  f"largest difference {float(np.max(np.abs(qlig - q))):.2e}")
            check(f"{name}: barrel and farnesol come before water and ions", dry_ok)
            check(f"{name}: minimised energy finite", math.isfinite(e1))
            check(f"{name}: no farnesol-barrel clash after minimisation", dmin >= 2.5, f"{dmin:.2f} A")
            check(f"{name}: farnesol still in the lumen after minimisation", rad.max() < 6.0,
                  f"max {rad.max():.2f} A from the axis")
            check(f"{name}: minimisation kept the start pose", moved_lig < 0.5 and moved_ca < 0.5,
                  f"farnesol moved {moved_lig:.2f} A, barrel CA {moved_ca:.2f} A")
            manifest["starts"][name] = {
                "barrel": barrel, "n_atoms": len(atoms), "n_dry": n_dry, "n_prot": n_prot,
                "lig_idx": lig_idx, "lig_heavy_idx": lig_heavy_idx, "ca_idx": ca_idx,
                "ca_ref_A": ca_ref.tolist(), "rmsd_start_A": r_start, "rmsd_minimised_A": r_min,
                "n_restrained": n_rest, "dG_minimised_kcal": dG}
            del ctx

        write_atomic(os.path.join(IN_DIR, "manifest.json"), json.dumps(manifest, indent=1))

        # ---- timing test on the real systems (nothing is saved; section 2 starts fresh) ----
        L("\ntiming test (about 1 minute; the same steps, frame grabs and saves as section 2):")
        per_chunk = {}
        for name in ("6EIZ_crystal", "4PN9_crystal"):
            d = os.path.join(IN_DIR, name)
            with open(os.path.join(d, "system.xml"), encoding="utf-8") as f:
                sysb = openmm.XmlSerializer.deserialize(f.read())
            with open(os.path.join(d, "minimised_state.xml"), encoding="utf-8") as f:
                stb = openmm.XmlSerializer.deserialize(f.read())
            ib = openmm.LangevinMiddleIntegrator(TEMP_K * unit.kelvin, FRICTION / unit.picosecond, DT_PS * unit.picoseconds)
            cb = openmm.Context(sysb, ib, plat, {"Precision": "mixed"})
            cb.setPeriodicBoxVectors(*stb.getPeriodicBoxVectors()); cb.setPositions(stb.getPositions())
            cb.setVelocitiesToTemperature(TEMP_K * unit.kelvin, SEEDS[0])
            cb.setParameter("k_restr", RESTRAINT_K)
            ib.step(1000); cb.getState(getEnergy=True)                      # GPU code compiles here
            n_frames, t0b = 0, time.time()
            while time.time() - t0b < 20.0:
                ib.step(FRAME_STEPS)
                cb.getState(getPositions=True, enforcePeriodicBox=False); n_frames += 1
            t_frame = (time.time() - t0b) / n_frames
            t1b = time.time()
            full = cb.getState(getPositions=True, getVelocities=True, getParameters=True, enforcePeriodicBox=False)
            tmpf = os.path.join(IN_DIR, "_timing_state.xml")
            write_atomic(tmpf, openmm.XmlSerializer.serialize(full)); os.remove(tmpf)
            t_save = time.time() - t1b
            per_chunk[name[:4]] = t_frame * (CHUNK_STEPS // FRAME_STEPS) + t_save
            L(f"  {name[:4]}: {FRAME_STEPS * DT_PS / 1000 / t_frame * 86400:.0f} ns/day, "
              f"{per_chunk[name[:4]]:.1f} s per 50 ps chunk (save {t_save:.1f} s)")
            del cb
        n_chunks = WARM_CHUNKS + PROD_CHUNKS
        total_s = len(SEEDS) * n_chunks * sum(per_chunk[n[:4]] for n, _b, _s in STARTS)
        finish = datetime.datetime.now() + datetime.timedelta(seconds=total_s)
        L(f"EXPECTED SECTION 2 TIME: {int(total_s // 3600)} h {int(total_s % 3600 // 60)} min for all 18 runs "
          f"({len(SEEDS) * len(STARTS) * n_chunks} chunks), if the laptop runs it without stopping "
          f"(if started now it would finish about {finish.strftime('%H:%M on %d %b')}). "
          f"Section 3 adds about 15 minutes.")
        manifest["timing_s_per_chunk"] = per_chunk
        write_atomic(os.path.join(IN_DIR, "manifest.json"), json.dumps(manifest, indent=1))
        if not fails:
            write_atomic(OK_FILE, json.dumps({"time": datetime.datetime.now().isoformat(timespec="seconds"),
                                              "forcefield": sage_name, "nagl_model": nagl_model}))
    except SystemExit as e:
        L(f"STOPPED: {e}"); fails.append(str(e))
    except Exception as e:
        L("ERROR in section 1: " + (str(e).splitlines()[0] if str(e) else repr(e)))
        L(traceback.format_exc(), show=False)
        fails.append("error")
    L("\nSECTION 1 RESULT: " + ("ALL PASS - ready for section 2" if not fails else
                                f"{len(fails)} problem(s): " + "; ".join(fails)))
    L(f"full log: {L.path}")
    L("# ---- END OF SECTION 1 ----")
    L.close()


# --------------------------------------------------------------------------
# Section 2: MD, resumable
# --------------------------------------------------------------------------
def section2():
    import openmm
    from openmm import unit
    L = Log("md_mmgbsa_redock_section2_md.txt", append=True)
    L("\n# ---- SECTION 2: MD " + datetime.datetime.now().isoformat(timespec="seconds") + " ----")
    if not os.path.exists(OK_FILE):
        pass; L.close(); return
    with open(os.path.join(IN_DIR, "manifest.json"), encoding="utf-8") as f:
        man = json.load(f)
    plat = openmm.Platform.getPlatformByName("OpenCL")
    total_chunks = WARM_CHUNKS + PROD_CHUNKS
    jobs = [(seed, name) for seed in SEEDS for name, _b, _s in STARTS]

    def progress_of(run_dir):
        p = os.path.join(run_dir, "progress.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        return {"chunks_done": 0, "resumes": [], "finished": False}

    remaining = sum(total_chunks - progress_of(os.path.join(WORK_DIR, n, f"seed_{s}"))["chunks_done"] for s, n in jobs)
    L(f"{len(jobs)} runs, {remaining} of {len(jobs) * total_chunks} chunks of 50 ps still to do "
      f"(~{remaining * 50 / 1000 / 165 * 24:.1f} h at the benchmark speed). Ctrl+C stops safely; "
      f"the same command resumes.")
    L(f"keep-awake request to Windows: {'on' if keep_awake(True) else 'not available'}")
    session_steps, session_t0 = 0, time.time()
    try:
        for job_no, (seed, name) in enumerate(jobs, 1):
            run_dir = os.path.join(WORK_DIR, name, f"seed_{seed}")
            os.makedirs(run_dir, exist_ok=True)
            prog = progress_of(run_dir)
            if prog.get("finished"):
                continue
            d = os.path.join(IN_DIR, name)
            meta = man["starts"][name]
            n_dry = meta["n_dry"]
            with open(os.path.join(d, "system.xml"), encoding="utf-8") as f:
                system = openmm.XmlSerializer.deserialize(f.read())
            start_chunk = prog["chunks_done"]
            for fo in system.getForces():
                if isinstance(fo, openmm.MonteCarloBarostat):
                    fo.setRandomNumberSeed((seed + start_chunk) % 2147483647)
            integ = openmm.LangevinMiddleIntegrator(TEMP_K * unit.kelvin, FRICTION / unit.picosecond, DT_PS * unit.picoseconds)
            integ.setRandomNumberSeed((seed + start_chunk) % 2147483647)
            ctx = openmm.Context(system, integ, plat, {"Precision": "mixed"})
            if start_chunk == 0:
                with open(os.path.join(d, "minimised_state.xml"), encoding="utf-8") as f:
                    st = openmm.XmlSerializer.deserialize(f.read())
                ctx.setPeriodicBoxVectors(*st.getPeriodicBoxVectors())
                ctx.setPositions(st.getPositions())
                ctx.setVelocitiesToTemperature(TEMP_K * unit.kelvin, seed)
                L(f"[{job_no}/{len(jobs)}] {name} seed {seed}: new run on "
                  f"{plat.getPropertyValue(ctx, 'DeviceName')}")
            else:
                with open(os.path.join(run_dir, f"state_{start_chunk:03d}.xml"), encoding="utf-8") as f:
                    ctx.setState(openmm.XmlSerializer.deserialize(f.read()))
                prog["resumes"].append({"time": datetime.datetime.now().isoformat(timespec="seconds"),
                                        "from_chunk": start_chunk})
                L(f"[{job_no}/{len(jobs)}] {name} seed {seed}: RESUMED after chunk {start_chunk} of {total_chunks} "
                  f"(new thermostat seed {(seed + start_chunk) % 2147483647})")
            for k in range(start_chunk, total_chunks):
                ctx.setParameter("k_restr", RESTRAINT_K if k < WARM_CHUNKS else 0.0)
                frames = []
                for _f in range(CHUNK_STEPS // FRAME_STEPS):
                    integ.step(FRAME_STEPS)
                    s = ctx.getState(getPositions=True, enforcePeriodicBox=False)
                    frames.append(s.getPositions(asNumpy=True).value_in_unit(unit.nanometer)[:n_dry].astype(np.float32))
                e = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
                if not math.isfinite(e):
                    raise RuntimeError(f"{name} seed {seed}: energy not finite at chunk {k + 1}")
                buf = io.BytesIO(); np.save(buf, np.stack(frames))
                write_atomic(os.path.join(run_dir, f"frames_{k + 1:03d}.npy"), buf.getvalue(), binary=True)
                full = ctx.getState(getPositions=True, getVelocities=True, getParameters=True, enforcePeriodicBox=False)
                write_atomic(os.path.join(run_dir, f"state_{k + 1:03d}.xml"), openmm.XmlSerializer.serialize(full))
                prog["chunks_done"] = k + 1
                prog["finished"] = (k + 1 == total_chunks)
                write_atomic(os.path.join(run_dir, "progress.json"), json.dumps(prog, indent=1))
                old = os.path.join(run_dir, f"state_{k - 1:03d}.xml")      # keep the last two saves only
                if os.path.exists(old):
                    os.remove(old)
                session_steps += CHUNK_STEPS; remaining -= 1
                rate = session_steps / max(time.time() - session_t0, 1e-9)       # steps per second
                eta_h = remaining * CHUNK_STEPS / rate / 3600
                phase = "warm-up" if k < WARM_CHUNKS else f"free {(k + 1 - WARM_CHUNKS) * 50 / 1000:.2f} ns"
                L(f"   {name} seed {seed}: chunk {k + 1}/{total_chunks} ({phase}) | "
                  f"{rate * DT_PS / 1000 * 86400:.0f} ns/day | all runs done in ~{eta_h:.1f} h", show=True)
            L(f"   {name} seed {seed}: FINISHED")
            del ctx
    except KeyboardInterrupt:
        L("STOPPED by you (Ctrl+C). Everything up to the last saved chunk is kept. "
          "Run the same command to continue.")
    except Exception as e:
        L("ERROR in section 2: " + (str(e).splitlines()[0] if str(e) else repr(e)))
        L(traceback.format_exc(), show=False)
    finally:
        keep_awake(False)
    left = [f"{n} seed {s}" for s, n in jobs if not progress_of(os.path.join(WORK_DIR, n, f"seed_{s}")).get("finished")]
    L("SECTION 2 STATUS: " + ("ALL 18 RUNS FINISHED - ready for section 3" if not left
                             else f"{len(left)} run(s) not finished yet; run the same command again"))
    L("# ---- END OF SECTION 2 (this session) ----")
    L.close()


# --------------------------------------------------------------------------
# Section 3: MM/GBSA, RMSD, verdict
# --------------------------------------------------------------------------
def section3():
    import openmm
    L = Log("md_mmgbsa_redock_section3_score.txt")
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')}")
    try:
        with open(os.path.join(IN_DIR, "manifest.json"), encoding="utf-8") as f:
            man = json.load(f)
        jobs = [(seed, name) for seed in SEEDS for name, _b, _s in STARTS]
        total_chunks = WARM_CHUNKS + PROD_CHUNKS
        missing = []
        for s, n in jobs:
            p = os.path.join(WORK_DIR, n, f"seed_{s}", "progress.json")
            ok = os.path.exists(p) and json.load(open(p, encoding="utf-8")).get("finished")
            if not ok:
                missing.append(f"{n} seed {s}")
        if missing:
            raise SystemExit("not every run is finished: " + ", ".join(missing))

        # silence the console line for the reference fit
        c = redock_reference(lambda *a, **k: None)
        cpu = openmm.Platform.getPlatformByName("CPU")
        frame_rows, run_rows = [], []
        per_run = {}
        for name, barrel, _s in STARTS:
            meta = man["starts"][name]
            d = os.path.join(IN_DIR, name)
            n_prot, n_dry = meta["n_prot"], meta["n_dry"]
            ca_idx, ca_ref = meta["ca_idx"], np.array(meta["ca_ref_A"])
            lh = meta["lig_heavy_idx"]
            ctxs = {}
            for tag in ("complex", "receptor", "ligand"):
                with open(os.path.join(d, f"gb_{tag}.xml"), encoding="utf-8") as f:
                    ctxs[tag] = openmm.Context(openmm.XmlSerializer.deserialize(f.read()),
                                               openmm.VerletIntegrator(0.001), cpu)
            for seed in SEEDS:
                run_dir = os.path.join(WORK_DIR, name, f"seed_{seed}")
                prog = json.load(open(os.path.join(run_dir, "progress.json"), encoding="utf-8"))
                rms_all, dG_kept, rms_kept = [], [], []
                for k in range(1, total_chunks + 1):
                    fr = np.load(os.path.join(run_dir, f"frames_{k:03d}.npy"))
                    for j in range(fr.shape[0]):
                        t_ps = (k - WARM_CHUNKS - 1) * 50 + (j + 1) * 10      # time in the free run
                        X = fr[j].astype(np.float64)
                        R, tt = kabsch(X[ca_idx] * 10, ca_ref)
                        P = (X[lh] * 10) @ R.T + tt
                        r = rmsd_ref_order(to_6eiz(P, barrel, c), c)
                        rms_all.append((t_ps, r))
                        dG = ""
                        if t_ps > KEEP_AFTER_PS:
                            e = [gb_energy(ctxs[t], x) for t, x in
                                 (("complex", X[:n_dry]), ("receptor", X[:n_prot]), ("ligand", X[n_prot:n_dry]))]
                            dG = (e[0] - e[1] - e[2]) / KCAL
                            dG_kept.append(dG); rms_kept.append(r)
                        frame_rows.append({"start": name, "seed": seed, "t_ps": t_ps, "rmsd_A": "%.3f" % r,
                                           "dG_kcal": "" if dG == "" else "%.3f" % dG})
                if len(dG_kept) != 200:
                    raise RuntimeError(f"{name} seed {seed}: {len(dG_kept)} kept snapshots, expected 200")
                free = [r for t, r in rms_all if t > 0]
                row = {"start": name, "seed": seed, "dG_mean_kcal": "%.3f" % np.mean(dG_kept),
                       "dG_sd_kcal": "%.3f" % np.std(dG_kept, ddof=1),
                       "rmsd_median_kept_A": "%.3f" % np.median(rms_kept),
                       "rmsd_end_warmup_A": "%.3f" % [r for t, r in rms_all if t <= 0][-1],
                       "rmsd_min_free_A": "%.3f" % min(free), "rmsd_final_A": "%.3f" % free[-1],
                       "resumes": len(prog.get("resumes", []))}
                run_rows.append(row)
                per_run.setdefault(name, []).append((float(np.mean(dG_kept)), rms_kept))
                L(f"  {name:13s} seed {seed}: MM/GBSA {np.mean(dG_kept):8.2f} kcal/mol | RMSD median "
                  f"{np.median(rms_kept):5.2f} A, min {min(free):5.2f}, final {free[-1]:5.2f} | resumes {row['resumes']}")

        summ = {}
        for name, barrel, _s in STARTS:
            means = np.array([m for m, _r in per_run[name]])
            summ[name] = {"mean": float(means.mean()), "se": float(means.std(ddof=1) / math.sqrt(len(means))),
                          "rmsd_pooled_median": float(np.median(np.concatenate([r for _m, r in per_run[name]])))}
        L("\nper start (mean of the three run means +/- standard error):")
        for name, _b, _s in STARTS:
            s = summ[name]
            L(f"  {name:13s} MM/GBSA {s['mean']:8.2f} +/- {s['se']:.2f} kcal/mol | pooled median RMSD {s['rmsd_pooled_median']:.2f} A")
        verdict = {}
        L("\npass rule:")
        for barrel in ("6EIZ", "4PN9"):
            cr = summ[f"{barrel}_crystal"]
            parts = []
            for wrong in ("vina", "ad4"):
                w = summ[f"{barrel}_{wrong}"]
                gap = w["mean"] - cr["mean"]                          # positive = crystal more favourable
                need = 2 * math.sqrt(cr["se"] ** 2 + w["se"] ** 2)
                ok = gap > need
                parts.append(ok)
                L(f"  {barrel} 1. crystal vs {wrong}: crystal better by {gap:.2f} kcal/mol, needed > {need:.2f} -> "
                  f"{'PASS' if ok else 'FAIL'}")
            ok2 = cr["rmsd_pooled_median"] <= PASS_RMSD_A
            L(f"  {barrel} 2. crystal pose holds: pooled median RMSD {cr['rmsd_pooled_median']:.2f} A, "
              f"limit {PASS_RMSD_A} A -> {'PASS' if ok2 else 'FAIL'}")
            verdict[barrel] = all(parts) and ok2
        passed = all(verdict.values())

        with open(os.path.join(ROOT, "results", "redock_md_frames.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(frame_rows[0])); w.writeheader(); w.writerows(frame_rows)
        with open(os.path.join(ROOT, "results", "redock_md_runs.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(run_rows[0])); w.writeheader(); w.writerows(run_rows)
        with open(os.path.join(ROOT, "results", "redock_md.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["start", "dG_mean_kcal", "dG_se_kcal", "rmsd_pooled_median_A"])
            for name, _b, _s in STARTS:
                s = summ[name]
                w.writerow([name, "%.3f" % s["mean"], "%.3f" % s["se"], "%.3f" % s["rmsd_pooled_median"]])
            w.writerow([]); w.writerow(["verdict_6EIZ", "PASS" if verdict["6EIZ"] else "FAIL"])
            w.writerow(["verdict_4PN9", "PASS" if verdict["4PN9"] else "FAIL"])
            w.writerow(["C1_MD", "PASS" if passed else "FAIL"])
        L(f"\nC1-MD RESULT: {'PASS' if passed else 'FAIL'} (6EIZ {'PASS' if verdict['6EIZ'] else 'FAIL'}, "
          f"4PN9 {'PASS' if verdict['4PN9'] else 'FAIL'})")
        L("written: results/redock_md.csv, results/redock_md_runs.csv, results/redock_md_frames.csv")
    except SystemExit as e:
        L(f"STOPPED: {e}")
    except Exception as e:
        L("ERROR in section 3: " + (str(e).splitlines()[0] if str(e) else repr(e)))
        L(traceback.format_exc(), show=False)
    L(f"full log: {L.path}")
    L("# ---- END OF SECTION 3 ----")
    L.close()


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    {"1": section1, "2": section2, "3": section3}.get(arg, lambda: print(__doc__))()
