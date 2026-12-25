"""Prepare receptors and ligands for docking and run the re-docking control on farnesol in 6EIZ.

Run from the repository root:  python scripts/docking_setup_redock.py
"""
import os, sys, re, hashlib, inspect, platform, subprocess, datetime, math, time
import importlib.metadata as md
import numpy as np

ROOT     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGDIR   = os.path.join(ROOT, "results", "logs")
VINA_EXE = os.path.join(ROOT, "tools", "vina_1.2.7_win.exe")
VINA_MD5 = "51fd15a78c71da12958d55609c3720c7"
THREADS  = 16
SEED1, SEED2 = 20261031, 20261107


class Log:
    """Writes everything to the log file; console gets only lines marked show=True."""
    def __init__(self, name):
        os.makedirs(LOGDIR, exist_ok=True)
        self.path = os.path.join(LOGDIR, name)
        if os.path.exists(self.path):                      # never overwrite an earlier run
            k = 1
            while os.path.exists(self.path.replace(".txt", f"_previous_run{k}.txt")):
                k += 1
            os.rename(self.path, self.path.replace(".txt", f"_previous_run{k}.txt"))
        self.f = open(self.path, "w", encoding="utf-8")
    def __call__(self, text="", show=False):
        self.f.write(str(text) + "\n"); self.f.flush()
        if show:
            print(text)
    def close(self):
        self.f.close()


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def section1():
    L = Log("docking_setup_redock_section1_install_check.txt")
    fails = []
    def check(label, ok, detail=""):
        L(f"  {label:58s} {'PASS' if ok else 'FAIL'}  {detail}", show=True)
        if not ok:
            fails.append(label)

    L("# ---- SECTION 1: install check ----", show=True)
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')}", show=True)
    L(f"Python {platform.python_version()} | {platform.platform()}", show=True)
    L(f"script md5 {md5(os.path.abspath(__file__))}")
    vers = {}
    for pkg in ("numpy", "rdkit", "scipy", "gemmi", "meeko", "openmm", "pdbfixer", "legacy-cgi"):
        try:
            vers[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            vers[pkg] = "NOT INSTALLED"
    L(" | ".join(f"{k} {v}" for k, v in vers.items()), show=True)
    check("meeko is 0.8.0", vers["meeko"] == "0.8.0", vers["meeko"])
    check("openmm is 8.6.1", vers["openmm"] == "8.6.1", vers["openmm"])
    check("pdbfixer is 1.12.0", vers["pdbfixer"] == "1.12.0", vers["pdbfixer"])

    # ---- 1. Vina program ----
    L("", show=True); L("Vina program", show=True)
    ok = os.path.exists(VINA_EXE)
    check("tools/vina_1.2.7_win.exe exists", ok)
    if ok:
        m = md5(VINA_EXE)
        check("md5 matches the file read in the stored run", m == VINA_MD5, m)
        rc, ver = run([VINA_EXE, "--version"])
        L("---- vina --version ----"); L(ver)
        check("vina --version reports 1.2.7", "1.2.7" in ver, ver.strip().splitlines()[0] if ver.strip() else "(no output)")
        rc1, hlp = run([VINA_EXE, "--help"])
        rc2, adv = run([VINA_EXE, "--help_advanced"])
        L("---- vina --help ----"); L(hlp)
        L("---- vina --help_advanced ----"); L(adv)
        text = hlp + "\n" + adv
        for opt in ("receptor", "ligand", "out", "center_x", "size_x", "scoring", "exhaustiveness",
                    "seed", "cpu", "num_modes", "energy_range", "spacing", "score_only",
                    "local_only", "verbosity"):
            check(f"option --{opt} exists", re.search(r"--" + opt + r"\b", text) is not None)
        def default(opt):
            mm = re.search(r"--" + opt + r"\s+arg\s+\(=([^)]+)\)", text)
            return mm.group(1).strip() if mm else None
        for opt, mem in (("exhaustiveness", "8"), ("num_modes", "9"), ("energy_range", "3"),
                         ("spacing", "0.375"), ("scoring", "vina")):
            got = default(opt)
            check(f"FROM MEMORY default --{opt} = {mem}", got == mem, f"program says {got}")
        check("FROM MEMORY --scoring accepts vinardo", "vinardo" in text.lower())

    # ---- 2. CPU threads ----
    L("", show=True); L("CPU", show=True)
    n = os.cpu_count()
    check(f"logical CPUs ({n}) >= fixed THREADS ({THREADS})", n is not None and n >= THREADS)

    # ---- 3. Meeko: functions to be called, with their code ----
    L("", show=True); L("Meeko", show=True)
    try:
        import meeko
        from meeko import (Polymer, ResidueChemTemplates, MoleculePreparation,
                           PDBQTWriterLegacy, PDBQTMolecule, RDKitMolCreate)
        check("meeko imports", True, meeko.__file__)
        funcs = [("Polymer.from_pdb_string", Polymer.from_pdb_string),
                 ("ResidueChemTemplates.create_from_defaults", ResidueChemTemplates.create_from_defaults),
                 ("MoleculePreparation.__init__", MoleculePreparation.__init__),
                 ("MoleculePreparation.prepare", MoleculePreparation.prepare),
                 ("PDBQTWriterLegacy.write_from_polymer", PDBQTWriterLegacy.write_from_polymer),
                 ("PDBQTWriterLegacy.write_string", PDBQTWriterLegacy.write_string),
                 ("PDBQTMolecule.__init__", PDBQTMolecule.__init__),
                 ("RDKitMolCreate.from_pdbqt_mol", RDKitMolCreate.from_pdbqt_mol)]
        for name, fn in funcs:
            L(f"\n==== {name}{inspect.signature(fn)} ====")
            L(inspect.getsource(fn))
            L(f"  printed signature and code: {name}", show=True)

        L("\n==== MoleculePreparation.get_defaults_dict() (ligand defaults) ====")
        defaults = MoleculePreparation.get_defaults_dict()
        for k in sorted(defaults):
            L(f"  {k} = {defaults[k]!r}")
        L(f"  ligand defaults printed ({len(defaults)} settings); rigid_macrocycles={defaults.get('rigid_macrocycles')!r}, "
          f"hydrate={defaults.get('hydrate')!r}, merge_these_atom_types={defaults.get('merge_these_atom_types')!r}", show=True)

        tpl = ResidueChemTemplates.create_from_defaults()
        L("\n==== residue forms (ambiguous lists, first entries tried first) ====")
        for res in ("LYS", "GLU", "ASP", "HIS", "ARG"):
            L(f"  {res}: {tpl.ambiguous.get(res)!r}", show=True)
        for key in ("LYS", "GLU", "HIE", "NGLY", "CGLY", "NGLU", "CLYS"):
            t = tpl.residue_templates.get(key)
            L(f"  template {key}: {Chem_smiles(t)}", show=True)

        # Smoke test on one ligand: prepared in memory only, nothing saved
        from rdkit import Chem
        sdf = os.path.join(ROOT, "data", "ligands", "farnesol.sdf")
        mol = Chem.MolFromMolFile(sdf, removeHs=False)
        setups = MoleculePreparation().prepare(mol)
        pdbqt, ok, err = PDBQTWriterLegacy.write_string(setups[0])
        tors = sum(1 for line in pdbqt.splitlines() if line.startswith("BRANCH"))
        types = sorted({line[77:79].strip() for line in pdbqt.splitlines() if line.startswith(("ATOM", "HETATM"))})
        L("\n==== farnesol, Meeko defaults, PDBQT (memory only) ====")
        L(pdbqt)
        check("farnesol prepares with Meeko defaults", ok, f"{tors} rotatable bonds, atom types {types}")
    except Exception as e:
        import traceback
        L(traceback.format_exc())
        check("meeko section ran without error", False, repr(e))

    # ---- 4. PDBFixer: functions to be called, with their code ----
    L("", show=True); L("PDBFixer", show=True)
    try:
        from pdbfixer import PDBFixer
        for name, fn in (("PDBFixer.findMissingAtoms", PDBFixer.findMissingAtoms),
                         ("PDBFixer.addMissingAtoms", PDBFixer.addMissingAtoms)):
            L(f"\n==== {name}{inspect.signature(fn)} ====")
            src = inspect.getsource(fn)
            L(src)
            L(f"  printed signature and code: {name}", show=True)
        src = inspect.getsource(PDBFixer.addMissingAtoms)
        check("addMissingAtoms holds existing atoms (mass 0)", "setParticleMass(atom.index, 0.0)" in src)
        check("addMissingAtoms takes a seed", "seed" in str(inspect.signature(PDBFixer.addMissingAtoms)))
        src2 = inspect.getsource(PDBFixer.findMissingAtoms)
        check("findMissingAtoms adds the C-terminal OXT", "'OXT'" in src2)
    except Exception as e:
        import traceback
        L(traceback.format_exc())
        check("pdbfixer section ran without error", False, repr(e))

    L("", show=True)
    L("SECTION 1 RESULT: " + ("ALL PASS" if not fails else f"{len(fails)} FAIL: " + "; ".join(fails)), show=True)
    L(f"full log: {L.path}", show=True)
    L("# ---- END OF SECTION 1 ----", show=True)
    L.close()


# --------------------------------------------------------------------------
# Section 2: receptor files
# --------------------------------------------------------------------------
REC_DIR   = os.path.join(ROOT, "data", "docking_inputs", "receptors")
REC_CSV   = os.path.join(ROOT, "data", "docking_inputs", "receptor_report.csv")
HALO_RES  = {"4BF": "BR", "PHI": "I"}
MOUTH     = 5.0
WHOLE_PAD = 5.0
CHAIN_IDS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def load_s07():
    import importlib.util
    path = os.path.join(ROOT, "scripts", "lumen_profiles.py")
    spec = importlib.util.spec_from_file_location("mod_lumen_profiles", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, md5(path)


def pdb_line(serial, name, resname, chain, resnum, xyz, element):
    nm = name if len(name) == 4 or len(element) == 2 else " " + name
    return ("ATOM  %5d %-4s %3s %1s%4d    %8.3f%8.3f%8.3f%6.2f%6.2f          %2s"
            % (serial, nm[:4], resname, chain, resnum, xyz[0], xyz[1], xyz[2], 1.0, 0.0, element.rjust(2)))


def read_pdb_atoms(text):
    """(chain, resnum, atom name) -> (resname, element, xyz) for ATOM/HETATM lines."""
    out = {}
    for line in text.splitlines():
        if line.startswith(("ATOM", "HETATM")):
            key = (line[21], int(line[22:26]), line[12:16].strip())
            out[key] = (line[17:20].strip(), line[76:78].strip().upper(),
                        np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])]))
    return out


def frame(g):
    """Rotation R (rows ex, ey, ez) and origin: ez = barrel axis of lumen_profiles, origin = CPOINT,
    ex points from the axis to the first lumen-lining helix."""
    ez = np.asarray(g["axis"], float); ez /= np.linalg.norm(ez)
    c = np.asarray(g["cpoint"], float)
    v = g["helices"][0][2].mean(0) - c
    ex = v - np.dot(v, ez) * ez; ex /= np.linalg.norm(ex)
    ey = np.cross(ez, ex)
    return np.vstack([ex, ey, ez]), c


def inside(xyz, box):
    lo = np.array(box["center"]) - np.array(box["size"]) / 2
    hi = np.array(box["center"]) + np.array(box["size"]) / 2
    return np.all((xyz >= lo) & (xyz <= hi), axis=-1)


def section2():
    import csv, json, io, collections, traceback, time
    L = Log("docking_setup_redock_section2_receptors.txt")
    L("# ---- SECTION 2: receptor files ----", show=True)
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')} | Python {platform.python_version()}", show=True)
    mod_lumen_profiles, s07md5 = load_s07()
    import gemmi, openmm
    from openmm import app
    from pdbfixer import PDBFixer
    from meeko import Polymer, ResidueChemTemplates, MoleculePreparation, PDBQTWriterLegacy
    L(f"lumen_profiles imported (md5 {s07md5}) | gemmi {gemmi.__version__} | openmm {openmm.__version__} | "
      f"meeko {md.version('meeko')} | pdbfixer {md.version('pdbfixer')}", show=True)
    from openmm import unit
    ff_amber = app.ForceField("amber14-all.xml", "implicit/gbn2.xml")
    # keep the files of an earlier run (nothing is deleted)
    os.makedirs(REC_DIR, exist_ok=True)
    old = [fn for fn in os.listdir(REC_DIR) if os.path.isfile(os.path.join(REC_DIR, fn))]
    if old or os.path.exists(REC_CSV):
        k = 1
        while os.path.exists(os.path.join(REC_DIR, f"previous_run{k}")):
            k += 1
        dest = os.path.join(REC_DIR, f"previous_run{k}")
        os.makedirs(dest)
        for fn in old:
            os.replace(os.path.join(REC_DIR, fn), os.path.join(dest, fn))
        if os.path.exists(REC_CSV):
            os.replace(REC_CSV, REC_CSV.replace(".csv", f"_previous_run{k}.csv"))
        L(f"earlier run kept: {len(old)} files moved to {os.path.relpath(dest, ROOT)}", show=True)

    with open(os.path.join(ROOT, "results", "lumen_summary.csv"), encoding="utf-8") as f:
        lumen = {r["structure_id"]: r for r in csv.DictReader(f)}
    items = [x for x in mod_lumen_profiles.structure_list() if x[2] == "primary"]
    items += [x for x in mod_lumen_profiles.structure_list() if x[0] == "6EIZ"]
    L(f"structures: {len(items)} (61 primary expected, plus 6EIZ for REDOCK)", show=True)
    platform_cpu = openmm.Platform.getPlatformByName("CPU")
    templates = ResidueChemTemplates.create_from_defaults()
    mk_prep = MoleculePreparation()

    cols = ["structure_id", "barrel_id", "kind", "source_md5", "helices", "window_lo_A", "window_hi_A",
            "window_matches_07", "halogen_atoms_deleted", "residues_renamed_to_PHE",
            "heavy_atoms_in", "heavy_atoms_added", "added_inside_primary_box", "max_shift_existing_A",
            "worst_added_bond_A", "closest_added_contact_A", "residues", "his_forms", "n_terminal_forms", "c_terminal_forms", "pdbqt_atoms", "pdbqt_md5",
            "box_center", "box_size", "whole_box_center", "whole_box_size", "seconds", "error"]
    rows, fails = [], []
    for sid, bid, role, kind, path, nexp in items:
        t0 = time.time()
        row = dict.fromkeys(cols, "")
        row.update({"structure_id": sid, "barrel_id": bid, "kind": kind})
        try:
            row["source_md5"] = md5(path)
            g = mod_lumen_profiles.lumen_helices(path)
            R, c0 = frame(g)
            w0, w1 = g["window"]
            ref = lumen.get(sid)
            same = (ref is not None and abs(float(ref["window_lo_A"]) - w0) <= 0.01
                    and abs(float(ref["window_hi_A"]) - w1) <= 0.01)
            row.update({"helices": g["n_inner"], "window_lo_A": "%.2f" % w0, "window_hi_A": "%.2f" % w1,
                        "window_matches_07": same})
            # split lumen_profiles's flat atom list back into its helices
            counts = [sum(len(r) for r in res) for _, res, _ in g["helices"]]
            if sum(counts) != len(g["atoms"]):
                raise RuntimeError("helix atom counts do not add up to lumen_profiles's atom list")
            lines, serial, k, nhal, renamed = [], 0, 0, 0, set()
            ca = []
            for h, n in enumerate(counts):
                chain = CHAIN_IDS[h]
                for (name, resname, _c, num, el, pos) in g["atoms"][k:k + n]:
                    if name == "OXT":
                        continue
                    if resname in HALO_RES:
                        renamed.add((chain, num))
                        if el == HALO_RES[resname]:
                            nhal += 1
                            continue
                        resname = "PHE"
                    xyz = R @ (np.array(pos) - c0)
                    if name == "CA":
                        ca.append(xyz)
                    serial += 1
                    lines.append(pdb_line(serial, name, resname, chain, num, xyz, el))
                lines.append("TER")
                k += n
            lines.append("END")
            in_pdb = "\n".join(lines) + "\n"
            ca = np.array(ca)
            d_ax = float(np.mean(np.hypot(ca[:, 0], ca[:, 1])))
            box = {"center": [0.0, 0.0, round((w0 + w1) / 2, 3)],
                   "size": [round(2 * d_ax, 3), round(2 * d_ax, 3), round((w1 - w0) + 2 * MOUTH, 3)]}
            row.update({"halogen_atoms_deleted": nhal, "residues_renamed_to_PHE": len(renamed)})
            fn_in = os.path.join(REC_DIR, f"{sid}_input.pdb")
            with open(fn_in, "w", encoding="utf-8", newline="\n") as f:
                f.write(in_pdb)

            A_in = read_pdb_atoms(in_pdb)
            fx = PDBFixer(filename=fn_in, platform=platform_cpu)
            fx.missingResidues = {}                # no missing residues are added
            fx.findMissingAtoms()
            fx.addMissingAtoms(seed=SEED1)
            fx.addMissingHydrogens(7.4)
            top = fx.topology
            atoms_t = list(top.atoms())
            key_of = lambda a: (a.residue.chain.id, int(a.residue.id), a.name)
            is_h = [a.element is not None and a.element.symbol in ("H", "D") for a in atoms_t]
            orig = [key_of(a) in A_in for a in atoms_t]
            missing = [kk for kk in A_in if kk not in {key_of(a) for a in atoms_t}]
            if missing:
                raise RuntimeError(f"PDBFixer dropped {len(missing)} atoms, first {missing[:3]}")
            system = ff_amber.createSystem(top, nonbondedMethod=app.CutoffNonPeriodic,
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
            pos = sim.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.angstrom)
            pos = np.asarray(pos)

            # checks on the repaired structure
            shift = max(float(np.linalg.norm(A_in[key_of(a)][2] - pos[a.index]))
                        for a, o in zip(atoms_t, orig) if o)
            if shift > 0.0011:                    # PDB coordinates carry 0.001 A
                raise RuntimeError(f"an existing atom moved by {shift:.4f} A")
            added_idx = [a.index for a, o, h in zip(atoms_t, orig, is_h)
                         if not o and not h and a.name != "OXT"]
            heavy_idx = [a.index for a, h in zip(atoms_t, is_h) if not h and a.name != "OXT"]
            nbr = collections.defaultdict(set)
            for b1, b2 in top.bonds():
                nbr[b1.index].add(b2.index); nbr[b2.index].add(b1.index)
            worst_bond, closest = None, None
            sym = {a.index: (a.element.symbol if a.element is not None else "") for a in atoms_t}
            for i in added_idx:
                for j in nbr[i]:
                    if is_h[j] or atoms_t[j].name == "OXT":
                        continue
                    d = float(np.linalg.norm(pos[i] - pos[j]))
                    lo, hi = (1.70, 1.90) if "S" in (sym[i], sym[j]) else (1.15, 1.65)
                    bad = 0.0 if lo <= d <= hi else min(abs(d - lo), abs(d - hi))
                    if worst_bond is None or bad > worst_bond[0]:
                        worst_bond = (bad, d, key_of(atoms_t[i]), key_of(atoms_t[j]))
                near = nbr[i] | {k2 for j in nbr[i] for k2 in nbr[j]} | {i}
                hv = np.array([j for j in heavy_idx if j not in near])
                if len(hv):
                    dd = np.linalg.norm(pos[hv] - pos[i], axis=1)
                    m = int(np.argmin(dd))
                    if closest is None or dd[m] < closest[0]:
                        closest = (float(dd[m]), key_of(atoms_t[i]), key_of(atoms_t[hv[m]]))
            add_xyz = pos[added_idx] if added_idx else np.zeros((0, 3))
            row.update({"heavy_atoms_in": len(A_in), "heavy_atoms_added": len(added_idx),
                        "added_inside_primary_box": int(inside(add_xyz, box).sum()) if added_idx else 0,
                        "max_shift_existing_A": "%.4f" % shift,
                        "worst_added_bond_A": "%.3f" % worst_bond[1] if worst_bond else "",
                        "closest_added_contact_A": "%.3f" % closest[0] if closest else ""})
            if worst_bond and worst_bond[0] > 0:
                raise RuntimeError(f"added-atom bond {worst_bond[1]:.3f} A {worst_bond[2]}-{worst_bond[3]}")
            if closest and closest[0] < 2.0:
                raise RuntimeError(f"added atom {closest[1]} {closest[0]:.3f} A from {closest[2]}")

            # final heavy-atom file: no hydrogens, no OXT
            out_lines, serial = [], 0
            prev_chain = None
            for a, h in zip(atoms_t, is_h):
                if h or a.name == "OXT":
                    continue
                ch = a.residue.chain.id
                if prev_chain is not None and ch != prev_chain:
                    out_lines.append("TER")
                prev_chain = ch
                serial += 1
                out_lines.append(pdb_line(serial, a.name, a.residue.name, ch, int(a.residue.id),
                                          pos[a.index], sym[a.index].upper()))
            out_lines += ["TER", "END"]
            fixed_pdb = "\n".join(out_lines) + "\n"
            A_out = read_pdb_atoms(fixed_pdb)
            with open(os.path.join(REC_DIR, f"{sid}_fixed.pdb"), "w", encoding="utf-8", newline="\n") as f:
                f.write(fixed_pdb)

            # Meeko: hydrogens from residue templates, PDBQT
            polymer = Polymer.from_pdb_string(fixed_pdb, templates, mk_prep)
            valid = polymer.get_valid_monomers()
            if len(valid) != len(polymer.monomers):
                raise RuntimeError(f"Meeko could not match {len(polymer.monomers) - len(valid)} residues")
            keys = collections.Counter(m.residue_template_key for m in valid.values())
            rigid, flex = PDBQTWriterLegacy.write_from_polymer(polymer)
            if flex:
                raise RuntimeError("unexpected flexible residues")
            fn_q = os.path.join(REC_DIR, f"{sid}.pdbqt")
            with open(fn_q, "w", encoding="utf-8", newline="\n") as f:
                f.write(rigid)
            qxyz = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])]
                             for l in rigid.splitlines() if l.startswith(("ATOM", "HETATM"))])
            qel = [l[77:79].strip() for l in rigid.splitlines() if l.startswith(("ATOM", "HETATM"))]
            heavy = qxyz[[e not in ("H", "HD") for e in qel]]
            rmax = float(np.max(np.hypot(heavy[:, 0], heavy[:, 1])))
            zlo, zhi = float(heavy[:, 2].min()), float(heavy[:, 2].max())
            whole = {"center": [0.0, 0.0, round((zlo + zhi) / 2, 3)],
                     "size": [round(2 * (rmax + WHOLE_PAD), 3)] * 2 + [round(zhi - zlo + 2 * WHOLE_PAD, 3)]}
            row.update({"residues": len(valid),
                        "his_forms": " ".join(f"{kk}:{v}" for kk, v in sorted(keys.items()) if "HI" in kk) or "none",
                        "n_terminal_forms": " ".join(sorted({kk for kk in keys if kk.startswith("N")})),
                        "c_terminal_forms": " ".join(sorted({kk for kk in keys if kk.startswith("C") and kk not in ("CYS", "CYX")})),
                        "pdbqt_atoms": len(qel), "pdbqt_md5": md5(fn_q),
                        "box_center": " ".join("%.3f" % v for v in box["center"]),
                        "box_size": " ".join("%.3f" % v for v in box["size"]),
                        "whole_box_center": " ".join("%.3f" % v for v in whole["center"]),
                        "whole_box_size": " ".join("%.3f" % v for v in whole["size"])})
            if len(heavy) != len(A_out):
                raise RuntimeError(f"PDBQT has {len(heavy)} heavy atoms, fixed PDB {len(A_out)}")
            with open(os.path.join(REC_DIR, f"{sid}_box.json"), "w", encoding="utf-8") as f:
                json.dump({"structure_id": sid, "barrel_id": bid, "rotation_rows": R.tolist(),
                           "origin_cpoint": c0.tolist(), "axis": list(map(float, g["axis"])),
                           "window": [w0, w1], "mean_CA_distance_from_axis": d_ax,
                           "primary_box": box, "whole_barrel_box": whole}, f, indent=1)
            if not same:
                fails.append(f"{sid}: window differs from results/lumen_summary.csv")
            L(f"  {sid:44s} hx {g['n_inner']:2d} | added {len(added_idx):3d} ({row['added_inside_primary_box']:>3} in box)"
              f" | shift {shift:.4f} | bond {row['worst_added_bond_A'] or '-':>5} | contact {row['closest_added_contact_A'] or '-':>5}"
              f" | res {len(valid):3d} | box {box['size'][0]:5.1f} x {box['size'][2]:5.1f}"
              f" | z0 {box['center'][2]:+5.2f} | {row['his_forms'] if row['his_forms'] != 'none' else ''}"
              f"{' | halogen ' + str(nhal) if nhal else ''}{'' if same else ' | WINDOW MISMATCH'}", show=True)
        except Exception as e:
            row["error"] = str(e).splitlines()[0][:200] if str(e) else repr(e)
            fails.append(f"{sid}: {row['error']}")
            L(f"  {sid:44s} ERROR: {row['error']}", show=True)
            L(traceback.format_exc())
        row["seconds"] = "%.1f" % (time.time() - t0)
        rows.append(row)

    with open(REC_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    ok = [r for r in rows if not r["error"]]
    L("", show=True)
    L(f"written: {len(ok)} receptors in data/docking_inputs/receptors/, report data/docking_inputs/receptor_report.csv", show=True)
    if ok:
        L(f"heavy atoms added: total {sum(int(r['heavy_atoms_added']) for r in ok)}, inside primary boxes "
          f"{sum(int(r['added_inside_primary_box']) for r in ok)} | largest shift of an existing atom "
          f"{max(float(r['max_shift_existing_A']) for r in ok):.4f} A", show=True)
        L(f"His forms: {sorted({r['his_forms'] for r in ok if r['his_forms'] != 'none'})} | "
          f"N-terminal forms: {sorted({x for r in ok for x in r['n_terminal_forms'].split()})} | "
          f"C-terminal forms: {sorted({x for r in ok for x in r['c_terminal_forms'].split()})}", show=True)
    L("SECTION 2 RESULT: " + ("ALL PASS" if not fails and len(ok) == len(items)
                              else f"{len(fails)} problem(s): " + "; ".join(fails)), show=True)
    L(f"full log: {L.path}", show=True)
    L("# ---- END OF SECTION 2 ----", show=True)
    L.close()


# --------------------------------------------------------------------------
# Section 3: ligand files
# --------------------------------------------------------------------------
LIG_DIR = os.path.join(ROOT, "data", "docking_inputs", "ligands")
LIG_CSV = os.path.join(ROOT, "data", "docking_inputs", "ligand_report.csv")
CHARGE_PLAN = {"Palmitic acid": (-1, "[CX3](=O)[OX2][H]"),
               "Farnesyl diphosphate (FPP)": (-3, "[PX4][OX2][H]")}
EXPECTED_CHARGE = {"TMA-DPH": 1, "Methyl orange": -1}


def keep_earlier(folder, report):
    os.makedirs(folder, exist_ok=True)
    old = [fn for fn in os.listdir(folder) if os.path.isfile(os.path.join(folder, fn))]
    if not old and not os.path.exists(report):
        return None
    k = 1
    while os.path.exists(os.path.join(folder, f"previous_run{k}")):
        k += 1
    dest = os.path.join(folder, f"previous_run{k}")
    os.makedirs(dest)
    for fn in old:
        os.replace(os.path.join(folder, fn), os.path.join(dest, fn))
    if os.path.exists(report):
        os.replace(report, report.replace(".csv", f"_previous_run{k}.csv"))
    return dest, len(old)


def section3():
    import csv, traceback
    from rdkit import Chem
    from meeko import MoleculePreparation, PDBQTWriterLegacy
    L = Log("docking_setup_redock_section3_ligands.txt")
    L("# ---- SECTION 3: ligand files ----", show=True)
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')} | Python {platform.python_version()} | "
      f"rdkit {md.version('rdkit')} | meeko {md.version('meeko')}", show=True)
    kept = keep_earlier(LIG_DIR, LIG_CSV)
    if kept:
        L(f"earlier run kept: {kept[1]} files moved to {os.path.relpath(kept[0], ROOT)}", show=True)
    with open(os.path.join(ROOT, "results", "ligand_shapes.csv"), encoding="utf-8") as f:
        ligs = [(r["ligand_name"], r["sdf_file"], r["smiles_used"]) for r in csv.DictReader(f)]
    L(f"ligands: {len(ligs)} (12 expected)", show=True)
    mk = MoleculePreparation()
    cols = ["ligand_name", "file_stem", "source_sdf", "source_md5", "hydrogens_removed", "formal_charge",
            "charge_expected", "heavy_atoms", "max_coordinate_change_A", "rotatable_bonds", "atom_types",
            "pdbqt_heavy_coordinates_match", "smiles_after", "pdbqt_md5", "error"]
    rows, fails = [], []
    for name, sdf_rel, smi in ligs:
        row = dict.fromkeys(cols, "")
        stem = os.path.splitext(os.path.basename(sdf_rel))[0]
        row.update({"ligand_name": name, "file_stem": stem, "source_sdf": sdf_rel})
        try:
            path = os.path.join(ROOT, *sdf_rel.split("/"))
            row["source_md5"] = md5(path)
            mol = Chem.MolFromMolFile(path, removeHs=False)
            if mol is None:
                raise RuntimeError("RDKit could not read the file")
            if any(a.GetNumImplicitHs() for a in mol.GetAtoms()):
                raise RuntimeError("the stored file has implicit hydrogens; expected all explicit")
            before = {a.GetIdx(): np.array(mol.GetConformer().GetAtomPosition(a.GetIdx())) for a in mol.GetAtoms()}
            want = EXPECTED_CHARGE.get(name, 0)
            nrem = 0
            if name in CHARGE_PLAN:
                want, smarts = CHARGE_PLAN[name]
                patt = Chem.MolFromSmarts(smarts)
                hits = mol.GetSubstructMatches(patt)
                h_idx = sorted({m[-1] for m in hits}, reverse=True)
                o_idx = {m[-2] for m in hits}
                if len(h_idx) != -want or len(o_idx) != -want:
                    raise RuntimeError(f"found {len(h_idx)} acidic hydrogens, expected {-want}")
                rw = Chem.RWMol(mol)
                for i in o_idx:
                    rw.GetAtomWithIdx(i).SetFormalCharge(-1)
                    rw.GetAtomWithIdx(i).SetNoImplicit(True)
                kept_idx = [i for i in range(mol.GetNumAtoms()) if i not in h_idx]
                for i in h_idx:
                    rw.RemoveAtom(i)
                mol = rw.GetMol()
                Chem.SanitizeMol(mol)
                before = {new: before[old] for new, old in enumerate(kept_idx)}
                nrem = len(h_idx)
            q = Chem.GetFormalCharge(mol)
            moved = max(float(np.linalg.norm(np.array(mol.GetConformer().GetAtomPosition(i)) - before[i]))
                        for i in range(mol.GetNumAtoms()))
            row.update({"hydrogens_removed": nrem, "formal_charge": q, "charge_expected": want,
                        "heavy_atoms": mol.GetNumHeavyAtoms(), "max_coordinate_change_A": "%.4f" % moved,
                        "smiles_after": Chem.MolToSmiles(Chem.RemoveHs(mol))})
            if q != want:
                raise RuntimeError(f"formal charge {q}, expected {want}")
            if moved > 1e-6:
                raise RuntimeError(f"a coordinate changed by {moved:.4f} A")
            mol.SetProp("_Name", name)
            mol.SetProp("charge_state", f"pH 7.4 form, formal charge {q:+d}")
            w = Chem.SDWriter(os.path.join(LIG_DIR, f"{stem}_pH7.4.sdf"))
            w.write(mol); w.close()

            setups = mk.prepare(mol)
            if len(setups) != 1:
                raise RuntimeError(f"Meeko returned {len(setups)} setups, expected 1")
            pdbqt, ok, err = PDBQTWriterLegacy.write_string(setups[0])
            if not ok:
                raise RuntimeError(f"Meeko PDBQT error: {err}")
            fn = os.path.join(LIG_DIR, f"{stem}.pdbqt")
            with open(fn, "w", encoding="utf-8", newline="\n") as f:
                f.write(pdbqt)
            at = [l for l in pdbqt.splitlines() if l.startswith(("ATOM", "HETATM"))]
            types = sorted({l[77:79].strip() for l in at})
            qh = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in at
                           if l[77:79].strip() not in ("H", "HD")])
            mh = np.array([list(mol.GetConformer().GetAtomPosition(a.GetIdx())) for a in mol.GetAtoms()
                           if a.GetAtomicNum() > 1])
            match = len(qh) == len(mh) and all(np.min(np.linalg.norm(mh - x, axis=1)) < 0.0011 for x in qh)
            row.update({"rotatable_bonds": sum(1 for l in pdbqt.splitlines() if l.startswith("BRANCH")),
                        "atom_types": " ".join(types), "pdbqt_heavy_coordinates_match": match,
                        "pdbqt_md5": md5(fn)})
            if not match:
                raise RuntimeError("PDBQT heavy atoms do not match the SDF heavy atoms")
            L(f"  {name:28s} charge {q:+d} (H removed {nrem}) | heavy {row['heavy_atoms']:3d} | "
              f"rotatable {row['rotatable_bonds']:2d} | types {row['atom_types']}", show=True)
            L(f"      {row['smiles_after']}")
        except Exception as e:
            row["error"] = str(e).splitlines()[0][:200] if str(e) else repr(e)
            fails.append(f"{name}: {row['error']}")
            L(f"  {name:28s} ERROR: {row['error']}", show=True)
            L(traceback.format_exc())
        rows.append(row)
    with open(LIG_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    ok = [r for r in rows if not r["error"]]
    L("", show=True)
    L(f"written: {len(ok)} ligands in data/docking_inputs/ligands/, report data/docking_inputs/ligand_report.csv", show=True)
    L("SECTION 3 RESULT: " + ("ALL PASS" if not fails and len(ok) == 12
                              else f"{len(fails)} problem(s): " + "; ".join(fails)), show=True)
    L(f"full log: {L.path}", show=True)
    L("# ---- END OF SECTION 3 ----", show=True)
    L.close()


REDOCK_DIR = os.path.join(ROOT, "results", "docking_work", "REDOCK")
REDOCK_CSV = os.path.join(ROOT, "results", "redock.csv")
REDOCK_PASS_A = 2.0
FARNESOL_SMILES = "CC(C)=CCC/C(C)=C/CC/C(C)=C/CO"     # results/ligand_shapes.csv, checked below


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
    """PDBQT heavy-atom row k -> RDKit atom index, by coordinates (section 3 checked they coincide)."""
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


def run_vina(args, stdout_path):
    t0 = time.time()
    p = subprocess.run([VINA_EXE] + [str(a) for a in args], capture_output=True, text=True, errors="replace")
    with open(stdout_path, "w", encoding="utf-8") as f:
        f.write(" ".join(str(a) for a in args) + "\n\n" + (p.stdout or "") + (p.stderr or ""))
    if p.returncode != 0:
        raise RuntimeError(f"Vina exit code {p.returncode}: {(p.stderr or p.stdout).strip().splitlines()[-1:]}")
    return p.stdout or "", time.time() - t0


def box_args(box):
    c, s = box["center"], box["size"]
    return ["--center_x", c[0], "--center_y", c[1], "--center_z", c[2],
            "--size_x", s[0], "--size_y", s[1], "--size_z", s[2]]


def section4():
    import csv, json, traceback, gemmi
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdDetermineBonds
    from meeko import MoleculePreparation, PDBQTWriterLegacy
    L = Log("docking_setup_redock_section4_REDOCK.txt")
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')} | Python {platform.python_version()} | "
      f"Vina md5 {md5(VINA_EXE)} | threads {THREADS}", show=True)
    if md5(VINA_EXE) != VINA_MD5:
        raise SystemExit("Vina program md5 has changed since section 1")
    kept = keep_earlier(REDOCK_DIR, REDOCK_CSV)
    if kept:
        L(f"earlier run kept: {kept[1]} files moved to {os.path.relpath(kept[0], ROOT)}", show=True)
    fails = []
    try:
        # ---- inputs ----
        with open(os.path.join(ROOT, "results", "ligand_shapes.csv"), encoding="utf-8") as f:
            smi = {r["ligand_name"]: r["smiles_used"] for r in csv.DictReader(f)}["Farnesol"]
        if smi != FARNESOL_SMILES:
            raise RuntimeError(f"farnesol SMILES in ligand_shapes.csv is {smi}")
        boxes = {}
        for sid in ("6EIZ", "4PN9"):
            with open(os.path.join(REC_DIR, f"{sid}_box.json"), encoding="utf-8") as f:
                boxes[sid] = json.load(f)
        lig_pdbqt_path = os.path.join(LIG_DIR, "farnesol.pdbqt")
        with open(lig_pdbqt_path, encoding="utf-8") as f:
            lig_pdbqt = f.read()
        lig_mol = Chem.MolFromMolFile(os.path.join(LIG_DIR, "farnesol_pH7.4.sdf"), removeHs=False)
        lig_rows = heavy_rows(lig_pdbqt)
        lig_map = map_rows_to_mol(lig_rows, lig_mol)
        lig_heavy = heavy_copy(Chem.Mol(lig_mol))
        L(f"ligand: data/docking_inputs/ligands/farnesol.pdbqt, {len(lig_rows)} heavy atoms, md5 {md5(lig_pdbqt_path)}", show=True)

        # ---- crystal farnesol, moved into the 6EIZ docking frame ----
        st = gemmi.read_structure(os.path.join(ROOT, "data", "structures", "pdb_raw", "6EIZ-assembly1.cif.gz"))
        fof = [r for m in st for ch in m for r in ch if r.name == "FOF"]
        st0 = [r for ch in st[0] for r in ch if r.name == "FOF"]
        if len(st0) != 1:
            raise RuntimeError(f"expected one FOF in 6EIZ model 1, found {len(st0)}")
        atoms = [a for a in st0[0] if a.element.name not in ("H", "D") and a.altloc in ("\x00", "A", " ")]
        R6 = np.array(boxes["6EIZ"]["rotation_rows"]); c6 = np.array(boxes["6EIZ"]["origin_cpoint"])
        xyz = np.array([R6 @ (np.array(a.pos.tolist()) - c6) for a in atoms])
        xyzblock = f"{len(atoms)}\n6EIZ FOF\n" + "\n".join(
            f"{a.element.name.capitalize()} {x:.4f} {y:.4f} {z:.4f}" for a, (x, y, z) in zip(atoms, xyz))
        raw = Chem.MolFromXYZBlock(xyzblock)
        rdDetermineBonds.DetermineConnectivity(raw)
        ref = AllChem.AssignBondOrdersFromTemplate(Chem.MolFromSmiles(FARNESOL_SMILES), raw)
        Chem.AssignStereochemistryFrom3D(ref)
        ez_ok = Chem.MolToSmiles(ref) == Chem.MolToSmiles(Chem.MolFromSmiles(FARNESOL_SMILES))
        L(f"crystal farnesol: {len(atoms)} heavy atoms ({', '.join(a.name for a in atoms)}), "
          f"occupancy {min(a.occ for a in atoms):.2f}-{max(a.occ for a in atoms):.2f}, "
          f"E/Z as the SMILES: {ez_ok}", show=True)
        if len(atoms) != 16:
            raise RuntimeError("crystal farnesol does not have 16 heavy atoms")
        box6 = boxes["6EIZ"]["primary_box"]
        n_in = int(inside(xyz, box6).sum())
        box_ok = n_in == len(atoms)
        L(f"box rule: {n_in} of {len(atoms)} crystal farnesol atoms inside the 6EIZ primary box "
          f"(centre {box6['center']}, size {box6['size']}) -> {'PASS' if box_ok else 'FAIL'}", show=True)
        if not box_ok:
            fails.append("crystal farnesol not wholly inside the primary box")

        # ---- six helix copies of the crystal ligand ----
        ca6 = ca_by_chain(os.path.join(REC_DIR, "6EIZ_fixed.pdb"))
        chains6 = sorted(ca6)
        copies, oprms = [], []
        for ch in chains6:
            a, b = fit_chains(ca6, ca6, chains6[0], ch)
            Rk, tk = kabsch(a, b)
            oprms.append(float(np.sqrt(np.mean(np.sum((a @ Rk.T + tk - b) ** 2, axis=1)))))
            copies.append(xyz @ Rk.T + tk)
        L(f"helix copies: {len(copies)} (chains {' '.join(chains6)}), CA fit RMSD of each turn "
          f"{' '.join('%.2f' % r for r in oprms)} A", show=True)
        if len(copies) != 6:
            raise RuntimeError("expected six helices in 6EIZ")
        ref_heavy = Chem.RemoveHs(ref)

        # ---- 4PN9 laid onto 6EIZ by alpha-carbons (for the cross-dock) ----
        ca9 = ca_by_chain(os.path.join(REC_DIR, "4PN9_fixed.pdb"))
        ang = lambda cas, ch: math.atan2(np.mean([v[1] for v in cas[ch].values()]), np.mean([v[0] for v in cas[ch].values()]))
        o9 = sorted(ca9, key=lambda c: ang(ca9, c)); o6 = sorted(ca6, key=lambda c: ang(ca6, c))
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
        L(f"4PN9 onto 6EIZ: CA RMSD {best9[0]:.2f} A over {best9[4]} CA atoms (ring offset {best9[3]})", show=True)

        # ---- crystal pose as its own ligand file (for scoring only) ----
        refH = Chem.AddHs(ref, addCoords=True)
        cs = MoleculePreparation().prepare(refH)
        cryst_pdbqt, ok, err = PDBQTWriterLegacy.write_string(cs[0])
        if not ok:
            raise RuntimeError(f"Meeko could not write the crystal pose: {err}")
        cryst_path = os.path.join(REDOCK_DIR, "crystal_farnesol_6EIZframe.pdbqt")
        with open(cryst_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(cryst_pdbqt)
        Chem.MolToMolFile(ref, os.path.join(REDOCK_DIR, "crystal_farnesol_6EIZframe.sdf"))
        cryst_rows = heavy_rows(cryst_pdbqt)
        cryst_map = map_rows_to_mol(cryst_rows, refH)
        cryst_heavy = heavy_copy(Chem.Mol(refH))

        rec = {sid: os.path.join(REC_DIR, f"{sid}.pdbqt") for sid in ("6EIZ", "4PN9")}
        common = ["--num_modes", 9, "--energy_range", 3, "--spacing", 0.375, "--cpu", THREADS, "--verbosity", 1]
        runs = [("primary",       "6EIZ", "primary_box",      "vina",    32, SEED1),
                ("repeat",        "6EIZ", "primary_box",      "vina",    32, SEED1),
                ("seed2",         "6EIZ", "primary_box",      "vina",    32, SEED2),
                ("exh8",          "6EIZ", "primary_box",      "vina",     8, SEED1),
                ("exh64",         "6EIZ", "primary_box",      "vina",    64, SEED1),
                ("vinardo",       "6EIZ", "primary_box",      "vinardo", 32, SEED1),
                ("whole_box",     "6EIZ", "whole_barrel_box", "vina",    32, SEED1),
                ("crossdock_4PN9", "4PN9", "primary_box",     "vina",    32, SEED1)]
        cols = ["run_id", "receptor", "box", "scoring", "exhaustiveness", "seed", "top_score_kcal_mol",
                "rmsd_top_A", "copy_of_top", "first_rank_within_2A", "best_rmsd_any_pose_A", "n_poses",
                "all_scores", "seconds", "out_md5", "note"]
        rows = []
        for run_id, sid, boxname, scoring, exh, seed in runs:
            row = dict.fromkeys(cols, "")
            row.update({"run_id": run_id, "receptor": sid, "box": boxname, "scoring": scoring,
                        "exhaustiveness": exh, "seed": seed})
            try:
                out = os.path.join(REDOCK_DIR, f"{run_id}.pdbqt")
                args = ["--receptor", rec[sid], "--ligand", lig_pdbqt_path, "--scoring", scoring,
                        *box_args(boxes[sid][boxname]), "--exhaustiveness", exh, "--seed", seed,
                        "--out", out, *common]
                _so, secs = run_vina(args, os.path.join(REDOCK_DIR, f"{run_id}_stdout.txt"))
                with open(out, encoding="utf-8") as f:
                    models = pdbqt_models(f.read())
                if not models:
                    raise RuntimeError("no poses in the Vina output")
                rms = []
                for score, atoms_m in models:
                    if [a[0] for a in atoms_m] != [a[0] for a in lig_rows]:
                        raise RuntimeError("atom order in the Vina output differs from the input ligand")
                    P = np.array([a[2] for a in atoms_m])
                    if sid == "4PN9":
                        P = P @ best9[1].T + best9[2]
                    (r, ci), nmatch = sym_rmsd(P, lig_map, lig_heavy, ref_heavy, copies)
                    rms.append((r, ci))
                within = [k + 1 for k, (r, _c) in enumerate(rms) if r <= REDOCK_PASS_A]
                row.update({"top_score_kcal_mol": "%.3f" % models[0][0], "rmsd_top_A": "%.3f" % rms[0][0],
                            "copy_of_top": chains6[rms[0][1]], "first_rank_within_2A": within[0] if within else "none",
                            "best_rmsd_any_pose_A": "%.3f" % min(r for r, _c in rms), "n_poses": len(models),
                            "all_scores": " ".join("%.2f" % m[0] for m in models),
                            "seconds": "%.1f" % secs, "out_md5": md5(out)})
                L(f"  {run_id:15s} {sid} {boxname:16s} {scoring:7s} exh {exh:2d} seed {seed} | top {models[0][0]:7.3f}"
                  f" kcal/mol, RMSD {rms[0][0]:5.2f} A | first pose <= 2 A: {row['first_rank_within_2A']}"
                  f" | best {min(r for r, _c in rms):5.2f} A | {secs:6.1f} s", show=True)
                L(f"      symmetry matches used: {nmatch}; all RMSD {' '.join('%.2f' % r for r, _c in rms)}")
            except Exception as e:
                row["note"] = "ERROR: " + (str(e).splitlines()[0][:200] if str(e) else repr(e))
                fails.append(f"{run_id}: {row['note']}")
                L(f"  {run_id:15s} {row['note']}", show=True)
                L(traceback.format_exc())
            rows.append(row)

        # ---- crystal pose scored as it is, and after local-only optimisation ----
        for scoring in ("vina", "vinardo"):
            for mode in ("score_only", "local_only"):
                run_id = f"crystal_{mode}_{scoring}"
                row = dict.fromkeys(cols, "")
                row.update({"run_id": run_id, "receptor": "6EIZ", "box": "primary_box", "scoring": scoring})
                try:
                    args = ["--receptor", rec["6EIZ"], "--ligand", cryst_path, "--scoring", scoring,
                            *box_args(box6), f"--{mode}", "--cpu", THREADS, "--verbosity", 1]
                    out = None
                    if mode == "local_only":
                        out = os.path.join(REDOCK_DIR, f"{run_id}.pdbqt")
                        args += ["--out", out]
                    so, secs = run_vina(args, os.path.join(REDOCK_DIR, f"{run_id}_stdout.txt"))
                    m = re.search(r"Estimated Free Energy of Binding\s*:\s*(-?\d+\.\d+)", so)
                    row.update({"top_score_kcal_mol": m.group(1) if m else "not found", "seconds": "%.1f" % secs})
                    extra = ""
                    if out and os.path.exists(out):
                        with open(out, encoding="utf-8") as f:
                            txt = f.read()
                        ms = pdbqt_models(txt)
                        hv = ms[0][1] if ms else heavy_rows(txt)
                        P = np.array([a[2] for a in hv])
                        (r, ci), _n = sym_rmsd(P, cryst_map, cryst_heavy, ref_heavy, copies)
                        row.update({"rmsd_top_A": "%.3f" % r, "out_md5": md5(out)})
                        extra = f" | moved {r:.2f} A from the crystal pose"
                    L(f"  {run_id:27s} {row['top_score_kcal_mol']} kcal/mol{extra}", show=True)
                except Exception as e:
                    row["note"] = "ERROR: " + (str(e).splitlines()[0][:200] if str(e) else repr(e))
                    L(f"  {run_id:27s} {row['note']}", show=True)
                    L(traceback.format_exc())
                rows.append(row)

        with open(REDOCK_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
        by = {r["run_id"]: r for r in rows}
        same = by["primary"]["out_md5"] and by["primary"]["out_md5"] == by["repeat"]["out_md5"]
        L("", show=True)
        L(f"same-seed repeat identical: {bool(same)}", show=True)
        prim = by["primary"]
        passed = bool(box_ok and prim["rmsd_top_A"] and float(prim["rmsd_top_A"]) <= REDOCK_PASS_A)
        L(f"REDOCK RESULT: {'PASS' if passed else 'FAIL'} (top pose RMSD {prim['rmsd_top_A'] or 'n/a'} A, "
          f"limit {REDOCK_PASS_A} A; box rule {'PASS' if box_ok else 'FAIL'})", show=True)
        L(f"written: results/redock.csv ({len(rows)} rows), results/docking_work/REDOCK/", show=True)
    except Exception as e:
        L("ERROR in section 4: " + str(e), show=True)
        L(traceback.format_exc())
        fails.append(str(e))
    L("SECTION 4 RAN " + ("WITHOUT ERRORS" if not [f for f in fails if 'box' not in f] else
                          f"WITH {len(fails)} problem(s): " + "; ".join(fails)), show=True)
    L(f"full log: {L.path}", show=True)
    L("# ---- END OF SECTION 4 ----", show=True)
    L.close()


C1AD4_DIR = os.path.join(ROOT, "results", "docking_work", "redock_ad4")
C1AD4_CSV = os.path.join(ROOT, "results", "redock_ad4.csv")
AUTOGRID_EXE = r"C:\Program Files (x86)\The Scripps Research Institute\Autodock\4.2.6\autogrid4.exe"
AD4_LIG_TYPES = ["A", "C", "HD", "N", "NA", "OA", "P", "S"]   # every type in the 12 ligand files (checked below)
AD4_SPACING = 0.375


def even_up(size, spacing):
    """Grid points along one side, rounded UP to an even number, so the map is never smaller than the box."""
    n = int(math.ceil(size / spacing - 1e-9))
    return n + (n % 2)


def read_map(path):
    """AutoGrid .map file -> (header dict, numpy array of the values)."""
    hdr, vals = {}, []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            p = line.split()
            if not p:
                continue
            try:
                vals.append(float(p[0]))
            except ValueError:
                hdr[p[0]] = p[1:]
    return hdr, np.array(vals)


def redock_reference(L, boxes):
    import csv, gemmi
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdDetermineBonds
    from meeko import MoleculePreparation, PDBQTWriterLegacy
    c = {}
    with open(os.path.join(ROOT, "results", "ligand_shapes.csv"), encoding="utf-8") as f:
        smi = {r["ligand_name"]: r["smiles_used"] for r in csv.DictReader(f)}["Farnesol"]
    if smi != FARNESOL_SMILES:
        raise RuntimeError(f"farnesol SMILES in ligand_shapes.csv is {smi}")
    c["lig_path"] = os.path.join(LIG_DIR, "farnesol.pdbqt")
    with open(c["lig_path"], encoding="utf-8") as f:
        lig_pdbqt = f.read()
    lig_mol = Chem.MolFromMolFile(os.path.join(LIG_DIR, "farnesol_pH7.4.sdf"), removeHs=False)
    c["lig_rows"] = heavy_rows(lig_pdbqt)
    c["lig_map"] = map_rows_to_mol(c["lig_rows"], lig_mol)
    c["lig_heavy"] = heavy_copy(Chem.Mol(lig_mol))
    L(f"ligand: data/docking_inputs/ligands/farnesol.pdbqt, {len(c['lig_rows'])} heavy atoms, "
      f"md5 {md5(c['lig_path'])}", show=True)

    # crystal farnesol, moved into the 6EIZ docking frame (code as section 4)
    st = gemmi.read_structure(os.path.join(ROOT, "data", "structures", "pdb_raw", "6EIZ-assembly1.cif.gz"))
    st0 = [r for ch in st[0] for r in ch if r.name == "FOF"]
    if len(st0) != 1:
        raise RuntimeError(f"expected one FOF in 6EIZ model 1, found {len(st0)}")
    atoms = [a for a in st0[0] if a.element.name not in ("H", "D") and a.altloc in ("\x00", "A", " ")]
    if len(atoms) != 16:
        raise RuntimeError("crystal farnesol does not have 16 heavy atoms")
    R6 = np.array(boxes["6EIZ"]["rotation_rows"]); c6 = np.array(boxes["6EIZ"]["origin_cpoint"])
    xyz = np.array([R6 @ (np.array(a.pos.tolist()) - c6) for a in atoms])
    xyzblock = f"{len(atoms)}\n6EIZ FOF\n" + "\n".join(
        f"{a.element.name.capitalize()} {x:.4f} {y:.4f} {z:.4f}" for a, (x, y, z) in zip(atoms, xyz))
    raw = Chem.MolFromXYZBlock(xyzblock)
    rdDetermineBonds.DetermineConnectivity(raw)
    ref = AllChem.AssignBondOrdersFromTemplate(Chem.MolFromSmiles(FARNESOL_SMILES), raw)
    Chem.AssignStereochemistryFrom3D(ref)
    old = Chem.MolFromMolFile(os.path.join(REDOCK_DIR, "crystal_farnesol_6EIZframe.sdf"), removeHs=False)
    if old is None or old.GetNumAtoms() != ref.GetNumAtoms():
        c["same_as_s4"] = None
    else:
        c["same_as_s4"] = max(float(np.linalg.norm(np.array(list(old.GetConformer().GetAtomPosition(i)))
                                                   - np.array(list(ref.GetConformer().GetAtomPosition(i)))))
                              for i in range(ref.GetNumAtoms()))
    box6 = boxes["6EIZ"]["primary_box"]
    c["n_in_box"] = int(inside(xyz, box6).sum())
    c["xyz"] = xyz

    # six helix copies of the crystal ligand (code as section 4)
    ca6 = ca_by_chain(os.path.join(REC_DIR, "6EIZ_fixed.pdb"))
    chains6 = sorted(ca6)
    copies, oprms = [], []
    for ch in chains6:
        a, b = fit_chains(ca6, ca6, chains6[0], ch)
        Rk, tk = kabsch(a, b)
        oprms.append(float(np.sqrt(np.mean(np.sum((a @ Rk.T + tk - b) ** 2, axis=1)))))
        copies.append(xyz @ Rk.T + tk)
    if len(copies) != 6:
        raise RuntimeError("expected six helices in 6EIZ")
    L(f"helix copies: {len(copies)} (chains {' '.join(chains6)}), CA fit RMSD of each turn "
      f"{' '.join('%.2f' % r for r in oprms)} A", show=True)
    c["copies"], c["chains6"], c["ref_heavy"] = copies, chains6, Chem.RemoveHs(ref)

    # 4PN9 laid onto 6EIZ by alpha-carbons, for the cross-dock (code as section 4)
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
    L(f"4PN9 onto 6EIZ: CA RMSD {best9[0]:.2f} A over {best9[4]} CA atoms (ring offset {best9[3]})", show=True)
    c["best9"] = best9

    # crystal pose as its own ligand file, for scoring only (code as section 4)
    refH = Chem.AddHs(ref, addCoords=True)
    cs = MoleculePreparation().prepare(refH)
    cryst_pdbqt, ok, err = PDBQTWriterLegacy.write_string(cs[0])
    if not ok:
        raise RuntimeError(f"Meeko could not write the crystal pose: {err}")
    c["cryst_path"] = os.path.join(C1AD4_DIR, "crystal_farnesol_6EIZframe.pdbqt")
    with open(c["cryst_path"], "w", encoding="utf-8", newline="\n") as f:
        f.write(cryst_pdbqt)
    Chem.MolToMolFile(ref, os.path.join(C1AD4_DIR, "crystal_farnesol_6EIZframe.sdf"))
    with open(os.path.join(REDOCK_DIR, "crystal_farnesol_6EIZframe.pdbqt"), encoding="utf-8") as f:
        c["cryst_same_as_s4"] = f.read() == cryst_pdbqt
    c["cryst_map"] = map_rows_to_mol(heavy_rows(cryst_pdbqt), refH)
    c["cryst_heavy"] = heavy_copy(Chem.Mol(refH))
    return c


def make_maps(map_id, sid, box, gpf_fn, argname, L):
    import shutil
    folder = os.path.join(C1AD4_DIR, "maps", map_id)
    os.makedirs(folder)
    rep = {"map_id": map_id, "receptor": sid}
    rec_name = f"{sid}.pdbqt"
    src, dst = os.path.join(REC_DIR, rec_name), os.path.join(folder, rec_name)
    shutil.copyfile(src, dst)                         # same file, so the grid file can name it without a path
    if md5(src) != md5(dst):
        raise RuntimeError("receptor copy differs from data/docking_inputs/receptors")
    with open(dst, encoding="utf-8") as f:
        rec_types = sorted({l[77:79].strip() for l in f if l.startswith(("ATOM", "HETATM"))})
    npts = [even_up(s, AD4_SPACING) for s in box["size"]]
    ext = [n * AD4_SPACING for n in npts]

    res = gpf_fn(**{argname["center"]: list(box["center"]), argname["size"]: list(box["size"]),
                    argname["rec_file"]: rec_name, argname["rec_types"]: rec_types,
                    argname["lig_types"]: list(AD4_LIG_TYPES)})
    gpf = res[0] if isinstance(res, tuple) else res
    if not isinstance(gpf, str):
        raise RuntimeError(f"get_gpf_string returned {type(gpf).__name__}, not text")
    m = re.search(r"^npts\s+(\d+)\s+(\d+)\s+(\d+)", gpf, re.M)
    if not m:
        raise RuntimeError("no npts line in Meeko's grid parameter file")
    meeko_npts = [int(v) for v in m.groups()]
    gpf = gpf[:m.start()] + "npts %d %d %d" % tuple(npts) + gpf[m.end():]   # rounded up to even (spec)

    def field(key):
        mm = re.search(r"^" + key + r"\s+([^#\n]*)", gpf, re.M)
        return mm.group(1).split() if mm else []
    spacing, smooth, diel = field("spacing"), field("smooth"), field("dielectric")
    gc, recline = field("gridcenter"), field("receptor")
    ltypes, rtypes = field("ligand_types"), field("receptor_types")
    emap, dmap = field("elecmap"), field("dsolvmap")
    maps = re.findall(r"^map\s+(\S+)", gpf, re.M)
    prefix = emap[0][:-len(".e.map")] if emap and emap[0].endswith(".e.map") else None
    problems = []
    # Meeko writes spacing 0.375, smooth 0.5, a negative (distance-dependent) dielectric
    if not (spacing and abs(float(spacing[0]) - AD4_SPACING) < 1e-9): problems.append(f"spacing {spacing}")
    if not (smooth and abs(float(smooth[0]) - 0.5) < 1e-9):           problems.append(f"smooth {smooth}")
    if not (diel and float(diel[0]) < 0):                              problems.append(f"dielectric {diel}")
    if not (len(gc) == 3 and max(abs(float(a) - b) for a, b in zip(gc, box["center"])) <= 0.001):
        problems.append(f"gridcenter {gc} against box centre {box['center']}")
    if recline != [rec_name]:                                          problems.append(f"receptor {recline}")
    if sorted(ltypes) != sorted(AD4_LIG_TYPES):                        problems.append(f"ligand_types {ltypes}")
    if sorted(rtypes) != rec_types:                                    problems.append(f"receptor_types {rtypes}")
    if prefix is None or dmap != [prefix + ".d.map"] or \
            sorted(maps) != sorted(f"{prefix}.{t}.map" for t in AD4_LIG_TYPES):
        problems.append(f"map names {maps} {emap} {dmap}")
    if re.search(r"^parameter_file", gpf, re.M):
        problems.append("a parameter_file line is present (AutoGrid's built-in AD4 parameters expected)")
    if problems:
        raise RuntimeError("Meeko's grid parameter file is not as expected: " + "; ".join(problems))
    gpf_path = os.path.join(folder, f"{prefix}.gpf")
    with open(gpf_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(gpf)
    L(f"\n==== {map_id}: grid parameter file as run ====\n{gpf}")

    t0 = time.time()
    p = subprocess.run([AUTOGRID_EXE, "-p", f"{prefix}.gpf", "-l", f"{prefix}.glg"], cwd=folder,
                       capture_output=True, text=True, errors="replace", stdin=subprocess.DEVNULL)
    secs = time.time() - t0
    with open(os.path.join(folder, "autogrid_stdout.txt"), "w", encoding="utf-8") as f:
        f.write((p.stdout or "") + (p.stderr or ""))
    glg_path = os.path.join(folder, f"{prefix}.glg")
    glg = open(glg_path, encoding="utf-8", errors="replace").read() if os.path.exists(glg_path) else ""
    if p.returncode != 0 or "Successful Completion" not in glg:
        last = (glg or p.stdout or p.stderr or "").strip().splitlines()[-1:]
        raise RuntimeError(f"AutoGrid did not finish (exit code {p.returncode}); last log line: {last}")
    rep.update({"autogrid_version_4.2.6_in_log": "4.2.6" in glg,
                "distance_dependent_dielectric_in_log": re.search(r"distance[- ]dependent", glg, re.I) is not None})

    ranges = []
    n_expected = int(np.prod(np.array(npts) + 1))
    for t in AD4_LIG_TYPES + ["e", "d"]:
        path = os.path.join(folder, f"{prefix}.{t}.map")
        if not os.path.exists(path):
            raise RuntimeError(f"AutoGrid did not write {prefix}.{t}.map")
        hdr, vals = read_map(path)
        ne = [int(v) for v in hdr.get("NELEMENTS", [])]
        ce = [float(v) for v in hdr.get("CENTER", [])]
        sp = float(hdr.get("SPACING", ["nan"])[0])
        if not (ne == npts and abs(sp - AD4_SPACING) < 1e-9 and len(ce) == 3 and
                max(abs(a - b) for a, b in zip(ce, box["center"])) <= 0.001 and len(vals) == n_expected
                and np.all(np.isfinite(vals))):
            raise RuntimeError(f"{prefix}.{t}.map is wrong: NELEMENTS {ne}, SPACING {sp}, CENTER {ce}, "
                               f"{len(vals)} values (expected {n_expected})")
        ranges.append(f"{t} {vals.min():.3g} to {vals.max():.3g}")
    L(f"  {map_id} map value ranges: " + " | ".join(ranges))
    rep.update({"box_center": " ".join("%.3f" % v for v in box["center"]),
                "box_size": " ".join("%.3f" % v for v in box["size"]),
                "npts": " ".join(map(str, npts)), "meeko_npts": " ".join(map(str, meeko_npts)),
                "map_extent_A": " ".join("%.3f" % v for v in ext), "receptor_types": " ".join(rec_types),
                "autogrid_seconds": "%.1f" % secs, "gpf_md5": md5(gpf_path)})
    L(f"  maps {map_id:13s} receptor types {' '.join(rec_types)} | box {rep['box_size']} A -> points "
      f"{rep['npts']} (Meeko gave {rep['meeko_npts']}), map {rep['map_extent_A']} A | AutoGrid {secs:.1f} s",
      show=True)
    return os.path.join(folder, prefix), rep


def section5():
    import csv, json, traceback
    L = Log("docking_setup_redock_section5_redock_ad4.txt")
    L(f"run at {datetime.datetime.now().isoformat(timespec='seconds')} | Python {platform.python_version()} | "
      f"Vina md5 {md5(VINA_EXE)} | threads {THREADS}", show=True)
    if md5(VINA_EXE) != VINA_MD5:
        raise SystemExit("Vina program md5 has changed since section 1")
    fails = []
    def check(label, ok, detail=""):
        L(f"  {label:58s} {'PASS' if ok else 'FAIL'}  {detail}", show=True)
        if not ok:
            fails.append(label)
        return ok

    # an earlier run of this section is moved aside, never overwritten
    kept = keep_earlier(C1AD4_DIR, C1AD4_CSV)
    maps_root = os.path.join(C1AD4_DIR, "maps")
    if os.path.isdir(maps_root):
        dest = kept[0] if kept else None
        if dest is None:
            k = 1
            while os.path.exists(os.path.join(C1AD4_DIR, f"previous_run{k}")):
                k += 1
            dest = os.path.join(C1AD4_DIR, f"previous_run{k}"); os.makedirs(dest)
        os.replace(maps_root, os.path.join(dest, "maps"))
        kept = (dest, (kept[1] if kept else 0))
    if kept:
        L(f"earlier run kept: moved to {os.path.relpath(kept[0], ROOT)}", show=True)
    try:
        # ---- 1. AutoGrid program ----
        L("", show=True); L("AutoGrid and Meeko's grid parameter writer", show=True)
        if not check("autogrid4.exe exists", os.path.exists(AUTOGRID_EXE), AUTOGRID_EXE):
            raise RuntimeError("autogrid4.exe not found")
        L(f"  autogrid4.exe md5 {md5(AUTOGRID_EXE)}", show=True)

        from meeko import gridbox
        gpf_fn = gridbox.get_gpf_string
        sig = inspect.signature(gpf_fn)
        L(f"\n==== meeko.gridbox.get_gpf_string{sig} ====")
        L(inspect.getsource(gpf_fn))
        L(f"  printed signature and code: meeko.gridbox.get_gpf_string{sig}", show=True)
        names = list(sig.parameters)
        argname, missing = {}, []
        for key, pat in (("center", r"center\w*"), ("size", r"size\w*"),
                         ("rec_file", r"rec\w*(fname|file\w*|name|path)"),
                         ("rec_types", r"rec\w*types?"), ("lig_types", r"lig\w*types?")):
            hits = [n for n in names if re.fullmatch(pat, n)]
            if len(hits) == 1:
                argname[key] = hits[0]
            else:
                missing.append(key)
        check("get_gpf_string arguments recognised", not missing,
              ", ".join(f"{k}={v}" for k, v in argname.items()) + (f" | not found: {missing}" if missing else ""))
        for nm, mem in (("spacing", 0.375), ("smooth", 0.5), ("dielectric", -42)):
            if nm in sig.parameters:
                got = sig.parameters[nm].default
                check(f"FROM MEMORY Meeko default {nm} = {mem}", got == mem, f"Meeko says {got}")

        # ---- 3. ligand atom types: the maps must cover every type in the 12 ligand files ----
        found = set()
        for fn in sorted(os.listdir(LIG_DIR)):
            if fn.endswith(".pdbqt"):
                with open(os.path.join(LIG_DIR, fn), encoding="utf-8") as f:
                    found |= {l[77:79].strip() for l in f if l.startswith(("ATOM", "HETATM"))}
        check("map types = every ligand atom type", sorted(found) == sorted(AD4_LIG_TYPES),
              f"ligand files have {' '.join(sorted(found))}; maps {' '.join(AD4_LIG_TYPES)} e d")

        pass; pass
        boxes = {}
        for sid in ("6EIZ", "4PN9"):
            with open(os.path.join(REC_DIR, f"{sid}_box.json"), encoding="utf-8") as f:
                boxes[sid] = json.load(f)
        ref = redock_reference(L, boxes)
        check("crystal farnesol same as section 4's file", ref["same_as_s4"] is not None and ref["same_as_s4"] <= 0.001,
              f"largest difference {ref['same_as_s4'] if ref['same_as_s4'] is None else '%.4f A' % ref['same_as_s4']}")
        check("crystal pose ligand file same as section 4's", ref["cryst_same_as_s4"])
        check("box rule: crystal farnesol wholly inside the 6EIZ primary box", ref["n_in_box"] == 16,
              f"{ref['n_in_box']} of 16 atoms")
        if fails:
            raise RuntimeError("stopped before AutoGrid: " + "; ".join(fails))

        # ---- 5. AutoGrid maps ----
        L("", show=True); L("AutoGrid maps", show=True)
        map_sets = [("6EIZ_primary", "6EIZ", "primary_box"), ("4PN9_primary", "4PN9", "primary_box"),
                    ("6EIZ_whole", "6EIZ", "whole_barrel_box")]
        prefixes, map_rows = {}, []
        for map_id, sid, boxname in map_sets:
            try:
                prefixes[map_id], rep = make_maps(map_id, sid, boxes[sid][boxname], gpf_fn, argname, L)
                rep["box"] = boxname
                check(f"{map_id}: AutoGrid log names 4.2.6 and the distance-dependent dielectric",
                      rep["autogrid_version_4.2.6_in_log"] and rep["distance_dependent_dielectric_in_log"])
            except Exception as e:
                rep = {"map_id": map_id, "receptor": sid, "box": boxname,
                       "error": str(e).splitlines()[0][:300] if str(e) else repr(e)}
                fails.append(f"maps {map_id}: {rep['error']}")
                L(f"  maps {map_id:13s} ERROR: {rep['error']}", show=True)
                L(traceback.format_exc())
            map_rows.append(rep)
        mcols = ["map_id", "receptor", "box", "box_center", "box_size", "npts", "meeko_npts", "map_extent_A",
                 "receptor_types", "autogrid_seconds", "gpf_md5", "autogrid_version_4.2.6_in_log",
                 "distance_dependent_dielectric_in_log", "error"]
        with open(os.path.join(C1AD4_DIR, "maps_report.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=mcols, extrasaction="ignore"); w.writeheader(); w.writerows(map_rows)

        # ---- 6. docking runs: --scoring ad4 --maps, no --receptor and no box (the maps set the space) ----
        L("", show=True); L("Docking runs, AutoDock4 scoring", show=True)
        common = ["--scoring", "ad4", "--num_modes", 9, "--energy_range", 3, "--cpu", THREADS, "--verbosity", 1]
        runs = [("primary",        "6EIZ_primary", 32, SEED1),
                ("repeat",         "6EIZ_primary", 32, SEED1),
                ("seed2",          "6EIZ_primary", 32, SEED2),
                ("exh8",           "6EIZ_primary",  8, SEED1),
                ("exh64",          "6EIZ_primary", 64, SEED1),
                ("whole_box",      "6EIZ_whole",   32, SEED1),
                ("crossdock_4PN9", "4PN9_primary", 32, SEED1)]
        cols = ["run_id", "receptor", "maps", "scoring", "exhaustiveness", "seed", "top_score_kcal_mol",
                "rmsd_top_A", "copy_of_top", "first_rank_within_2A", "best_rmsd_any_pose_A", "n_poses",
                "all_scores", "seconds", "out_md5", "note"]
        rows = []
        for run_id, map_id, exh, seed in runs:
            sid = map_id.split("_")[0]
            row = dict.fromkeys(cols, "")
            row.update({"run_id": run_id, "receptor": sid, "maps": map_id, "scoring": "ad4",
                        "exhaustiveness": exh, "seed": seed})
            try:
                if map_id not in prefixes:
                    raise RuntimeError(f"no maps for {map_id}")
                out = os.path.join(C1AD4_DIR, f"{run_id}.pdbqt")
                args = ["--ligand", ref["lig_path"], "--maps", prefixes[map_id], "--exhaustiveness", exh,
                        "--seed", seed, "--out", out, *common]
                so, secs = run_vina(args, os.path.join(C1AD4_DIR, f"{run_id}_stdout.txt"))
                with open(out, encoding="utf-8") as f:
                    models = pdbqt_models(f.read())
                if not models:
                    raise RuntimeError("no poses in the Vina output")
                rms = []
                for score, atoms_m in models:
                    if [a[0] for a in atoms_m] != [a[0] for a in ref["lig_rows"]]:
                        raise RuntimeError("atom order in the Vina output differs from the input ligand")
                    P = np.array([a[2] for a in atoms_m])
                    if sid == "4PN9":
                        P = P @ ref["best9"][1].T + ref["best9"][2]
                    (r, ci), nmatch = sym_rmsd(P, ref["lig_map"], ref["lig_heavy"], ref["ref_heavy"], ref["copies"])
                    rms.append((r, ci))
                within = [k + 1 for k, (r, _c) in enumerate(rms) if r <= REDOCK_PASS_A]
                row.update({"top_score_kcal_mol": "%.3f" % models[0][0], "rmsd_top_A": "%.3f" % rms[0][0],
                            "copy_of_top": ref["chains6"][rms[0][1]],
                            "first_rank_within_2A": within[0] if within else "none",
                            "best_rmsd_any_pose_A": "%.3f" % min(r for r, _c in rms), "n_poses": len(models),
                            "all_scores": " ".join("%.2f" % m[0] for m in models),
                            "seconds": "%.1f" % secs, "out_md5": md5(out)})
                L(f"  {run_id:15s} {map_id:13s} ad4 exh {exh:2d} seed {seed} | top {models[0][0]:7.3f}"
                  f" kcal/mol, RMSD {rms[0][0]:5.2f} A | first pose <= 2 A: {row['first_rank_within_2A']}"
                  f" | best {min(r for r, _c in rms):5.2f} A | {secs:6.1f} s", show=True)
                L(f"      symmetry matches used: {nmatch}; all RMSD {' '.join('%.2f' % r for r, _c in rms)}")
                gm = re.search(r"Grid center:.*\n.*Grid size.*", so)
                if gm:
                    L("      search space reported by Vina: " + " | ".join(s.strip() for s in gm.group(0).splitlines()))
            except Exception as e:
                row["note"] = "ERROR: " + (str(e).splitlines()[0][:200] if str(e) else repr(e))
                fails.append(f"{run_id}: {row['note']}")
                L(f"  {run_id:15s} {row['note']}", show=True)
                L(traceback.format_exc())
            rows.append(row)

        # ---- 7. crystal pose scored as it is, and after local-only optimisation ----
        for mode in ("score_only", "local_only"):
            run_id = f"crystal_{mode}_ad4"
            row = dict.fromkeys(cols, "")
            row.update({"run_id": run_id, "receptor": "6EIZ", "maps": "6EIZ_primary", "scoring": "ad4"})
            try:
                if "6EIZ_primary" not in prefixes:
                    raise RuntimeError("no maps for 6EIZ_primary")
                args = ["--ligand", ref["cryst_path"], "--maps", prefixes["6EIZ_primary"], "--scoring", "ad4",
                        f"--{mode}", "--cpu", THREADS, "--verbosity", 1]
                out = None
                if mode == "local_only":
                    out = os.path.join(C1AD4_DIR, f"{run_id}.pdbqt")
                    args += ["--out", out]
                so, secs = run_vina(args, os.path.join(C1AD4_DIR, f"{run_id}_stdout.txt"))
                m = re.search(r"Estimated Free Energy of Binding\s*:\s*(-?\d+\.\d+)", so)
                row.update({"top_score_kcal_mol": m.group(1) if m else "not found", "seconds": "%.1f" % secs})
                extra = ""
                if out and os.path.exists(out):
                    with open(out, encoding="utf-8") as f:
                        txt = f.read()
                    ms = pdbqt_models(txt)
                    hv = ms[0][1] if ms else heavy_rows(txt)
                    P = np.array([a[2] for a in hv])
                    (r, ci), _n = sym_rmsd(P, ref["cryst_map"], ref["cryst_heavy"], ref["ref_heavy"], ref["copies"])
                    row.update({"rmsd_top_A": "%.3f" % r, "out_md5": md5(out)})
                    extra = f" | moved {r:.2f} A from the crystal pose"
                L(f"  {run_id:27s} {row['top_score_kcal_mol']} kcal/mol{extra}", show=True)
            except Exception as e:
                row["note"] = "ERROR: " + (str(e).splitlines()[0][:200] if str(e) else repr(e))
                fails.append(f"{run_id}: {row['note']}")
                L(f"  {run_id:27s} {row['note']}", show=True)
                L(traceback.format_exc())
            rows.append(row)

        with open(C1AD4_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)

        by = {r["run_id"]: r for r in rows}
        same = by["primary"]["out_md5"] and by["primary"]["out_md5"] == by["repeat"]["out_md5"]
        L("", show=True)
        L(f"same-seed repeat identical: {bool(same)}", show=True)
        r6, r9 = by["primary"]["rmsd_top_A"], by["crossdock_4PN9"]["rmsd_top_A"]
        pass6 = bool(r6) and float(r6) <= REDOCK_PASS_A
        pass9 = bool(r9) and float(r9) <= REDOCK_PASS_A
        passed = pass6 and pass9
        L(f"REDOCK (AutoDock4) RESULT: {'PASS' if passed else 'FAIL'} (6EIZ top pose RMSD {r6 or 'n/a'} A "
          f"{'PASS' if pass6 else 'FAIL'}; 4PN9 cross-dock {r9 or 'n/a'} A {'PASS' if pass9 else 'FAIL'}; "
          f"limit {REDOCK_PASS_A} A, both must pass)", show=True)
        L(" " + ("the pass rule applies: AutoDock4 becomes DOCK, post hoc; Vina and Vinardo "
                            "still run and reported." if passed else
                            "the fail rule applies: no further method; the stated label stands and the comparison runs with Vina."),
          show=True)
        t32 = [float(by[k]["seconds"]) for k in ("primary", "repeat", "seed2", "crossdock_4PN9") if by[k]["seconds"]]
        tg = [float(r["autogrid_seconds"]) for r in map_rows if r.get("autogrid_seconds") and r["box"] == "primary_box"]
        if t32 and tg:
            L(f"timing for the stored plan: docking run at exh 32 {min(t32):.1f}-{max(t32):.1f} s; "
              f"AutoGrid maps per receptor (primary box) {min(tg):.1f}-{max(tg):.1f} s", show=True)
        L(f"written: results/redock_ad4.csv ({len(rows)} rows), results/docking_work/redock_ad4/ "
          f"(maps in maps/, maps_report.csv)", show=True)
    except Exception as e:
        L("ERROR in section 5: " + str(e), show=True)
        L(traceback.format_exc())
        fails.append(str(e))
    L("SECTION 5 RAN " + ("WITHOUT ERRORS" if not fails else f"WITH {len(fails)} problem(s): " + "; ".join(fails)),
      show=True)
    L(f"full log: {L.path}", show=True)
    L("# ---- END OF SECTION 5 ----", show=True)
    L.close()


def Chem_smiles(t):
    if t is None:
        return "(none)"
    for attr in ("smiles", "_smiles"):
        if hasattr(t, attr):
            return getattr(t, attr)
    try:
        from rdkit import Chem
        return Chem.MolToSmiles(t.mol)
    except Exception:
        return repr(t)[:120]


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("1", "2", "3", "4", "5"):
        print("usage: python scripts/docking_setup_redock.py <section 1, 2, 3, 4 or 5>")
        sys.exit(2)
    {"1": section1, "2": section2, "3": section3, "4": section4, "5": section5}[sys.argv[1]]()
