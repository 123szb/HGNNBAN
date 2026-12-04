import torch
import numpy as np
from collections import defaultdict
from rdkit import Chem
from rdkit.Chem import FunctionalGroups


DEBUG_COUNTER = 0
DEBUG_MAX = 0

FG_DEBUG_COUNTER = 0
FG_DEBUG_MAX = 0

DEBUG_MAX_PRINT = 100


def preprocess_molecule(smiles, remove_salts=True, remove_isotopes=True):

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        print(f"错误：无法解析SMILES: {smiles}")
        return None

    if remove_isotopes:
        atoms_to_remove = []
        for atom in mol.GetAtoms():
            if atom.GetIsotope() != 0:
                atoms_to_remove.append(atom.GetIdx())

        if atoms_to_remove:
            emol = Chem.RWMol(mol)
            for idx in sorted(atoms_to_remove, reverse=True):
                emol.RemoveAtom(idx)
            mol = emol.GetMol()

    return mol


def deduplicate_hyperedges(hyperedges):

    seen = set()
    unique_hyperedges = []
    for hyperedge in hyperedges:

        key = frozenset(hyperedge)
        if key not in seen:
            seen.add(key)
            unique_hyperedges.append(hyperedge)

    return unique_hyperedges


def remove_subset_hyperedges(hyperedges):

    if len(hyperedges) == 0:
        return hyperedges
    

    hyperedge_sets = [(i, set(he)) for i, he in enumerate(hyperedges)]
    hyperedge_sets.sort(key=lambda x: len(x[1]), reverse=True)
    

    non_subset_indices = set()
    for i, he_set in hyperedge_sets:
        is_subset = False
        for j, larger_set in hyperedge_sets:
            if i == j:
                continue

            if len(larger_set) > len(he_set) and he_set.issubset(larger_set):
                is_subset = True
                break
        if not is_subset:
            non_subset_indices.add(i)
    

    return [hyperedges[i] for i in sorted(non_subset_indices)]


def get_ring_atoms(mol):
    ring_atoms = set()
    ring_info = mol.GetRingInfo()


    for atom_ring in ring_info.AtomRings():
        ring_atoms.update(atom_ring)

    return ring_atoms


def build_cyclic_hyperedges(mol, debug=False):

    hyperedges = []
    ring_info = mol.GetRingInfo()
    atom_rings = ring_info.AtomRings()
    # Disable verbose debug output. trainer.py prints concise information during training.
    # if debug:
    #     print("========== CYCLIC HYPEREDGES ==========")
    #     print("SMILES:", Chem.MolToSmiles(mol))
    #     print("Number of rings:", len(atom_rings))
    for i, atom_ring in enumerate(atom_rings):
        he = list(atom_ring)

        # if debug and i < DEBUG_MAX_PRINT:
        #     print(f"Ring {i}: size={len(he)} nodes={he}")
        # elif debug and i == DEBUG_MAX_PRINT:
        #     print(f"... (more rings omitted)")

        hyperedges.append(he)
    # if debug and len(atom_rings) == 0:
    #     print("No rings detected.")
    # if debug:
    #     print("======================================")
    return hyperedges


def get_functional_group_atoms(mol):

    functional_smarts = {
        # Oxygen-containing functional groups
        'carboxylic_acid': 'C(=O)[OH]',  # Carboxyl group
        'ester': 'C(=O)O[*]',  # Ester group ([#6] replaced with any atom)
        'amide': 'C(=O)N',  # Amide
        'ketone': '[*][CX3](=O)[*]',  # Ketone ([#6] on both sides replaced with any atom)
        'aldehyde': '[CX3H1](=O)[*]',  # Aldehyde group ([#6] on the right replaced with any atom)
        'ether': '[*][OD2][*]',  # Ether linkage ([#6] on both sides replaced with any atom)
        'alcohol': '[*][OX2H]',  # Alcohol hydroxyl group ([#6] replaced with any atom)
        'phenol': '[OX2H][c]',  # Phenolic hydroxyl group (aromatic carbon retained)
        'peroxide': '[*][OX2][OX2][*]',  # Peroxide
        'anhydride': '[*]C(=O)OC(=O)[*]',  # Acid anhydride
        'acyl_halide': '[*]C(=O)[F,Cl,Br,I]',  # Acyl halide
        'enol': '[*]C=C[OX2H]',  # Enol (C=C-OH)
        'enol_ether': '[*]C=C[*]',  # Enol ether (the C=C moiety itself is an alkene)
        # Nitrogen-containing functional groups
        'amine_primary': '[NX3;H2][*]',  # Primary amine ([#6] replaced with any atom)
        'amine_secondary': '[NX3;H1]([*])[*]',  # Secondary amine ([#6] on both sides replaced with any atom)
        'amine_tertiary': '[NX3]([*])([*])[*]',  # Tertiary amine (all three [#6] atoms replaced with any atom)
        'imine': '[CX3]=[NX2]',  # Imine (C=N, with unrestricted attachment)
        'nitrile': '[*]#[NX1]',  # Nitrile group ([#6] replaced with any atom)
        'nitro': '[$([N+](=O)[O-])]',  # Nitro group (attachment unrestricted)
        'nitroso': '[*]N=O',  # Nitroso group
        'oxime': '[*]C=N[OX2H]',  # Oxime (C=N-OH)
        'hydrazone': '[*]C=N[NX3]',  # Hydrazone (C=N-N, simplified)
        'azide': '[*]N=[N+]=[N-]',  # Azide
        'diazo': '[*]C=[N+]=[N-]',  # Diazo compound (C=N+=N-)
        'isonitrile': '[*][N+]#[C-]',  # Isocyanide (:C≡N⁺- or [N+]#[C-])
        'cyanate': '[*]OC#N',  # Cyanate ester (O-C≡N)
        'isocyanate': '[*]N=C=O',  # Isocyanate
        'thiocyanate': '[*]SC#N',  # Thiocyanate (S-C≡N)
        'isothiocyanate': '[*]N=C=S',  # Isothiocyanate
        'carbodiimide': '[*]N=C=N[*]',  # Carbodiimide
        'guanidine': 'NC(=N)N',  # Guanidine (retains the core pattern, which may match too broadly)
        'urea': '[*]NC(=O)N[*]',  # Urea
        'thiourea': '[*]NC(=S)N[*]',  # Thiourea
        'nitrile_oxide': '[*]C#[N+][O-]',  # Nitrile oxide (C≡N⁺-O⁻)
        # Sulfur-containing functional groups
        'thiol': '[*][SX2H]',  # Thiol
        'thioether': '[*][SX2][*]',  # Thioether ([#6] on both sides replaced with any atom)
        'disulfide': '[*][SX2][SX2][*]',  # Disulfide bond
        'sulfoxide': '[*][SX3](=O)[*]',  # Sulfoxide
        'sulfone': '[*][SX4](=O)(=O)[*]',  # Sulfone (modified)
        'sulfonic_acid': '[*][SX4](=O)(=O)[OX2H]',  # Sulfonic acid
        'sulfonamide': '[*][SX4](=O)(=O)[NX3]',  # Sulfonamide
        'sulfonyl_halide': '[*][SX4](=O)(=O)[F,Cl,Br,I]',  # Sulfonyl halide
        'thioacid': '[*]C(=S)[OX2H]',  # Thiocarboxylic acid (C=S-OH)
        'thioester': '[*]C(=S)[*]',  # Thioester (C=S-O- or C=O-S-, simplified here)
        # Phosphorus-containing functional groups
        'phosphate': 'P(=O)([OX2H])([OX2H])O[*]',  # Phosphate monoester (can attach to any group)
        'phosphonate': 'P(=O)([OX2H])[*][*]',  # Phosphonate ester (simplified)
        'phosphine': '[*][PX3]([*])[*]',  # Phosphine (PR3)
        'phosphine_oxide': '[*][PX4](=O)([*])[*]',  # Phosphine oxide (O=PR3)
        # Carbon-carbon multiple bonds
        'alkene': '[*]C=C[*]',  # Alkene (C=C)
        'alkyne': '[*]C#C[*]',  # Alkyne (C≡C)
        'allene': '[*]C=C=C[*]',  # Cumulated diene
        # Halogenated hydrocarbons
        'alkyl_halide': '[*][F,Cl,Br,I]',  # Alkyl halide (C-X)
        'vinyl_halide': '[*]C=C[F,Cl,Br,I]',  # Vinyl halide (C=C-X)
        'acyl_halide': '[*]C(=O)[F,Cl,Br,I]',  # Acyl halide (already included)
        # Other groups
        'hydrazine': '[*][NX3][NX3][*]',  # Hydrazine derivative
        'hydroxylamine': '[*][NX3][OX2H]',  # Hydroxylamine
        'nitrate': '[*]O[N+](=O)[O-]',  # Nitrate ester
        'nitrite': '[*]ON=O',  # Nitrite ester
        'azo': '[*]N=N[*]' # Azo group
    }

    all_matches = []


    for fg_name, smarts in functional_smarts.items():
        pattern = Chem.MolFromSmarts(smarts)
        if pattern is None:
            continue

        matches = mol.GetSubstructMatches(pattern)
        for match in matches:
            all_matches.extend(match)

    return set(all_matches)


def build_molecular_hypergraph(mol, config, max_nodes=130):
    enable_cyclic = config.DRUG.ENABLE_CYCLIC_HYPEREDGES
    enable_functional_env = config.DRUG.ENABLE_FUNCTIONAL_ENV_HYPEREDGES
    enable_functional = config.DRUG.ENABLE_FUNCTIONAL_HYPEREDGES
    target_atoms_list = config.DRUG.TARGET_ATOMS

    target_atoms = set(target_atoms_list)


    ring_atoms = get_ring_atoms(mol)

    cyclic_hyperedges = []
    functional_group_hyperedges = []
    specific_atom_hyperedges = []


    if enable_cyclic:

        temp_cyclic = build_cyclic_hyperedges(mol, debug=False)
        cyclic_hyperedges.extend(temp_cyclic)


    functional_atoms = set()
    if enable_functional:
        functional_group_hyperedges, functional_atoms = build_common_functional_groups(mol, return_atoms=True)


    exclude_atoms = ring_atoms | functional_atoms

    if enable_functional_env:
        temp_func_env = build_local_environment_hyperedges(
            mol,
            target_atoms=target_atoms,
            exclude_atoms=exclude_atoms
        )
        specific_atom_hyperedges.extend(temp_func_env)


    cyclic_hyperedges = deduplicate_hyperedges(cyclic_hyperedges)
    functional_group_hyperedges = deduplicate_hyperedges(functional_group_hyperedges)
    specific_atom_hyperedges = deduplicate_hyperedges(specific_atom_hyperedges)


    cyclic_hyperedges = remove_subset_hyperedges(cyclic_hyperedges)
    functional_group_hyperedges = remove_subset_hyperedges(functional_group_hyperedges)
    specific_atom_hyperedges = remove_subset_hyperedges(specific_atom_hyperedges)


    num_atoms = mol.GetNumAtoms()
    valid_cyclic = []
    for he in cyclic_hyperedges:
        if all(0 <= idx < num_atoms for idx in he):
            valid_cyclic.append(he)
        else:
            print(f"警告：发现无效环超边 {he}，包含超出范围的原子索引。分子原子数：{num_atoms}")
    cyclic_hyperedges = valid_cyclic


    valid_functional = []
    for he in functional_group_hyperedges:
        if all(0 <= idx < num_atoms for idx in he):
            valid_functional.append(he)
        else:
            print(f"警告：发现无效官能团超边 {he}，包含超出范围的原子索引。分子原子数：{num_atoms}")
    functional_group_hyperedges = valid_functional


    valid_specific = []
    for he in specific_atom_hyperedges:
        if all(0 <= idx < num_atoms for idx in he):
            valid_specific.append(he)
        else:
            print(f"警告：发现无效特定原子超边 {he}，包含超出范围的原子索引。分子原子数：{num_atoms}")
    specific_atom_hyperedges = valid_specific


    for he in cyclic_hyperedges:
        if len(he) < 2:
            print("Single node cyclic hyperedge:", he)
            print("SMILES:", Chem.MolToSmiles(mol))
        for v in he:
            if v >= num_atoms or v < 0:
                print("ERROR SMILES:", Chem.MolToSmiles(mol))
                print("num_atoms:", num_atoms)
                print("illegal cyclic hyperedge:", he)
                raise ValueError("Illegal cyclic hyperedge node index")


    for he in functional_group_hyperedges:
        if len(he) < 2:
            print("Single node functional hyperedge:", he)
            print("SMILES:", Chem.MolToSmiles(mol))
        for v in he:
            if v >= num_atoms or v < 0:
                print("ERROR SMILES:", Chem.MolToSmiles(mol))
                print("num_atoms:", num_atoms)
                print("illegal functional hyperedge:", he)
                raise ValueError("Illegal functional hyperedge node index")

    for he in specific_atom_hyperedges:
        if len(he) < 2:
            print("Single node specific atom hyperedge:", he)
            print("SMILES:", Chem.MolToSmiles(mol))
        for v in he:
            if v >= num_atoms or v < 0:
                print("ERROR SMILES:", Chem.MolToSmiles(mol))
                print("num_atoms:", num_atoms)
                print("illegal specific atom hyperedge:", he)
                raise ValueError("Illegal specific atom hyperedge node index")


    all_hyperedges = cyclic_hyperedges + functional_group_hyperedges + specific_atom_hyperedges
    covered_atoms = set()
    for he in all_hyperedges:
        covered_atoms.update(he)

    coverage_ratio = len(covered_atoms) / num_atoms if num_atoms > 0 else 0.0

    if coverage_ratio < 1.0:
        uncovered_atoms = set(range(num_atoms)) - covered_atoms
        print("=" * 80)
        print(f"⚠️  原子覆盖率不足 - COVERAGE: {coverage_ratio:.2%}")
        print("=" * 80)
        print(f"SMILES: {Chem.MolToSmiles(mol)}")
        print(f"分子原子数: {num_atoms}")
        print(f"已覆盖原子数: {len(covered_atoms)}")
        print(f"未覆盖原子数: {len(uncovered_atoms)}")
        print(f"未覆盖原子索引: {sorted(uncovered_atoms)}")
        print("=" * 80)

    if len(cyclic_hyperedges) == 0 and len(functional_group_hyperedges) == 0 and len(specific_atom_hyperedges) == 0:
        smiles = Chem.MolToSmiles(mol)
        num_atoms = mol.GetNumAtoms()
        print("=" * 80)
        print("❌ 超图构建失败 - EMPTY HYPERGRAPH")
        print("=" * 80)
        print(f"SMILES: {smiles}")
        print(f"分子原子数: {num_atoms}")
        print(f"最大节点数: {max_nodes}")
        print(f"\n配置信息:")
        print(f"  - 启用环超边: {enable_cyclic}")
        print(f"  - 启用官能团环境超边: {enable_functional_env}")
        print(f"  - 启用官能团超边: {enable_functional}")
        print(f"  - 目标原子: {target_atoms_list}")
        print(f"\n超图构建统计:")
        print(f"  - 环超边数量: {len(cyclic_hyperedges)}")
        print(f"  - 官能团超边数量: {len(functional_group_hyperedges)}")
        print(f"  - 特定原子超边数量: {len(specific_atom_hyperedges)}")
        print(f"\n分子结构信息:")
        print(f"  - 环原子数: {len(ring_atoms)}")
        print(f"  - 官能团原子数: {len(functional_atoms)}")
        print(f"  - 排除原子数: {len(exclude_atoms)}")
        print("=" * 80)
        raise ValueError("Hypergraph construction failed")


    if not cyclic_hyperedges and not functional_group_hyperedges and not specific_atom_hyperedges:
        smiles = Chem.MolToSmiles(mol)
        num_atoms = mol.GetNumAtoms()
        print("=" * 80)
        print("❌ 超图构建失败 - 程序将退出")
        print("=" * 80)
        print(f"SMILES: {smiles}")
        print(f"分子原子数: {num_atoms}")
        print(f"最大节点数: {max_nodes}")
        print(f"\n配置信息:")
        print(f"  - 启用环超边: {enable_cyclic}")
        print(f"  - 启用官能团环境超边: {enable_functional_env}")
        print(f"  - 启用官能团超边: {enable_functional}")
        print(f"  - 目标原子: {target_atoms_list}")
        print(f"\n超图构建统计:")
        print(f"  - 环超边数量: {len(cyclic_hyperedges)}")
        print(f"  - 官能团超边数量: {len(functional_group_hyperedges)}")
        print(f"  - 特定原子超边数量: {len(specific_atom_hyperedges)}")
        print("=" * 80)
        exit(1)

    cyclic_bond_feats = [get_hyperedge_bond_features(mol, he) for he in cyclic_hyperedges]
    func_bond_feats = [get_hyperedge_bond_features(mol, he) for he in functional_group_hyperedges]
    spec_bond_feats = [get_hyperedge_bond_features(mol, he) for he in specific_atom_hyperedges]

    return (cyclic_hyperedges, functional_group_hyperedges, specific_atom_hyperedges,
            cyclic_bond_feats, func_bond_feats, spec_bond_feats)


def get_hyperedge_bond_features(mol, hyperedge):

    atoms = set(hyperedge)
    bond_vecs = []
    for bond in mol.GetBonds():
        if bond.GetBeginAtomIdx() in atoms and bond.GetEndAtomIdx() in atoms:
            bt = bond.GetBondType()
            btype = [
                1.0 if bt == Chem.BondType.SINGLE else 0.0,
                1.0 if bt == Chem.BondType.DOUBLE else 0.0,
                1.0 if bt == Chem.BondType.TRIPLE else 0.0,
                1.0 if bt == Chem.BondType.AROMATIC else 0.0,
            ]
            conj_ring = [
                1.0 if bond.GetIsConjugated() else 0.0,
                1.0 if bond.IsInRing() else 0.0,
            ]
            stereo = bond.GetStereo()
            stereo_vec = [
                1.0 if stereo == Chem.BondStereo.STEREOE else 0.0,
                1.0 if stereo == Chem.BondStereo.STEREOZ else 0.0,
                1.0 if stereo in (Chem.BondStereo.STEREONONE, Chem.BondStereo.STEREOANY) else 0.0,
            ]
            bd = bond.GetBondDir()
            bd_vec = [
                1.0 if bd == Chem.BondDir.BEGINDASH else 0.0,
                1.0 if bd == Chem.BondDir.BEGINWEDGE else 0.0,
                1.0 if bd == Chem.BondDir.ENDDOWNRIGHT else 0.0,
                1.0 if bd == Chem.BondDir.ENDUPRIGHT else 0.0,
                1.0 if bd == Chem.BondDir.EITHERDOUBLE else 0.0,
            ]
            bond_vecs.append(btype + conj_ring + stereo_vec + bd_vec)
    if bond_vecs:
        return np.mean(bond_vecs, axis=0).tolist()
    return [0.0] * 14


def build_local_environment_hyperedges(mol, target_atoms=None, exclude_atoms=None):

    if target_atoms is None:
        target_atoms = set()
    if exclude_atoms is None:
        exclude_atoms = set()
    hyperedges = []
    for atom in mol.GetAtoms():
        atom_idx = atom.GetIdx()
        atom_symbol = atom.GetSymbol()

        if atom_idx in exclude_atoms:
            continue

        if target_atoms and atom_symbol not in target_atoms:
            continue

        neighbors_1hop = {n.GetIdx() for n in atom.GetNeighbors()}

        hyperedge = [atom_idx] + list(neighbors_1hop)
        hyperedges.append(hyperedge)
    return hyperedges

def build_functional_group_hyperedges(mol, debug=False):

    hyperedges = []
    if debug:
        print("\n========== FUNCTIONAL GROUP HYPEREDGES ==========")
        print("SMILES:", Chem.MolToSmiles(mol))

    for fg_name, fg_defn in FunctionalGroups.groupDefns.items():
        if not hasattr(fg_defn, 'smarts') or not fg_defn.smarts:
            continue
        try:
            pattern = Chem.MolFromSmarts(fg_defn.smarts)
            if pattern is None:
                continue
            matches = mol.GetSubstructMatches(pattern)
            if debug and len(matches) > 0:
                print(f"\n[FG] {fg_name}  matches: {len(matches)}")
            for match in matches:
                he = list(match)
                if debug:
                    print(f"   nodes={he} size={len(he)}")
                hyperedges.append(he)
        except Exception:
            continue
    if debug and len(hyperedges) == 0:
        print("No functional groups detected.")
    if debug:
        print("===============================================\n")
    return hyperedges

def build_common_functional_groups(mol, return_atoms=False):

    functional_smarts = {
        # Oxygen-containing functional groups
        'carboxylic_acid': 'C(=O)[OH]',  # Carboxyl group
        'ester': 'C(=O)O[*]',  # Ester group ([#6] replaced with any atom)
        'amide': 'C(=O)N',  # Amide
        'ketone': '[*][CX3](=O)[*]',  # Ketone ([#6] on both sides replaced with any atom)
        'aldehyde': '[CX3H1](=O)[*]',  # Aldehyde group ([#6] on the right replaced with any atom)
        'ether': '[*][OD2][*]',  # Ether linkage ([#6] on both sides replaced with any atom)
        'alcohol': '[*][OX2H]',  # Alcohol hydroxyl group ([#6] replaced with any atom)
        'phenol': '[OX2H][c]',  # Phenolic hydroxyl group (aromatic carbon retained)
        'peroxide': '[*][OX2][OX2][*]',  # Peroxide
        'anhydride': '[*]C(=O)OC(=O)[*]',  # Acid anhydride
        'acyl_halide': '[*]C(=O)[F,Cl,Br,I]',  # Acyl halide
        'enol': '[*]C=C[OX2H]',  # Enol (C=C-OH)
        'enol_ether': '[*]C=C[*]',  # Enol ether (the C=C moiety itself is an alkene)
        # Nitrogen-containing functional groups
        'amine_primary': '[NX3;H2][*]',  # Primary amine ([#6] replaced with any atom)
        'amine_secondary': '[NX3;H1]([*])[*]',  # Secondary amine ([#6] on both sides replaced with any atom)
        'amine_tertiary': '[NX3]([*])([*])[*]',  # Tertiary amine (all three [#6] atoms replaced with any atom)
        'imine': '[CX3]=[NX2]',  # Imine (C=N, with unrestricted attachment)
        'nitrile': '[*]#[NX1]',  # Nitrile group ([#6] replaced with any atom)
        'nitro': '[$([N+](=O)[O-])]',  # Nitro group (attachment unrestricted)
        'nitroso': '[*]N=O',  # Nitroso group
        'oxime': '[*]C=N[OX2H]',  # Oxime (C=N-OH)
        'hydrazone': '[*]C=N[NX3]',  # Hydrazone (C=N-N, simplified)
        'azide': '[*]N=[N+]=[N-]',  # Azide
        'diazo': '[*]C=[N+]=[N-]',  # Diazo compound (C=N+=N-)
        'isonitrile': '[*][N+]#[C-]',  # Isocyanide (:C≡N⁺- or [N+]#[C-])
        'cyanate': '[*]OC#N',  # Cyanate ester (O-C≡N)
        'isocyanate': '[*]N=C=O',  # Isocyanate
        'thiocyanate': '[*]SC#N',  # Thiocyanate (S-C≡N)
        'isothiocyanate': '[*]N=C=S',  # Isothiocyanate
        'carbodiimide': '[*]N=C=N[*]',  # Carbodiimide
        'guanidine': 'NC(=N)N',  # Guanidine (retains the core pattern, which may match too broadly)
        'urea': '[*]NC(=O)N[*]',  # Urea
        'thiourea': '[*]NC(=S)N[*]',  # Thiourea
        'nitrile_oxide': '[*]C#[N+][O-]',  # Nitrile oxide (C≡N⁺-O⁻)
        # Sulfur-containing functional groups
        'thiol': '[*][SX2H]',  # Thiol
        'thioether': '[*][SX2][*]',  # Thioether ([#6] on both sides replaced with any atom)
        'disulfide': '[*][SX2][SX2][*]',  # Disulfide bond
        'sulfoxide': '[*][SX3](=O)[*]',  # Sulfoxide
        'sulfone': '[*][SX4](=O)(=O)[*]',  # Sulfone (modified)
        'sulfonic_acid': '[*][SX4](=O)(=O)[OX2H]',  # Sulfonic acid
        'sulfonamide': '[*][SX4](=O)(=O)[NX3]',  # Sulfonamide
        'sulfonyl_halide': '[*][SX4](=O)(=O)[F,Cl,Br,I]',  # Sulfonyl halide
        'thioacid': '[*]C(=S)[OX2H]',  # Thiocarboxylic acid (C=S-OH)
        'thioester': '[*]C(=S)[*]',  # Thioester (C=S-O- or C=O-S-, simplified here)
        # Phosphorus-containing functional groups
        'phosphate': 'P(=O)([OX2H])([OX2H])O[*]',  # Phosphate monoester (can attach to any group)
        'phosphonate': 'P(=O)([OX2H])[*][*]',  # Phosphonate ester (simplified)
        'phosphine': '[*][PX3]([*])[*]',  # Phosphine (PR3)
        'phosphine_oxide': '[*][PX4](=O)([*])[*]',  # Phosphine oxide (O=PR3)
        # Carbon-carbon multiple bonds
        'alkene': '[*]C=C[*]',  # Alkene (C=C)
        'alkyne': '[*]C#C[*]',  # Alkyne (C≡C)
        'allene': '[*]C=C=C[*]',  # Cumulated diene
        # Halogenated hydrocarbons
        'alkyl_halide': '[*][F,Cl,Br,I]',  # Alkyl halide (C-X)
        'vinyl_halide': '[*]C=C[F,Cl,Br,I]',  # Vinyl halide (C=C-X)
        'acyl_halide': '[*]C(=O)[F,Cl,Br,I]',  # Acyl halide (already included)
        # Other groups
        'hydrazine': '[*][NX3][NX3][*]',  # Hydrazine derivative
        'hydroxylamine': '[*][NX3][OX2H]',  # Hydroxylamine
        'nitrate': '[*]O[N+](=O)[O-]',  # Nitrate ester
        'nitrite': '[*]ON=O',  # Nitrite ester
        'azo': '[*]N=N[*]' # Azo group
    }

    all_matches = []
    all_atoms = set()

    for fg_name, smarts in functional_smarts.items():
        pattern = Chem.MolFromSmarts(smarts)
        if pattern is None:
            continue

        matches = mol.GetSubstructMatches(pattern)
        for match in matches:
            all_matches.append(set(match))
            if return_atoms:
                all_atoms.update(match)


    merged_groups = []

    for match in all_matches:
        merged = False
        for group in merged_groups:
            if len(group & match) > 0:  # Overlap found
                group |= match  # Merge
                merged = True
                break
        if not merged:
            merged_groups.append(set(match))

    hyperedges = [list(group) for group in merged_groups if len(group) >= 2]


    if return_atoms:
        return hyperedges, all_atoms
    else:
        return hyperedges


def build_conjugated_system_hyperedges(mol):


    aromatic_atoms = {atom.GetIdx() for atom in mol.GetAtoms()
                      if atom.GetIsAromatic()}

    if not aromatic_atoms:
        return []


    parent = {atom: atom for atom in aromatic_atoms}

    def find(x):
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(x, y):
        px, py = find(x), find(y)
        if px != py:
            parent[px] = py


    for bond in mol.GetBonds():
        if bond.GetIsAromatic():
            union(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())


    systems = defaultdict(list)
    for atom in aromatic_atoms:
        root = find(atom)
        systems[root].append(atom)

    hyperedges = [list(system) for system in systems.values() if len(system) > 1]

    return hyperedges


def validate_hyperedges(hyperedges, num_atoms):

    if not isinstance(hyperedges, list):
        return False

    for hyperedge in hyperedges:
        if not isinstance(hyperedge, list):
            return False
        for atom_idx in hyperedge:
            if not isinstance(atom_idx, int) or atom_idx < 0 or atom_idx >= num_atoms:
                return False

    return True


def get_hyperedge_statistics(hyperedges, num_atoms):

    if not hyperedges:
        return {
            'num_hyperedges': 0,
            'avg_hyperedge_size': 0,
            'max_hyperedge_size': 0,
            'min_hyperedge_size': 0,
            'atom_coverage': 0.0
        }

    sizes = [len(he) for he in hyperedges]
    covered_atoms = set()
    for he in hyperedges:
        covered_atoms.update(he)

    return {
        'num_hyperedges': len(hyperedges),
        'avg_hyperedge_size': np.mean(sizes),
        'max_hyperedge_size': max(sizes),
        'min_hyperedge_size': min(sizes),
        'atom_coverage': len(covered_atoms) / num_atoms if num_atoms > 0 else 0.0
    }
