
"""Generate an explicit-H, charge-annotated 3D Tripos MOL2 file with RDKit."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem


DEFAULT_SMILES = "CCc1cccc2c3c([nH]c12)C(CC)(CC(=O)O)OCC3"
DEFAULT_OUTPUT = "ETODOLAC_3d.mol2"


def _is_carbonyl_carbon(atom: Chem.Atom) -> bool:
    return atom.GetSymbol() == "C" and any(
        bond.GetBondType() == Chem.BondType.DOUBLE
        and bond.GetOtherAtom(atom).GetSymbol() in {"O", "S"}
        for bond in atom.GetBonds()
    )


def tripos_atom_type(atom: Chem.Atom) -> str:
    """Return a practical Sybyl/Tripos atom type for common organic atoms."""
    symbol = atom.GetSymbol()
    hyb = atom.GetHybridization()

    if symbol == "H":
        return "H"
    if symbol == "C":
        if atom.GetIsAromatic():
            return "C.ar"
        if hyb == Chem.HybridizationType.SP:
            return "C.1"
        if hyb == Chem.HybridizationType.SP2:
            return "C.2"
        return "C.3"
    if symbol == "N":
        if atom.GetIsAromatic():
            return "N.ar"
        if atom.GetFormalCharge() > 0 and atom.GetTotalDegree() >= 4:
            return "N.4"
        if any(_is_carbonyl_carbon(nbr) for nbr in atom.GetNeighbors()):
            return "N.am"
        if hyb == Chem.HybridizationType.SP:
            return "N.1"
        if hyb == Chem.HybridizationType.SP2:
            return "N.2"
        return "N.3"
    if symbol == "O":
        if any(b.GetBondType() == Chem.BondType.DOUBLE for b in atom.GetBonds()):
            return "O.2"
        return "O.3"
    if symbol == "S":
        if atom.GetIsAromatic():
            return "S.2"
        if sum(b.GetBondTypeAsDouble() for b in atom.GetBonds()) >= 5:
            return "S.o2"
        return "S.3"
    if symbol == "P":
        return "P.3"
    if symbol in {"F", "Cl", "Br", "I"}:
        return symbol
    return symbol


def tripos_bond_type(bond: Chem.Bond) -> str:
    if bond.GetIsAromatic():
        return "ar"
    a1, a2 = bond.GetBeginAtom(), bond.GetEndAtom()
    if (
        (a1.GetSymbol() == "N" and _is_carbonyl_carbon(a2))
        or (a2.GetSymbol() == "N" and _is_carbonyl_carbon(a1))
    ):
        return "am"
    return {
        Chem.BondType.SINGLE: "1",
        Chem.BondType.DOUBLE: "2",
        Chem.BondType.TRIPLE: "3",
    }.get(bond.GetBondType(), "1")


def atom_names(mol: Chem.Mol) -> list[str]:
    counts: dict[str, int] = {}
    names: list[str] = []
    for atom in mol.GetAtoms():
        symbol = atom.GetSymbol()
        counts[symbol] = counts.get(symbol, 0) + 1
        names.append(f"{symbol}{counts[symbol]}")
    return names


def gasteiger_charges(mol: Chem.Mol) -> list[float]:
    """Calculate partial charges, falling back to formal charges if unsupported."""
    try:
        AllChem.ComputeGasteigerCharges(mol, nIter=24, throwOnParamFailure=True)
        charges = [float(a.GetProp("_GasteigerCharge")) for a in mol.GetAtoms()]
        if all(math.isfinite(q) for q in charges):
            return charges
    except (RuntimeError, ValueError, KeyError):
        pass
    return [float(a.GetFormalCharge()) for a in mol.GetAtoms()]


def build_3d_molecule(smiles: str, seed: int = 20260919) -> tuple[Chem.Mol, str, int]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles}")
    mol = Chem.AddHs(mol)

    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.maxIterations = 2000
    params.useRandomCoords = True
    embed_status = AllChem.EmbedMolecule(mol, params)
    if embed_status != 0:
        raise RuntimeError(f"ETKDG embedding failed (status {embed_status})")

    method = "UFF"
    optimize_status: int
    if AllChem.MMFFHasAllMoleculeParams(mol):
        method = "MMFF94s"
        properties = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
        optimize_status = AllChem.MMFFOptimizeMolecule(
            mol, mmffVariant="MMFF94s", maxIters=2000
        )
        if properties is None:
            raise RuntimeError("MMFF properties unexpectedly unavailable")
    elif AllChem.UFFHasAllMoleculeParams(mol):
        optimize_status = AllChem.UFFOptimizeMolecule(mol, maxIters=2000)
    else:
        raise RuntimeError("Neither MMFF nor UFF has parameters for this molecule")

    return mol, method, optimize_status


def write_mol2(mol: Chem.Mol, output: Path, name: str, source_smiles: str) -> None:
    if mol.GetNumConformers() == 0:
        raise ValueError("Molecule has no 3D conformer")
    conf = mol.GetConformer()
    names = atom_names(mol)
    charges = gasteiger_charges(mol)
    formal_charge_atoms = [
        f"{names[a.GetIdx()]}={a.GetFormalCharge():+d}"
        for a in mol.GetAtoms()
        if a.GetFormalCharge() != 0
    ]

    lines = [
        "@<TRIPOS>MOLECULE",
        name,
        f"{mol.GetNumAtoms():5d} {mol.GetNumBonds():5d}     1     0     0",
        "SMALL",
        "GASTEIGER",
        "****",
        f"SMILES: {source_smiles}",
        "Formal charges: " + (", ".join(formal_charge_atoms) or "none"),
        "@<TRIPOS>ATOM",
    ]

    for atom, atom_name, charge in zip(mol.GetAtoms(), names, charges):
        idx = atom.GetIdx() + 1
        pos = conf.GetAtomPosition(atom.GetIdx())
        lines.append(
            f"{idx:7d} {atom_name:<8s} {pos.x:11.6f} {pos.y:11.6f} "
            f"{pos.z:11.6f} {tripos_atom_type(atom):<7s} 1 MOL {charge:11.6f}"
        )

    lines.append("@<TRIPOS>BOND")
    for bond in mol.GetBonds():
        lines.append(
            f"{bond.GetIdx() + 1:6d} {bond.GetBeginAtomIdx() + 1:5d} "
            f"{bond.GetEndAtomIdx() + 1:5d} {tripos_bond_type(bond)}"
        )

    lines.extend(
        [
            "@<TRIPOS>SUBSTRUCTURE",
            "     1 MOL         1 GROUP             0 ****  ****    0 ROOT",
            "",
        ]
    )
    output.write_text("\n".join(lines), encoding="ascii", newline="\n")


def validate_output(path: Path, expected_atoms: int, expected_bonds: int) -> dict[str, float]:
    """Perform format/count/coordinate checks independent of RDKit MOL2 parsing."""
    text = path.read_text(encoding="ascii")
    required = ("@<TRIPOS>MOLECULE", "@<TRIPOS>ATOM", "@<TRIPOS>BOND")
    if not all(section in text for section in required):
        raise RuntimeError("MOL2 validation failed: required section missing")

    atom_block = text.split("@<TRIPOS>ATOM\n", 1)[1].split("@<TRIPOS>BOND\n", 1)[0]
    bond_block = text.split("@<TRIPOS>BOND\n", 1)[1].split(
        "@<TRIPOS>SUBSTRUCTURE\n", 1
    )[0]
    atom_rows = [line.split() for line in atom_block.splitlines() if line.strip()]
    bond_rows = [line.split() for line in bond_block.splitlines() if line.strip()]
    if len(atom_rows) != expected_atoms or len(bond_rows) != expected_bonds:
        raise RuntimeError(
            f"MOL2 validation failed: got {len(atom_rows)} atoms/{len(bond_rows)} bonds"
        )
    if not any(row[1].startswith("H") for row in atom_rows):
        raise RuntimeError("MOL2 validation failed: explicit hydrogens not found")

    xyz = [[float(row[i]) for i in (2, 3, 4)] for row in atom_rows]
    if max(p[2] for p in xyz) - min(p[2] for p in xyz) < 0.1:
        raise RuntimeError("MOL2 validation failed: coordinates do not appear three-dimensional")
    charge_sum = sum(float(row[8]) for row in atom_rows)
    return {"charge_sum": charge_sum, "z_span": max(p[2] for p in xyz) - min(p[2] for p in xyz)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smiles", default=DEFAULT_SMILES, help="input SMILES")
    parser.add_argument("--output", type=Path, default=Path(DEFAULT_OUTPUT))
    parser.add_argument("--name", default="hexadecylphosphocholine")
    parser.add_argument("--seed", type=int, default=20260919)
    args = parser.parse_args()

    mol, method, optimize_status = build_3d_molecule(args.smiles, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_mol2(mol, args.output, args.name, args.smiles)
    checks = validate_output(args.output, mol.GetNumAtoms(), mol.GetNumBonds())

    formal_charge = sum(a.GetFormalCharge() for a in mol.GetAtoms())
    hydrogens = sum(a.GetAtomicNum() == 1 for a in mol.GetAtoms())
    print(f"Created: {args.output.resolve()}")
    print(f"Atoms: {mol.GetNumAtoms()} (explicit H: {hydrogens}); bonds: {mol.GetNumBonds()}")
    print(f"Optimization: {method}; status: {optimize_status} (0 means converged)")
    print(f"Formal charge: {formal_charge:+d}; MOL2 partial-charge sum: {checks['charge_sum']:+.6f}")
    print(f"3D coordinate z-span: {checks['z_span']:.3f} A")
    print("Validation: PASS")


if __name__ == "__main__":
    main()
