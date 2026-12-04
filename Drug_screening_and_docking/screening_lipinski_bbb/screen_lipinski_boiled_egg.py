
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable

from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors


DEFAULT_INPUT = Path(
    r"C:\Users\29729\Desktop\人源GCN预测.csv"
)
DEFAULT_START_RECORD = 1


LIPINSKI_LIMITS = {
    "mw": 500.0,
    "wlogp": 5.0,
    "hba": 10,
    "hbd": 5,
}

BBB_ELLIPSE_CENTER = (38.068649093024511, 3.1849477813945306)
BBB_ELLIPSE_MINOR_RADIUS = 2.7776426745126184
BBB_ELLIPSE_MAJOR_RADIUS = 41.031822652983202
BBB_ELLIPSE_MINOR_VECTOR = (-0.0027670103286522416, -0.99999617181959322)
BBB_ELLIPSE_MAJOR_VECTOR = (-0.99999617181959322, 0.0027670103286522416)
BBB_METHOD = (
    "BOILED-Egg BBB ellipse (Daina and Zoete, 2016, Data S3 boundary); "
    "RDKit WLOGP/TPSA"
)
BBB_SOURCE = "https://doi.org/10.1002/cmdc.201600182"


def as_text(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def boiled_egg_bbb_score(tpsa: float, wlogp: float) -> float:

    delta_tpsa = tpsa - BBB_ELLIPSE_CENTER[0]
    delta_wlogp = wlogp - BBB_ELLIPSE_CENTER[1]

    minor_projection = (
        delta_tpsa * BBB_ELLIPSE_MINOR_VECTOR[0]
        + delta_wlogp * BBB_ELLIPSE_MINOR_VECTOR[1]
    )
    major_projection = (
        delta_tpsa * BBB_ELLIPSE_MAJOR_VECTOR[0]
        + delta_wlogp * BBB_ELLIPSE_MAJOR_VECTOR[1]
    )
    return (
        (minor_projection / BBB_ELLIPSE_MINOR_RADIUS) ** 2
        + (major_projection / BBB_ELLIPSE_MAJOR_RADIUS) ** 2
    )


def predict(smiles: str) -> dict[str, str] | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    mw = Descriptors.MolWt(mol)
    hba = Lipinski.NumHAcceptors(mol)
    hbd = Lipinski.NumHDonors(mol)
    wlogp = Crippen.MolLogP(mol)
    tpsa = rdMolDescriptors.CalcTPSA(mol)

    violations: list[str] = []
    if mw > LIPINSKI_LIMITS["mw"]:
        violations.append("MW>500")
    if wlogp > LIPINSKI_LIMITS["wlogp"]:
        violations.append("WLOGP>5")
    if hba > LIPINSKI_LIMITS["hba"]:
        violations.append("HBA>10")
    if hbd > LIPINSKI_LIMITS["hbd"]:
        violations.append("HBD>5")

    # Unchanged from the original project: at most one violation still passes.
    lipinski_pass = len(violations) <= 1
    bbb_score = boiled_egg_bbb_score(tpsa, wlogp)
    bbb_pass = bbb_score <= 1.0

    return {
        "rdkit_canonical_smiles": Chem.MolToSmiles(mol, canonical=True),
        "rdkit_mw": as_text(mw),
        "rdkit_hba": str(hba),
        "rdkit_hbd": str(hbd),
        "rdkit_wlogp": as_text(wlogp),
        "rdkit_tpsa": as_text(tpsa),
        "lipinski_violations": str(len(violations)),
        "lipinski_violation_reasons": ";".join(violations),
        "lipinski_pass": str(lipinski_pass),
        "bbb_ellipse_score": f"{bbb_score:.8f}",
        "bbb_pass": str(bbb_pass),
        "lipinski_and_bbb_pass": str(lipinski_pass and bbb_pass),
        "bbb_method": BBB_METHOD,
        "bbb_source": BBB_SOURCE,
    }


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run(input_path: Path, output_dir: Path, start_record: int) -> None:
    if start_record < 1:
        raise ValueError("--start-record must be at least 1")
    output_dir.mkdir(parents=True, exist_ok=True)

    with input_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "SMILES" not in reader.fieldnames:
            raise ValueError("Input CSV must contain a SMILES column")
        source_fields = list(reader.fieldnames)
        source_rows = list(reader)

    selected = source_rows[start_record - 1 :]
    if not selected:
        raise ValueError(
            f"No rows selected: input has {len(source_rows)} data rows, "
            f"but start record is {start_record}"
        )

    prediction_fields = [
        "source_record_number",
        "rdkit_canonical_smiles",
        "rdkit_mw",
        "rdkit_hba",
        "rdkit_hbd",
        "rdkit_wlogp",
        "rdkit_tpsa",
        "lipinski_violations",
        "lipinski_violation_reasons",
        "lipinski_pass",
        "bbb_ellipse_score",
        "bbb_pass",
        "lipinski_and_bbb_pass",
        "bbb_method",
        "bbb_source",
        "prediction_error",
    ]
    output_fields = source_fields + [
        field for field in prediction_fields if field not in source_fields
    ]
    all_rows: list[dict[str, str]] = []
    passed_rows: list[dict[str, str]] = []
    invalid_rows: list[dict[str, str]] = []

    for record_number, source_row in enumerate(selected, start=start_record):
        row = dict(source_row)
        row["source_record_number"] = str(record_number)
        result = predict((source_row.get("SMILES") or "").strip())
        if result is None:
            row["prediction_error"] = "Invalid or empty SMILES"
            for field in prediction_fields:
                row.setdefault(field, "")
            invalid_rows.append(row)
        else:
            row.update(result)
            row["prediction_error"] = ""
            if result["lipinski_and_bbb_pass"] == "True":
                passed_rows.append(row)
        all_rows.append(row)

    write_csv(output_dir / "all_predictions_boiled_egg.csv", output_fields, all_rows)
    write_csv(
        output_dir / "passed_lipinski_and_boiled_egg.csv",
        output_fields,
        passed_rows,
    )
    write_csv(output_dir / "invalid_smiles.csv", output_fields, invalid_rows)

    lipinski_count = sum(row.get("lipinski_pass") == "True" for row in all_rows)
    bbb_count = sum(row.get("bbb_pass") == "True" for row in all_rows)
    summary = (
        f"Input: {input_path}\n"
        f"Input data rows: {len(source_rows)}\n"
        f"Start record (header excluded): {start_record}\n"
        f"Processed: {len(all_rows)}\n"
        f"Valid SMILES: {len(all_rows) - len(invalid_rows)}\n"
        f"Invalid SMILES: {len(invalid_rows)}\n"
        f"Lipinski pass: {lipinski_count}\n"
        f"BBB pass (BOILED-Egg ellipse): {bbb_count}\n"
        f"Both pass: {len(passed_rows)}\n"
        f"BBB source: {BBB_SOURCE}\n"
    )
    (output_dir / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary, end="")
    print(f"Results: {output_dir.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "RDKit Lipinski screening plus the BOILED-Egg BBB ellipse."
        )
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--start-record", type=int, default=DEFAULT_START_RECORD)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "output_boiled_egg",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.input, args.output_dir, args.start_record)
