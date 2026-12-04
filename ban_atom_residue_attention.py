
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# ========================= Settings =========================
PROJECT_DIR = Path(__file__).resolve().parent
INPUT_CSV = r"C:\Users\29729\Desktop\案例研究\anliyanjiu.csv"
TRAINED_MODEL = r"C:\Users\29729\Desktop\data\16\result\best_model_hyper_epoch_96.pth"
CONFIG_PATH = str(PROJECT_DIR / "HGNNBAN_DA.yaml")
ROW_INDEX = 0  # Zero-based data row index. Index 0 is the first row after the CSV header.
NUM_ROWS = 1   # Set this to 10 to process 10 consecutive rows with a single model load.
OUTPUT_ROOT = PROJECT_DIR / "outputs" / "ban_attention"
DEVICE = "auto"  # auto / cpu / cuda
PROTEIN_INPUT_LIMIT = 1022
SHOW_ATOM_INDICES = True
SEED = 42
# =============================================================


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, content):
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        raise ValueError("Cannot export an empty table")
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_pairs(path, start, count):
    if start < 0 or count < 1:
        raise ValueError("row_index >= 0 and num_rows >= 1 are required")
    pairs = []
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"SMILES", "Protein"}.issubset(reader.fieldnames or []):
            raise ValueError("Input CSV must contain SMILES and Protein")
        for index, row in enumerate(reader):
            if start <= index < start + count:
                smiles = (row["SMILES"] or "").strip()
                sequence = "".join((row["Protein"] or "").split()).upper()
                if not smiles or not sequence or set(sequence) - set("ACBEDGFIHKMLONPSRUTWVYXZQ"):
                    raise ValueError(f"Empty molecule or invalid protein at data row {index + 1}")
                name = row.get("ingredient_name") or row.get("Name") or f"row_{index + 1}"
                pairs.append((index, smiles, sequence, name))
                if len(pairs) == count:
                    break
    if len(pairs) != count:
        raise IndexError("Requested range exceeds the input CSV; reduce num_rows or row_index")
    return pairs


def relative_to_max(values):
    import numpy as np
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Attention strength must be finite and nonnegative")
    scale = float(values.max()) if values.size else 0.0
    return (values / scale if scale > 0 else np.zeros_like(values)), scale


def window_to_residues(values, starts, receptive_field, sequence_length):
    """Map the last (window) axis to residues and average scores by coverage, including at the sequence ends."""
    import numpy as np
    values = np.asarray(values, dtype=np.float64)
    starts = np.asarray(starts, dtype=np.int64)
    if (values.ndim < 1 or values.shape[-1] != len(starts) or receptive_field < 1
            or sequence_length < 1 or len(set(starts.tolist())) != len(starts)
            or not np.isfinite(values).all()):
        raise ValueError("Invalid window mapping inputs")
    mapped = np.zeros(values.shape[:-1] + (sequence_length,), dtype=np.float64)
    coverage = np.zeros(sequence_length, dtype=np.int64)
    for column, start in enumerate(starts):
        end = int(start) + receptive_field
        if start < 0 or end > sequence_length:
            raise ValueError("A CNN window lies outside the model input sequence")
        mapped[..., start:end] += values[..., column, None]
        coverage[start:end] += 1
    np.divide(mapped, coverage, out=mapped, where=coverage > 0)
    mapped[..., coverage == 0] = np.nan  # Leave uncovered residues unscored to distinguish them from low attention.
    return mapped, coverage


def summarize_attention(raw, atom_mask, window_mask, receptive_field, sequence_length):
    """Summarize real atoms and valid windows while preserving the original signed matrix."""
    import numpy as np
    raw = np.asarray(raw)
    atom_mask, window_mask = np.asarray(atom_mask, dtype=bool), np.asarray(window_mask, dtype=bool)
    if (raw.ndim != 3 or raw.shape[0] < 1 or atom_mask.shape != (raw.shape[1],)
            or window_mask.shape != (raw.shape[2],)):
        raise ValueError("Expected raw [heads, atom_positions, window_positions] and matching masks")
    atoms, windows = np.flatnonzero(atom_mask), np.flatnonzero(window_mask)
    if not len(atoms) or not len(windows) or not np.array_equal(atoms, np.arange(len(atoms))):
        raise ValueError("No valid atom/window, or atom mask does not preserve original atom order")
    valid = raw[:, atoms][:, :, windows].astype(np.float64)
    if not np.isfinite(valid).all():
        raise ValueError("Nonfinite valid BAN attention")
    # abs BEFORE averaging: heads with opposite signs must not cancel silently.
    pair_strength = np.abs(valid).mean(axis=0)
    window_strength = pair_strength.mean(axis=0)
    atom_strength = pair_strength.mean(axis=1)
    residue_strength, coverage = window_to_residues(window_strength, windows, receptive_field, sequence_length)
    pair_residue, _ = window_to_residues(pair_strength, windows, receptive_field, sequence_length)
    atom_relative, atom_scale = relative_to_max(atom_strength)
    covered = coverage > 0
    residue_relative = np.full(sequence_length, np.nan)
    residue_relative[covered], residue_scale = relative_to_max(residue_strength[covered])
    return dict(raw=valid, atoms=atoms, windows=windows, pair_strength=pair_strength,
                pair_residue_strength=pair_residue, atom_strength=atom_strength,
                window_strength=window_strength, residue_strength=residue_strength,
                atom_relative=atom_relative, residue_relative=residue_relative,
                atom_scale=atom_scale, residue_scale=residue_scale, coverage=coverage)


def cnn_receptive_field(extractor):
    """Derive the window mapping and length from the CNN layers independently of the SHAP segments."""
    receptive_field, jump, kernels = 1, 1, []
    for name in ("conv1", "conv2", "conv3"):
        conv = getattr(extractor, name)
        kernel, stride, padding, dilation = (int(getattr(conv, key)[0])
                                             for key in ("kernel_size", "stride", "padding", "dilation"))
        if padding != 0 or stride != 1:
            raise ValueError("Current residue mapper requires valid stride-1 convolutions")
        receptive_field += (kernel - 1) * dilation * jump
        jump *= stride
        kernels.append(kernel)
    if receptive_field - 1 != extractor.output_length_reduction:
        raise ValueError("CNN mapping differs from model output_mask")
    return receptive_field, kernels


def load_checkpoint(model, path):
    import torch
    state = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("state_dict", "model_state_dict"):
        if isinstance(state, dict) and isinstance(state.get(key), dict):
            state = state[key]
            break
    if not isinstance(state, dict):
        raise TypeError("Checkpoint must contain a state dictionary")
    state = {key.removeprefix("module."): value for key, value in state.items()}
    is_hyper = any(key.startswith("drug_extractor.hgcn_layers.") for key in state)
    is_gcn = any(key.startswith("drug_extractor.gnn.") for key in state)
    if (is_hyper and not model.use_hypergraph) or (is_gcn and model.use_hypergraph):
        raise ValueError("Checkpoint encoder differs from DRUG.USE_HYPERGRAPH in the supplied config")
    model.load_state_dict(state, strict=True)


def probability(logits):
    import torch
    if logits.ndim == 1 or logits.shape[-1] == 1:
        return torch.sigmoid(logits.reshape(-1))
    if logits.shape[-1] != 2:
        raise ValueError("Only binary prediction is supported")
    return torch.softmax(logits, dim=-1)[:, 1]


def capture_forward(model, graph, smiles, tokens, embedding, edges, types, device):
    import torch
    captured = []

    def hook(_module, _inputs, kwargs, output):
        if kwargs.get("softmax", False):
            raise ValueError("Expected the unchanged raw BAN forward (softmax=False)")
        captured.append((output[1].detach().cpu().numpy(),
                         kwargs["v_mask"].detach().cpu().numpy(),
                         kwargs["q_mask"].detach().cpu().numpy()))

    handle = model.bcn.register_forward_hook(hook, with_kwargs=True)
    try:
        with torch.inference_mode():
            _, _, logits, _ = model(graph, [smiles], tokens, embedding, edges, types, device, mode="eval")
            score = float(probability(logits)[0])
    finally:
        handle.remove()
    if len(captured) != 1 or captured[0][0].shape[0] != 1:
        raise RuntimeError("Expected exactly one BAN call for a single pair")
    with torch.inference_mode():
        # Independently check that reading attention has not changed model predictions.
        _, _, direct_logits, _ = model(graph, [smiles], tokens, embedding, edges, types, device, mode="eval")
        direct = float(probability(direct_logits)[0])
    if not math.isclose(score, direct, rel_tol=1e-5, abs_tol=1e-6):
        raise RuntimeError("Hooked and ordinary model predictions differ")
    raw, atom_mask, window_mask = captured[0]
    return score, raw[0], atom_mask[0], window_mask[0]


def encode_proteins(sequences, device):
    """Encode proteins with the same ESM-1b used for inference and release it before loading the DTI model."""
    import esm
    import torch
    print("Loading ESM1b; encode each distinct protein once...", flush=True)
    model, alphabet = esm.pretrained.esm1b_t33_650M_UR50S()
    model = model.eval().to(device).requires_grad_(False)
    converter, result = alphabet.get_batch_converter(), {}
    for sequence in dict.fromkeys(sequences):
        _, _, tokens = converter([("protein", sequence)])
        with torch.inference_mode():
            outputs = model(tokens.to(device), repr_layers=[33], return_contacts=False)
            vector = outputs["representations"][33][0, 1:len(sequence) + 1].mean(0)
            result[sequence] = vector.detach().cpu()[None, :].clone()
        del outputs, vector, tokens
    del model
    import gc
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def save_case(output, pair, mol, canonical, score, stats, metadata):
    import numpy as np
    from rdkit import Chem
    index, smiles, sequence, name = pair
    output.mkdir(parents=True, exist_ok=False)
    # Preserve the model's actual atom order in a structure file for independent rendering.
    (output / "model_input_molecule.mol").write_text(Chem.MolToMolBlock(mol), encoding="utf-8")
    raw = stats["raw"]
    atom_rows = []
    for i, atom in enumerate(mol.GetAtoms()):
        row = dict(atom_index_0based=i, atom_number_1based=i + 1, element=atom.GetSymbol(),
                   is_aromatic=atom.GetIsAromatic(), attention_strength=float(stats["atom_strength"][i]),
                   relative_attention_0to1=float(stats["atom_relative"][i]),
                   raw_signed_mean=float(raw[:, i, :].mean()))
        for head in range(len(raw)):
            row[f"head_{head + 1}_abs_mean"] = float(np.abs(raw[head, i]).mean())
            row[f"head_{head + 1}_signed_mean"] = float(raw[head, i].mean())
        atom_rows.append(row)
    write_csv(output / "atom_attention.csv", atom_rows)
    window_rows = []
    for j, start in enumerate(stats["windows"]):
        row = dict(window_index_0based=int(start), residue_start_1based=int(start) + 1,
                   residue_end_1based=int(start) + metadata["cnn_receptive_field"],
                   attention_strength=float(stats["window_strength"][j]), raw_signed_mean=float(raw[:, :, j].mean()))
        for head in range(len(raw)):
            row[f"head_{head + 1}_abs_mean"] = float(np.abs(raw[head, :, j]).mean())
            row[f"head_{head + 1}_signed_mean"] = float(raw[head, :, j].mean())
        window_rows.append(row)
    write_csv(output / "protein_window_attention.csv", window_rows)
    residue_rows = []
    for i, letter in enumerate(sequence):
        covered = bool(stats["coverage"][i])
        residue_rows.append(dict(sequence_position_1based=i + 1, amino_acid=letter, covered_by_cnn=covered,
                                 covering_window_count=int(stats["coverage"][i]),
                                 mapped_attention_strength=float(stats["residue_strength"][i]) if covered else None,
                                 relative_attention_0to1=float(stats["residue_relative"][i]) if covered else None))
    write_csv(output / "residue_attention.csv", residue_rows)
    ranked = sorted((row for row in residue_rows if row["covered_by_cnn"]),
                    key=lambda row: (-row["mapped_attention_strength"], row["sequence_position_1based"]))
    write_csv(output / "residue_attention_ranked.csv", [dict(rank=i + 1, **row) for i, row in enumerate(ranked)])
    np.savez_compressed(output / "attention_arrays.npz", raw_heads_atom_window=raw,
                        atom_indices_0based=stats["atoms"], window_start_indices_0based=stats["windows"],
                        pair_abs_mean_heads=stats["pair_strength"], pair_atom_residue_mapped=stats["pair_residue_strength"],
                        atom_relative=stats["atom_relative"], residue_relative=stats["residue_relative"],
                        residue_coverage=stats["coverage"])
    summary = dict(metadata, row_index_0based=index, data_row_1based=index + 1, name=name,
                   smiles=smiles, canonical_smiles=canonical, protein_sequence=sequence,
                   protein_length=len(sequence), atom_count=mol.GetNumAtoms(), valid_window_count=len(stats["windows"]),
                   prediction_probability=score, atom_raw_scale=stats["atom_scale"], residue_raw_scale=stats["residue_scale"],
                   attention_head_count=len(raw), show_atom_indices=SHOW_ATOM_INDICES,
                   normalization="Each molecule/protein separately divided by its own maximum; zero stays zero.",
                   atom_formula="s_i = mean_{heads, valid CNN windows} abs(A_hij)",
                   window_formula="t_j = mean_{heads, valid atoms} abs(A_hij)",
                   residue_formula="r_k = mean(t_j for windows j covering sequence residue k)",
                   interpretation=["Raw BAN softmax=False values are signed bilinear scores, not probabilities or SHAP.",
                                   "Absolute mean is a declared display convention, not the direction of prediction contribution.",
                                   "Residue scores are overlapping CNN-window mappings, not independently identified residue effects.",
                                   "With feature fusion, attention includes ChemBERTa and global ESM information.",
                                   "Red means stronger relative attention within this input, not experimentally verified binding.",
                                   "Atom IDs follow preprocessed original SMILES, not reparsed canonical SMILES.",
                                   "Sequence positions are not automatically PDB chain/residue numbers; align before 3D coloring."])
    write_json(output / "summary.json", summary)


def render_case(case):
    """Render in a separate process that skips Torch and ESM imports to avoid OpenMP runtime conflicts on Windows."""
    from io import BytesIO
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from PIL import Image
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D

    summary = json.loads((case / "summary.json").read_text(encoding="utf-8"))
    with np.load(case / "attention_arrays.npz", allow_pickle=False) as arrays:
        atom_values, residue_values = arrays["atom_relative"], arrays["residue_relative"]
        matrix = arrays["pair_abs_mean_heads"]
    mol = Chem.MolFromMolFile(str(case / "model_input_molecule.mol"), removeHs=False)
    if mol is None or mol.GetNumAtoms() != len(atom_values):
        raise ValueError("Atom order/number changed between inference and drawing")
    cmap = LinearSegmentedColormap.from_list("attention", ["#fff7bc", "#fec44f", "#f03b20", "#bd0026"])
    norm = Normalize(0, 1)

    def save(figure, filename):
        figure.savefig(case / filename, format="jpg", dpi=220, facecolor="white", bbox_inches="tight",
                       pil_kwargs={"quality": 95, "subsampling": 0})
        plt.close(figure)
        with Image.open(case / filename) as check:
            check.verify()

    drawer = rdMolDraw2D.MolDraw2DCairo(1100, 650)
    drawer.drawOptions().addAtomIndices = summary["show_atom_indices"]
    drawer.DrawMolecule(mol, highlightAtoms=list(range(len(atom_values))), highlightBonds=[],
                        highlightAtomColors={i: tuple(cmap(norm(value))[:3]) for i, value in enumerate(atom_values)},
                        highlightAtomRadii={i: 0.32 for i in range(len(atom_values))})
    drawer.FinishDrawing()
    with Image.open(BytesIO(drawer.GetDrawingText())) as picture:
        image = picture.convert("RGB").copy()
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.imshow(image)
    ax.axis("off")
    ax.set_title(f"BAN atom attention | prediction {summary['prediction_probability']:.4f}\n"
                 "Mean absolute raw attention; atom labels are 0-based", fontsize=13)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, orientation="horizontal", shrink=0.65,
                 pad=0.02, label="Relative attention strength (own maximum = 1)")
    save(fig, "atom_attention.jpg")

    sequence, width = summary["protein_sequence"], 60
    nrows = math.ceil(len(sequence) / width)
    fig = plt.figure(figsize=(14, 3.7 + nrows * 0.55))
    grid = fig.add_gridspec(2, 1, height_ratios=[3, max(2, nrows * 0.55)], hspace=0.5)
    ax = fig.add_subplot(grid[0])
    ax.plot(np.arange(1, len(sequence) + 1), residue_values, color="#9c1839", linewidth=1)
    ax.scatter(np.arange(1, len(sequence) + 1), residue_values, c=residue_values, cmap=cmap,
               norm=norm, s=9, zorder=3)
    ax.set(xlim=(0, len(sequence) + 1), ylim=(-0.04, 1.05), xlabel="Sequence position (1-based; not PDB numbering)",
           ylabel="Relative attention", title=f"BAN protein attention mapped from CNN windows (RF={summary['cnn_receptive_field']})")
    ax.spines[["top", "right"]].set_visible(False)
    ax = fig.add_subplot(grid[1])
    values = np.full((nrows, width), np.nan)
    values.flat[:len(sequence)] = residue_values
    grid_cmap = cmap.copy()
    grid_cmap.set_bad("#e5e5e5")
    ax.imshow(values, cmap=grid_cmap, norm=norm, aspect="auto")
    for i, letter in enumerate(sequence):
        value = residue_values[i]
        ax.text(i % width, i // width, letter, ha="center", va="center", fontsize=8,
                color="white" if np.isfinite(value) and value > 0.78 else "black")
    ax.set_yticks(range(nrows), [f"{i * width + 1}-{min((i + 1) * width, len(sequence))}" for i in range(nrows)])
    ax.set_xticks([])
    ax.set_title("Overlapping-window mean; gray = no CNN coverage", fontsize=10)
    fig.text(0.1, 0.01, "Attention is a model display score, not SHAP, binding energy, or experimental contact evidence.", fontsize=10)
    save(fig, "residue_attention.jpg")

    matrix_relative, _ = relative_to_max(matrix)
    fig, ax = plt.subplots(figsize=(14, max(4, min(13, len(atom_values) * 0.24))))
    shown = ax.imshow(matrix_relative, aspect="auto", cmap=cmap, norm=norm, origin="upper",
                      extent=(0.5, matrix.shape[1] + 0.5, len(atom_values) - 0.5, -0.5))
    ax.set(xlabel="CNN window start (1-based sequence position)", ylabel="Atom index (0-based)",
           title="BAN atom-window attention | absolute mean across heads")
    if len(atom_values) <= 40:
        ax.set_yticks(range(len(atom_values)))
    fig.colorbar(shown, ax=ax, label="Relative pair attention")
    fig.tight_layout()
    save(fig, "atom_window_attention.jpg")
    print(f"JPG figures verified: {case}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_csv", default=INPUT_CSV)
    parser.add_argument("--trained_model", default=TRAINED_MODEL)
    parser.add_argument("--config", default=CONFIG_PATH)
    parser.add_argument("--row_index", type=int, default=ROW_INDEX)
    parser.add_argument("--num_rows", type=int, default=NUM_ROWS)
    parser.add_argument("--output_root", default=str(OUTPUT_ROOT))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=DEVICE)
    parser.add_argument("--render_only", default="", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.render_only:
        render_case(Path(args.render_only))
        return
    pairs = load_pairs(args.input_csv, args.row_index, args.num_rows)
    for path in (args.trained_model, args.config):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    # Heavy model imports stay outside rendering and pure numerical checks.
    import torch
    import pandas as pd
    from configs import get_cfg_defaults
    from dataloader import DTIDataset
    from hypergraph_constructor import preprocess_molecule
    from models import HGNNBAN
    from utils import integer_label_protein, set_seed

    config = get_cfg_defaults()
    config.merge_from_file(args.config)
    if not config.BCN.USE:
        raise ValueError("This checkpoint configuration must enable BCN.USE (BAN)")
    config.freeze()
    set_seed(SEED)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    sequences = [sequence[:PROTEIN_INPUT_LIMIT] for _, _, sequence, _ in pairs]
    embeddings = encode_proteins(sequences, device) if config.FUSION.USE else {}
    print("Loading trained DTI model with strict checkpoint matching...", flush=True)
    model = HGNNBAN(**config)
    load_checkpoint(model, args.trained_model)
    model = model.eval().to(device).requires_grad_(False)
    receptive_field, kernels = cnn_receptive_field(model.protein_extractor)
    checkpoint_sha256 = file_hash(args.trained_model)
    metadata = dict(input_csv=str(Path(args.input_csv).resolve()), input_sha256=file_hash(args.input_csv),
                    trained_model=str(Path(args.trained_model).resolve()), checkpoint_sha256=checkpoint_sha256,
                    config_path=str(Path(args.config).resolve()), config_dump=config.dump(),
                    script_sha256=file_hash(__file__), cnn_kernels=kernels, cnn_receptive_field=receptive_field,
                    protein_input_limit=PROTEIN_INPUT_LIMIT, device=str(device), ban_softmax=False,
                    seed=SEED, hook_prediction_verified=True)
    root = Path(args.output_root).resolve() / f"ban_{datetime.now():%Y%m%d_%H%M%S_%f}"
    root.mkdir(parents=True, exist_ok=False)
    results = []
    for pair, sequence in zip(pairs, sequences):
        index, smiles, full_sequence, name = pair
        if len(sequence) < receptive_field:
            raise ValueError(f"Data row {index + 1}: protein is shorter than CNN receptive field")
        dataset = DTIDataset([0], pd.DataFrame({"SMILES": [smiles], "Protein": [sequence]}), config,
                             max_drug_nodes=config.DRUG.MAX_NODES)
        graph, canonical, edges, types, _ = dataset._build_molecule(smiles, 0)
        mol = preprocess_molecule(smiles)
        if mol is None or graph.num_nodes() != mol.GetNumAtoms():
            raise ValueError("Graph atom order/count differs from the molecule used for rendering")
        tokens = torch.as_tensor(integer_label_protein(sequence), dtype=torch.long, device=device)[None, :]
        embedding = embeddings[sequence].to(device) if config.FUSION.USE else torch.zeros((1, 1280), device=device)
        score, raw, atom_mask, window_mask = capture_forward(model, graph.to(device), canonical, tokens,
                                                            embedding, edges, types, device)
        stats = summarize_attention(raw, atom_mask, window_mask, receptive_field, len(full_sequence))
        if len(stats["atoms"]) != mol.GetNumAtoms() or len(stats["windows"]) != len(sequence) - receptive_field + 1:
            raise RuntimeError("BAN mask dimensions disagree with molecule/CNN inputs")
        safe_name = re.sub(r"[^\w-]+", "_", name)[:60].strip("_") or "molecule"
        output = root / f"row_{index + 1:03d}_{safe_name}"
        save_case(output, pair, mol, canonical, score, stats, metadata)
        subprocess.run([sys.executable, "-X", "utf8", "-B", str(Path(__file__).resolve()),
                        "--render_only", str(output)], check=True)
        results.append(dict(data_row_1based=index + 1, name=name, prediction_probability=score,
                            atom_count=mol.GetNumAtoms(), valid_windows=len(stats["windows"]), output_dir=str(output)))
        write_csv(root / "batch_summary.csv", results)
        print(f"Row {index + 1}: probability={score:.8f}; atoms={mol.GetNumAtoms()}; "
              f"windows={len(stats['windows'])}; CNN RF={receptive_field}", flush=True)
    print(f"Finished. Results: {root}", flush=True)


if __name__ == "__main__":
    main()
