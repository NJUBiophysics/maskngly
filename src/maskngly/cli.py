from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .core import MAX_RESIDUES, InfluenceModel, read_fasta, site_score, window


def analyze(
    input_path: Path,
    output: Path,
    *,
    device: str = "cpu",
    batch_size: int = 8,
    mode: str = "st",
    threshold: float = 0.5,
    save_npz: bool = False,
    save_png: bool = False,
    radius: int = 50,
) -> None:
    if batch_size < 1 or radius < 0 or not 0 <= threshold <= 1:
        raise ValueError(
            "Batch size must be positive, radius nonnegative, and threshold in [0, 1]"
        )
    if input_path.resolve() == output.resolve():
        raise ValueError("Input and output must be different files")
    proteins = list(read_fasta(input_path))
    if not proteins:
        raise ValueError("Input FASTA contains no valid protein sequences")
    if len({protein.identifier for protein in proteins}) != len(proteins):
        raise ValueError("FASTA protein identifiers must be unique")
    model: InfluenceModel | None = None
    rows: list[dict[str, str | int | float]] = []
    artifacts = output.parent / output.stem
    matrix_count = 0
    paired = mode == "paired"
    for protein in proteins:
        targets: dict[tuple[int, str], list[int]] = {}
        for position in protein.sites:
            targets.setdefault(window(protein.sequence, position), []).append(position)
        if save_npz and not targets and len(protein.sequence) <= MAX_RESIDUES:
            targets[(1, protein.sequence)] = []
        for (start, sequence), positions in targets.items():
            if model is None:
                model = InfluenceModel(device, batch_size)
            length = len(sequence)
            sites = {position - start for position in positions}
            required_rows = {site + 2 for site in sites}
            if paired or save_png:
                required_rows.update(sites)

            # Keep only the column segment used by each plot.
            profile_columns: dict[int, tuple[int, NDArray[np.float32]]] = {}
            profile_masks: dict[int, list[int]] = defaultdict(list)
            if save_png:
                for site in sites:
                    left = max(0, site - radius)
                    right = min(length, site + radius + 1)
                    profile_columns[site] = (left, np.empty(right - left, np.float32))
                    for index in range(left, right):
                        profile_masks[index].append(site)

            matrix = np.empty((length, length), np.float32) if save_npz else None
            indices = (
                range(length)
                if save_npz
                else sorted(required_rows | profile_masks.keys())
            )
            score_rows: dict[int, NDArray[np.float32]] = {}
            for index, row in model.influence_rows(sequence, indices):
                if matrix is not None:
                    matrix[index] = row
                if index in required_rows:
                    score_rows[index] = (
                        matrix[index] if matrix is not None else row.copy()
                    )
                for site in profile_masks.get(index, ()):
                    left, column = profile_columns[site]
                    column[index - left] = row[site]

            matrix_relative = ""
            if matrix is not None:
                matrix_count += 1
                matrix_path = artifacts / "matrices" / f"{matrix_count:09d}.npz"
                matrix_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(matrix_path, matrix=matrix)
                matrix_relative = matrix_path.relative_to(output.parent).as_posix()
            for position in positions:
                profile_path = artifacts / "profiles" / f"{len(rows) + 1:09d}.png"
                site = position - start
                value = site_score(score_rows, site, paired=paired)
                rows.append(
                    {
                        "protein_id": protein.identifier,
                        "position": position,
                        "motif": protein.sequence[position - 1 : position + 2],
                        "score": value,
                        "prediction": int(value > threshold),
                        "window_start": start,
                        "png_path": (
                            profile_path.relative_to(output.parent).as_posix()
                            if save_png
                            else ""
                        ),
                        "npz_path": matrix_relative,
                    }
                )
                if save_png:
                    left, column = profile_columns[site]
                    plot_profile(
                        score_rows[site][left : left + len(column)],
                        column,
                        position,
                        profile_path,
                        start + left,
                    )
    _write_csv(
        output,
        rows,
        [
            "protein_id",
            "position",
            "motif",
            "score",
            "prediction",
            "window_start",
            "png_path",
            "npz_path",
        ],
    )
    print(f"Wrote {len(rows)} site scores to {output}")


def _write_csv(
    path: Path, rows: Sequence[Mapping[str, str | int | float]], fields: list[str]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def evaluate(
    scores: Path, labels_path: Path, output: Path, fixed_threshold: float
) -> None:
    try:
        from sklearn.metrics import (
            accuracy_score,
            average_precision_score,
            balanced_accuracy_score,
            confusion_matrix,
            f1_score,
            matthews_corrcoef,
            precision_score,
            recall_score,
            roc_auc_score,
            roc_curve,
        )
    except ImportError as error:
        raise RuntimeError(
            "Install the evaluation extra: uv sync --extra evaluation"
        ) from error
    with labels_path.open(newline="", encoding="utf-8") as handle:
        labels = {
            (row["protein_id"], int(row["position"])): int(row["label"])
            for row in csv.DictReader(handle)
        }
    with scores.open(newline="", encoding="utf-8") as handle:
        scored = list(csv.DictReader(handle))
    matches = [
        (labels[key], float(row["score"]))
        for row in scored
        if (key := (row["protein_id"], int(row["position"]))) in labels
    ]
    if not matches:
        raise ValueError("No labeled sites matched the score table")
    truth = np.array([item[0] for item in matches])
    values = np.array([item[1] for item in matches])
    if set(truth) != {0, 1}:
        raise ValueError("Evaluation requires both binary label classes")
    fpr, tpr, thresholds = roc_curve(truth, values)
    optimal = float(thresholds[int(np.argmax(tpr - fpr))])
    report: list[dict[str, str | int | float]] = []
    for name, threshold in (("fixed", fixed_threshold), ("youden", optimal)):
        predicted = (
            values > threshold if name == "fixed" else values >= threshold
        ).astype(int)
        tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=[0, 1]).ravel()
        report.append(
            {
                "method": name,
                "threshold": threshold,
                "sites": len(truth),
                "sensitivity": recall_score(truth, predicted),
                "specificity": tn / (tn + fp),
                "balanced_accuracy": balanced_accuracy_score(truth, predicted),
                "accuracy": accuracy_score(truth, predicted),
                "precision": precision_score(truth, predicted, zero_division=0),
                "f1": f1_score(truth, predicted),
                "mcc": matthews_corrcoef(truth, predicted),
                "roc_auc": roc_auc_score(truth, values),
                "average_precision": average_precision_score(truth, values),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
            }
        )
    _write_csv(output, report, list(report[0]))
    print(f"Wrote evaluation of {len(matches)} sites to {output}")


def plot_profile(
    row: NDArray[np.float32],
    column: NDArray[np.float32],
    position: int,
    output: Path,
    start: int,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError("Install the plot extra: uv sync --extra plot") from error
    x = np.arange(start, start + len(row))
    fig, axis = plt.subplots(figsize=(8, 4))
    axis.plot(x, row, label="Mask site; response across sequence")
    axis.plot(
        x,
        column,
        label="Mask across sequence; response at site",
    )
    axis.axvline(position, color="darkorange", linestyle="--")
    axis.set(xlabel="Residue position", ylabel="Embedding change (L2)")
    axis.legend()
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)
    print(f"Wrote {output}")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="maskngly",
        description="ESM-2 influence analysis for N-glycosylation sites",
    )
    parser.add_argument("--input", type=Path, required=True, help="Protein FASTA file")
    parser.add_argument("--output", type=Path, required=True, help="Site scores CSV")
    parser.add_argument(
        "--save-npz",
        action="store_true",
        help="Compute and archive full influence matrices",
    )
    parser.add_argument(
        "--save-png", action="store_true", help="Save one profile per candidate site"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--mode", choices=("st", "paired"), default="st")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--radius", type=int, default=50)
    parser.add_argument(
        "--labels", type=Path, help="Optional labels CSV for evaluation"
    )
    args = parser.parse_args()
    try:
        analyze(
            args.input,
            args.output,
            device=args.device,
            batch_size=args.batch_size,
            mode=args.mode,
            threshold=args.threshold,
            save_npz=args.save_npz,
            save_png=args.save_png,
            radius=args.radius,
        )
        if args.labels is not None:
            evaluate(
                args.output,
                args.labels,
                args.output.with_name(f"{args.output.stem}_evaluation.csv"),
                args.threshold,
            )
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
