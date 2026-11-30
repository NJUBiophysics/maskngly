"""Run the human N-GlyDE independent test with MaskNGly paired scoring."""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray
from sklearn.metrics import roc_auc_score, roc_curve

from maskngly.core import (
    InfluenceModel,
    Protein,
    minmax,
    read_fasta,
    window,
)

LABELS = re.compile(r"^>\s*(\S+)\s+Positive:\s*([\d,\s]*)Negative:\s*([\d,\s]*)$")
Site = tuple[str, int]
Window = tuple[int, int]
Score = tuple[str, int, int, float]


def read_labeled_fasta(path: Path) -> tuple[list[Protein], dict[str, dict[int, int]]]:
    labels: dict[str, dict[int, int]] = {}
    with path.open(encoding="utf-8") as handle:
        for header in (line.strip() for line in handle if line.startswith(">")):
            match = LABELS.fullmatch(header)
            if match is None:
                raise ValueError(
                    f"Expected '>ID Positive: ... Negative: ...': {header}"
                )
            accession, positive, negative = match.groups()
            if accession in labels:
                raise ValueError(f"Duplicate protein ID: {accession}")
            sites: dict[int, int] = {}
            for label, field in ((1, positive), (0, negative)):
                for value in field.split(",") if field.strip() else ():
                    position = int(value)
                    if position in sites:
                        raise ValueError(f"Duplicate site: {accession}:{position}")
                    sites[position] = label
            if not sites:
                raise ValueError(f"No labeled sites: {accession}")
            labels[accession] = sites
    proteins = list(read_fasta(path))
    if {protein.identifier for protein in proteins} != set(labels):
        raise ValueError("Some labeled FASTA records could not be read by MaskNGly.")
    if {label for sites in labels.values() for label in sites.values()} != {0, 1}:
        raise ValueError("The benchmark requires both positive and negative sites.")
    for protein in proteins:
        invalid = set(labels[protein.identifier]) - set(protein.sites)
        if invalid:
            raise ValueError(
                f"Non-N-X-S/T or out-of-range sites in {protein.identifier}: "
                f"{sorted(invalid)}"
            )
    return proteins, labels


def read_windows(path: Path, expected: set[Site]) -> dict[Site, Window]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    windows = {
        (row["protein_id"], int(row["position"])): (
            int(row["start"]),
            int(row["length"]),
        )
        for row in rows
    }
    if set(windows) != expected or len(windows) != len(rows):
        raise ValueError("Window CSV must cover each labeled site exactly once.")
    return windows


def paired_scores(
    model: InfluenceModel, sequence: str, positions: Sequence[int]
) -> Iterator[float]:
    """Evaluate the two rows used by MaskNGly's paired score."""
    baseline = model._embed([sequence], len(sequence))[0]
    indices = sorted(
        {i for position in positions for i in (position - 1, position + 1)}
    )
    rows: dict[int, NDArray[np.float64]] = {}
    for start in range(0, len(indices), model.batch_size):
        batch = indices[start : start + model.batch_size]
        masked = [f"{sequence[:i]}<mask>{sequence[i + 1 :]}" for i in batch]
        distances = np.linalg.norm(
            model._embed(masked, len(sequence)) - baseline[None, :, :], axis=2
        )
        rows.update((i, minmax(row)) for i, row in zip(batch, distances, strict=True))
    for position in positions:
        n, st = position - 1, position + 1
        yield float((rows[st][n] + rows[n][st]) / 2)


def predict(
    proteins: Sequence[Protein],
    labels: dict[str, dict[int, int]],
    windows: dict[Site, Window] | None,
    model: InfluenceModel,
) -> list[Score]:
    scores: list[Score] = []
    for number, protein in enumerate(proteins, 1):
        accession, sequence = protein.identifier, protein.sequence
        targets: dict[tuple[int, str], list[tuple[int, int]]] = defaultdict(list)
        for position, label in sorted(labels[accession].items()):
            if windows is None:
                start, subsequence = window(sequence, position)
            else:
                start, length = windows[accession, position]
                end = start + length - 1
                if not 1 <= start <= position < position + 2 <= end <= len(sequence):
                    raise ValueError(f"Invalid window for {accession}:{position}")
                subsequence = sequence[start - 1 : end]
            targets[start, subsequence].append((position, label))
        for (start, subsequence), sites in targets.items():
            values = paired_scores(
                model, subsequence, [pos - start + 1 for pos, _ in sites]
            )
            for (position, label), value in zip(sites, values, strict=True):
                scores.append((accession, position, label, value))
        if number % 10 == 0 or number == len(proteins):
            print(f"Scored {number}/{len(proteins)} proteins", flush=True)
    return scores


def save_plot(fig: Figure, path: Path) -> None:
    for suffix in (".png", ".svg"):
        fig.savefig(path.with_suffix(suffix), dpi=300)
    plt.close(fig)


def plot_results(output: Path, scores: Sequence[Score]) -> None:
    plt.switch_backend("Agg")
    truth = np.array([row[2] for row in scores])
    values = np.array([row[3] for row in scores])
    plt.rcParams.update(
        {
            "font.size": 16,
            "axes.labelsize": 18,
            "legend.fontsize": 15,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
        }
    )
    fig, ax = plt.subplots(figsize=(5.6, 4.5), layout="constrained")
    bins = np.linspace(0, 1, 21)
    for label, name, color in ((0, "Negative", "#276D91"), (1, "Positive", "#B34634")):
        density, _ = np.histogram(values[truth == label], bins=bins, density=True)
        ax.stairs(density, bins, fill=True, color=color, alpha=0.19)
        ax.stairs(density, bins, color=color, linewidth=2.2, label=name)
    ax.set(xlabel="MaskNGly score", ylabel="Probability density", xlim=(0, 1))
    ax.set_ylim(0, 1.23 * ax.get_ylim()[1])
    ax.legend(loc="upper left", frameon=False)
    save_plot(fig, output / "score_distribution")

    auc = roc_auc_score(truth, values)
    fpr, tpr, _ = roc_curve(truth, values)
    fig, ax = plt.subplots(figsize=(5.6, 4.5), layout="constrained")
    ax.plot([0, 1], [0, 1], color="#a3a8ad", linewidth=1.3, linestyle="--")
    ax.plot(fpr, tpr, color="#276D91", linewidth=2.5, label=f"AUC = {auc:.3f}")
    ax.set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    ax.legend(loc="lower right", frameon=False)
    save_plot(fig, output / "roc_curve")
    print(f"ROC AUC: {auc:.6f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, required=True, help="Labeled protein FASTA"
    )
    parser.add_argument("--output", type=Path, required=True, help="Output directory")
    parser.add_argument(
        "--windows", type=Path, help="CSV of exact benchmark window coordinates"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    proteins, labels = read_labeled_fasta(args.input)
    expected = {
        (accession, position)
        for accession, sites in labels.items()
        for position in sites
    }
    windows = read_windows(args.windows, expected) if args.windows else None
    model = InfluenceModel(args.device, args.batch_size)
    scores = predict(proteins, labels, windows, model)
    scores.sort(key=lambda row: row[:2])
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "site_scores.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(("protein_id", "position", "label", "score"))
        writer.writerows(scores)
    plot_results(args.output, scores)


if __name__ == "__main__":
    main()
