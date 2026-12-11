"""Run the human N-GlyDE independent test with MaskNGly."""

from __future__ import annotations

import argparse
import csv
import re
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import roc_auc_score, roc_curve

from maskngly.cli import analyze
from maskngly.core import Protein, read_fasta


LABELS = re.compile(r"^>\s*(\S+)\s+Positive:\s*([\d,\s]*)Negative:\s*([\d,\s]*)$")
Site = tuple[str, int]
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
        raise ValueError("The test set requires both positive and negative sites.")
    for protein in proteins:
        invalid = set(labels[protein.identifier]) - set(protein.sites)
        if invalid:
            raise ValueError(
                f"Non-N-X-S/T or out-of-range sites in {protein.identifier}: "
                f"{sorted(invalid)}"
            )
    return proteins, labels


def save_plot(fig: Figure, path: Path) -> None:
    fig.savefig(path, dpi=300)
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
    save_plot(fig, output / "score_distribution.png")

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
    save_plot(fig, output / "roc_curve.png")
    print(f"ROC AUC: {auc:.6f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Labeled protein FASTA")
    parser.add_argument("--output", type=Path, required=True, help="Output directory")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    proteins, labels = read_labeled_fasta(args.input)
    expected = {(accession, position): label
                for accession, sites in labels.items() for position, label in sites.items()}

    # Present the labeled positions to the regular MaskNGly FASTA interface.
    with TemporaryDirectory() as directory:
        input_path = Path(directory) / "sites.fasta"
        output_path = Path(directory) / "scores.csv"
        with input_path.open("w", encoding="utf-8") as handle:
            for protein in proteins:
                sites = ",".join(str(position) for position in sorted(labels[protein.identifier]))
                handle.write(f">{protein.identifier} Sites: {sites}\n{protein.sequence}\n")
        analyze(input_path, output_path, device=args.device, batch_size=args.batch_size)
        with output_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))

    values = {(row["protein_id"], int(row["position"])): float(row["score"]) for row in rows}
    if values.keys() != expected.keys() or len(values) != len(rows):
        raise ValueError("MaskNGly scores must match each labeled site exactly once.")
    scores = [(*key, expected[key], values[key]) for key in sorted(expected)]

    args.output.mkdir(parents=True, exist_ok=True)
    plot_results(args.output, scores)


if __name__ == "__main__":
    main()
