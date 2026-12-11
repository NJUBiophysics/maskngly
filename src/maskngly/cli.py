from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from unicodedata import normalize
from urllib.parse import quote

import numpy as np
from numpy.typing import NDArray

from .core import MAX_RESIDUES, InfluenceModel, read_fasta, site_score, window

INVALID_FILENAME_CHARACTERS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
WINDOWS_DEVICE_NAMES = {"CON", "PRN", "AUX", "NUL"} | {
    f"{prefix}{number}" for prefix in ("COM", "LPT") for number in "123456789¹²³"
}


def export_path(directory: Path, stem: str, suffix: str, used_names: set[str]) -> Path:
    stem = quote(stem, safe="")
    if stem.split(".", 1)[0].upper() in WINDOWS_DEVICE_NAMES:
        stem = f"_{stem}"
    name = f"{stem}{suffix}"
    number = 2
    while name.casefold() in used_names:
        name = f"{stem}~{number}{suffix}"
        number += 1
    used_names.add(name.casefold())
    return directory / name


def analyze(
    input_path: Path,
    output: Path,
    *,
    device: str = "cpu",
    batch_size: int = 8,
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
    matrix_names: set[str] = set()
    profile_names: set[str] = set()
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
            required_rows = sites | {site + 2 for site in sites}

            matrix = np.empty((length, length), np.float32) if save_npz else None
            indices = range(length) if save_npz else sorted(required_rows)
            score_rows: dict[int, NDArray[np.float32]] = {}
            for index, row in model.influence_rows(sequence, indices):
                if matrix is not None:
                    matrix[index] = row
                if index in required_rows:
                    score_rows[index] = (
                        matrix[index] if matrix is not None else row.copy()
                    )
            matrix_relative = ""
            if matrix is not None:
                stem = protein.identifier
                if length != len(protein.sequence):
                    stem = f"{stem}_{start}_{start + length - 1}"
                matrix_path = export_path(
                    artifacts / "matrices", stem, ".npz", matrix_names
                )
                matrix_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(matrix_path, matrix=matrix)
                matrix_relative = matrix_path.relative_to(output.parent).as_posix()
            for position in positions:
                site = position - start
                motif = protein.sequence[position - 1 : position + 2]
                score = site_score(score_rows, site)
                profile_relative = ""
                if save_png:
                    name = f"{protein.identifier}_{position}.png"
                    name_key = normalize("NFC", name.casefold())
                    if (
                        INVALID_FILENAME_CHARACTERS.search(name)
                        or name.split(".", 1)[0].upper() in WINDOWS_DEVICE_NAMES
                        or len(name.encode("utf-8")) > 255
                        or name_key in profile_names
                    ):
                        name = f"{len(rows) + 1:09d}.png"
                    else:
                        profile_names.add(name_key)
                    profile_path = artifacts / "profiles" / name
                    left = max(0, site - radius)
                    right = min(length, site + max(radius, 2) + 1)
                    plot_profile(
                        score_rows[site][left:right],
                        score_rows[site + 2][left:right],
                        position,
                        motif,
                        profile_path,
                        start + left,
                    )
                    profile_relative = profile_path.relative_to(
                        output.parent
                    ).as_posix()
                rows.append(
                    {
                        "protein_id": protein.identifier,
                        "position": position,
                        "motif": motif,
                        "score": score,
                        "prediction": int(score > threshold),
                        "png_path": profile_relative,
                        "npz_path": matrix_relative,
                    }
                )
    fields = [
        "protein_id",
        "position",
        "motif",
        "score",
        "prediction",
        "png_path",
        "npz_path",
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} site scores to {output}")


def plot_profile(
    n_row: NDArray[np.float32],
    partner_row: NDArray[np.float32],
    position: int,
    motif: str,
    output: Path,
    start: int,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError("Install the plot extra: uv sync --extra plot") from error
    x = np.arange(start, start + len(n_row))
    fig, axis = plt.subplots(figsize=(8, 4))
    for row, residue, color in (
        (n_row, position, "#276D91"),
        (partner_row, position + 2, "#B34634"),
    ):
        label = f"{motif[residue - position]}{residue}"
        axis.plot(x, row, color=color, label=f"Mask {label}")
        axis.axvline(residue, color=color, linestyle="--", linewidth=1)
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
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--radius", type=int, default=50)
    args = parser.parse_args()
    try:
        analyze(
            args.input,
            args.output,
            device=args.device,
            batch_size=args.batch_size,
            threshold=args.threshold,
            save_npz=args.save_npz,
            save_png=args.save_png,
            radius=args.radius,
        )
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
