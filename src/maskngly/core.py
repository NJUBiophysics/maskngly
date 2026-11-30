from __future__ import annotations

import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

MAX_RESIDUES = 1022
AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")


@dataclass(frozen=True)
class Protein:
    identifier: str
    sequence: str
    sites: tuple[int, ...]


def candidate_sites(sequence: str) -> tuple[int, ...]:
    return tuple(
        index + 1
        for index in range(len(sequence) - 2)
        if sequence[index] == "N"
        and sequence[index + 1] != "P"
        and sequence[index + 2] in {"S", "T"}
    )


def read_fasta(path: Path) -> Iterator[Protein]:
    identifier: str | None = None
    sites: tuple[int, ...] | None = None
    parts: list[str] = []
    with path.open(encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if identifier is not None:
                    if (
                        protein := _protein(identifier, "".join(parts), sites)
                    ) is not None:
                        yield protein
                header = line[1:]
                name, separator, site_text = header.partition("Sites:")
                names = name.strip().split()
                identifier = names[0] if names else ""
                sites = (
                    tuple(
                        int(value.strip())
                        for value in site_text.split(",")
                        if value.strip()
                    )
                    if separator
                    else None
                )
                parts = []
            elif identifier is None:
                raise ValueError("FASTA sequence appears before a header")
            else:
                parts.append(line)
    if identifier is not None:
        if (protein := _protein(identifier, "".join(parts), sites)) is not None:
            yield protein


def _protein(
    identifier: str, sequence: str, sites: tuple[int, ...] | None
) -> Protein | None:
    sequence = sequence.upper()
    invalid = sorted(set(sequence) - AMINO_ACIDS)
    if not identifier:
        raise ValueError("FASTA header contains no protein identifier")
    if invalid:
        print(
            f"warning: skipping protein {identifier!r}: unsupported residues {invalid}",
            file=sys.stderr,
            flush=True,
        )
        return None
    if len(sequence) < 3:
        raise ValueError(f"Invalid protein {identifier!r}: fewer than 3 residues")
    selected = candidate_sites(sequence) if sites is None else sites
    if any(position < 1 or position + 2 > len(sequence) for position in selected):
        raise ValueError(f"Invalid site position for {identifier}")
    return Protein(identifier, sequence, selected)


def window(sequence: str, position: int) -> tuple[int, str]:
    """Return 1-based start and a model-sized window containing N and its +2 partner."""
    if len(sequence) <= MAX_RESIDUES:
        return 1, sequence
    start = max(0, min(position - 1 - MAX_RESIDUES // 2, len(sequence) - MAX_RESIDUES))
    return start + 1, sequence[start : start + MAX_RESIDUES]


def minmax(row: NDArray[np.floating]) -> NDArray[np.float64]:
    minimum = float(np.min(row))
    span = float(np.max(row)) - minimum
    if not np.isfinite(span) or span <= 0:
        return np.zeros(len(row), dtype=np.float64)
    return (row.astype(np.float64) - minimum) / span


def site_score(
    rows: Mapping[int, NDArray[np.float32]], index: int, *, paired: bool
) -> float:
    """Score a zero-based N index using rows keyed by zero-based mask position."""
    partner = index + 2
    st_at_n = float(minmax(rows[partner])[index])
    if paired:
        return (st_at_n + float(minmax(rows[index])[partner])) / 2
    return st_at_n


class InfluenceModel:
    """Keep one ESM-2 model loaded while evaluating masked sequences."""

    def __init__(self, device: str, batch_size: int) -> None:
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        try:
            import esm
            import torch
        except ImportError as error:
            raise RuntimeError(
                "Install the inference extra: uv sync --extra inference"
            ) from error
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("CUDA requested but not available")
        model_name = "esm2_t33_650M_UR50D"
        base_url = "https://dl.fbaipublicfiles.com/fair-esm"
        model_data = torch.hub.load_state_dict_from_url(
            f"{base_url}/models/{model_name}.pt", map_location="cpu", progress=True
        )
        regression_data = torch.hub.load_state_dict_from_url(
            f"{base_url}/regression/{model_name}-contact-regression.pt",
            map_location="cpu",
            progress=True,
        )
        model, alphabet = esm.pretrained.load_model_and_alphabet_core(
            model_name, model_data, regression_data
        )
        self.model = model.eval().to(device)
        self.convert = alphabet.get_batch_converter()
        self.torch = torch
        self.device = device
        self.batch_size = batch_size

    def _embed(self, sequences: list[str], length: int) -> NDArray[np.float32]:
        _, _, tokens = self.convert(
            [(str(i), value) for i, value in enumerate(sequences)]
        )
        with self.torch.inference_mode():
            result = self.model(
                tokens.to(self.device), repr_layers=[33], return_contacts=False
            )
        return result["representations"][33][:, 1 : length + 1].float().cpu().numpy()

    def influence_rows(
        self, sequence: str, indices: Sequence[int]
    ) -> Iterator[tuple[int, NDArray[np.float32]]]:
        """Yield distance rows for the requested zero-based mask positions."""
        if not indices:
            return
        length = len(sequence)
        baseline = self._embed([sequence], length)[0]
        for start in range(0, len(indices), self.batch_size):
            batch = indices[start : start + self.batch_size]
            masked = [f"{sequence[:i]}<mask>{sequence[i + 1 :]}" for i in batch]
            distances = np.linalg.norm(
                self._embed(masked, length) - baseline[None, :, :], axis=2
            )
            yield from zip(batch, distances, strict=True)
