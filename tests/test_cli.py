import csv
import io
import tempfile
import unittest
from collections.abc import Callable, Iterator, Sequence
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import call, patch

import numpy as np
from numpy.typing import NDArray

from maskngly.cli import analyze, main


def matrix_rows(
    matrix: NDArray[np.float32],
) -> Callable[[str, Sequence[int]], Iterator[tuple[int, NDArray[np.float32]]]]:
    def requested_rows(
        _sequence: str, indices: Sequence[int]
    ) -> Iterator[tuple[int, NDArray[np.float32]]]:
        return ((index, matrix[index]) for index in indices)

    return requested_rows


class AnalysisTests(unittest.TestCase):
    def test_unsupported_sequences_are_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fasta = root / "proteins.fasta"
            fasta.write_text(
                ">unknown_first\nANxTAA\n"
                ">valid_first\nANVTAA\n"
                ">ambiguous\nANBZAA\n"
                ">valid_last\nnataaa\n"
                ">unknown_last\nANXTAA\n"
            )
            stderr = io.StringIO()
            with patch("maskngly.cli.InfluenceModel") as model, redirect_stderr(stderr):
                model.return_value.influence_rows.side_effect = matrix_rows(
                    np.zeros((6, 6), dtype=np.float32)
                )
                analyze(fasta, root / "scores.csv")
                self.assertEqual(
                    model.return_value.influence_rows.call_args_list,
                    [call("ANVTAA", [3]), call("NATAAA", [2])],
                )
            with (root / "scores.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(
                [row["protein_id"] for row in rows], ["valid_first", "valid_last"]
            )
            warnings = stderr.getvalue()
            for identifier in ("unknown_first", "ambiguous", "unknown_last"):
                self.assertIn(f"warning: skipping protein '{identifier}'", warnings)
            self.assertIn("unsupported residues ['X']", warnings)
            self.assertIn("unsupported residues ['B', 'Z']", warnings)

    def test_all_unsupported_sequences_exit_before_inference(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fasta = root / "proteins.fasta"
            fasta.write_text(">unknown\nANxTAA\n>ambiguous\nANBTAA\n")
            output = root / "scores.csv"
            stderr = io.StringIO()
            with (
                patch("maskngly.cli.InfluenceModel") as model,
                patch(
                    "sys.argv",
                    ["maskngly", "--input", str(fasta), "--output", str(output)],
                ),
                redirect_stderr(stderr),
                self.assertRaises(SystemExit) as exit_result,
            ):
                main()
            self.assertEqual(exit_result.exception.code, 1)
            model.assert_not_called()
            self.assertFalse(output.exists())
            self.assertEqual(stderr.getvalue().count("warning: skipping protein"), 2)
            self.assertIn("no valid protein sequences", stderr.getvalue())

    def test_csv_and_optional_exports(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fasta = root / "proteins.fasta"
            fasta.write_text(">example Sites: 2,7\nANVTAANVTAA\n")
            matrix = np.zeros((11, 11), dtype=np.float32)
            matrix[3, 1] = 10
            matrix[8, 1] = 10
            matrix[1, 3] = 5
            matrix[6, 8] = 10
            matrix[2, 1] = 4
            matrix[1, 2] = 3
            with patch("maskngly.cli.InfluenceModel") as model:
                influence_rows = model.return_value.influence_rows
                influence_rows.side_effect = matrix_rows(matrix)
                analyze(fasta, root / "scores.csv")
                influence_rows.assert_called_once_with("ANVTAANVTAA", [3, 8])
                self.assertFalse((root / "scores").exists())
                with (root / "scores.csv").open() as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual([row["score"] for row in rows], ["1.0", "0.0"])
                self.assertTrue(
                    all(row["png_path"] == row["npz_path"] == "" for row in rows)
                )
                analyze(fasta, root / "paired.csv", mode="paired")
                influence_rows.assert_called_with("ANVTAANVTAA", [1, 3, 6, 8])
                with (root / "paired.csv").open() as handle:
                    paired_rows = list(csv.DictReader(handle))
                self.assertEqual([row["score"] for row in paired_rows], ["1.0", "0.5"])
                with patch("maskngly.cli.plot_profile") as plot:
                    analyze(fasta, root / "plots.csv", save_png=True, radius=1)
                    influence_rows.assert_called_with(
                        "ANVTAANVTAA", [0, 1, 2, 3, 5, 6, 7, 8]
                    )
                    for site, plot_call in zip(
                        (1, 6), plot.call_args_list, strict=True
                    ):
                        row, column, position, _, start = plot_call.args
                        np.testing.assert_array_equal(
                            row, matrix[site, site - 1 : site + 2]
                        )
                        np.testing.assert_array_equal(
                            column, matrix[site - 1 : site + 2, site]
                        )
                        self.assertEqual((position, start), (site + 1, site))
                self.assertFalse((root / "plots/matrices").exists())
                analyze(
                    fasta,
                    root / "scores.csv",
                    mode="paired",
                    save_npz=True,
                    save_png=True,
                )
                influence_rows.assert_called_with("ANVTAANVTAA", range(11))
            with np.load(root / "scores/matrices/000000001.npz") as archive:
                np.testing.assert_array_equal(archive["matrix"], matrix)
            for number in (1, 2):
                self.assertTrue((root / f"scores/profiles/{number:09d}.png").exists())
            with (root / "scores.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(
                [row["score"] for row in rows], [row["score"] for row in paired_rows]
            )
            self.assertEqual(
                [row["npz_path"] for row in rows],
                ["scores/matrices/000000001.npz"] * 2,
            )
            self.assertEqual(
                [row["png_path"] for row in rows],
                [f"scores/profiles/{number:09d}.png" for number in (1, 2)],
            )

    def test_long_sequence_positions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fasta = root / "proteins.fasta"
            fasta.write_text(">long Sites: 1090\n" + "A" * 1100 + "\n")
            matrix = np.zeros((1022, 1022), dtype=np.float32)
            # Window begins at protein position 79; N maps to local position 1012.
            matrix[1013, 1011] = 10
            output = root / "scores.csv"
            with (
                patch("maskngly.cli.InfluenceModel") as model,
                patch(
                    "sys.argv",
                    [
                        "maskngly",
                        "--input",
                        str(fasta),
                        "--output",
                        str(output),
                        "--save-npz",
                    ],
                ),
            ):
                model.return_value.influence_rows.side_effect = matrix_rows(matrix)
                main()
            with output.open() as handle:
                row = next(csv.DictReader(handle))
            self.assertEqual(
                (row["position"], row["window_start"], row["score"]),
                ("1090", "79", "1.0"),
            )
            self.assertEqual(row["npz_path"], "scores/matrices/000000001.npz")
            self.assertTrue((root / row["npz_path"]).exists())

    def test_punctuated_identifiers_and_numeric_exports(self) -> None:
        identifiers = (
            "PHI_I1CCV9_PHI:4843_Fob2",
            "PHI:11037_NRPS14_(VM1G_03342)",
            "../../PHI:123/[a+b]<c>",
            "PHI|123",
            "PHI_123",
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fasta = root / "proteins.fasta"
            fasta.write_text("".join(f">{name}\nANVTAA\n" for name in identifiers))
            output = root / "results" / "my-analysis.csv"
            matrix = np.arange(36, dtype=np.float32).reshape(6, 6)
            with patch("maskngly.cli.InfluenceModel") as model:
                model.return_value.influence_rows.side_effect = matrix_rows(matrix)
                analyze(fasta, output, save_npz=True, save_png=True)
            with output.open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([row["protein_id"] for row in rows], list(identifiers))
            for number, row in enumerate(rows, 1):
                self.assertEqual(
                    row["npz_path"], f"my-analysis/matrices/{number:09d}.npz"
                )
                self.assertEqual(
                    row["png_path"], f"my-analysis/profiles/{number:09d}.png"
                )
                with np.load(output.parent / row["npz_path"]) as archive:
                    np.testing.assert_array_equal(archive["matrix"], matrix)
                self.assertTrue((output.parent / row["png_path"]).exists())

    def test_empty_identifier_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fasta = root / "proteins.fasta"
            fasta.write_text(">\nANVTAA\n")
            with self.assertRaisesRegex(ValueError, "no protein identifier"):
                analyze(fasta, root / "scores.csv")


if __name__ == "__main__":
    unittest.main()
