# MaskNGly

MaskNGly measures ESM-2 embedding changes after masking individual residues and scores N-X-S/T candidate sites.

## Setup

### System requirements

This package have been tested on following software and hardware environment:

1. OS: Ubuntu 24.04.5 LTS x86_64, kernel: 6.8.0-147-generic, GPU: NVIDIA GeForce RTX 3060 12G with Driver Version: 595.99.02 CUDA Version: 13.2
2. OS: macOS 27.3 arm64, kernel: Darwin 27.3.0, CPU: Apple M4 Pro with 14 cores (10 performance + 4 efficiency), RAM: 48 GB.

Package versions we used for tests are recorded in `uv.lock`, following the instructions below should give you exactly the same versions we used.

| Software     | Installed version          |
| ------------ | -------------------------- |
| Python       | `3.12.12`                  |
| MaskNGly     | `0.1.0` — commit `32140b4` |
| fair-esm     | `2.0.0`                    |
| PyTorch      | `2.14.0`                   |
| NumPy        | `2.5.3`                    |
| Matplotlib   | `3.11.2`                   |
| scikit-learn | `1.9.1`                    |
| SciPy        | `1.18.1`                   |
| tqdm         | `4.70.1`                   |

### Setup guide

If `uv` is not installed, run `curl -LsSf https://astral.sh/uv/install.sh | sh` on macOS/Linux; see the [installation guide](https://docs.astral.sh/uv/getting-started/installation/) for other platforms.

Requires Python 3.11 or 3.12. The `esm2_t33_650M_UR50D` weights are downloaded on first use. Use `--device cuda` when CUDA is available.

```bash
# Clone the repo
git clone https://github.com/NJUBiophysics/maskngly.git
cd maskngly
```

```bash
# Prepare the environment
uv sync --extra inference --extra plot
```

Software installation should take less than 5 minutes depending on network.

## Usage

The example contains the 193-residue human erythropoietin precursor ([UniProt P01588](https://www.uniprot.org/uniprotkb/P01588/entry), sequence version 1). Candidate sites are detected at positions 51, 65, and 110.

```bash
uv run maskngly --input examples/P01588.fasta --output outputs/scores.csv
```

CSV-only runs compute the mask rows needed for scoring. Use `--save-png` to
export a profile for each candidate site. Use `--save-npz` to compute and export full
co-evolutionary coupling matrices.

```bash
uv run maskngly --input examples/P01588.fasta --output outputs/scores.csv --save-npz --save-png
```

Matrices are saved under `outputs/scores/matrices/` as `P01588.npz` for a full-length sequence or `PROTEIN_START_END.npz` for a cropped window. Window coordinates are 1-based and inclusive. Each archive stores the array under the `matrix` key. Sites in the same window share one matrix file.

Profiles under `outputs/scores/profiles/` use `PROTEIN_POSITION.png` names such as `P01588_51.png`. If the filename is invalid, the profile uses the nine-digit data row number from the CSV, such as `000000002.png` for the second site. The CSV records the generated path in `png_path`. Profiles show both mask responses with dashed lines at the two masked residues. Use `--radius` to set the profile span (default: 50 residues).

This demo takes 28.30 seconds wall time on a M4 Pro MacBook CPU for inference. ESM weights are downloaded when running inference for the first time, it's about 2.5G so actual run time depends mainly on network situation.

**Expected outputs (csv)**

```csv
protein_id,position,motif,score,prediction,png_path,npz_path
P01588,51,NIT,0.7497142055541952,1,scores/profiles/P01588_51.png,scores/matrices/P01588.npz
P01588,65,NIT,0.8002413310333022,1,scores/profiles/P01588_65.png,scores/matrices/P01588.npz
P01588,110,NSS,0.761004865831505,1,scores/profiles/P01588_110.png,scores/matrices/P01588.npz
```

FASTA identifiers are the first whitespace-delimited token after `>` and are preserved exactly in the CSV `protein_id` column, including punctuation. Headers may specify candidate N positions as `Sites: 51,65,110`; otherwise N-X-S/T sites are detected automatically. Sequences over 1,022 residues use a model-sized window around each candidate site.

Sequences containing unsupported residues, including `X`, are skipped with a warning. Analysis continues with valid sequences; the command exits with an error if none remain.

Each site score averages the response at N when S/T is masked and the response
at S/T when N is masked. Each response is min–max normalized across its full
mask row. Scores above `--threshold` (default 0.5) are predicted positive.
`--batch-size` defaults to 8, and `--device` defaults to `cpu`.

Run `uv run maskngly --help` for all options and `uv build` to build distribution archives.

## Test set

Run MaskNGly on the human N-GlyDE independent test set. Use `--device cpu` for CPU inference.

```bash
uv run --extra inference --extra plot --group test python examples/test_set/run_test.py \
  --input examples/test_set/nglyde_test.fasta \
  --output outputs/test_set \
  --device cuda
```

The script writes `score_distribution.png` and `roc_curve.png`.

## Citation

If you use MaskNGly, please cite the bioRxiv preprint.

Xiao Zhou, Xingyue Guan, Yao Zhou, Jie Wang, Zhiyu Peng, Weitong Ren, Wei Wang,
Ran Xie, and Wenfei Li. Omics-scale decoding of protein _N_-glycosylation using
protein language model embeddings. bioRxiv 2026.11.02.763593.
[DOI 10.64898/2026.11.02.763593](https://doi.org/10.64898/2026.11.02.763593)

```bibtex
@article{Zhou2026.11.02.763593,
  author = {Zhou, Xiao and Guan, Xingyue and Zhou, Yao and Wang, Jie
            and Peng, Zhiyu and Ren, Weitong and Wang, Wei and Xie, Ran
            and Li, Wenfei},
  title = {Omics-scale decoding of protein {N}-glycosylation using protein language model embeddings},
  journal = {bioRxiv},
  year = {2026},
  elocation-id = {2026.11.02.763593},
  doi = {10.64898/2026.11.02.763593},
  url = {https://doi.org/10.64898/2026.11.02.763593}
}
```
