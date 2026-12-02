# Better to Initialize Better

This repository provides the implementation of **Better to Initialize Better** by Team .bib (Jinah Lee, Dohyun Bu, and Yujung Byun), a Learn2Design 2026 finalist selected to present at the NeurIPS 2026 workshop in Sydney. [NeurIPS poster session](https://neurips.cc/virtual/2026/loc/sydney/181067)


<p align="center">
  <a href="assets/L2D.pdf"><img src="assets/poster.png" alt="Better to Initialize Better poster" width="85%"></a>
</p>

*Build designs. Initialize adaptively. Boost performance.*

Two interferometers can have different numbers of parameters and still share mirrors, spaces, and optical settings. BIB transfers solved designs by component and property, measures them on the new topology, and spends the remaining budget refining promising starts. [Shared solver](bib/inference.py) · [Parameter transfer](bib/transfer.py) · [SLSQP portfolio](bib/portfolio.py)

### Table of Contents

1. [Installation](#installation)
2. [Build Design Bank](#build-design-bank)
3. [Inference](#inference)
4. [Benchmark](#benchmark)

## Installation

The competition environment used Python 3.13, double-precision JAX, and SciPy. For a CUDA 13 GPU, run the following commands.

```bash
git clone https://github.com/DohyunBu/BIB.git
cd BIB
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt "dfbench[cuda13]==0.3.3"
```

For CPU execution, install `requirements.txt` alone. The bundled bank is ready for inference.

## Build Design Bank

**Start from a design corpus.** Supply an HDF5 file in the Differometor-30k format. The builder scans the input for 3×3 designs with finite stored loss below 0.2, keeps the lowest-loss entry for each distinct topology, and uses up to eight of those entries as anchors. [Dataset format](https://github.com/artificial-scientist-lab/Learn2Design-2026/tree/1dc4d6e7d0ff656555f48bcf3c22a4d284779386/dataset)

```bash
python build_design_bank.py corpus --dataset /path/to/designs.h5 --output runs/bank.json.gz
```

To reproduce the poster's 134 public designs, use the original 29,650-entry dataset and the supplied training split. The CSV selects 26,618 rows by their positions in that dataset. A custom split uses the same `start,stop` columns with zero-based indices and an exclusive stop.

```bash
python build_design_bank.py corpus --dataset /path/to/dataset.h5 --train-ranges assets/train_ranges.csv --output runs/public.json.gz
```

**Generate and solve another topology.** Supply a seed for a fresh 3×3 topology, edit one interior cell of a bank design, or pass a known layout with `--topology`. Cells are numbered 1–9 in row-major order. Each command solves its target using the input bank and writes a new snapshot. A distinct topology enters the snapshot when its best feasible loss is below 0.2. An accepted design is available as a donor on the next call.

```bash
python build_design_bank.py extend --bank runs/public.json.gz --topology-seed 42 --seconds 900 --output runs/bank1.json.gz
python build_design_bank.py extend --bank runs/bank1.json.gz --parent 7636 --cell 1 --component D --seconds 900 --output runs/bank2.json.gz
```

The released bank contains the 134 corpus designs and 41 team solutions. The latter cover 29 public round targets, nine one-cell variants of Round 1 parents, and three freshly generated topologies. All 175 physical vectors and their ordered parameter maps come from the archived final candidate. For example, changing interior cell 2 from C to D in Round 1 design 9000010 produced child 9100018. The historical collection used several search budgets and one trust-region refinement. The released `extend` command calls the same `solve(objective, bank, seed)` function as inference. [Collection code](bib/collection.py) · [Released design bank](assets/design_bank.json.gz)

## Inference

Run on a new topology using the released bank. The default budget is four hours per topology, measured from the start of Objective logging and including candidate screening and JAX compilation. Use `--seconds` to set a shorter budget and `--seed` to control initialization and local restarts.

```bash
python inference.py --topology-seed 42 --seconds 3600 --output runs/seed42.json
python inference.py --topology GABFCDHBG-HLSLSLSLSLLS --bank runs/public.json.gz --output runs/target.json
```

| Stage | What happens on the target |
| --- | --- |
| Match, transfer and fill | Try each donor at 0°, 90°, 180°, and 270°. Copy a physical value when the target component and property match. A coupled parameter requires agreement across all members. Apply target bounds and fill missing coordinates from one shared fallback vector in logit space. |
| Screen and select | Evaluate 700 transferred proposals and nine anchors (eight public templates with their own fallback draws, plus one random start). Rank feasible candidates by loss, then infeasible ones by penalty. Select up to 15 donor-distinct proposals and the best anchor. |
| Race and refine | Give each of the 16 SLSQP runs up to 150 evaluations. Continue four at a time using their existing solver state. Parked runs, fresh candidates, and restarts refill the active slots as searches finish or stall. |
| Score | SLSQP minimizes sensitivity with three explicit power-limit inequalities. The reported result is the lowest finite, feasible whole loss observed within budget, including screening. |

Choose a new output path for each run. The output JSON includes the target topology, optimizer seed, paid evaluation count, best feasible loss, and corresponding bounded physical parameters in target order. A run that finishes before finding a feasible point writes `null` for the loss and parameters.

The same optimizer accepts a benchmark-provided Objective.

```python
from bib.inference import BIB

BIB().optimize(objective, random_seed=42)
```

## Benchmark


The poster compares random and corpus initialization with the same SLSQP solver on four unseen topologies, two seeds each, and a 30-minute budget. Corpus initialization achieved a lower final feasible loss in all eight pairs. On the ten Round 4 targets, Team .bib's one-hour mean feasible loss was at most −0.277, ahead of at least 95 of 109 opponents' official four-hour means. These measurements come from the competition implementation. [Poster](assets/L2D.pdf) · [Organizer's benchmark and results](https://github.com/artificial-scientist-lab/Learn2Design-2026)

The public corpus is distributed by Artificial Scientist Lab. Its license is included with the derived assets. [Corpus license](assets/CORPUS_LICENSE.txt)
