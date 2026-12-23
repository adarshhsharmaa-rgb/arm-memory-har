# Activity recognition on ARM Cortex-M4

Can a wearable keep recognizing movement when unsent readings compete with its neural network for memory? This project studies a monitor that shares 16 KiB between a queue and the temporary arrays used for one classification.

## Prepare the recordings

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). Install the locked CPU dependencies with `uv sync --locked`. Download the [original UCI HAR archive](https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip) and save the outer ZIP as `data/raw/uci240.zip`. Keep it zipped.

```sh
uv run armhar prepare
uv run pytest -q
```

The command checks the pinned archive, shapes, labels, participant split and duplicate windows. It saves a manifest and three local arrays under `data/processed/uci/`. Tests use synthetic examples and add an archive check when the download is present.

Each window contains 128 time steps at 50 Hz. At each step we use three axes of total acceleration and three axes of angular velocity. The next window begins 64 time steps later. A signed byte per reading makes the prepared input 768 bytes. Its storage is separate from the shared pool.

| Development role | People | Windows | Purpose |
| --- | ---: | ---: | --- |
| Fit | 14 | 4,694 | Learn the six normalization scales and train weights |
| Stop | 3 | 1,173 | Choose when to stop training |
| Route | 4 | 1,485 | Compare networks and select a policy |

The other nine participants remain outside development. Their 2,947 windows are checked for structure and split integrity, then discarded by the preparation command. No test scores are computed.

## Train a classifier

```sh
uv run armhar overfit
uv run armhar train --width XS --seed 17 --smoke
uv run armhar train --width XS --seed 17
```

The first command checks whether learning works on 32 windows and discards the weights. The second exercises one epoch and checkpoint export in `runs/smoke/`. Only the third performs normal training, under `runs/development/`. Each invocation receives a fresh attempt folder. Inspect `history.json` for class recall and per-person scores, `best.pt` for the selected weights and `complete.json` for their checksum. Use only checkpoints you created or trust.

The network scans time separately on each axis, mixes channels, halves the time resolution, adds a residual connection and averages the 64 output positions. Its final six numbers are class scores. The largest score picks the activity. The four widths (XS, S, M, L) use the same operations with different numbers of channels.

Checkpoint selection averages F1 over the activities each participant performed, then averages those participant scores. Rejected windows count as missed predictions. A development score helps select a model and does not estimate performance on unseen test subjects.

## Sources

- Base study: R. Groh et al., [EdgeVolution](https://doi.org/10.1038/s44172-026-00708-2). This project adapts its hardware-constrained model selection question to varying memory availability during inference.
- J. Reyes-Ortiz et al., [Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K), UCI Machine Learning Repository, 2013, CC BY 4.0. The local transform selects six sensor channels, standardizes them using the fit participants, clips values at six standard deviations and produces signed 8-bit inputs.
