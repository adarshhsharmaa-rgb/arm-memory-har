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

## Pack weights

```sh
uv run armhar export --width XS --seed 17 --smoke --mask I8
uv run armhar export --width XS --seed 17 --smoke --mask MIX
```

Omit `--smoke` to use a full run. The exporter checks the checkpoint and dataset fingerprints. It combines each convolution with its batch normalization, then represents each output channel's weights with a separate scale. I8 uses eight bits everywhere. LOW uses four bits at pw2, rpw and fc1. MIX ranks those three layers by the entropy of their activations on fit windows, then gives them four, six and eight bits in ascending order. This is a proposed assignment rule. Its accuracy needs to be measured.

Each attempt has a `profile.json` with offsets, scratch estimates, stop scores and saturation counts. `model.bin` contains a 16-byte header, eight 16-byte descriptors and aligned arrays of packed weights, signed biases and scaling multipliers. Signed weights occupy consecutive low bits first. A 32-bit FNV-1a checksum catches accidental changes to the payload. Only use trusted models.

A score is an integer in units of 1/256. Other activations use units of 6/127. Multiply in a wide integer, add the residual in the same units before rounding, round halves away from zero and clamp. The exporter reloads the exact bytes it wrote and saves input windows, expected layer tensors and scores in `vectors.npz` and `vectors.bin` for independent C checks. All generated data stays local.

## Run C on a host and an emulated Cortex-M4

Generate the local sample files on the Python side. These examples use random weights and artificial inputs so they can run without a UCI download.

```sh
uv run python tools/fixture.py
```

Run the following in Linux or Ubuntu under WSL from the repository root. The build uses GNU Make, GCC with AddressSanitizer and UndefinedBehaviorSanitizer, Python 3, the GNU Arm Embedded toolchain and QEMU with the MPS2 AN386 machine.

```sh
make host-all
make qemu-smoke MODEL=build/fixtures/M-MIX CASES=16
```

For trained weights set `MODEL` to the attempt folder printed by the export command.

```sh
make host-test qemu-smoke MODEL=runs/smoke/XS-17/ptq-I8/attempt-0001 CASES=128
```

The host harness checks each intermediate integer and all final scores against the exported records. The ARM smoke build embeds the requested cases and checks every score after boot. Its map includes the test examples, so measure a deployment separately. Only run a trusted image with semihosting enabled.

`firmware/format.c` checks the packed file before any inference. `firmware/inference.c` uses one caller-provided aligned workspace. The two-buffer reference alternates between equally sized arrays. The linker limits the application to 128 KiB of flash, 128 KiB of RAM and a 10 KiB model region. There is no heap. Results in QEMU demonstrate functional parity. Board timing, current and energy need physical measurements.

## How much temporary RAM does one window need?

| Model | Two buffers | Stream | Compact | Recompute | MACs for compact → recompute |
| --- | ---: | ---: | ---: | ---: | ---: |
| XS | 2,048 B | 192 B | 160 B | 144 B | 40,896 → 55,638 |
| S | 4,096 B | 288 B | 240 B | 192 B | 88,256 → 112,070 |
| M | 6,144 B | 384 B | 320 B | 224 B | 152,000 → 184,886 |
| L | 8,192 B | 544 B | 448 B | 320 B | 295,360 → 337,318 |

Each row runs the same weights and produces identical scores. Stream retains the last five intermediate rows and three skip rows. Compact also stores each sum in two bytes because 64 × 127 fits. Recompute keeps five six-channel rows and regenerates the next layer as necessary. That saves space but calculates 189 extra rows. MACs count convolutions and linear layers, including padding positions.

For example, M uses compact at 320 bytes and recomputes at 256 bytes. Below 224 bytes M cannot run. A caller can select a narrower network if one is stored. The lease in `firmware/lease.c` grants a single aligned span and rejects a simultaneous request. Diagnostic builds checksum all bytes outside the lease. A damaged guard locks the pool.

These are workspace sizes within the shared 16 KiB pool. A board still needs the pool, input, stack, guards and other state. Using less temporary storage leaves more of the pool available to another task.

## Simulate a competing sensor logger

```sh
uv run python -m armhar.logger
```

This software experiment needs no model or labels. A simulated logger receives one 16-byte record every 20 ms. When enabled, the serial link starts sending up to 12 records every 100 ms. Each record occupies its slot until transmission completes. The FIFO grows down from the top of the pool in 256-byte pages. The classifier can use the contiguous space left at the bottom.

The simulator holds off transmissions for 0, 12, 19 or 20 seconds each minute. It runs five starting phases per condition, discards the first minute and samples 1,024 grants per phase, one every 1.28 s. Each trace in `runs/logger` records arrivals, queue occupancy, in-flight frames, grants and sequence-checked deliveries. The manifest also reports delay and total bytes moved during compaction. Copy time, interrupt jitter and processor contention are unmeasured. These traces describe an engineered load and cannot establish how often a wearable runs short of memory.

## Train the development grid

```sh
uv run armhar grid --seeds 17 --widths XS
uv run armhar grid
```

The first invocation runs a single pilot. The second fills in the remaining widths and random seeds (17, 43, 97). A complete run creates 12 floating-point fits, 36 direct exports and 36 quantization-aware fine-tunes. Rerunning checks the fingerprints of completed stages and starts a fresh attempt for any incomplete stage. One ledger per width and seed is saved under `runs/development`. Keep this directory when resuming. The command also fits majority and logistic regression baselines for the stop group.

Direct post-training quantization (PTQ) compresses weights once. Quantization-aware training (QAT) lets the network adapt to rounding for up to 20 more epochs using the original scales. A rounded number has a zero derivative almost everywhere, so the training pass uses a straight-through gradient inside the clipping range. The integer engine chooses the best epoch on the stop group. Check `profile.json` for the measured changes, including saturation and disagreement with floating point.

## Compare decisions on the development participants

```sh
uv run python -m armhar.logger
uv run armhar compare --seeds 17
```

Run the grid first for every requested seed. Omit the seed option to run all three. For one seed there are twelve weight sets. Choosing up to three, with at most one precision per width, gives 12 singletons, 54 pairs and 108 triples. The search checks the complete model storage estimate, full coverage on the five development traces and a mean cap of 185,000 MACs per request. Equal scores prefer less work and then smaller estimated banks. Confirm final occupancy with the linker.

The selector counts how often each sensor falls in each of sixteen value ranges. It summarizes their spread with entropy and chooses thresholds using only the fit group. To score each route participant it learns per-model success rates from the other three participants. Sparse groups are pulled toward the overall success rate. Eight penalties trade that rate against the cost of computation. A lookup table stores the winning model and execution schedule for each memory interval and entropy group.

`runs/comparison/<seed>/results.json` reports out-of-fold (OOF) scores used for selection, refitted tables used for replay, infeasible methods and the effect of allowing the fixed model 0–512 additional contiguous bytes. The route group is used for model selection. Results remain exploratory. The official test group stays outside this workflow.

## Link a policy and check its decisions

```sh
uv run armhar package --seeds 17
```

Then run the following in Ubuntu. The default bank is `runs/comparison/17/joint`. Set `BANK=runs/comparison/17/memory` to check another bank or `BANK=build/test-bank` for the synthetic two-model diagnostic.

```sh
make dispatch
make stress
make qemu-replay CASES=128 STEPS=10000
make application
python3 tools/verify_native.py 17
```

The host replays the route group on five traces and checks 128 additional boundary requests first. The stress target adds 100,000 randomized allocation, contention and selection checks. QEMU cycles through a bounded set of examples until it completes the requested number of successful calls. It also checks explicit refusals. The verification script runs the four schedules independently on 128 fit windows per trained profile.

`build/application.elf` and `build/application.bin` target the emulated MPS2 AN386 memory map. The application omits test records and semihosting. Its debugger mailbox accepts a prepared window and a byte grant. Wait for ready to equal 1 and request to equal done, write the 768 input bytes and grant, then increment request. Read the decision when done catches up. The map charges both the mailbox and the private copy of its input. This is a debugger interface. A physical board requires its own startup, peripheral and capture port.

## Open the local replay

Double-click `tools/replay.cmd` on Windows. From a terminal on other systems, run `uv run streamlit run app/replay.py --server.address 127.0.0.1`. The app needs a completed comparison and package for at least one seed. All sensor windows and predictions are read locally.

The dashboard and exports use the following activity names. The model keeps the original UCI class order.

| Model index | Activity | Category |
| ---: | --- | --- |
| 0 | Level Walking | Locomotion |
| 1 | Stair Ascent | Locomotion |
| 2 | Stair Descent | Locomotion |
| 3 | Seated Posture | Static posture |
| 4 | Standing Posture | Static posture |
| 5 | Recumbent Posture | Static posture |

Recumbent Posture covers lying down in any orientation. The confusion matrix uses a separate **Rejected** column for requests that exceed the available memory. The CSV records these as `NO_FIT`.

1. Pick a participant and press **Play participant windows**. Each step advances 64 samples. The two plots show the same interval of acceleration and rotation.
2. Choose **Manual**. Try zero bytes to see a refusal. Compare one byte below a listed threshold with the exact threshold to see when a choice becomes safe.
3. Choose **Logger** for the simulated queue, **Burst** for a controlled stress pattern or **Steady** for the full pool. The fixed comparator receives the same grants.
4. Use the tabs for the confusion matrix, memory offsets, development selection scores and CSV or JSON downloads. Live controls query cached integer predictions with the refitted rule. The development comparison tab shows out-of-fold selection scores across all four participants.

After all three seeds are packaged, `uv run python tools/results.py` writes a local development table and a list of profiles whose fingerprints match host and ARM verification records. Keep these results separate from physical board measurements.

## Sources

- Base study: R. Groh et al., [EdgeVolution](https://doi.org/10.1038/s44172-026-00708-2). This project adapts its hardware-constrained model selection question to varying memory availability during inference.
- J. Reyes-Ortiz et al., [Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K), UCI Machine Learning Repository, 2013, CC BY 4.0. The local transform selects six sensor channels, standardizes them using the fit participants, clips values at six standard deviations and produces signed 8-bit inputs.
