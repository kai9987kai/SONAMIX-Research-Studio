# SONAMIX Lab

An opt-in recurrent add-on for two frozen language models. The host processes isolated events one at a time; an eight-value GRU state carries information between calls. At the query, the adapter adds a small learned correction at the final transformer block. Leaving the hook off runs the ordinary model. This is a local research prototype, not a self-installing module or a plug-in for hosted APIs.

## Open SONAMIX Studio

After installing the dependencies below, start the local browser GUI.

```sh
python studio.py --open --model-dir PATH
```

The studio serves [http://127.0.0.1:8788/](http://127.0.0.1:8788/). Use `--port` for another port and omit `--model-dir` to let the live modes load the pinned Hugging Face revisions. The saved reports and pair previews load before any host model is needed.

- **Stream Lab** plays either half of a held-out pair and shows each predicted write and the three carried slot values. Run a live pair to compare the learned gate and forced writes with the same checkpoint. Omit any selected event from both streams to test its effect. Export JSON to keep the event-level results, choices, and audit hashes.
- **Benchmarks** compares complete pairs, controls, and diagnostics across all four packaged protocols. Download the original reports from the results view.
- **Classic Demo** runs both hosts with the three original adapter modes or explicit one-bit calibration. It displays the two candidate logits with the hook off and on.

## Run it

Use Python 3.12 and a PyTorch CPU build. On Windows/Linux x86-64, create and activate a fresh virtual environment, then:

```sh
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest -v
python demo.py --calibrate --direction right
python demo.py --normalized --direction left
python sonamix.py --out replay-smol
python sonamix.py --second --out replay-both
python sonamix.py --second --cue-write-only --out replay-controlled
python sonamix.py --second --cue-write-only --normalize --out replay-normalized
```

The calibration demo uses an explicit one-bit rule to confirm that the hook can change both choices. Use the demo without `--calibrate` for the included learned checkpoints. Full host model files are not included. The first run downloads [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct); the two-host run adds [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). Both model cards list Apache-2.0. The upstream models are separate from the small adapter files. For offline runs after setup, pass `--model-dir PATH` with local Transformers snapshots in `PATH/smol/` and `PATH/qwen/`. Use exact revisions listed in `sonamix.py`; the report includes a digest of loaded host weights. CPU-only is the tested path. This project does not claim a Windows-on-ARM run.

Use `python demo.py --normalized --direction right` for the other cue and `python demo.py --normalized --host qwen` to try the transferred module. To test another checkpoint, pass `--weights PATH`. The demo defaults to the controlled mode; use `--ungated` to try the harder all-events mode. It prints a **forced choice** between two tokens; it does not generate chat answers. Training commands write to the requested output directory.

## Original protocols

1. **All events:** every passage, including distractors, updates the carry state. This is the harder test.
2. **Controlled cue write:** a trusted caller marks the first event as a write opportunity; the cue block ends with the direction word and no distractor can overwrite state. This follow-up uses new cue templates and held-out draw seed 321. It tests a narrower capability and is not a score for the all-events protocol.
3. **Normalized follow-up:** same controlled protocol with layer-normalized features and a smaller learning rate; new held-out cue templates and seed 441. It is an exploratory follow-up, not a clean comparison of normalization alone.

## What the experiment measures

- A labelled route cue appears once, followed by unrelated messages. The final prompt is identical across each left/right pair. Independent host forwards use no KV cache or old text. Only the recurrent adapter carries the clue between calls.
- The test uses new cue, distractor and prompt templates and twice as many distractors as the training split. It is a narrow synthetic task; success on it does not establish general reasoning or long-context ability. Reported pair scores require getting both halves right.
- Compare the shortened-context host, the full-context host, a privileged baseline that reinserts the true clue, and a perfect one-bit oracle. A no-cue adapter control removes the first event. The oracle controls are upper-bound references, not trained peers.
- For transfer, freeze the learned SmolLM2 GRU and fit new Qwen read/write projections. Compare with a frozen random GRU (same trainable size) and a fully trained fresh adapter (same total size). All Qwen arms use the same target data and optimization steps. The source training cost is additional, not free. Curves are taken at fixed steps and no checkpoint is selected from the test set.
- After training, compare a real last-block hook against cached activation scores on eight held-out inputs per arm/seed, verify streamed state updates against batched computation and check exact unhooked outputs. Hash host tensors before and after. The adapter weights and small carried state are **not** the RAM footprint of the host, PyTorch or the benchmark caches.

See `results/report.json` , `controlled/report.json` and `normalized/report.json` for individual seed results, saved model hashes and controls. Read `VERDICT.md` before interpreting transfer. The training uses no user data and never modifies the upstream model files.

## Selective streaming memory

The write-or-ignore benchmark tests three named route records. Each event arrives in isolation. A learned decoder predicts which slot to write, the direction to store, and whether the record is signed. Evaluation changes exactly one signed record per pair and appends unrelated writes and misleading drafts in the longer condition. The benchmark includes a matched always-write adapter, a GRU, a forced-write ablation of the same selective weights, and an explicit parser.

```sh
python summarize.py write-ignore/report.json
python write_ignore.py --replay write-ignore
python write_ignore.py --trace write-ignore --host smol --seed 7 --split stress --pair 1
python write_ignore.py --out replay-write-ignore
```

Pass `--model-dir PATH` for offline replay or training with local pinned snapshots. Add `--host smol` or `--host qwen` to run one host. The trace prints both halves of a pair with the predicted write or ignore action and resulting slot values after each event. Read [the write-or-ignore results](WRITE_IGNORE.md) for the protocol and its limits.
