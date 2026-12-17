# Ora: Real-Time, Long-Context Robot Intelligence

[![Play with Ora on Hugging Face](docs/media/play-with-ora.svg)](https://huggingface.co/spaces/Amazon-FAR/Ora)

[Project website](https://ora-omni.github.io) · [Checkpoints](https://huggingface.co/collections/Amazon-FAR/ora-6b20afcb4bc1fc17457e350c) · **Technical Report: coming soon**

Ora is a 9B-parameter Realtime Omni Action Model (ROMA) that interleaves grounded visual-textual reasoning and robot actions in a single long-context token stream. Built directly on a vision-language model, Ora preserves frontier-style contextual reasoning while absorbing real-world dexterity from large-scale robot action data and on-policy RL. Using a 1M-token context window—up to 5 to 10 minutes of continuous interaction—Ora decides on its own when to think and when to act, and can execute 30 Hz bimanual control within a 167 ms step budget while hiding nearly all reasoning latency behind execution.

![Two robot arms face three numbered wooden cubes on a table outside the university library.](docs/media/figure-1-top-left-three-cubes.jpg)

## Checkpoints

The policy produces the actions sent to the robot. For speculative decoding, a DFlash2 drafter proposes blocks of tokens that the policy verifies.

| Checkpoint | Available formats |
| --- | --- |
| Ora policy | [NVFP4](https://huggingface.co/Amazon-FAR/Ora-NVFP4) · [FP8](https://huggingface.co/Amazon-FAR/Ora-FP8) · [BF16](https://huggingface.co/Amazon-FAR/Ora-BF16) |
| DFlash2 drafter | [NVFP4](https://huggingface.co/Amazon-FAR/Ora-DFlash2-NVFP4) · [FP8](https://huggingface.co/Amazon-FAR/Ora-DFlash2-FP8) · [BF16](https://huggingface.co/Amazon-FAR/Ora-DFlash2-BF16) |

NVFP4 checkpoints pack the MLP weights into four bits and store selected other projections in FP8. FP8 checkpoints store selected projections with one scale per output row. BF16 checkpoints contain the reference weights before quantization.

The policy repos include the camera processor and the tokenizers for language and robot actions. Each model card describes how that checkpoint was generated. All six checkpoints are licensed under Apache 2.0.

## Usage

### Download checkpoints

From the root of the Ora checkout, download the FP8 policy at the revision pinned by this release.

```bash
scripts/playground_setup.sh --models-only --precision fp8 --skip-drafter
```

The installer puts the policy in `.cache/models/policy-fp8`. For speculative decoding, omit `--skip-drafter` to also download the matching drafter to `.cache/models/dflash2-fp8`. The installer also accepts `--precision bf16` and `--precision mixed` (NVFP4).

Pass `--precision fp8` to `scripts/playground.sh` to use the downloaded FP8 checkpoints. Add `--drafter none` to run with the policy alone.

### Inference backends

We support two inference backends, **SGLang** and **TensorRT-LLM (TRT)**. We use SGLang for throughput when several stations share a GPU, and TRT for low latency when a robot is waiting for its next action. Select the backend in `scripts/playground.sh` with `--engine sglang` or `--engine trt`.

### Run LMMS evaluations

To see how Ora answers an image question, try one example from ERQA. This command runs Ora on one GPU and scores its answer.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/eval/run_ora_lmms_eval.sh --setup --backend sglang --precision fp8 --tasks erqa --limit 1
```

You’ll find the score in `result.json` in the directory the launcher prints. To run all nine image benchmarks or compare Ora with MolmoAct2, follow the [LMMS evaluation guide](docs/workflows/evaluations.md#lmms-image-benchmarks).

### Run headless evaluations

You can test Ora in simulation from the terminal. Start with one trial where the robot puts plastic bottles in a bin, then run all 29 ABC tasks across 20 seeds each. The runner writes the trial outcomes and summarizes successes and errors in `report.json`. [Run a headless ABC evaluation](docs/workflows/evaluations.md#headless-abc-simulation)

### Use the simulation playground

You can also drive the simulated robot from your browser. On a Linux GPU host, this command installs the simulator, its assets and the model on first use, then starts one model server, one simulated YAM station and the web UI.

```bash
scripts/playground.sh --setup --gpus 0 --stations 1
```

The UI listens on `127.0.0.1:8770` only. Forward it from your computer with `ssh -N -L 18770:127.0.0.1:8770 <your-node>` and open http://127.0.0.1:18770. Open the Scene panel to choose a task and a variation, keep the task's instruction or type your own, and press play. You'll see Ora's reasoning in the chat while the arms move in the 3D view and the three camera feeds. Stop everything with `scripts/playground.sh --stop`.

The [playground quickstart](docs/playground-quickstart.md) lists hardware requirements and walks through cloning Ora, starting a station and using the UI. For several GPUs, multiple stations or public hosting, follow the [simulation playground guide](docs/launch-sim-playground.md).

### Use Mixed Autonomy text steering

With the ABC simulator environment prepared, install the matching Mixed Autonomy
Python SDK into `envs/abc-sim/.venv`, then start the station-owned policy bridge:

```bash
envs/abc-sim/.venv/bin/python -m ora.playground.station_server \
  --adapter abc_da \
  --ma-model ws://127.0.0.1:18371 \
  --ma-robot ora \
  --ma-shm /tmp/ora-ma.shm
```

`--ma-robot` names the Mixed Autonomy endpoint. The Ora model session keeps the
playground-compatible `robot_id=yam-hardware` by default; override it separately
with `--ma-ora-robot-id` when required. Start the Mixed Autonomy sidecar on the
same mapping and use the lease-gated composer in the Mixed Autonomy web app.
The station prints `ORA_MA_READY` after the private station and model session
complete their handshake. Protocol v9/shared-memory schema v8 require a freshly
created mapping. This mode
does not expose a legacy Ora station driver and is not enabled for real-robot
adapters. The model server needs no Mixed Autonomy dependency. See Mixed
Autonomy's `docs/ora-steering.md` for deployment and safety behavior.

### Use the real-robot playground

The same UI runs a real bimanual YAM station. On the GPU host, start the model with the real cameras' shapes.

```bash
scripts/playground.sh --setup --preset real --gpus 0 --stations 0 --no-prewarm
```

On the YAM box, the computer wired to the arms and cameras, run setup once. Leave the model tunnel open in this terminal.

```bash
scripts/playground_setup.sh --real
ssh -N -L 18371:127.0.0.1:18371 <gpu-node>
```

In a second terminal on the YAM box, start the station and UI from the Ora checkout.

```bash
scripts/playground.sh --preset real --station-adapter yam_real --model ws://127.0.0.1:18371
```

Setup asks which CAN adapter drives each arm and which RealSense camera is the top, left-wrist and right-wrist view. Before you press play, check the three camera feeds and the measured joints in the 3D view, and press Home so the arms start from the pose the model was trained from. Hold the arms and keep the grippers clear whenever you start or stop the station, because the arms can move.

The [real-robot playground guide](docs/launch-real-playground.md) walks through the setup, the checks before a rollout, and how to stop safely.

## Training

Coming soon.

## Reinforcement learning

Coming soon.
