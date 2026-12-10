# Franka-Wuji online RL implementation

The approved scope is a GPU-side remote client, interchangeable human/LLM reward judges, and asynchronous EXPO-FT training. Every new file stays under `franka_wuji_rl/`; existing repository files and Li Agent stay unchanged.

## Design

- `client.py`: own the remote session, validate named 54D absolute joint actions and observations, return explicit before/action/after transitions, stop on terminal results and errors. No network protocol duplication or automatic action replay.
- `rewards.py`: `judge(context) -> Verdict`; nonblocking human input and an injected LLM callback share this interface. No fabricated LLM response or implicit external API calls.
- `replay.py`: complete episodes, bounded retention, contiguous n-step windows and full action horizons. Preserve terminal observations and exclude incomplete/truncated critic windows. Build relative-action transforms against each sampled window's initial state.
- `runtime.py` / `model.py`: reuse EXPO-FT's learner and Pi05 training code by importing/subclassing; preserve actual observation state for output transforms. Require explicit normalization and compatible model config.
- `training.py` / `train.py`: rollout in the foreground, one learner thread, immutable inference snapshots published at chunk boundaries, learner-owned checkpointing, visible worker failures and orderly shutdown.
- `recording.py`: replayable episode files and JSON metrics; no GPU tensors in the recording contract.

## Tasks and validation

- [x] Client and reward judges: named reordering, grouped radians, timestamps, step/reward alignment, terminal stop, errors, invalid actions, nonblocking human input and injected LLM verdict validation. Includes actual Inspect 0.59 dataclasses.
- [x] Replay and recording: reward discounting, terminal/truncation windows, capacity eviction, no cross-episode windows, action horizon anchoring, persistence roundtrip.
- [x] Async orchestration: fake backend/robot rollout -> replay -> update -> snapshot -> checkpoint, worker failures, terminal queue discard and clean shutdown. Reward failures retain confirmed execution feedback without inserting it into replay.
- [x] EXPO-FT backend and CLI implementation: explicit checkpoint/norm/config validation, CPU preflight, documented two-GPU launch and model/config limitations.
- [x] Focused CPU suite and syntax checks; tracked original files have no diff. Independent dependency lock resolves successfully.
- [ ] Deployment validation: GPU synthetic `--check-model`, original SFT preprocessing equivalence, real robotd rollout. Python 3.12 Lia remote installation and a separate-process 54D/three-camera RPC test are complete; the complete training environment also passes package checks and CPU runtime imports. These require the deployment environment and are not claimed as executed.

The current checkpoint root is `/home/user/Downloads/29999`, superseding the earlier path. Global Zarr metadata confirms 54D projections with hidden width 1024; Orbax write shapes are smaller shards and must not be used for architecture validation. No standalone LoRA leaves are present. The matching directory contains `assets/tomato_1002_ab190_full_v1_30hz/norm_stats.json`; normalization remains an explicit argument. The original SFT preprocessing, instruction and control frequency still need confirmation. The built-in model config supports replacement through `--config-factory`.

Environment decision: align the isolated project with lia-robots (Python 3.12 and websockets >=15,<18), install lia-robots[remote] from a pinned source snapshot, and omit unused lazy-loaded RLDS dependencies. No upstream dependency metadata is bypassed.
