# Cup lid RL

This repository combines the robot/client workspace in `li-agent-mono/` and the
local inference plus server learner workspace in `expo-ft/`.

The current task uses one left Franka arm and one left Sharpa hand: 29 physical
actions at 30 Hz, 120-second episodes, a 50-step action horizon and 8-step execution
window. Collect 10 accepted episodes, then perform 20 learner calls. Save a model
checkpoint every 20 accepted episodes. Discarded/aborted episodes do not count.

Mixed human/policy episodes train the critic and editor; any intervention excludes
the entire episode from VLA autonomous-success supervision. The independent VLA
expert pool contains 20 successful demonstrations; VLA batches use 16 expert and
48 autonomous-success samples and skip VLA updates if online eligibility is absent.

Follow `li-agent-mono/AGENTS.md` when working in that workspace. Manage its Python
environment through its root Pixi manifest and lock. The model workspace uses its
own `pyproject.toml` and `uv.lock`; its exact OpenPI checkout is included.

Keep new deployment commands in `docs/deployment.md`. Machine paths belong in
ignored `.local/` configuration. Do not commit API keys, recordings, checkpoints,
private keys, or licensed Manus/Sharpa V4 SDK distributions. Run scoped tests for
modified behavior. A compile or mock check is not a hardware acceptance test.
