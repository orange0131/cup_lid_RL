# Source provenance

This is a source snapshot prepared on 2026-12-10. Original working directories were
left unchanged; their Git history and local secrets were not imported.

- `li-agent-mono/`: robot/client workspace, including its existing uncommitted
  Franka, Sharpa, RTC, teleoperation, reward and episode recovery changes.
- `expo-ft/`: local model/learner workspace including its existing uncommitted
  changes. The production training files were compared with the deployment at
  `/mnt/data/users/zhaohuan/workspace/code/expo-ft` on SSH host `29`.
- `expo-ft/expo_ft/agents/vla/openpi/`: copied from that server, with upstream
  license and Gemma notice preserved. This checkout was missing locally and is
  required by both the actor and learner.
- `third_party/gello_input/`: only the current GELLO reader, shared input types and
  Dynamixel driver imported from the existing teleoperation workspace. Both MIT
  license files are retained.

The comparison found 247 identical files shared by the local/server model source.
Three older server files differed: its README and two tests. Their differences
are preserved in `server-differences/`; the newer local copies are used in the
working source. Server-only loose duplicate files at the repository root were
old transfer artifacts, not imports used by the current learner; their bytes are
retained as text under `server-transfer-artifacts/`. OpenPI was the
required server-only dependency and was copied in full.

`server-source-manifest.json` records hashes before the portable configuration
addition. The original model `AGENTS.md` described a historical dual-UR lemon
task; it is retained as a text archive rather than active instructions for this
Franka/Sharpa project.

Portable deployment additions are in the root `scripts/` and `docs/` directories.
One model configuration extension accepts `EXPO_EXPERT_DATASETS` as a JSON array
of the two expert dataset paths; absence keeps the original defaults. Training
budget, VLA eligibility, timing, Home, limits and runtime libraries are otherwise
preserved.

Checkpoints, demo datasets, observation NPZs, recordings, API keys and runtime
environments are external assets. Manus/Sharpa SDK and V4 optimizer files contain
an explicit prohibition on publication to public/shared repositories and are
therefore an external, authorized installation requirement.

Original upstream licenses and notices remain with their respective source;
this snapshot does not replace them with a repository-wide license.
