# RoboLab bamboo table provenance

This directory contains a geometry-only URDF adaptation of RoboLab's complete
bamboo table fixture.

- Source repository: `RoboLab`
- Source revision: `9db0aaf09d9fe5d4f37b168320788258c7012463`
- Source path: `assets/fixtures/table_bamboo.usda`
- Copyright: © 2026 NVIDIA Corporation
- License: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
- License evidence: source `THIRD_PARTY_NOTICES.md` at the revision above

Modifications: the source table's one cube and four cylinders were transcribed
primitive-for-primitive from USD to URDF because the LitChiMimic runtime
intentionally has no OpenUSD dependency. Dimensions and local positions were
scaled by `(8/7, 1.2, 15/14)` to produce a 0.80 × 1.20 m top and a 0.75 m
floor-to-top height, then recentered so the tabletop top is local `Z=0`.
Round legs retain a 0.023 m radius rather than becoming elliptical under the
XY envelope correction. Unsupported MDL materials were replaced by plain
bamboo and dark-metal display colors. The adapted asset remains under CC
BY-NC-SA 4.0.
