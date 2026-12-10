# Agent instructions

Limit the amount of comments you put in the code to a strict minimum. You should almost never add comments, except sometimes on non-trivial code, function definitions if the arguments aren't self-explanatory, and class definitions and their members.

Do not remove existing comments unless they are directly related to what you are changing.

## Context

- Read `README.md` for the product goal and the boundary with external training and model systems.
- When changing responsibilities or interfaces, read `docs/architecture.md`; use `docs/inspect-guide/README.md` for Inspect Robots contracts.
- For setup and working conventions, use `docs/development.md`; for verification requirements, use `docs/testing.md`. Resolve current commands from `pixi.toml`.
- Manage project environments exclusively through root `pixi.toml` and `pixi.lock`; run commands with `pixi run --locked`. Resolve dependency problems in Pixi rather than creating separate venvs or installing packages outside its manifest.
- Before creating, editing, moving, or reviewing documentation, read `docs/README.md` for ownership and navigation rules.

## Design from the domain

- For non-trivial design work, define the problem and success criteria before choosing a code structure. Check established robotics approaches and shipped systems.
- Treat existing code and docs as evidence of one solution. Reassess their boundaries when the user changes the design goals.
- Keep task semantics; question scaffolding built around a limitation that is going away. Introduce abstractions to encapsulate demonstrated variation.
- Separate actual constraints from conventions, especially when code is unused or untested.
- Measure uncertain trade-offs with a small spike before committing to an architecture.

## Architecture and scope

- Always maintain Clean Architecture: domain logic stays independent of infrastructure, frameworks, and delivery mechanisms; dependencies point inward through explicit contracts. Temporary requirements do not justify coupled shortcuts.
- Encapsulate device protocols, channel mappings, and unit conversions in device adapters. Concrete robots compose them; shared code consumes contracts and injected dependencies.
- Keep task stages and success decisions in Task/Policy implementations. Adding or changing one device should leave other device implementations unchanged.
- Before adding a driver, bridge, loader, or framework layer, check existing SDKs, drivers, and framework mechanisms. Reuse them to implement the missing behavior within the agreed scope.
- Treat verified trajectories, units, calibration, and task parameters as behavior contracts. Investigate model, frame, clock, and execution mismatches before changing task values to accommodate a backend.
- Keep implementation and acceptance checks within the requested capabilities and success criteria.

## Verification

- Select test cases, files, or modules from the diff, covering modified behavior and directly affected contracts.
- Stop testing once relevant checks pass. Rerun them only for new relevant code changes, failures, or evidence that changes the verification needed.
- Do not run full suites after every edit or as a routine completion step; use checks scoped to the affected behavior.
- For documentation-only changes, complete the documentation checks in `docs/testing.md`.

## Communication and documentation

- Answer the user's specific question first, then give the conditions needed to assess that answer.
- Write design and usage docs around responsibilities, contracts, configuration, and examples, following `docs/inspect-guide/`. Keep agent plans, editing chronology, and review history out of those docs.
- Update only affected sections. Keep startup commands in `docs/quickstart/` and verification results in PRs, CI reports, or run artifacts.
