# Published evidence and reproduction

The [project overview](../README.md) reports the final continual-learning comparison. This directory contains selected original outputs and the smaller inputs needed to inspect the results. All paths below are relative to the repository root. [SHA256SUMS](SHA256SUMS) covers the data files and both archives. Run `python public_artifacts.py` to verify the hashes and recompute the main rates.

## Provenance

The following files are byte copies from the recorded Milestone 10.2 full run, `results/continual_world/2/`.

| Public file | Original relative path | Use |
|---|---|---|
| [settings.json](settings.json) | `settings.json` | Seeds, budgets, schedule and hyperparameters |
| [maps.csv](maps.csv) | `maps.csv` | Six A/B pairs, goals and reference lengths |
| [sources.csv](sources.csv) | `sources.csv` | Source checkpoint hashes before and after training |
| [sessions.csv](sessions.csv) | `analysis/sessions.csv` | Live outcomes for 792 sessions |
| [dynamic.csv](dynamic.csv) | `analysis/dynamic.csv` | Group averages and marginal standard deviations |
| [retention.csv](retention.csv) | `retention.csv` | Training and validation predictions at five budgets, summarized per session |
| [transfer.csv](transfer.csv) | `paired/transfer.csv` | Matched neural outcomes and counts on identical map-specific state-action pairs |

[inputs.zip](inputs.zip) contains the three original map-aware models `checkpoints/world_model/2/map-{0,1,2}.pt`, the full simulator dataset `results/world_model/2/transitions.csv` and earlier map definitions `results/planning/2/environments.csv`. These come from the world-model and planning studies. The two tables are sufficient for the full test suite, which can read them directly from the archive. No network access is needed once PyTorch is installed.

[replay.zip](replay.zip) is a **subset**, never a substitute for the original run. It contains original map and settings files, source hashes, 3,200 filtered action rows and 28 neural checkpoints with matching snapshot rows. The filter selects pairs 1 and 3 with sources 0 and 2 respectively, adaptation seed 0 and goal (4,4). Methods are frozen, memory, uniform and anchor. Neural weights are from budgets 0, 100, 125, 200, 225, 300 and 325. The final budget has no subsequent action. One metadata row per checkpoint suffices because both evaluation maps use identical weights. The archive has a new manifest for the subset. Source 1 is needed for the full protocol but not these two examples.

## What can be checked now?

- **Replay.** Open [demo.html](../demo.html) locally. To reconstruct the embedded data with PyTorch, run `python public_artifacts.py --demo`. This verifies both archives, works in a temporary directory and compares all replayed moves and displayed plans with the page. No optimizer runs.
- **Visuals.** Run `python make_figures.py`. The navigation plot uses each session's goals divided by completed episodes, then averages across sessions. The retention curve averages validation position accuracy at each recorded budget. The GIF uses observed positions and actions from pair 1, interactions 98–105, with no imagined positions. The static control never sees B during training.
- **Paired claims.** Join methods on pair, goal, source and seed. Compare unrounded values before formatting percentages. For each session, the acquired count measures positions predicted incorrectly at 0 and correctly at 100 on A. Lost corrections are the subset incorrect at 200. Counts refer to state-action instances across sessions. Forward transfer on B compares 100 to 0. Backward transfer on A compares 200 to 100.
- **Tests.** Run `python -m unittest discover` with the pinned dependency. The two portable replay tests also run with the standard library alone.

## Generating new results

The following optional commands run learning updates. They were not used to prepare the public figures. The restore command checks hashes and never replaces differing files.

```sh
python public_artifacts.py --restore
python evaluate_continual.py --smoke
python evaluate_continual.py
```

Use the number printed by the full run in place of `N` below. A new run can have a different number from the historical archive.

```sh
python summarize_continual.py N
python verify_continual.py N
```

The same five inputs support the map-aware online and dynamic protocols. Use a separate clean directory for historical regeneration if numbered output paths are already occupied.

## What requires other archives?

- The complete historical verifier needs the full numbered result and checkpoint trees for that run, including per-step logs and all intermediate models. The compact bundle supports checking the published aggregates and selected demonstrations. Historical `build_demo.py --check` expects the full original files. Use the temporary `--demo` command above for the public bundle.
- Earlier tabular transfer and neural approximation scripts use `checkpoints/milestone5-seed0.json` and, for transfer, `checkpoints/milestone6-seed42.json`. Regenerate them with the Q-learning commands in [EXPERIMENTS.md](../EXPERIMENTS.md).
- Action masking and neural transfer depend on `checkpoints/conditioned_dqn/2/` and the masking comparison reads `results/conditioned_dqn/2/measurements.csv`. Regenerate the conditioned DQN study first.
- The full planning comparison also uses the three basic predictors. Regenerate the original world-model study before that comparison. Historical scripts assume specific numbered directories. The archived smoke/full command order matters.
- A new training run checks the protocol. It does not guarantee bit-identical historical weights across software versions or hardware.

## Licensing and attribution

Both ZIP archives contain mixed material. The project-trained `.pt` weights in each are under [MIT](../LICENSE). The project-generated simulator tables, map definitions, experimental records, summaries and replay data inside and outside the archives are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), as are the scientific figures. In `demo.html`, MIT covers the implementation and CC BY 4.0 covers the embedded experimental data. Third-party materials retain their own terms.

For data and figures, credit Deepjyoti Roy, *Adaptive Agents in Dynamic Environments* (2026), identify the item, link to the source and CC BY 4.0, and indicate any changes.
