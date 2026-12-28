# Adaptive Agents in Dynamic Environments

How well can a learned world model adapt to changing obstacles while retaining earlier predictions? This repository studies that question in a deterministic GridWorld, where the simulator makes it possible to check predictions separately from navigation success.

[Hosted replay](https://deepjyoti98.github.io/adaptive-intelligence-lab/) · [Offline replay](demo.html) · [Experimental record](EXPERIMENTS.md) · [Data and reproduction guide](artifacts/README.md)

![Recorded GridWorld actions 98 through 105. Frozen repeatedly tries a blocked move while context memory reaches the goal.](figures/execution.gif)

**Recorded execution · interactions 98–105.** Both agents start the clip at (0,1) after moving right. The frozen predictor stays there for seven blocked attempts. Context memory reaches the goal at interaction 105. Map B adds an obstacle at interaction 101.

**Legend.** The red triangle marks the observed position after each action and points in the selected direction. An orange cross indicates a blocked attempt. Grey cells are obstacles. The green cell with a white G is the goal.

Open the [hosted replay](https://deepjyoti98.github.io/adaptive-intelligence-lab/) in your browser or download [demo.html](demo.html) for offline use on desktop or mobile. Both versions show recorded interactions. Select an agent, step through an episode or jump to a switch. Each first-step prediction and outcome is recorded. Longer imagined paths are reconstructed with the planner, using the latest available checkpoint for neural agents. Those continuations may differ from the original plan. To run a new experiment, follow the [local instructions](#run-locally).

## Research questions

- How does learning from one map affect navigation and prediction on an unseen map?
- When the first map returns, how well does the agent remember its earlier corrections?
- How do context-balanced replay and regularization toward pretrained weights affect that trade-off?

## Architecture

```mermaid
flowchart TD
    G[GridWorld · visible obstacles, position and goal] --> M[World model]
    M -->|Predicted next cell and goal flag| P[Five-step planner]
    P -->|Execute first action| G
    G -->|Observed transition| U{Update strategy}
    U -->|Remember matching transitions| C[Context memory]
    C -->|Override known predictions| P
    U -->|Store real examples| R[Replay buffer]
    R -->|Uniform or context-balanced batch| L[Neural update with optional weight penalty]
    L --> M
```

The model encodes position, goal, action and obstacle map in 79 features. Two 64-unit ReLU layers feed a next-cell classifier and a goal-termination classifier. The planner discounts rewards by 0.95 and breaks return ties by endpoint Manhattan distance. It executes one action and replans using the current map. It cannot see the switch schedule. Breadth-first search supplies independent connectivity and path-length checks.

## Experimental design

Six pairs of 5×5 maps were crossed with three goals, three pretrained models and two adaptation seeds. Each session used 400 attempted actions. The requested map alternated A/B/A/B every 100 attempts. A switch waited if it would cover the agent. Episodes continued across switches. Each move cost one point except reaching the goal, which paid ten. Episodes ended at the goal or after 100 attempts.

Four neural treatments varied replay sampling and a squared-distance penalty toward the pretrained parameters (λ = 0.1). Each update used the latest real transition and up to 31 earlier examples. Controls included a frozen predictor, context-specific transition memory, uniform replay on A alone and an exact simulator with the same planner.

Across **792 sessions**, agents took **316,800 actions** and made **216,000 neural updates**. Each primary method had 108 sessions. The exact planner had 36 because it requires no trained model.

## Findings

![Mean live navigation success across eight methods](figures/navigation.svg)

Live success is the mean of session-level success rates over completed episodes. Memory reached 99.25% against 84.22% for the frozen predictor. Uniform and balanced neural replay both reached 98.82%. Adding the penalty reduced both to 97.62%.

![Next-position accuracy on earlier validation examples across five measurement budgets](figures/retention.svg)

Validation accuracy measures the predicted next cell on 1,884 earlier examples. Points are measured at the indicated budgets. Lines connect observations. The two anchored curves nearly coincide.

- **Prior knowledge.** Regularized uniform replay retained 94.76% validation accuracy, compared with 90.23% for uniform replay. The paired difference was +4.54 percentage points. Live success was 1.20 points lower. Differences use unrounded measurements.
- **New corrections.** During the first B phase, uniform replay lost 9 of 131 corrections acquired on A. Regularized uniform replay lost 10 of 101. Keeping parameters close to their original values did not consistently preserve new corrections.
- **Failure case.** All five paired decreases in live success under regularized uniform replay occurred on pair 3. With goal (4,4), source 2 and adaptation seed 0, uniform replay reached 11 goals in 13 completed episodes. The regularized agent timed out four times without reaching the goal. Select pair 3 in the demo and move to interaction 400.

The [session records](artifacts/sessions.csv), [retention measurements](artifacts/retention.csv) and [paired comparisons](artifacts/transfer.csv) support these findings.

## Run locally

From the repository root, use Python 3.13. The demo needs only a browser. The following commands verify archive checksums and summary statistics, regenerate the figures and test the recorded transitions using only the standard library.

```sh
python public_artifacts.py
python make_figures.py
python -m unittest test_demo
```

For the complete tests and checkpoint reconstruction, create a virtual environment and use the activation command for your shell. The final command checks all 3,200 replay actions and reconstructed plans without training.

```sh
python -m venv .venv
# Linux
. .venv/bin/activate
# Windows PowerShell instead
# .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover
python public_artifacts.py --demo
```

The tested setup used Python 3.13.14 and CPU PyTorch 2.16.0 on 64-bit Windows. The dependency file targets the official CPU wheel index. No server, GPU or plotting library is required.

For a small experiment, restore the five bundled inputs and run the smoke configuration. This performs learning updates and writes new outputs in matching numbered directories under `results/continual_world/` and `checkpoints/continual_world/`.

```sh
python public_artifacts.py --restore
python evaluate_continual.py --smoke
```

See the [reproduction guide](artifacts/README.md) for the full protocol. The compact bundle covers selected runs. Reproducing the entire historical suite requires regenerating missing inputs in the order documented in [EXPERIMENTS.md](EXPERIMENTS.md) or obtaining the full archives. The published replay and summary checks do not retrain models.

## Repository guide

| Path | Purpose |
|---|---|
| `gridworld.py`, `dynamic_gridworld.py` | Static mechanics and safe map changes |
| `world_model.py`, `model_based_planner.py` | Learned dynamics and receding-horizon planning |
| `dynamic_session.py`, `continual_session.py` | Transition memory, replay and regularization |
| `train_*.py`, `evaluate_*.py`, `summarize_*.py`, `verify_*.py` | Training, evaluation, paired analysis and reconstruction |
| `test_*.py` | Unit and regression tests |
| `artifacts/`, `figures/` | Checksummed inputs, recorded outcomes and generated visuals |
| `demo.html`, `build_demo.py`, `make_figures.py` | Offline replay, reconstruction and figure generation |
| [EXPERIMENTS.md](EXPERIMENTS.md) | Historical protocols, baselines and detailed findings |

## Scientific limitations

The maps are small, deterministic and fully observable. The goals are familiar and the planning horizon is fixed. Policies collect different experience and can encounter switches at different times. The static control cannot isolate every causal effect. The six map pairs share pretrained models, and repeated evaluation episodes are not independent training runs. Comparisons are descriptive. They do not establish statistical significance, prevention of catastrophic forgetting or transfer to physical robots.

## License

- [MIT](LICENSE) covers the original Python, HTML, CSS and JavaScript implementation and project-trained model weights.
- [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) covers project-generated datasets, summaries, scientific figures and recorded demonstration data, including the data embedded in the replay.
- Third-party materials and dependencies retain their respective licenses. See [archive contents and attribution](artifacts/README.md).
