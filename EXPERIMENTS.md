# Adaptive Agents in Dynamic Environments

This project studies how intelligent agents learn internal models, predict, plan and adapt to changing environments. This archive records historical commands and run numbers. See the [current reproduction guide](artifacts/README.md) for the files in this distribution.

## Milestone 10.2 — continual learning and knowledge retention

Can an agent retain predictions learned before deployment and predictions acquired on a new map while still navigating well? The two kinds of retention have different reference points.

### Reproduce or verify

Use the same project root, CPU PyTorch virtual environment, three map-aware source checkpoints and earlier layout artifacts as Milestone 10.1. Verify the existing full run without training with `.\.venv\Scripts\python.exe verify_continual.py 2`. For a new experiment run the following commands, substituting the printed full run number for `N`.

```powershell
.\.venv\Scripts\python.exe -m unittest discover
.\.venv\Scripts\python.exe evaluate_continual.py --smoke
.\.venv\Scripts\python.exe evaluate_continual.py
.\.venv\Scripts\python.exe summarize_continual.py N
.\.venv\Scripts\python.exe verify_continual.py N
```

On Linux use `.venv/bin/python`. Summarize once per new run. Verification can be repeated. The smoke protocol uses one pair, one goal, source 0 and seed 0 across all eight methods. `evaluate_continual.py --help` lists size, seed, schedule, budget, planner, optimizer, replay and device options. Keep switch boundaries in the measurement budgets. Use four phase starts for the A/B/A/B transfer analysis.

### Matched design

Seed 10200 generates six new pairs, excluding prior layouts including all twelve from 10.1. Both maps have 2–6 obstacles, differ by one or two toggled cells and pass connectivity checks. Each pair uses the three standard goals, sources 0–2 and adaptation seeds 0–1. The four dynamic neural strategies form a 2×2 design.

| Method in CSV | Sampling | Penalty coefficient | Map schedule |
|---|---|---:|---|
| uniform | Uniform | 0 | A/B/A/B |
| balanced | Context-balanced | 0 | A/B/A/B |
| anchor | Uniform | 0.1 | A/B/A/B |
| combined | Context-balanced | 0.1 | A/B/A/B |
| static | Uniform | 0 | A only |

Frozen and memory use the same dynamic schedule. Exact has no source-checkpoint dimension. At 0, 100, 200 and 300 completed actions the current phase requests its map. The 10.1 safe-switch rules preserve episode progress and may defer a change. Every attempt counts toward 400, including collisions. The five-step planner uses discount 0.95 and endpoint Manhattan tie-breaking, assumes the observed map stays fixed and executes one action. No future switch, mask or simulator label guides neural adaptation.

Each neural session starts from an independent copy of the 79→64→64 map-aware network with ReLU, a 25-class position head and a binary termination head. Adam at 0.0003, the 512-entry buffer and learned weights persist through map switches and episode resets. Stored input tensors keep the original map. Only executed outcomes supply labels. A timeout is not a goal.

```mermaid
flowchart TD
    X[Real transition and original map features] --> L[Reserve latest example]
    L --> Q{Balanced and two contexts available?}
    Q -->|No| U[Uniform draw from earlier entries]
    Q -->|Yes| B[Divide up to 32 slots across A and B]
    B --> R[Count latest in its quota]
    R --> F[Fill shortages from the other context]
    F --> S[Sample prior indices without replacement]
    U --> M[One minibatch]
    S --> M
    L --> M
```

For a full balanced batch the target is 16 per map. An odd extra slot goes to the latest context. On the first B interaction, only the new B example exists, so 31 earlier A examples fill the batch. Repeated real visits are distinct replay entries. Before B the balanced sampler uses exactly the uniform random calls.

```mermaid
flowchart LR
    P[Original checkpoint] --> R[Fixed detached parameter copy]
    P --> W[Trainable parameters]
    W --> D[Sum of squared parameter differences]
    R --> D
    D --> K[Multiply by lambda]
    W --> C[Position CE plus termination BCE]
    C --> T[Total loss]
    K --> T
    T --> A[Adam update]
    A --> W
```

The anchor is fixed throughout. The unscaled penalty is the squared Euclidean distance from the pretrained weights. The coefficient was fixed at 0.1 before evaluation, with no tuning on these maps. This objective favors the pretrained parameters. It does not explicitly protect new corrections learned on A. Original training and validation labels are evaluation-only.

### Measurements and interpretation

Every snapshot is tested on both static maps with seeds 10000–10004 at 0, 100, 125, 200, 225, 300, 325 and 400 actions. Static A-only sessions never train on B. Earlier training and validation datasets are measured at 0, 100, 200, 300 and 400. Live outcomes, map-specific observed subsets, recovery clocks and shortest-path eligibility follow 10.1. Only completed episodes enter live episode means. Each session then has equal weight.

For a fixed map, let C(t) contain its valid nonterminal state-action pairs whose next position is correct at budget t. All set differences below use identical map and goal keys.

- **Forward transfer** on B is accuracy at 100 minus accuracy at 0. Positive and negative counts are entries gained and lost on B, which is entirely unseen at 100.
- **Backward transfer** on A is accuracy at 200 minus accuracy at 100. Damage counts C(100) minus C(200). Acquired improvements are C(100) minus C(0). Lost improvements are the intersection of those two sets. A lost entry is restored if correct again at 300. Return change is accuracy at 300 minus accuracy at 200. Navigation changes use the same budgets and matched evaluation seeds.
- **Pretrained retention** compares the original and adapted predictor on the same 7,716 training and 1,884 validation examples. A favorable value on these data can coexist with poor retention of A improvements.
- **Paired contrasts** match pair, goal, source and adaptation seed before subtraction. Named contrasts are method minus dynamic uniform, including static minus dynamic. Replay and anchor effects each average their simple differences at both levels of the other factor. Interaction is combined − balanced − anchor + uniform. Positive differences mean larger values, including for damage and error counts.
- Sample SDs are computed separately across six pair means, three source means and two adaptation-seed means. Neither probe episodes nor transition instances are independent trained models. The static comparison changes both the map and subsequent experience distribution. The crossed comparisons describe this sample and do not establish significance.

### Files for each run

- `results/continual_world/N/` contains configuration, map definitions, source digests, actual switches, interaction traces, static navigation, prediction counts and prior-data retention. `interactions.csv` logs pre-update prediction loss, raw and weighted penalties, total loss, batch counts, shortages and fallback draws from each map. `snapshots.csv` gives post-budget parameter displacement in L2 units.
- `analysis/` contains the 10.1 summaries, including per-seed results, actual episodes, requested and realized phase outcomes, first perfect probes, prediction means and pooled counts. `paired/` contains individual transfer measurements, matched contrasts, marginal summaries and the first timeout trajectory for each method with a timeout.
- `checkpoints/continual_world/N/` contains portable neural and memory snapshots at every budget, linked by filename in the measurements. The three SHA-256 manifests cover raw data with checkpoints, analysis and paired outputs respectively, excluding the manifests themselves. These are inference artifacts and omit optimizer and RNG state.
- `verify_continual.py` verifies the manifests and original sources, replays logged actions, checks the pre-switch prefixes and reconstructs static navigation, prediction and retention metrics from saved snapshots. It reuses the measurement routines and performs no optimization.

### Full run 2 — measured outcomes

The 432 dynamic neural, 108 static neural, 216 frozen/memory and 36 exact sessions took 316,800 actions and performed 216,000 updates. All 2,052 requested switches occurred. Of these, 41 waited one action, 16 waited two and one waited 40. The last was the frozen agent on pair 6, goal (4,4), source 0, adaptation seed 0, which switched back to A at 240. Global budgets therefore need not imply equal exposure.

| Live method | Success | Reward per episode | Steps | Shortest | Blocked | Goals per 400 |
|---|---:|---:|---:|---:|---:|---:|
| Uniform | 98.82% | 1.33 | 9.54 | 82.73% | 7.01% | 61.94 |
| Balanced | 98.82% | 1.33 | 9.54 | 82.88% | 7.04% | 61.94 |
| Anchor | 97.62% | 0.11 | 10.63 | 81.30% | 7.83% | 61.09 |
| Combined | 97.62% | 0.11 | 10.63 | 81.34% | 7.82% | 61.09 |
| Static A control | 98.62% | −0.20 | 11.05 | 79.81% | 7.38% | 60.97 |
| Memory | 99.25% | 1.90 | 9.02 | 82.37% | 7.53% | 61.33 |
| Frozen | 84.22% | −12.91 | 22.18 | 68.40% | 26.69% | 52.47 |
| Exact | 100% | 2.94 | 8.06 | 88.27% | 4.65% | 64.31 |

A goal occurred within 318/324 realized post-switch segments for each unregularized neural strategy and 311/324 for each anchored strategy. The median was four actions conditional on reaching a goal, including any progress carried over. The corresponding counts without a perfect static probe in the segment were seven and fourteen. These are sampled thresholds.

| Method | Final train | Final validation | L2 displacement | A probe at 400 | B probe at 400 |
|---|---:|---:|---:|---:|---:|
| Uniform | 96.16% | 90.23% | 1.001 | 95.56% | 97.59% |
| Balanced | 95.92% | 89.98% | 1.002 | 96.48% | 97.59% |
| Anchor | 99.60% | 94.76% | 0.120 | 98.70% | 94.81% |
| Combined | 99.60% | 94.80% | 0.120 | 98.70% | 94.81% |
| Static A | 96.70% | 90.70% | 0.860 | 99.26% | 82.78% |

The first two columns are mean next-position accuracy on earlier datasets, initially 100% and 96.11%. The last two are isolated navigation success. Anchoring improved validation accuracy relative to uniform in 106/108 matched sessions, but lost live success in five and tied in the other 103. All five losses occurred on pair 3. For goal (4,4), source 2, seed 0, uniform reached 11 goals in 13 completed episodes. Anchor reached zero in four. Both made one recorded one-step prediction error on executed actions. This count cannot diagnose the accuracy of imagined continuations. Exact dynamics also produced blocked actions.

### Transfer and paired differences

| Method | A corrections by 100 | A correct at 100 lost by 200 | Of initial corrections lost | Of those restored by 300 | B corrected / damaged by 100 |
|---|---:|---:|---:|---:|---:|
| Uniform | 131 | 136 | 9 | 2 | 182 / 276 |
| Balanced | 131 | 168 | 8 | 2 | 182 / 276 |
| Anchor | 101 | 33 | 10 | 2 | 128 / 83 |
| Combined | 101 | 37 | 9 | 1 | 128 / 83 |
| Static A | 131 | 54 | 1 | 0 | 182 / 276 |

These are summed transition instances across 108 sessions per row. Anchoring retained more of the pretrained model while acquiring fewer A corrections. It did not consistently retain a higher proportion of the new corrections. Balancing alone left all 108 live success rates unchanged and increased total A damage. The following deltas use session means in percentage points.

| Paired contrast | Live success | Final validation | A backward accuracy | B forward accuracy |
|---|---:|---:|---:|---:|
| Balanced − uniform | 0.00 | −0.25 | −0.42 | 0.00 |
| Anchor − uniform | −1.20 | +4.54 | +0.94 | +1.60 |
| Combined − uniform | −1.20 | +4.58 | +0.87 | +1.60 |
| Static − uniform | −0.19 | +0.47 | +0.66 | 0.00 |
| Replay effect | 0.00 | −0.10 | −0.25 | 0.00 |
| Anchor effect | −1.20 | +4.68 | +1.12 | +1.60 |
| Interaction | 0.00 | +0.29 | +0.35 | 0.00 |

For anchor minus uniform, SDs across pair/source/seed means were 2.93/1.39/0.90 points for live success and 0.66/0.40/0.12 points for validation. All marginal SDs are exported. In the first B phase, mean A accuracy fell 0.92 points under uniform versus 0.26 while staying on A. A navigation success changed by −3.33 versus +1.30 points. From 200 to 300 uniform A navigation recovered 4.63 points while position accuracy fell another 0.29. On unseen B at 100, uniform navigation gained 14.63 points despite a 1.04-point accuracy decline. Anchor gained 8.52 navigation points and 0.57 accuracy points. Navigation and prediction measure different outcomes.

These six pairs use visible maps, familiar goals and a single requested schedule. The observed trade-off depends on a small number of failures. The results do not show that any method prevents catastrophic forgetting.

### Resources and independent reproduction checks

Run 1 used one CPU thread and took 10.68 s at 290 MiB peak working set. The projected full run was 15–20 minutes with about 200 MiB of checkpoints. Run 2 took 691.43 s at 456 MiB peak, plus 22.04 s for analysis. Each network has 10,970 parameters. The 4,320 neural files use 47,819–47,875 bytes each. With 864 memory snapshots the checkpoint directory totals 199 MiB.

A separate CPU process took 128.59 s to verify all three run 2 manifests and the original source hashes, replay the action logs and reconstruct 12,672 navigation rows, 38,016 prediction rows and 5,400 retention rows without retraining. All 108 static/uniform, 108 balanced/uniform and 108 combined/anchor pairs matched on pre-switch logs and the weights at 100. Independent arithmetic checks covered 27,216 paired metric differences. Repeating the smoke protocol as run 3 after exposing the planner defaults as CLI options reproduced the original raw measurements and checkpoint bytes. These checks establish reproducibility from the saved artifacts. They are not replications with new training seeds.

## Milestone 10.1 — adaptation during operation

Do predictions learned on A help on B? Do they survive a return to A? The obstacle map is observable at each decision. The planner cannot see future switches.

### Reproduction

Use the existing PyTorch environment from the repository root. Keep the three original `checkpoints/world_model/2/map-*.pt` files, `results/world_model/2/transitions.csv` and `results/planning/2/environments.csv` available. The layout generator also reconstructs the earlier 9.3 layouts from their seed.

```powershell
.\.venv\Scripts\python.exe -m unittest discover
.\.venv\Scripts\python.exe evaluate_dynamic.py --smoke
.\.venv\Scripts\python.exe evaluate_dynamic.py
# Replace 3 with the new full run number printed above.
.\.venv\Scripts\python.exe summarize_dynamic.py 3
.\.venv\Scripts\python.exe verify_dynamic.py 3
```

Each experiment allocates a new number under both `results/dynamic_world/` and `checkpoints/dynamic_world/`. Summarize each new run once. Verification can be repeated without writing files. For the existing run 3, use only the verification command. The same steps work on Linux with `.venv/bin/python`. Use `evaluate_dynamic.py --help` for pair and goal counts, seeds, phase starts, measurement budgets, device, replay and learning settings. The last budget sets the interaction limit.

### Protocol

Seed 10100 generates six pairs of distinct, fully connected 5×5 layouts with 2–6 obstacles each. B toggles one or two cells of A. Earlier experimental layouts, the start (0,0) and the three goals are excluded as appropriate. BFS checks connectivity and gives static reference lengths. Each pair uses goals (4,4), (0,4), (4,0), adaptation seeds 0 and 1, and all three pretrained sources. That gives 108 sessions per learned method and 36 separate exact sessions without a source dimension.

```mermaid
flowchart TD
    T[Completed real actions] --> R[Request A or B for this phase]
    R --> C{Would the target block the agent?}
    C -->|Yes| D[Keep current map and retry next boundary]
    C -->|No| S[Apply safe change and refresh predictions]
    D --> P[Plan on current map only]
    S --> P
    P --> X[Execute one real action]
    X --> U[Update knowledge and count action]
    U --> E{Goal or 100 attempts?}
    E -->|Yes| W[Reset episode only]
    E -->|No| T
    W --> T
```

The requested phases start at 0, 100, 200 and 300 completed actions in A/B/A/B order. Switches preserve position, reward history and episode progress. An unsafe request expires at the next phase if still unrealized. A request for the already active map causes no switch. Policies can experience different switch times even under matched requested schedules.

```mermaid
flowchart LR
    M[Visible map and goal] --> F[Frozen pretrained prediction]
    F --> C[Override only matching real experiences]
    M --> N[Neural prediction with persistent weights]
    M --> E[Exact current dynamics]
    F --> P[Same horizon-five planner]
    C --> P
    N --> P
    E --> P
    P --> A[Real action in each independent session]
    A -->|Memory only| C
    A -->|Neural only| B[Replay original encoded observations]
    B --> N
```

The planner uses discount 0.95, endpoint Manhattan tie-breaking and seeded choice of tied first actions. Each imagined trajectory holds the map fixed. No action mask or future schedule enters planning. A switch rebuilds current-map predictions and invalidates plans. Memory keys include sorted obstacles, goal, position and action. Neural sessions keep one Adam optimizer (0.0003) and a 512-entry buffer across switches and episode resets. Each real action supplies the newest example plus up to 31 seeded prior samples for one position CE and termination BCE update. The stored input retains its original obstacle features. Timeouts are negative goal labels. No evaluation labels enter adaptation.

### Reading the measurements

- `interactions.csv` gives zero-based action indices, phase, actual map, episode, original action prediction before the step, outcome, post-update prediction, memory hit, losses and sizes. `switches.csv` records requests, actual times and delays. `analysis/phases.csv` groups both requested phases and contiguous realized segments. Rewards and goals belong to the segment of the action, including unfinished episodes.
- `analysis/episodes.csv` contains completed episodes. `analysis/sessions.csv` and `dynamic.csv` summarize live operation. Success, length and reward average completed episodes within each session, then weight sessions equally. Blocked attempts use all actions. Shortest-path rates exclude episodes spanning a map change. Stationary and longer cycle failures use the 9.3 three-repetition timeout rule.
- `snapshots.csv` probes A and B separately on static worlds with seeds 10000–10004. Measurements occur after the budget's actions and safe boundary processing, before the next action. The final budget has no new switch. `evaluation` is independent of `requested` and `active`. `analysis/first.csv` records first measured 5/5 globally. Within segments, `first_goal` counts actions to the first live goal and `first_perfect_offset` measures the first 5/5 static probe relative to segment start, including both boundary budgets. Blank means unobserved. A delayed switch may have no probe at offset zero.
- `predictions.csv` compares all, observed and unseen pairs with the original source on identical map-specific subsets. Exact uses itself as reference. Corrections and damage count position changes in correctness. Invalid means landing on an obstacle. `analysis/pooled.csv` sums events and denominators. `prediction_means.csv` weights defined session rates equally. Undefined rates are blank. `retention.csv` compares final neural weights on earlier training and validation data.
- `analysis/navigation.csv`, `seeds.csv` and `dynamic_seeds.csv` report static and live comparisons. Sample SDs across pair, source and adaptation-seed marginal means are separate. These are descriptive crossed measurements. Repeated tie draws and repeated frozen probes are not independent models.
- `settings.json`, `maps.csv`, `sources.csv` and snapshot filenames link both maps and source hashes to portable neural weights or memory JSON at every budget. Frozen uses the unchanged source and exact uses the simulator. These are evaluation snapshots without optimizer or RNG state. The raw and analysis directories each have a SHA-256 manifest covering their outputs, excluding the manifests themselves.

### Measured results, full run 3

The 324 primary sessions used 129,600 actions. The 36 exact sessions used another 14,400. All 1,080 switches occurred. Frozen, memory, neural and exact deferred 7, 2, 7 and 2 times respectively, always by one action. Each neural session made 400 updates and retained 400 examples.

| Live session means | Success | Episode reward | Steps | Shortest | Blocked | Stationary | Cycle | Goals per 400 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen | 86.83% | −9.64 | 19.19 | 76.56% | 29.95% | 12.96% | 0% | 54.75 |
| Memory | 99.63% | 3.63 | 7.33 | 89.55% | 5.75% | 0.17% | 0% | 67.09 |
| Neural | 98.81% | 2.78 | 8.09 | 88.79% | 5.91% | 0.55% | 0% | 67.28 |
| Exact | 100% | 4.09 | 6.91 | 92.83% | 4.48% | 0% | 0% | 68.83 |

Success SDs in percentage points across pair/source/seed means were 15.24/5.92/0.73 frozen, 0.41/0.29/0.05 memory, 2.88/2.03/0.93 neural and 0/undefined/0 exact. Memory had higher mean success than neural, while neural reached slightly more goals per fixed action budget. Episode counts vary by session, so these rankings can differ.

| Static success | 0 | 100 | 125 | 200 | 225 | 300 | 325 | 400 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Memory A | 79.63% | 99.63% | 99.63% | 99.63% | 99.63% | 99.63% | 99.63% | 99.63% |
| Memory B | 82.22% | 82.22% | 95.00% | 97.96% | 97.96% | 97.96% | 98.52% | 99.26% |
| Neural A | 79.63% | 99.07% | 99.26% | 97.22% | 98.33% | 99.26% | 99.63% | 99.63% |
| Neural B | 82.22% | 85.56% | 93.15% | 98.15% | 97.96% | 97.04% | 99.44% | 99.44% |

Frozen stayed at 79.63% A and 82.22% B. Exact passed every static probe. At 100, before any B experience, neural B navigation improved while pooled B position accuracy fell from 92.90% to 92.60%. Memory transferred no overrides to B. After switching back, neural A navigation recovered on average. Pair 1 with goal (0,4), source 2, seed 1 and pair 6 with goal (4,4), source 0, seed 0 each went from 5/5 to 0/5 to 5/5 at 100, 200 and 300.

After actual switches, a goal occurred before the next switch or session end in 275/324 frozen, 316/324 memory, 318/324 neural and 108/108 exact segments. Conditional median time to that goal was four actions for each method. This includes progress carried into a switch. A 5/5 static snapshot was never measured within 84, 5, 6 and 0 of those segments respectively. These thresholds do not identify exact convergence times.

### Diagnostics and independent checks

- Pair 1, goal (4,4), frozen source 2, seed 1. At action 100 the agent occupied the new obstacle (4,2). It moved RIGHT on A, switched at 101 and moved RIGHT to the goal on B. For memory source 0, seed 0, action 105 predicted DOWN into (4,2) from (3,2). The real collision corrected that entry immediately. RIGHT followed and the goal was reached at action 108.
- An independent check of all logged actions and switch boundaries found zero incorrect predictions on 40,048 memory hits. Unseen pairs still use the fallible pretrained predictor. Exact live planning blocked 4.48% of attempts despite correct dynamics. Tied plans and finite lookahead can waste actions. Blocked moves alone cannot diagnose prediction error.
- Reloading 864 neural and 864 memory files in a separate process reproduced all 3,456 adaptive snapshot/map navigation scores. Comparing identical A pairs at 100 and 200 showed 88 correct predictions lost and 85 gained. Of 176 improvements over pretrained at 100, three were lost by 200 and one of those was restored by 300. These are global budgets, so deferred switches can shift exposure.
- At 400 neural unseen position accuracy fell from 94.95% to 92.83% on A and 92.48% to 91.61% on B relative to the matching original subsets. Memory left unseen entries unchanged. Earlier training accuracy fell from 100% to 95.01% and validation from 96.11% to 89.26%. This is predictive deterioration. The study does not establish catastrophic forgetting or isolate a causal effect of B from further updates. The small paired sample, visible maps, familiar goals, policy-specific experience and fixed schedule limit generalization.

Run 1 was an incomplete smoke attempt due to a missing import and is excluded. Successful smoke run 2 took 3.56 s and peaked at 288 MiB. Full run 3 took 158.29 s on one CPU thread with a 347 MiB peak working set. Summary generation took another 3.78 s. Each model has 10,970 parameters. Neural snapshots occupied 47,721–47,749 bytes each. No source checkpoint hashes changed.

## Milestone 9.3 — online world-model adaptation

Can real experience improve navigation while preserving predictive knowledge? Run 2 found that both adaptation methods improved navigation. Neural updates also reduced accuracy on unseen transitions and on earlier maps.

Use the existing PyTorch environment, `checkpoints/world_model/2/map-{0,1,2}.pt`, `results/world_model/2/transitions.csv` and `results/planning/2/environments.csv`. From the repository root run

```powershell
.\.venv\Scripts\python.exe -m unittest discover
.\.venv\Scripts\python.exe evaluate_online_adaptation.py --smoke
.\.venv\Scripts\python.exe evaluate_online_adaptation.py
```

The smoke run uses layout 50, source 0 and adaptation seed 0 for all three methods. The full defaults are equivalent to `--sources 0 1 2 --seeds 0 1 --budgets 0 25 100 300 --eval-seeds 10000 10001 10002 10003 10004 --lr 0.0003 --capacity 512 --batch 32 --device cpu`. Each run chooses an unused number under both `results/online_world/` and `checkpoints/online_world/`.

### Methods and isolation

```mermaid
flowchart TD
    S[Independent pretrained copy] --> F[Frozen weights]
    S --> M[Fixed weights and empty local memory]
    S --> N[Trainable weights and empty replay]
    F --> P[Plan five steps]
    M --> T{Pair seen here?}
    T -->|Yes| R[Use real transition]
    T -->|No| B[Use pretrained prediction]
    R --> P
    B --> P
    N -->|Neural predictions only| P
    P --> A[Execute first action]
    A -->|Memory method only| M1[Store position, reward and goal flag]
    M1 --> M
    A -->|Neural method only| U[One supervised update]
    U --> N
```

```mermaid
flowchart LR
    A[Real state] --> B[Plan and act once]
    B --> C[Observe next position and goal flag]
    C --> D[Newest example plus up to 31 prior draws]
    C --> E[Append to bounded replay]
    E -->|Future draws| D
    D --> F[Adam on position CE and termination BCE]
    F --> G[Refresh predictions and clear plan cache]
    G --> H[Continue or reset ended episode]
    H --> A
    G -.-> I[Isolated snapshot evaluation]
```

Each session fixes one 5×5 layout and goal. The map-aware network has 79 inputs, two 64-unit ReLU layers and position and termination heads. The planner discounts by 0.95, breaks ties by endpoint Manhattan distance and samples tied first actions reproducibly. It infers the known +10 or −1 reward from termination, including for stored transitions. Memory replaces only observed entries and clears cached plans. Neural learning uses a fresh optimizer, a separate replay RNG and every executed action, including correct predictions and collisions. Timeouts at 100 steps are external. No masking, exploration bonus or simulator supervision enters planning or learning.

Layout seed 9300 generates 12 reachable layouts with 2–6 obstacles, excluding the 48 dataset maps, 16 additional planning maps and earlier transfer layouts. BFS checks reachability and supplies reference lengths only. Each layout uses goals (4,4), (0,4) and (4,0) from (0,0). Layout 50 with goal (4,0) is a separate diagnostic. The 648 fresh and 18 diagnostic sessions preserve unfinished episodes at measurement points. Resets preserve session knowledge. Matched seeds do not force identical experiences.

Evaluation uses a copy of the effective prediction table, fresh worlds and independent tie streams. Five episodes per snapshot measure tie variation. The exact planner uses simulator transitions with the same horizon. Blocked rate averages snapshot fractions of attempts. Stationary and cycle rates count timeouts ending with three copies of a position or longer repeating block, respectively, divided by all episodes.

### Fresh-layout results, run 2

| Snapshot | Success at 0 | 25 | 100 | 300 | Final reward | Steps | Shortest | Blocked |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen | 71.67% | 71.67% | 71.67% | 71.67% | −25.77 | 33.65 | 58.52% | 32.86% |
| Memory | 71.67% | 97.96% | 98.89% | 99.26% | 2.50 | 8.42 | 91.48% | 3.00% |
| Neural | 71.67% | 97.13% | 99.17% | 99.44% | 2.86 | 8.08 | 93.33% | 2.76% |
| Exact reference | — | — | — | 99.44% | 2.86 | 8.08 | 93.33% | 2.76% |

Stationary failure fell from 27.78% to zero for both adaptive methods. Final repeated-cycle rates were zero throughout. Of 216 sessions per method, 144 already passed all five trials at zero. First perfect measurements at 25/100/300/never numbered 58/5/2/7 for memory and 59/7/0/6 for neural. These are sampled thresholds, with no guarantee of lasting recovery.

| Source / adaptation seed | Frozen | Memory | Neural |
|---|---:|---:|---:|
| 0 / 0 | 71.11% | 98.33% | 99.44% |
| 0 / 1 | 71.11% | 99.44% | 99.44% |
| 1 / 0 | 67.22% | 99.44% | 99.44% |
| 1 / 1 | 67.22% | 99.44% | 99.44% |
| 2 / 0 | 76.67% | 99.44% | 99.44% |
| 2 / 1 | 76.67% | 99.44% | 99.44% |

Final success sample SDs across layout/source/adaptation-seed marginal means were 22.25/4.75/0, 1.97/0.32/0.26 and 1.92/0/0 percentage points respectively for frozen, memory and neural. These crossed descriptive summaries share maps, checkpoints and tie seeds. Repeated episodes are not independent trained models. The small final difference between adaptive methods does not establish superiority.

During **actual adaptation**, each method attempted 64,800 fresh actions. Goals/completed episodes were 7,694/7,886 frozen, 10,526/10,532 memory and 10,530/10,533 neural. Unfinished episodes are excluded from these ratios. Mean cumulative rewards were 91.82, 236.05 and 236.25. Memory stored 14.45 distinct pairs on average. Neural sessions each made 300 updates and retained 300 replay examples. Mean sampled loss fell from 0.73948 on update 1 to 0.000103 on update 300. Batches change over time.

### Prediction quality and retention

Simulator labels cover every free, nonterminal state and action. Each method's observed subset follows its own experience. Compare to its original model on precisely those pairs. Pooled final counts include repeated pairs across sessions.

| Method and subset | Pairs | Original → final position accuracy | Corrected / damaged |
|---|---:|---:|---:|
| Frozen, all | 17,496 | 95.63% → 95.63% | 0 / 0 |
| Memory, observed | 3,121 | 93.34% → 100% | 208 / 0 |
| Memory, unseen | 14,375 | 96.13% → 96.13% | 0 / 0 |
| Neural, observed | 3,229 | 93.56% → 100% | 208 / 0 |
| Neural, unseen | 14,267 | 96.10% → 93.62% | 149 / 503 |

Overall position accuracy reached 96.82% with memory and 94.80% with neural updates. Of 5,742 blocked transitions, frozen/memory/neural predicted 5,120/5,325/5,103 correctly. Predictions landing inside obstacles numbered 578/383/459 out of 17,496, following the earlier invalid-position definition. All methods detected all 378 goal events. Precision was 378/378 for frozen and memory but 378/590 for neural. Memory gains came from explicit lookup. Neural changes helped some unseen pairs while damaging more.

On earlier data, mean neural position accuracy dropped from 100% to 96.58% on 7,716 training examples and 96.11% to 90.72% on 1,884 validation examples. Termination accuracy fell from 100% to 99.23% and 98.89%, respectively. These post-session measurements show predictive deterioration. They do not establish catastrophic forgetting or its cause.

### Trajectory checks

- Diagnostic layout 50, source 0, adaptation seed 0. DOWN predicted (1,0) but returned (0,0). Frozen repeated it 299 more times without escaping. Both adaptive predictors corrected it immediately, chose RIGHT on interaction 2 and reached the goal at 14. Each attempted DOWN at the start 30 more times across the entire session. Correct predictions still permit tied blocked choices. With source 1 and seed 0, neural prediction remained wrong after one update, repeated DOWN and escaped at 8, reaching the goal at 36. Source 2 already predicted the collision.
- Fresh layout 66, goal (4,0), source and seed 0. Frozen kept attempting DOWN at (2,0). Memory and neural first succeeded at interactions 8 and 12.
- Fresh layout 73, goal (4,4), source and seed 0. Memory timed out three times, then passed 3/5 snapshot trials. Neural first reached the goal at 22 and passed 5/5.

### Layout 65 and the limits of exact prediction

Run 2 recorded four successes in five exact-planner trials for goal (4,0). None took the shortest route of 10 actions. Obstacles at (2,2), (3,0) and (3,1) require a detour through column 3. From the start, the goal lies beyond the five-action horizon. All four first actions, including blocked UP and LEFT, have equally valued continuations ending at (2,0). Manhattan distance favors that endpoint despite the barrier below it.

An independent audit replayed seeds 10000–10004 and reproduced episode lengths of 38, 100, 53, 12 and 54. Seed 10001 timed out after 40 blocked attempts without reaching column 3. Replanning with random tie selection can therefore fail even with exact transitions. Matching the exact planner's navigation score does not establish prediction accuracy.

### Retrospective verification limits

The audit checked final predictions against saved weights and memory entries. Interaction logs reconstruct the observed subsets at every budget and support checks of the exported counts and rates. Run 2 saved adapted neural weights only at 300 interactions. Independently reproducing neural outputs at 25 and 100 would require repeating the updates.

The three source SHA-256 hashes matched earlier planning records and the before/after values in `hashes.csv`. Earlier result files lacked a complete historical checksum manifest. Their timestamps support preservation, but cannot establish byte-for-byte identity with their pre-experiment contents.

### Artifacts and cost

- `settings.json`, `environments.csv` and `hashes.csv` capture the protocol and unchanged source SHA-256 values. `interactions.csv` records full real trajectories, before/after predictions, losses and replay sizes. `diagnostic.csv` summarizes start-DOWN attempts over all episodes.
- `adaptation.csv` records cumulative real outcomes. `snapshots.csv`, `exact.csv`, `recovery.csv` and `seeds.csv` separate navigation measurements, references, first perfect budgets and seed summaries. `predictions.csv` and `retention.csv` contain prediction and prior-data measurements. Summary CSVs leave undefined rates blank.
- `models.csv` links final CPU-loadable weights to layout, goal, source hash, adaptation seed and update count. Load with `WorldModel.load(path)`. Epoch zero denotes online updates outside epoch training. JSON memory snapshots store the session metadata and entries in position, action, destination, reward, termination order. Neither format resumes optimizer or RNG state.
- One CPU thread, 10,970 parameters, 47,721 bytes per adapted network. Smoke run 1 took 2.52 s at 287 MiB peak working set. Full run 2 took 206.61 s at 300 MiB peak, plus 1.56 s for separately generated summaries. Subsequent runs generate summaries automatically. All 222 saved neural models reproduced their final navigation scores after reload.

## Milestone 9.2 — receding-horizon planning

Use the six frozen checkpoints in `checkpoints/world_model/2/` and the matching `results/world_model/2/transitions.csv`. From the project root in PowerShell run

```powershell
.\.venv\Scripts\python.exe evaluate_planning.py --smoke
.\.venv\Scripts\python.exe evaluate_planning.py
.\.venv\Scripts\python.exe -m unittest discover
```

The smoke run evaluates one diagnostic map and one tie seed. The full CPU run uses one thread, eight earlier test maps as diagnostics and sixteen new layouts from seed 9200. Sampling excludes all 48 dataset maps, the prior transfer wall, start and goals. Earlier single-obstacle layouts are excluded by the two-obstacle minimum. BFS independently checks reachability and supplies reference lengths. All three goals use five episodes with seeds 10000–10004 from (0,0) and a 100-action limit.

```mermaid
flowchart LR
    A[Actual position] --> B[Expand predicted transitions]
    B --> C[Memoize best returns by position and remaining depth]
    C --> D[Rank by return then endpoint distance]
    D --> E[Sample tied first actions]
    E --> F[Execute one real move]
    F -->|Episode active| A
    F -->|Goal or timeout| G[Record outcome]
    F -.-> H[Replay chosen plan in isolation for analysis]
```

Each predictor supplies a separate cached table for a fixed map. Learned tables use the uncorrected position and termination heads, including predictions inside obstacles. The boundary baseline ignores obstacles. The exact table comes from isolated simulator steps. Every planner searches all four actions at depths 1, 3, 5 and 10. A predicted goal earns +10 and stops the branch. Other actions earn −1 plus 0.95 times the best continuation value, with zero continuation at depth zero. Smaller predicted endpoint Manhattan distance breaks equal returns. This is external planning knowledge. Equally ranked tails use enum order and the executed first action is sampled uniformly among tied best actions. Only the masked random reference receives external movement constraints.

### Reading the outputs

Each invocation creates a numbered `results/planning/` directory. `preprocessing.csv` counts table entries and construction seconds separately from planning. A query is a transition lookup on a cache miss for a state and remaining depth. Each episode starts a fresh search cache. Decision time excludes simulator execution and trajectory checks. Random rows use horizon 0 and run once per layout, goal and seed.

`measurements.csv` contains episodes. `models.csv` and `layouts.csv` group them by checkpoint and map respectively with descriptive episode dispersion. `summary.csv` reports split means and separate sample deviations across checkpoint means and layout means. Repeated episodes sample ties. Successful length and excess over BFS condition on success. Optimal, stationary-ending and cycle-ending fractions use all episodes. A truncated path ending in three repetitions of a position block has period one for stationary or a larger period for cycles. Blocked rates pool attempted moves.

`trajectories.csv` samples the first episode per split, model, seed, horizon, outcome and false-success status. Each selected plan is checked from the real position in an isolated simulator. A change compares the overlapping suffix of the old plan with the new plan, including changes due to ties. A false-success failure is a timeout containing a predicted goal route that failed isolated replay. Search error rates compare distinct feasible-origin state-action pairs on chosen sequences versus other expanded pairs per episode. Imagined obstacle origins lack simulator labels and are excluded from these pair rates. The full-trajectory check retains invalid predictions.

### Measured results, run 2

| Horizon | Diagnostic map-aware success | Fresh map-aware success | Fresh exact success | Fresh map-aware optimal |
|---:|---:|---:|---:|---:|
| 1 | 60.83% | 61.25% | 61.67% | 56.11% |
| 3 | 81.11% | 77.50% | 91.67% | 65.97% |
| 5 | 84.17% | 82.50% | 100% | 69.72% |
| 10 | 84.72% | 81.94% | 100% | 73.61% |

Basic learned and boundary-only fresh success stayed at 60.14% and 61.67% respectively across depths. At depth 10 the map-aware planner timed out in 130 of 720 fresh episodes. In 129 it predicted at least one goal route that failed replay. On layout 50, model seed 0 predicted entry into the obstacle at (1,0) from the start. Replanning can repeat this error because the predictor is frozen. The three checkpoints share a training split. The fixed grid size, familiar goals, external distance heuristic and small map sample limit generalization claims.

## Milestone 9.1 — supervised one-step world models

Use the existing CPU PyTorch environment. From the repository root run the smoke test, full experiment and tests in sequence.

```powershell
.\.venv\Scripts\python.exe train_world_model.py --sizes 4 2 2 --epochs 3 --seeds 0 --sequences 10
.\.venv\Scripts\python.exe train_world_model.py
.\.venv\Scripts\python.exe -m unittest discover
```

The default dataset seed 9100 selects 48 distinct maps with 2–6 obstacles, reserving the start and all three goals. The prior three-obstacle wall is excluded, and all other earlier experimental maps had fewer than two obstacles. BFS verifies reachability from (0,0) for each goal. Layouts are assigned to train, validation and test (32/8/8) before collecting labels. For each of (4,4), (0,4) and (4,0), temporary simulators call `GridWorld.step` for every free nonterminal position and action, including positions outside the start's reachable component.

The basic input concatenates row-major one-hot position and goal vectors and one-hot UP, DOWN, LEFT, RIGHT actions (54 features). The map model adds 25 row-major occupancy bits (79 features). Two 64-unit ReLU layers feed 25 next-position logits and one termination logit. Predictions use argmax and a zero-logit threshold independently, including inconsistent or invalid outcomes. Predicted reward follows the known rule of +10 on predicted termination and −1 otherwise. There is no reward head. Time limits are external to the dynamics.

Both models use the same data and seeded minibatch orders. Adam minimizes the sum of position cross-entropy and unweighted binary cross-entropy. Defaults are `--hidden 64 --lr 0.001 --batch-size 64 --epochs 100 --seeds 0 1 2 --device cpu` with one CPU thread. Each seed retains the earliest minimum combined validation loss. Test scoring starts after all checkpoints are selected. Two baselines stay still or follow actions subject only to grid boundaries. Each predicts termination by comparing its next cell to the goal.

### Random rollouts

Seed 9101 draws 100 ten-action sequences per layout and goal with uniform free nonterminal starts and independent uniform actions. All predictors receive the same sequences. Each predictor's outputs are cached for every position, including obstacle cells, and its own predicted position indexes the next step. The map and goal stay fixed. Neither simulator nor predictor takes further steps after its own termination. Each final position and flag is carried forward for scoring. The other trajectory continues independently.

At horizons 1, 3, 5 and 10, endpoint accuracy checks position only. Complete accuracy requires matching every position and termination flag through the horizon. First mismatch is one-based and averaged over mismatched sequences. The CSV also counts each first-error step and error-free prefixes. Early and missed termination count sequences with either timing discrepancy anywhere in the prefix. Invalid rate counts endpoint positions inside obstacles. Rejoining a correct path can restore endpoint accuracy while complete accuracy stays lost.

### Run 2 results and limitations

On 1,956 exhaustive test transitions the basic and map-aware models averaged 88.60% and 97.48% position accuracy respectively. The boundary-only baseline achieved 88.55%. On 2,400 random test sequences the corresponding ten-action complete-path scores were 48.72%, 85.50% and 48.79%. The map-aware model matched every training transition but still predicted obstacle cells on 2.04% of test transitions. Only 41 test transitions reached a goal. All goals, grid dimensions and movement rules were familiar, so the comparison measures generalization to different obstacle arrangements. Seed deviations describe initialization and minibatch variation on a single fixed split.

### Outputs

Each invocation uses a new run number under `results/world_model/` and `checkpoints/world_model/`. The settings, exhaustive transitions, epoch losses and representative errors are in `settings.json`, `transitions.csv`, `curves.csv` and `failures.csv`. The two metric families `one_step` (horizon 0 denotes the exhaustive dataset) and `rollouts` have layout-level counts, pooled counts per seed and summaries with sample deviations across training seeds. Blank fields indicate undefined values. Precision is undefined when the model predicts no goals. The portable checkpoints store the selected epoch, seed, encoding, layer width, action ordering and CPU weights. Load with `WorldModel.load(path)`.

## Milestone 8.3 — goal and obstacle observations

With the CPU PyTorch setup below, run a smoke test, the full comparison and the tests from PowerShell.

```powershell
.\.venv\Scripts\python.exe train_conditioned_dqn.py --seeds 0 --interactions 1000
.\.venv\Scripts\python.exe train_conditioned_dqn.py --seeds 0 1 2 --interactions 30000 --device cpu
.\.venv\Scripts\python.exe -m unittest discover
```

The default run trains all three encoders sequentially. Select a subset with `--encoders position goal blocked`. Each fresh DQN uses the 8.2 settings below, with epsilon matched by attempted action count n at `0.05 ** (min(n, 18000) / 18000)`. Two 32-unit ReLU layers map the following inputs to four unrestricted action values.

| Encoder | Input features |
|---|---|
| position | Agent row and column divided by 4 |
| goal | Position features plus goal row and column divided by 4 |
| blocked | Goal features plus collision flags for up, down, left and right, including boundaries |

Every episode starts at (0,0) on a 5 × 5 grid. Goals (4,4), (0,4) and (4,0) combine with an empty layout or one obstacle at (0,1) or (1,0). Two pairs are evaluation-only, goal (0,4) with obstacle (0,1) and goal (4,0) with obstacle (1,0). An independent seeded stream samples the other seven uniformly at episode boundaries. Episode lengths vary, so action counts per layout can differ. Replay stores both encoded observations at collection time.

At 0, 1,000, 5,000, 10,000, 20,000 and 30,000 actions a separate CPU copy plays 30 greedy episodes per layout. Each measurement restarts tie-breaking at 10,000 plus the training seed. Random baselines use the same evaluation seeds and repeat across budgets. BFS supplies only the shortest-path reference. Repeated deterministic trajectories offer limited independent evidence. Local flags reveal adjacent collisions only, and the two held-out pairs test recombination of familiar features.

Each run writes a new numbered folder in `results/conditioned_dqn/`. The file `measurements.csv` includes cumulative training interactions per layout. `environments.csv` summarizes each layout across seeds. `seeds.csv` averages layouts equally within each split and seed. `summary.csv` reports split means and sample standard deviations across seeds. Success and optimal-path rates are fractions of all episodes.

Version 2 inference files in `checkpoints/conditioned_dqn/<run>/` record the encoder, dimensions, action order and online weights. Load with `NeuralQNetwork.load(path)` and use `Greedy(model, world, seed)` from `train_conditioned_dqn` for each fixed layout. Version 1 files load as position-only models.

### Milestone 8.4 — neural adaptation and transfer

Use the six goal-aware and obstacle-aware files from `checkpoints/conditioned_dqn/2/`. Run these commands sequentially with the existing CPU PyTorch environment.

```powershell
.\.venv\Scripts\python.exe evaluate_neural_transfer.py --smoke
.\.venv\Scripts\python.exe evaluate_neural_transfer.py
.\.venv\Scripts\python.exe -m unittest discover
```

The smoke run checks the horizontal detour for both encoders with seed 0 and 600 attempts. The full experiment uses all three source and adaptation seeds (0–2). Each fixed 5 × 5 task starts at (0,0). Control uses goal (4,4) and no obstacles. Horizontal and vertical detours put a single obstacle halfway along the direct route to (0,4) or (4,0). The multiple-obstacle task puts a wall at (0,1), (1,1), (2,1) with goal (4,4). BFS checks reachability and supplies only the evaluation distance.

Each target gets fresh learners. Warm starts copy only the source weights into both networks, resetting Adam, replay, exploration and counters. Scratch starts with randomly initialized weights. Both use the Milestone 8.2 settings, including the 6,000-attempt decay schedule. Training always permits all actions. Evaluation pauses training at 0, 100, 500, 1,000, 2,500, 5,000 and 10,000 attempts without resetting partially completed episodes. Frozen and random policies are measured once at zero interactions per evaluation seed. Each measurement uses 30 episodes in a separate world with seed 10,000 plus the adaptation seed. The masked diagnostic supplies external movement constraints. Unrestricted greedy play is the primary comparison.

Each invocation creates a numbered folder under both `results/neural_transfer/` and `checkpoints/neural_transfer/`. Checkpoint names identify the encoder, target, scratch or warm source, and adaptation seed. Files contain final online weights for inference. The output tables use fractions for success, shortest-path completion, blocked attempts, and stationary or cyclic endings (see 8.3.1). Loss is the latest optimizer minibatch, blank before the first update. Frozen epsilon is zero and random exploration settings are undefined.

- `measurements.csv` records actual budgets and metrics. `hashes.csv` records source integrity. `failures.csv` captures the first timeout per measurement with actions U/D/L/R and visited positions.
- `first_perfect.csv` records the first sampled budget with 30 successes for each run and condition. A blank means never observed. Earlier success can be lost later.
- `summary.csv` averages source checkpoints within each adaptation seed, then reports the mean and sample deviation across the three seed means. `by_seed.csv` and `by_source.csv` show the two margins. `source_variation.csv` summarizes variation across source means.
- `paired.csv` subtracts each matching scratch score from a warm score. `transfer.csv` summarizes those differences across adaptation seeds after averaging the three sources. `transfer_by_source.csv` retains each source separately. Each scratch observation is measured once. Source and adaptation margins describe a crossed design with shared baselines. These deviations are descriptive and the sparse budgets only bracket changes in performance.

#### Measured unrestricted success in run 2

Each entry gives scratch / warm success, averaged over adaptation seeds after averaging warm sources.

| Encoder | Target | 2,500 attempts | 10,000 attempts |
|---|---|---:|---:|
| Goal | Control | 0 / 77.8% | 33.3 / 88.9% |
| Goal | Horizontal | 0 / 0% | 0 / 55.6% |
| Goal | Vertical | 0 / 22.2% | 33.3 / 77.8% |
| Goal | Multiple | 0 / 44.4% | 33.3 / 100% |
| Blocked | Control | 100 / 100% | 100 / 100% |
| Blocked | Horizontal | 0 / 88.9% | 100 / 100% |
| Blocked | Vertical | 0 / 55.6% | 100 / 100% |
| Blocked | Multiple | 0 / 100% | 100 / 100% |

On the vertical detour at 1,000 attempts, obstacle-aware scratch reached 33.3% and warm starts reached 0%. That scratch success disappeared by 2,500. On the horizontal detour at 10,000, goal-aware warm success varied from 0% to 100% by source. Masking raised goal-aware horizontal scratch success from 0% to 100%, while warm success stayed at 55.6%. Failed warm policies cycled between valid positions. These four fixed tasks, three sources and three adaptation seeds give limited evidence about other layouts. Repeated greedy episodes often trace identical paths.

### Milestone 8.3.1 — frozen action masking diagnostics

Use the nine final networks in `checkpoints/conditioned_dqn/2/` and the corresponding `results/conditioned_dqn/2/measurements.csv`. From PowerShell run

```powershell
.\.venv\Scripts\python.exe evaluate_action_masking.py
.\.venv\Scripts\python.exe -m unittest discover
```

The evaluator checks all unrestricted final measurements against run 2 before masking and compares SHA-256 checkpoint hashes before and after. The two previously examined combinations are diagnostic cases. Each layout uses 30 episodes per condition with seed 10,000 plus the source seed (0–2). Random baselines use those same streams. BFS supplies the shortest-path reference only.

The mask supplies external collision information to every encoder, including position-only and goal-aware. Greedy selection breaks ties uniformly among valid actions with the highest original score. Masked random samples uniformly from all valid actions. With no legal exit, both masked policies attempt UP as a counted blocked move until timeout. All nine experimental layouts have exits.

Each new `results/action_masking/<run>/` contains individual measurements, environment and split summaries, per-seed split averages, checkpoint hashes and first-episode traces for both diagnostic layouts and conditions for each obstacle-aware checkpoint. Trace Q-values precede filtering. Blocked rate is the fraction of attempts leaving position unchanged. Distinct positions include the start. Revisits count subsequent arrivals at any visited cell, including self-transitions. Both are episode means. Never-left, stationary-ending and cycle-ending counts are per 30 episodes. For truncated paths the shortest suffix block repeated three times defines a stationary ending (period one) or cycle (longer period). Chance repetitions can occur. Split summaries average layouts equally within each seed and report sample deviations across three seeds.

Run 1 reproduced all 108 reference rows. Diagnostic success rose from zero to 83.3% for goal-aware and 50% for obstacle-aware policies. Position-only stayed at zero. Random success rose from 60% to 67.2%. Every masked obstacle-aware policy left the start. Three of six checkpoint-layout pairs took optimal six-step routes and three cycled until timeout. These observations measure policies with external constraints. The small, previously inspected diagnostic set and repeated deterministic paths limit claims about learned avoidance or planning.

## Milestone 8.2 — Deep Q-Network

Use the PyTorch setup below. From the repository root, run a smoke test, the sequential experiment and the test suite in PowerShell.

```powershell
.\.venv\Scripts\python.exe train_dqn.py --interactions 600 --seeds 0
.\.venv\Scripts\python.exe train_dqn.py --interactions 10000 --seeds 0 1 2 --device cpu
.\.venv\Scripts\python.exe -m unittest discover
```

On Linux use `.venv/bin/python`. Each invocation creates a new numbered run. Use the printed checkpoint path for independent CPU inference. For example, for run 2 and seed 0 use

```powershell
.\.venv\Scripts\python.exe train_dqn.py --load checkpoints/dqn/2/seed0.pt --eval-seed 10000
```

Training starts from random weights on the default 5 × 5 grid. The network maps normalized coordinates through two 32-unit ReLU layers to four linear action values. The target starts as a frozen copy. Each target is the observed reward plus 0.95 times the maximum target-network value at the next position. The goal suppresses the future term. Time limits retain it.

The starting settings in `DQNConfig` use Adam at 0.001, Huber loss, a 5,000-transition FIFO buffer and uniform minibatches of 32 sampled without replacement. Optimization starts at action 128 and repeats every four attempts. Every 100 optimizer updates the online weights replace the target weights. CPU execution uses one PyTorch thread. The device flag selects the training device. The portable inference files contain the online weights, version, dimensions and action ordering.

Both learners start from scratch and use the Milestone 7.1 interaction schedule. The tabular learning rate is 0.1. Collisions count toward budgets. Each run measures at 0, 100, 500, 1,000, 2,500, 5,000 and 10,000 actions up to the chosen limit, including the final limit. Training pauses mid-episode while separate CPU policies run 100 episodes on fresh grids with seed 10,000 plus the training seed. Greedy evaluation breaks ties randomly. The random baseline repeats the same stream at each budget. BFS only supplies the optimal length.

Under `results/dqn/<run>/`, `measurements.csv` records per-seed fractions, returns, lengths, optimal-path rates, next-action epsilon and latest minibatch loss. Training seconds cover the interval since the previous measurement. Evaluation seconds cover the current measurement. `summary.csv` reports means and sample standard deviations across seeds. Empty entries denote unavailable statistics, including loss before optimization and successful length when all episodes timed out.

## Milestone 8.1 — supervised neural Q-value approximation

Run these commands in PowerShell from the repository root with the existing virtual environment. The tested setup uses Windows AMD64, Python 3.13.14 and PyTorch 2.16.0+cpu. PyTorch may warn about optional NumPy support. These experiments use PyTorch tensors directly.

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.tensor([2,3]) @ torch.tensor([4,5]))"
.\.venv\Scripts\python.exe train_neural_q.py
.\.venv\Scripts\python.exe train_neural_q.py --load
.\.venv\Scripts\python.exe -m unittest discover
```

Use the existing `checkpoints/milestone5-seed0.json` or generate it with the first training command in Milestone 6. The script fits observed state-action values from nonterminal, traversable positions. It lists missing entries and excludes them from loss and error calculations. Greedy agreement requires identical sets of best actions at positions with all four targets.

The network divides each zero-based coordinate by its axis length minus one (minimum divisor one). Two 32-unit ReLU layers feed four linear outputs in UP, DOWN, LEFT, RIGHT order. The 1,284 parameters are trained on one CPU thread with seed 0, full-batch Adam at 0.01 and 5,000 mean squared error updates.

The first run saves `checkpoints/neural-seed0.pt`. Format version 1 identifies this architecture and encoding. The file includes dimensions, action order and weights. The separate `--load` process reads those weights and the source table for comparison. Each run prints both greedy policies and evaluates 1,000 episodes per agent with tie-breaking seed 1. BFS supplies the shortest-path reference. All targets come from the same grid used for evaluation, so the metrics describe in-sample imitation.

## Milestone 7.1 — controlled exploration

Longer episodes delay episode-based exploration decay. To compare learners at equal exploration probabilities, run both schedules from the same Milestone 6 checkpoints in PowerShell.

```powershell
.\.venv\Scripts\python.exe evaluate_adaptation.py --schedule episode
.\.venv\Scripts\python.exe evaluate_adaptation.py --schedule interaction
.\.venv\Scripts\python.exe -m unittest discover
```

Both commands write schedule-specific files under `results/` with prefixes `adaptation_episode` and `adaptation_interaction`. Omitting `--schedule` is equivalent to `--schedule episode`. The unsuffixed CSV files hold the original Milestone 7 results. Each schedule exports per-seed measurements, a `_summary.csv` with sample standard deviations and a `_trajectories.csv` with the first greedy episode replayed independently at every budget for both learners on Large-far and Top-right.

After n attempted training actions the next action uses `epsilon = 0.05 ** (min(n, 6000) / 6000)` in interaction mode. Training collisions count. The CSV records that next-action epsilon and completed episode count. Frozen rows use zero for both. All other experimental settings follow Milestone 7. Trace positions precede the action. `source_best` lists the original checkpoint's maximizing actions, including all four for unseen positions. Repeated positions can identify blocked moves or cycles. Agreement with a source action alone cannot establish why an agent chose it.

## Milestone 7 — adaptation after a layout change

Use the two original-grid checkpoints from Milestone 6. From the repository root run

```powershell
.\.venv\Scripts\python.exe -m unittest discover
.\.venv\Scripts\python.exe evaluate_adaptation.py
```

Each source seed (0 and 42) is tested on control, block-right, block-down, large-far and top-right. The layout stays fixed during each run. Scratch starts empty. Continued learning copies only Q-values into a fresh agent. This warm start restarts the random stream and exploration schedule and cannot resume an interrupted episode. Both learners inherit the same source settings (learning rate 0.1, discount 0.95, epsilon 1.0 multiplied by 0.995 after each completed episode down to 0.05). Episode lengths can differ, so epsilon at an action budget can differ too.

For each matched adaptation seed 0–4, measure at 0, 100, 500, 1,000, 2,500, 5,000 and 10,000 attempted training actions, including collisions. Training continues from the same episode after measurement. Each measurement uses 100 greedy episodes in a separate world with a fresh tie-breaking generator seeded at 10,000 plus the adaptation seed. Evaluation consumes zero training actions and performs no updates. The frozen result is measured once per seed and layout and repeated at each budget with zero interactions. BFS supplies only the shortest-path reference.

The ignored `results/adaptation.csv` contains per-seed metrics. `results/adaptation_summary.csv` reports means and sample standard deviations across five seeds separately for each source, layout, group and budget. Success rates are fractions. Successful lengths exclude runs with zero successes, with the contributing count recorded. Empty cells indicate undefined statistics. Scratch runs repeat across source seeds under identical settings and should count only once in pooled comparisons.

## Milestone 6 — frozen policy evaluation

Changes occur between experiments. Each layout stays fixed throughout every episode. The six scenarios are `control`, `block-right` (obstacle at 0,1), `block-down` (1,0), `large` (7 × 7 with the original goal), `large-far` (7 × 7 with goal 6,6) and `top-right` (5 × 5 with goal 0,4). All inherit the checkpoint start, rewards and step limit.

Use the existing checkpoints for the last two commands. On a fresh checkout, create the two source policies once on the default grid using the first two commands.

```powershell
.\.venv\Scripts\python.exe train_q_learning.py --seed 0 --save-checkpoint checkpoints/milestone5-seed0.json
.\.venv\Scripts\python.exe train_q_learning.py --seed 42 --save-checkpoint checkpoints/milestone6-seed42.json
.\.venv\Scripts\python.exe evaluate_environment_changes.py --checkpoint checkpoints/milestone5-seed0.json --seed 0 --render control
.\.venv\Scripts\python.exe evaluate_environment_changes.py --checkpoint checkpoints/milestone6-seed42.json --seed 0 --render control
```

Replace `control` with any scenario name to display its first greedy episode, or omit `--render control` for metrics alone. Each scenario runs 1,000 episodes per policy. The random stream restarts at the supplied evaluation seed and greedy tie-breaking at that seed plus one. Both checkpoints therefore share a reproducible baseline. Greedy play disables exploration and updates. Unseen positions have four equal zero values, so ties there are random. Breadth-first search checks reachability and reports the minimum move count independently of action selection.

## Train and evaluate Q-learning

### Save and evaluate a checkpoint

The following PowerShell commands run in separate Python processes. The first trains and saves a version 1 JSON checkpoint. The second rebuilds the saved environment and evaluates the greedy policy for 1,000 episodes. Add `--render` to inspect the first episode or `--episodes N` to change the evaluation count.

```powershell
.\.venv\Scripts\python.exe train_q_learning.py --seed 0 --save-checkpoint checkpoints/seed0.json
.\.venv\Scripts\python.exe evaluate_q_learning.py --checkpoint checkpoints/seed0.json --seed 1
```

The evaluation seed controls tie-breaking and defaults to the training seed plus one for CLI-trained agents. Each checkpoint records the environment, training count, seed, hyperparameters, final epsilon and sparse Q-table. Positions are integer pairs and actions use enum names. Python's JSON float representation round-trips finite Q-values. Checkpoints support evaluation only. Generated files under `checkpoints/` are ignored by Git.

From the repository root in PowerShell, run the two seeded experiments. Add `--render` to display the first greedy evaluation episode. Each invocation trains a fresh agent.

```powershell
.\.venv\Scripts\python.exe train_q_learning.py --seed 0 --render
.\.venv\Scripts\python.exe train_q_learning.py --seed 42
.\.venv\Scripts\python.exe -m unittest discover -v
```

The default is 1,000 training episodes. Override it with `--episodes N`. The `train()` function returns each episode's reward, length, ending and epsilon in memory. The CLI summarizes consecutive batches of 100 and prints a policy grid. Arrows show the first maximizing action in enum order for each cell when values tie. During play the agent breaks ties uniformly at random.

The table starts with zero for every position-action pair. After each attempted move the learner applies `Q ← Q + α(target − Q)` with learning rate 0.1. At the goal the target equals the observed reward. Otherwise it is the reward plus 0.95 times the largest next-position Q-value. This includes time-limit truncations because the step budget cuts off observation while the underlying position still has future value.

Training starts at epsilon 1.0 and multiplies it by 0.995 after each episode down to 0.05. These parameters can be configured on `QLearningAgent`. After training, each policy runs 1,000 evaluation episodes on the same default layout. Greedy evaluation uses a separate tie-breaking generator seeded with `seed + 1`. It performs no updates or exploration. The random baseline uses the original seed.

## Evaluate the random baseline

Run 1,000 episodes on the default 5 × 5 grid from the repository root in PowerShell. The default seed is 0. Pass another integer to reproduce a different run.

```powershell
.\.venv\Scripts\python.exe evaluate_random.py --seed 0
```

One agent draws uniformly from all four actions, including blocked moves. Its random stream continues across episodes while the runner resets the world each time. The report gives success and truncation rates, mean total reward, mean episode length and mean steps among successful episodes (`N/A` if none succeed).

To inspect the first episode for the same seed, render the starting grid and each attempted move.

```powershell
.\.venv\Scripts\python.exe evaluate_random.py --seed 0 --render
```

## Run GridWorld

From the repository root in PowerShell, display the default grid and run the tests with the existing virtual environment.

```powershell
.\.venv\Scripts\python.exe gridworld.py
.\.venv\Scripts\python.exe -m unittest discover -v
```

Use zero-based `(row, column)` coordinates. Rows increase downward. The default start is the upper left and the default goal is the lower right.

```python
from gridworld import Action, GridWorld

world = GridWorld(rows=1, columns=3, max_steps=2, movement_reward=-0.5, goal_reward=5)
first = world.step(Action.RIGHT)
assert first.position == (0, 1) and first.reward == -0.5
last = world.step(Action.RIGHT)
assert last.reward == 5.0 and last.terminated and not last.truncated

assert world.reset() == (0, 0)
world.step(Action.LEFT)  # Blocked at the boundary, consumes step 1.
last = world.step(Action.RIGHT)
assert last.truncated and not last.terminated and world.step_count == 2
```

`step()` returns a frozen `StepResult(position, reward, terminated, truncated)`. Every valid action consumes one step, including a collision with an obstacle or boundary. The default movement reward is −1.0. Reaching the goal pays +10.0 instead, including on the final allowed step. The default limit is 100 steps. Rewards must be finite integers or floats representable as floats, and the limit must be a positive integer.

After either ending, `step()` raises `RuntimeError`. Call `reset()` to restore the start and clear the counter. If the start is the goal, the episode begins terminated, with zero actions and no reward issued.

Rendering uses `A` for the agent (including at the goal), `G` for the goal, `#` for obstacles and `.` for empty cells. Layout validation permits unreachable goals.

## Recommended local environment

Use Python 3.13.14 and the standard library's `venv` module. A project-local `.venv` keeps future experiment dependencies isolated. To create it later, run these commands from the repository root in PowerShell using the Windows app alias verified on this machine.

```powershell
$pythonExe = Join-Path $env:LOCALAPPDATA 'Microsoft\WindowsApps\python3.13.exe'
& $pythonExe -m venv .venv
.\.venv\Scripts\python.exe --version
```

Use `.\.venv\Scripts\python.exe` to run project code directly. Activation is optional.
