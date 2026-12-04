# DPFL / GGC reward experiments

Open **[DPFL_GGC_experiments.ipynb](DPFL_GGC_experiments.ipynb)** and run its cells from top to bottom. Scientific tools live in `ggc_experiments/`; the notebook contains the experimental layout, explanations, plots, and exported results.

## Setup and execution

Use Python 3.10 or later. From this folder, install dependencies if needed:

```powershell
python -m pip install -r requirements.txt
```

Select that Python environment as the notebook kernel. You can also execute the complete notebook without opening a notebook editor:

```powershell
python run_experiments.py
```

This executes the cells in-process using IPython, saves rich outputs into the notebook, and writes figures, CSV tables, and configuration metadata into `results/`. It does not need a separate kernel process or local network sockets. For conventional execution in a separate Jupyter kernel, use `python run_experiments.py --kernel`. A faster smoke run uses fewer restarts, rounds, and seeds:

```powershell
python run_experiments.py --quick --output quick_run.ipynb
```

Use `--quick --output quick_run.ipynb` to preserve the full notebook's executed outputs. Quick runs write their exports into `results/quick/`. Full runs use `results/full/`.

## Default experiment

- Seven clients; two-feature linear regression without an intercept.
- Per client: 200 training, 500 validation, and 500 test examples, drawn independently.
- Features are standard Gaussian. Labels are `x @ theta_i + noise`, with noise standard deviation 0.1.
- The focus client has parameter `[1, 1]`; peer parameters are spread around it by a heterogeneity parameter `h`.
- Equal aggregation weights. Self is always included exactly once.
- Shared zero initialization and five warm-up gradient steps.
- LocalOpt uses five full-batch gradient steps with learning rate 0.05.
- Forty DPFL rounds, 500 frozen GGC restarts, five independent data seeds.
- Each fixed candidate neighborhood contains the other six clients. The default external-peer budget is six.

Reward is **negative validation half-MSE**, evaluated on averaged model parameters. All 64 subset rewards are cached for each frozen snapshot. Brute-force OPT includes the empty external set and uses the same candidate pool, budget, model snapshot, and validation objective as GGC. Exact reward ties in OPT are resolved by fewer peers, then mask order.

## Experiments included

1. **Known counterexample:** reproduce the fixed models `0, +1, -1`, the four rewards, and negative raw-gain sum.
2. **Frozen restarts:** individual reward, cumulative average, OPT, best-so-far reward, average gap, and witnessed violations. Models never change between calls. A separately labelled hand-constructed stress snapshot contrasts with the unmodified warm-up snapshot; it never enters DPFL training.
3. **Validation-distribution sweep:** change only the focus client's validation target, preserving all model parameters, features, and residual noise.
4. **Inter-client heterogeneity sweep:** change peer task parameters, rebuild warm-up models, and freeze a separate snapshot per condition. The focus task, feature draws, and noise draws remain paired across conditions.
5. **Synchronous DPFL:** LocalOpt for all clients, freeze all models, compute diagnostics and GGC, then commit all aggregates simultaneously.
6. **Independent seed replications** and an optional active-budget comparison.

## Interpretation

- Repeated frozen GGC calls estimate its expected reward. They do not learn toward OPT. Best-of-restarts is a separately labelled selection procedure.
- No LocalOpt calls alone does not ensure fixed weights: the frozen experiment also suppresses aggregation updates.
- During training, reward tables and OPT change. The same-round gap `OPT reward - GGC reward` measures selection quality. Collaboration gain is `GGC reward - local-only reward` on that same snapshot. A rising historical reward average alone does not establish improved selection.
- The violation count is based on **raw** gains, before clipping, with absolute tolerance `1e-10`. Count per call, fraction of visited decisions, and summed violation magnitude are distinct quantities.
- A negative raw sum witnesses a diminishing-returns violation. A GGC path with no witnesses does not prove submodularity. The global audit checks all 240 adjacent-context inequalities for six peers, independently of the chosen budget.
- Sweeps show variation across independent data seeds. Plot bands/error bars are one sample standard deviation across seed-level results, not confidence intervals and not independent GGC calls treated as independent datasets.
- Increasing label-noise variance alone adds a constant to population squared loss. The validation sweep therefore shifts the mean target rather than only adding noise. No monotonic relation between heterogeneity and violations is assumed.
- Test data never enters GGC, OPT, warm-up, or LocalOpt. Test reward is recorded only as a held-out diagnostic; do not use it to tune selection or stopping.
- A budget smaller than six with all six candidates is an **active-cap mechanism variant**. The default avoids that confound. Users can instead supply fixed smaller neighborhoods to `simulate_dpfl` to match a bounded-neighborhood setup.

This is a reduced mechanism study, not a numerical reproduction of the paper. It fixes neighborhoods directly and does not implement initial BGGC graph construction, attacks, or neural-network training. DPFL cites RGL's selected-set Corollary 2; it does not claim GGC reaches RGL's convergence or cumulative regret rate. The notebook does not interpret negative reward ratios as approximation guarantees.

## Python modules

| File | Responsibility |
| --- | --- |
| `ggc_experiments/data.py` | Paired synthetic data, immutable splits, local optimization, warm-up, validation shifts |
| `ggc_experiments/objective.py` | Frozen weighted aggregation, reward tables, exact OPT, complete submodularity audit |
| `ggc_experiments/selection.py` | Seeded GGC and raw per-decision traces |
| `ggc_experiments/experiments.py` | Frozen restarts, both sweeps, synchronous DPFL |
| `ggc_experiments/plots.py` | Reusable figures; the notebook controls display and saving |
| `run_experiments.py` | Execute and save the notebook |

To inspect a particular decision, examine `FrozenExperiment.example_result.decisions`. Subset masks index positions in `RewardTable.candidates`; use `table.peers(mask)` to recover global client IDs.

## Verification

From the workspace root:

```powershell
python -m unittest discover -s DPFL_GGC_experiments/tests -v
```

The tests compare cached rewards against an independent direct prediction/MSE calculation, verify the analytical counterexample, enforce budgets and snapshot isolation, and check synchronous updates and diagnostic-only OPT.

References: [DPFL paper](../Research%20project/DPFL.pdf), [RGL paper](../Research%20project/RGL%20algo%20-%20GGC.pdf), and the [theoretical exploration](../Research%20project/person2.md).
