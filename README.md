# MNIST 3/8: BGGC, GGC, and DPFL

Open [DPFL_GGC_experiments.ipynb](DPFL_GGC_experiments.ipynb), restart its Python kernel after this replacement, and run all cells. The previous regression and validation-sampling experiments have been removed.

## Data, neural network, and losses

- Use only the existing `data/MNIST/raw` files. Loading sets `download=False`.
- Keep digits 3 and 8, remapped to 0 and 1; pixels are scaled to [0,1].
- Split MNIST's TRAIN images into globally disjoint client training and validation sets. The TEST split does not enter selection or OPT.
- Client 0 is balanced. Other clients' digit-8 proportions range from 15% to 85%, with the same prior in their training and validation sets.
- Use the course notebook's SmallCNN: two convolution/pooling blocks (8 and 16 channels), a 32-unit hidden layer, and two output logits. There are 26,434 parameters, no batch normalization, and no dropout.
- **LocalOpt:** SGD with momentum 0.9 on cross-entropy, a differentiable training surrogate.
- **All selection and plotted rewards:** negative 0-1 validation loss, computed by counting incorrect argmax predictions on the complete fixed validation set. Reward equals accuracy minus one; 0 is best. Cross-entropy is never used to score collaborator subsets.

## Initialization and BGGC

All clients receive the **same initial CNN parameters**. Each runs exactly one initialization LocalOpt call, containing five epochs by default. This common initialization makes parameter averaging meaningful.

BGGC then constructs each fixed candidate neighborhood from the initialized models. Default `B_C=3` counts external peers, excluding self. Its two passes actually receive model vectors in batches and maintain running sums: first sum all candidates, then receive models again in the seeded decision order. At most three peer vectors occur in a logical batch; the selected neighborhood also has at most three peers.

The notebook reports selected peers and batch counters. These simulate communication: the single Python process still stores the simulated clients' individual states. This is not a distributed deployment or a claim that the process globally stores only B_C vectors.

## Experiment 1: frozen weights

After initialization and BGGC, run a separate frozen GGC study without further LocalOpt or aggregation updates. It considers **all other initialized clients**, with the same B_C external-peer cap, rather than restricting GGC to BGGC's own previous output. Every call uses the same parameters and validation data. Plot average reward through call t against brute-force OPT.

OPT includes the empty external set and searches exactly the same full peer pool under the same cap. With nine peers and B_C=3, 130 subsets are feasible. GGC's upper-set queries also need rewards of larger, infeasible sets, so all 512 rewards are cached once. Repeated calls change only shuffle/coin randomness. DPFL's smaller-neighborhood OPT is a different comparator, always labelled and evaluated within its own feasible pool.

The average estimates GGC's expected reward and need not approach OPT. Coincident curves can mean GGC already achieves OPT on every call of this snapshot. The 0-1 objective has ties; no different outcome is forced.

## Experiment 2: DPFL

Start separately from the same initialized models and the same BGGC neighborhoods. Each round finishes LocalOpt for all clients, freezes all resulting parameters, selects collaborators, and commits all selected aggregates simultaneously. BGGC is not rerun. Exact OPT is diagnostic only and never controls training.

The notebook contains the three requested plots:

1. Same-round OPT reward and GGC reward for the chosen client.
2. Current GGC reward and its average from round 1 through t.
3. Count of visited decisions with raw, unclipped `a+b < 0` inside each round's GGC call.

The count uses tolerance `1e-12` to exclude floating-point roundoff. Rewards change in increments of one validation error, much larger than this tolerance. A negative raw sum witnesses a violation; no encountered witnesses does not prove submodularity.

## Files and defaults

| File | Purpose |
| --- | --- |
| `tools.py` | MNIST partitions, CNN, LocalOpt, 0-1 reward, parameter averaging |
| `selection.py` | GGC, two-pass BGGC, cached GGC, brute-force OPT |
| `experiments.py` | Initialization and the two experiment protocols |
| `DPFL_GGC_experiments.ipynb` | Configuration, explanations, four simple plots |
| `results/` | Four PNG figures and three CSV tables |

Defaults: 10 clients, 320 training and 160 validation images per client, five initialization epochs, one local epoch per DPFL round, 20 DPFL rounds, 500 frozen GGC calls, batch size 64, learning rate 0.05, and CPU execution with two PyTorch threads. All model averages have equal client weights because training-set sizes are equal. Self is always included exactly once. Change the configuration cell to adjust these choices.

Increasing B_C enlarges the DPFL candidate pool and its exact search: at most 2^B_C subsets per selected client/round. Its GGC processes every candidate in the fixed neighborhood. The separate frozen study uses the full peer pool with an active cap and caches 2^(N_CLIENTS-1) rewards. BGGC and GGC count the budget in external peers consistently.

## Run

From this folder, use your existing PyTorch environment or install the dependencies if needed:

```powershell
python -m pip install -r requirements.txt
python run_experiments.py
python -m unittest discover -s tests -v
```

The runner executes notebook cells in-process using IPython, saves embedded plots, and avoids separate-kernel socket startup issues in some Windows environments. You can also use your normal notebook editor. Data is never downloaded.

The implementation follows the selection mechanism with the documented external-peer convention; it is not a reproduction of the paper's reported numerical results. DPFL cites RGL's selected-set Corollary 2, without claiming GGC inherits RGL's convergence or regret rate. Here OPT and all plotted rewards concern validation classification error, not a poisoning-robustness guarantee.

Model reference: [course MNIST notebook](../../Lectures/L4/federated_poisoning_activity_mnist.ipynb). Algorithm reference: [DPFL paper](../DPFL.pdf), Sections 3.2-3.3 and Appendices B-D.
