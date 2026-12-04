"""MNIST38 initialization, frozen GGC calls, and synchronous DPFL."""

import numpy as np

from tools import aggregate, initialize_models, local_opt, make_reward
from selection import bggc, exact_opt, ggc, ggc_from_table


def initialize_experiment(
    clients, init_epochs=5, batch_size=64, learning_rate=0.05,
    budget=3, seed=7, verbose=False,
):
    """One LocalOpt call per client from a COMMON model, then initial BGGC.

    The returned models are not aggregated here. Both later experiments start
    from this same initialized snapshot and the same fixed neighborhoods.
    """
    models = initialize_models(clients, epochs=init_epochs, batch_size=batch_size,
                               learning_rate=learning_rate, seed=seed)
    neighborhoods, info = [], []
    for k, client in enumerate(clients):
        result = bggc(models, k, make_reward(client["validation"]),
                      budget=budget, seed=seed + 100 + k)
        neighborhoods.append(result["selected"])
        info.append({"client": k, **result})
        if verbose:
            print(f"BGGC client {k}: {sorted(result['selected'])}", flush=True)
    return models, neighborhoods, info


def frozen_experiment(
    models, validation, target=0, candidates=None, calls=500, seed=100,
    tolerance=1e-12, budget=None,
):
    """Frozen weights and validation: exact OPT once, fresh GGC on each call."""
    if calls < 1:
        raise ValueError("calls must be positive")
    if candidates is None:
        candidates = [i for i in range(len(models)) if i != target]
    optimum, optimum_reward, rewards = exact_opt(
        models, target, make_reward(validation), candidates, budget=budget,
    )
    rng = np.random.default_rng(seed)
    chosen_rewards, violations = [], []
    for _ in range(calls):
        chosen, count = ggc_from_table(
            rewards, candidates, seed=int(rng.integers(0, 2**31 - 1)),
            tolerance=tolerance, budget=budget,
        )
        chosen_rewards.append(rewards[chosen])
        violations.append(count)
    chosen_rewards = np.array(chosen_rewards)
    return {
        "rewards": chosen_rewards,
        "average_rewards": np.cumsum(chosen_rewards) / np.arange(1, calls + 1),
        "opt_reward": optimum_reward, "opt_set": optimum,
        "violations": np.array(violations),
    }


def dpfl_experiment(
    clients, initial_models, neighborhoods, rounds=20, local_epochs=1,
    batch_size=64, learning_rate=0.05, seed=100, target=0,
    tolerance=1e-12, verbose=False,
):
    """LocalOpt -> frozen selection -> simultaneous model aggregation.

    OPT is diagnostic only and uses the same fixed neighborhood and same
    post-LocalOpt snapshot as the chosen client's GGC call.
    """
    if rounds < 1 or len(clients) != len(initial_models) or len(clients) != len(neighborhoods):
        raise ValueError("positive rounds and one model/neighborhood per client are required")
    if not 0 <= target < len(clients):
        raise ValueError("target must index a client")
    models = [w.detach().clone() for w in initial_models]
    rng = np.random.default_rng(seed)
    history, local_history = [[w.clone() for w in models]], []
    chosen_rewards, optimal_rewards, violations = [], [], []
    for t in range(rounds):
        # Finish ALL local training before computing any client's aggregate.
        local_models = [
            local_opt(models[k], client["train"], epochs=local_epochs,
                      batch_size=batch_size, learning_rate=learning_rate,
                      seed=seed + 1000 * (t + 1) + k)
            for k, client in enumerate(clients)
        ]
        local_history.append([w.clone() for w in local_models])
        next_models = []
        for k, client in enumerate(clients):
            candidates = neighborhoods[k]
            evaluate = make_reward(client["validation"])
            call_seed = int(rng.integers(0, 2**31 - 1))
            if k == target:
                optimum, optimum_reward, rewards = exact_opt(local_models, k, evaluate, candidates)
                chosen, count = ggc_from_table(rewards, candidates, seed=call_seed, tolerance=tolerance)
                chosen_rewards.append(rewards[chosen])
                optimal_rewards.append(optimum_reward)
                violations.append(count)
            else:
                chosen, count = ggc(local_models, k, evaluate, candidates=candidates,
                                    seed=call_seed, tolerance=tolerance)
            next_models.append(aggregate(local_models, k, chosen))
        models = next_models  # commit only after every client has selected
        history.append([w.clone() for w in models])
        if verbose and (t == 0 or (t + 1) % 5 == 0 or t + 1 == rounds):
            print(f"DPFL round {t + 1}/{rounds}: client {target} reward={chosen_rewards[-1]:.4f}, "
                  f"OPT={optimal_rewards[-1]:.4f}", flush=True)
    chosen_rewards = np.array(chosen_rewards)
    return {
        "rounds": np.arange(1, rounds + 1), "rewards": chosen_rewards,
        "average_rewards": np.cumsum(chosen_rewards) / np.arange(1, rounds + 1),
        "opt_rewards": np.array(optimal_rewards), "violations": np.array(violations),
        "models": models, "model_history": history, "local_history": local_history,
    }
