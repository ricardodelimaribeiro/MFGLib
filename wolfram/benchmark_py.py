"""
benchmark_py.py
---------------
Benchmarks FictitiousPlay on the four Bench-MFG environments using
the MFGLib Python/PyTorch implementation.  Appends one JSON record per
environment to wolfram/benchmark_history.jsonl and prints a summary table.

Usage:
    python wolfram/benchmark_py.py
"""

from __future__ import annotations

import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

import torch
from mfglib.alg.fictitious_play import FictitiousPlay
from mfglib.env import Environment
from mfglib.scoring import exploitability_score

HISTORY_FILE = Path(__file__).parent / "benchmark_history.jsonl"

# ------------------------------------------------------------------ #
# Git commit                                                          #
# ------------------------------------------------------------------ #
try:
    git_commit = subprocess.check_output(
        ["git", "-C", str(Path(__file__).parent.parent),
         "rev-parse", "--short", "HEAD"],
        text=True,
    ).strip()
except Exception:
    git_commit = "unknown"

timestamp = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")

# ------------------------------------------------------------------ #
# Environment factories (match wolfram/environments.wl definitions)  #
# ------------------------------------------------------------------ #

def contraction_game(T: int, switch_cost: float = 1.0, cong_coeff: float = 1.0):
    mu0 = torch.tensor([0.5, 0.5])
    def reward_fn(env, t, Lt):
        mu = Lt.sum(dim=-1)          # marginal over actions, shape (2,)
        r = torch.zeros(2, 2)
        r[:, 1] = -switch_cost       # action index 1 = switch
        r -= cong_coeff * mu.unsqueeze(-1)
        return r
    def transition_fn(env, t, Lt):
        # prob[dst, src, a]: a=0 stay, a=1 switch
        P = torch.zeros(2, 2, 2)
        P[0, 0, 0] = P[1, 1, 0] = 1.0   # stay
        P[1, 0, 1] = P[0, 1, 1] = 1.0   # switch
        return P
    return Environment(T=T, S=(2,), A=(2,), mu0=mu0,
                       r_max=switch_cost + cong_coeff,
                       reward_fn=reward_fn, transition_fn=transition_fn)


def rock_paper_scissors(T: int):
    mu0 = torch.tensor([1/3., 1/3., 1/3.])
    A_mat = torch.tensor([[0., -1., 1.], [1., 0., -1.], [-1., 1., 0.]])
    def reward_fn(env, t, Lt):
        mu = Lt.sum(dim=-1)          # (3,)
        rwd = (A_mat @ mu).unsqueeze(-1).expand(3, 3)
        return rwd
    def transition_fn(env, t, Lt):
        # next state = action (0-indexed)
        P = torch.zeros(3, 3, 3)
        for a in range(3):
            P[a, :, a] = 1.0
        return P
    return Environment(T=T, S=(3,), A=(3,), mu0=mu0, r_max=1.0,
                       reward_fn=reward_fn, transition_fn=transition_fn)


def lasry_lions_chain(T: int, n_states: int = 10,
                      noise_probs=(0.025, 0.95, 0.025),
                      crowd_penalty: float = 1.0,
                      move_penalty: float = 0.1,
                      center_attraction: float = 0.5):
    mu0 = torch.full((n_states,), 1.0 / n_states)
    np_ = torch.tensor(noise_probs)
    center = (n_states - 1) / 2.0   # 0-indexed center
    action_dirs = [-1, 0, 1]
    noise_dirs  = [-1, 0, 1]

    # Precompute transition tensor (independent of mean field)
    P = torch.zeros(n_states, n_states, 3)
    for src in range(n_states):
        for ai, ad in enumerate(action_dirs):
            for ni, nd in enumerate(noise_dirs):
                dst = min(max(src + ad + nd, 0), n_states - 1)
                P[dst, src, ai] += np_[ni].item()

    def reward_fn(env, t, Lt):
        mu = Lt.sum(dim=-1)          # (n_states,)
        s_idx = torch.arange(n_states, dtype=torch.float32)
        r = torch.zeros(n_states, 3)
        for ai, ad in enumerate(action_dirs):
            r[:, ai] = (-move_penalty * abs(ad)
                        - center_attraction * (s_idx - center) ** 2
                        - crowd_penalty * mu)
        return r

    def transition_fn(env, t, Lt):
        return P

    return Environment(T=T, S=(n_states,), A=(3,), mu0=mu0,
                       r_max=abs(center_attraction * center**2) + crowd_penalty + move_penalty,
                       reward_fn=reward_fn, transition_fn=transition_fn)


def no_interaction_chain(T: int, n_states: int = 10,
                         noise_probs=(0.025, 0.95, 0.025),
                         move_penalty: float = 0.1):
    mu0 = torch.full((n_states,), 1.0 / n_states)
    np_ = torch.tensor(noise_probs)
    action_dirs = [-1, 0, 1]
    noise_dirs  = [-1, 0, 1]

    P = torch.zeros(n_states, n_states, 3)
    for src in range(n_states):
        for ai, ad in enumerate(action_dirs):
            for ni, nd in enumerate(noise_dirs):
                dst = min(max(src + ad + nd, 0), n_states - 1)
                P[dst, src, ai] += np_[ni].item()

    def reward_fn(env, t, Lt):
        s_idx = torch.arange(n_states, dtype=torch.float32)
        r = torch.zeros(n_states, 3)
        for ai, ad in enumerate(action_dirs):
            r[:, ai] = s_idx / (n_states - 1) - move_penalty * abs(ad)
        return r

    def transition_fn(env, t, Lt):
        return P

    return Environment(T=T, S=(n_states,), A=(3,), mu0=mu0, r_max=1.0,
                       reward_fn=reward_fn, transition_fn=transition_fn)


# ------------------------------------------------------------------ #
# Benchmark suite                                                     #
# ------------------------------------------------------------------ #

bench_envs = [
    ("ContractionGame", "T=5 S=2 A=2",   contraction_game(5),          2, 2),
    ("RPS",             "T=5 S=3 A=3",   rock_paper_scissors(5),       3, 3),
    ("LasryLions",      "T=5 S=10 A=3",  lasry_lions_chain(5, 10),    10, 3),
    ("NoInteraction",   "T=5 S=10 A=3",  no_interaction_chain(5, 10), 10, 3),
    ("LasryLions",      "T=10 S=20 A=3", lasry_lions_chain(10, 20),   20, 3),
    ("NoInteraction",   "T=10 S=20 A=3", no_interaction_chain(10, 20),20, 3),
]

N_WARMUP       = 3
N_TIMING_ITERS = 20
N_CONV_ITERS   = 50

print(f"Python/PyTorch FictitiousPlay Benchmark  [{timestamp}  commit:{git_commit}]")
print("-" * 75)
print(f"{'Env (config)':<28} {'ms/iter':>12} {'expl@' + str(N_CONV_ITERS):>18}  notes")
print("-" * 75)

for env_name, config, env, n_s, n_a in bench_envs:
    T   = env.T
    pi0 = torch.full((T + 1, n_s, n_a), 1.0 / n_a)
    fp  = FictitiousPlay(alpha=0.0)

    def safe_solve(n_iter):
        """solve() but fall back to step_next_state loop if expl0=0 triggers ZeroDivisionError."""
        try:
            return fp.solve(env, pi_0=pi0.clone(), max_iter=n_iter, atol=None, rtol=None)
        except ZeroDivisionError:
            from mfglib.scoring import exploitability_score
            state = fp.init_state(env, pi0.clone())
            pis, expls = [state.pi], [float(exploitability_score(env, state.pi))]
            for _ in range(n_iter):
                state = fp.step_next_state(state, None, None)
                pis.append(state.pi)
                expls.append(float(exploitability_score(env, state.pi)))
            return pis, expls, []

    # warmup
    safe_solve(N_WARMUP)

    # timing: N_TIMING_ITERS individual steps
    t0 = time.perf_counter()
    for _ in range(N_TIMING_ITERS):
        safe_solve(1)
    ms_per_iter = (time.perf_counter() - t0) * 1000.0 / N_TIMING_ITERS

    # convergence
    pis, expls, _ = safe_solve(N_CONV_ITERS)
    expl = expls[-1]

    record = {
        "timestamp":      timestamp,
        "git_commit":     git_commit,
        "runtime":        "python",
        "env":            env_name,
        "config":         config,
        "T":              T,
        "nS":             n_s,
        "nA":             n_a,
        "n_timing_iters": N_TIMING_ITERS,
        "n_conv_iters":   N_CONV_ITERS,
        "ms_per_iter":    round(ms_per_iter, 4),
        "exploitability": round(float(expl), 6),
    }

    with open(HISTORY_FILE, "a") as f:
        f.write(json.dumps(record) + "\n")

    label = f"{env_name} ({config})"
    print(f"{label:<28} {ms_per_iter:>12.3f} {expl:>18.4f}")

print("-" * 75)
print(f"Results appended to: {HISTORY_FILE}")
