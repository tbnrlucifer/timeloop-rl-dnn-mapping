#!/usr/bin/env python3
"""Unified Two-Stage RL + GAMMA runner under native Timeloop + Accelergy 0.3.

Modes (all capped at the exact same unique Timeloop evaluation budget):
  - gamma_only        : Native random Gen 0 -> uninterrupted GAMMA (420 evals)
  - hybrid_proxy_util : Utilization-aware reuse-proxy PPO (0 TL evals) ->
                        diverse max-utilization Gen 0 -> uninterrupted GAMMA (420 evals)
  - hybrid_real_edp   : Short-horizon PPO on real Accelergy 0.3 EDP (120 evals) ->
                        cached Top-20 Gen 0 (0 extra evals) -> uninterrupted GAMMA (300 evals)

Leaves all existing scripts untouched. Writes JSON results under:
  results/experiments/two_stage_acc03/<mode>/
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.optim as optim

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "gamma-timeloop").exists():
    ROOT = Path.home() / "timeloop-rl-dnn-mapping"

sys.path.insert(0, str(ROOT / "gamma-timeloop" / "src"))
sys.path.insert(0, str(ROOT / "Computationally-Efficient-DNN-Mapping"))

from gamma_lpf_env import GammaLPFEnv  # noqa: E402
from rl_script_fixed import (  # noqa: E402
    DEVICE,
    ActorCriticNetwork,
    assign_increasing_values,
    build_init_tuples,
    compute_reuse,
    format_mapping_dict,
    getmapping,
    ppo_update,
    swapTupleList,
    tuples_to_state,
)
from timeloop_env import TimeloopEnv  # noqa: E402

IN_CONFIG_DIR = str(ROOT / "gamma-timeloop" / "src" / "in_config_3d")

WORKLOADS: dict[str, list[int]] = {
    "small":         [1, 16, 8, 32, 32, 32, 3, 3, 3],
    "baseline":      [1, 32, 16, 120, 120, 120, 3, 3, 3],
    "spatial-heavy": [1, 32, 16, 224, 224, 224, 3, 3, 3],
    "channel-heavy": [1, 128, 64, 56, 56, 56, 3, 3, 3],
    "pointwise":     [1, 64, 32, 112, 112, 112, 1, 1, 1],
}

PAPER_LOOP_ORDERINGS = [
    ([8, 7, 6, 5, 4, 3, 2, 1], False),
    ([1, 2, 3, 4, 5, 6, 7, 8], False),
    ([8, 7, 6, 5, 4, 3, 2, 1], True),
    ([1, 2, 3, 4, 5, 6, 7, 8], True),
    ([1, 2, 3, 4, 5, 6, 8, 7], False),
    ([1, 2, 3, 4, 5, 8, 6, 7], False),
    ([1, 2, 3, 4, 8, 5, 6, 7], False),
    ([1, 2, 3, 4, 5, 7, 6, 8], False),
    ([1, 2, 3, 4, 7, 5, 6, 8], False),
    ([1, 2, 3, 7, 4, 5, 6, 8], False),
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_tuples(tuples: list[Any]) -> list[tuple[int, int]]:
    return [(int(x[0]), int(x[1])) for x in tuples]


def tuple_sig(tuples: list[tuple[int, int]]) -> str:
    return json.dumps([[int(a), int(b)] for a, b in tuples], separators=(",", ":"))


def initial_input_list_from_dim(dim: list[int]) -> list[int]:
    # Timeloop dim = [N, K, C, F, P, Q, R, S, T] -> PPO order = [R, S, T, P, Q, F, C, K]
    return [dim[6], dim[7], dim[8], dim[4], dim[5], dim[3], dim[2], dim[1]]


def compute_pe_util(memmap: list[list[tuple[int, int]]], max_pes: int = 256) -> float:
    pe = 1
    for _, fac in memmap[0]:
        pe *= int(fac)
    return min(1.0, pe / float(max_pes))


def structural_sig(memmap: list[list[tuple[int, int]]]) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
    """Signature of spatial and RF loop factor products to enforce Gen 0 diversity."""
    def level_products(lvl):
        d: dict[int, int] = {}
        for lid, fac in lvl:
            d[int(lid)] = d.get(int(lid), 1) * int(fac)
        return tuple(sorted(d.items()))
    return (level_products(memmap[0]), level_products(memmap[1]))


def util_aware_proxy_reward(
    memmap: list[list[tuple[int, int]]],
    wt_threshold: int,
    ot_threshold: int,
    pe_power: float = 4.0,
) -> tuple[float, float, float, bool]:
    """Bakshi & Johnsson potential-reuse reward weighted by PE utilization^pe_power."""
    norm_factor = 4096.0
    alpha = 4.321
    clip = 25.0
    w_sp, w_rf, o_sp, o_rf = compute_reuse(memmap)
    w, o = w_sp * w_rf, o_sp * o_rf
    pe_util = compute_pe_util(memmap)
    raw_reuse = float(
        np.clip((w / norm_factor + 1.0) ** alpha + (o / norm_factor + 1.0) ** alpha, 0.0, clip)
    )
    passed = (w >= wt_threshold) and (o >= ot_threshold)
    util_weight = pe_util ** pe_power
    shaped = (raw_reuse * util_weight) if passed else 0.0
    return shaped, raw_reuse * util_weight, pe_util, passed


class BudgetedAccelergy03Evaluator:
    """Single canonical evaluator with Accelergy 0.3 ERT verification,
    global deduplication cache, strict unique-eval cap, and trajectory logging.
    """

    def __init__(
        self,
        workload: str,
        dimension: list[int],
        max_unique_evals: int,
        tmp_dir: Path,
        t0_wall: float,
        t0_cpu: float,
    ):
        self.workload = workload
        self.dimension = list(dimension)
        self.max_unique_evals = int(max_unique_evals)
        self.tmp_dir = tmp_dir
        self.t0_wall = t0_wall
        self.t0_cpu = t0_cpu

        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.env = TimeloopEnv(
            config_path=str(self.tmp_dir),
            in_config_dir=IN_CONFIG_DIR,
            debug=False,
            use_sparse=False,
            use_IO=True,
        )
        self.env.create_pool_env(
            num_pools=1,
            dimension=self.dimension,
            indv=None,
            use_IO=True,
        )

        self.cache: dict[str, dict[str, Any] | None] = {}
        self.tuples_by_sig: dict[str, list[tuple[int, int]]] = {}
        self.unique_evals = 0
        self.cache_hits = 0
        self.failures = 0
        self.ert_verified = False

        self.best_record: dict[str, Any] | None = None
        self.trajectory: list[dict[str, Any]] = []

    @property
    def remaining(self) -> int:
        return max(0, self.max_unique_evals - self.unique_evals)

    def has_cached(self, tuples: list[tuple[int, int]]) -> bool:
        return tuple_sig(normalize_tuples(tuples)) in self.cache

    def evaluate(
        self,
        tuples: list[tuple[int, int]],
        stage: str,
        gen: int | None = None,
    ) -> tuple[dict[str, Any] | None, bool]:
        """Returns (result_dict_or_None, was_cache_hit).
        Returns (None, False) without calling Timeloop if budget is exhausted.
        """
        norm = normalize_tuples(tuples)
        sig = tuple_sig(norm)

        if sig in self.cache:
            self.cache_hits += 1
            return self.cache[sig], True

        if self.unique_evals >= self.max_unique_evals:
            return None, False

        memmap = getmapping(norm)
        mapping_dict = format_mapping_dict(memmap)
        res = self.env.run_mapping_dict(
            dimension=self.dimension,
            mapping=mapping_dict,
            pool_idx=0,
            fitness_obj=["edp"],
        )
        self.unique_evals += 1

        valid = (
            isinstance(res, dict)
            and res.get("edp") is not None
            and math.isfinite(float(res["edp"]))
            and float(res["edp"]) > 0
        )

        if not self.ert_verified:
            ert_path = self.tmp_dir / "pool-0" / "timeloop-model.ERT.yaml"
            if ert_path.exists():
                head = "\n".join(ert_path.read_text().splitlines()[:10])
                if "version: 0.3" not in head and "version: '0.3'" not in head:
                    raise RuntimeError(f"ABORTING: ERT is not version 0.3:\n{head}")
                self.ert_verified = True
                print("[OK] Verified active evaluator: Timeloop + Accelergy 0.3 (ERT.yaml version: 0.3)", flush=True)
            elif valid or self.unique_evals >= 5:
                raise RuntimeError(
                    f"ABORTING: {ert_path} was NOT generated after {self.unique_evals} eval(s)! "
                    "Active timeloop-model binary is not invoking Accelergy 0.3."
                )

        wall_s = time.perf_counter() - self.t0_wall
        cpu_s = time.process_time() - self.t0_cpu

        if not valid:
            self.failures += 1
            self.cache[sig] = None
            self.trajectory.append({
                "eval_idx": self.unique_evals,
                "stage": stage,
                "gen": gen,
                "valid": False,
                "edp": None,
                "energy_pJ": None,
                "cycles": None,
                "utilization": None,
                "best_edp_so_far": self.best_record["edp"] if self.best_record else None,
                "wall_s": round(wall_s, 3),
                "cpu_s": round(cpu_s, 3),
            })
            return None, False

        entry = {
            "edp": float(res["edp"]),
            "energy_pJ": float(res["energy_pJ"]),
            "cycles": float(res["cycles"]),
            "utilization": float(res["utilization"]),
            "tuples": norm,
            "mapping": mapping_dict,
            "eval_idx": self.unique_evals,
            "stage": stage,
            "gen": gen,
        }
        self.cache[sig] = entry
        self.tuples_by_sig[sig] = norm

        if self.best_record is None or entry["edp"] < self.best_record["edp"]:
            self.best_record = entry

        self.trajectory.append({
            "eval_idx": self.unique_evals,
            "stage": stage,
            "gen": gen,
            "valid": True,
            "edp": entry["edp"],
            "energy_pJ": entry["energy_pJ"],
            "cycles": entry["cycles"],
            "utilization": entry["utilization"],
            "best_edp_so_far": self.best_record["edp"],
            "wall_s": round(wall_s, 3),
            "cpu_s": round(cpu_s, 3),
        })
        return entry, False

    def top_cached_tuples(self, k: int) -> list[list[tuple[int, int]]]:
        valid = [v for v in self.cache.values() if v is not None]
        valid.sort(key=lambda x: x["edp"])
        return [copy.deepcopy(v["tuples"]) for v in valid[:k]]

    def top_diverse_cached_tuples(self, k: int) -> list[list[tuple[int, int]]]:
        valid = [v for v in self.cache.values() if v is not None]
        valid.sort(key=lambda x: x["edp"])
        chosen: list[list[tuple[int, int]]] = []
        chosen_sigs: set[str] = set()
        used_structs: set[Any] = set()
        for v in valid:
            if len(chosen) >= k:
                break
            sig = tuple_sig(v["tuples"])
            ssig = structural_sig(getmapping(v["tuples"]))
            if ssig not in used_structs:
                chosen.append(copy.deepcopy(v["tuples"]))
                chosen_sigs.add(sig)
                used_structs.add(ssig)
        for v in valid:
            if len(chosen) >= k:
                break
            sig = tuple_sig(v["tuples"])
            if sig not in chosen_sigs:
                chosen.append(copy.deepcopy(v["tuples"]))
                chosen_sigs.add(sig)
        return chosen


def select_diverse_top_k(
    candidates: dict[str, dict[str, Any]],
    k: int,
) -> list[list[tuple[int, int]]]:
    """Select top-k unique seeds prioritizing max PE utilization, high reward,
    and structural diversity across (spatial, RF) factorizations.
    """
    ranked = sorted(
        candidates.values(),
        key=lambda c: (round(c["pe_util"], 6), c["score"]),
        reverse=True,
    )
    chosen: list[list[tuple[int, int]]] = []
    chosen_sigs: set[str] = set()
    used_structs: set[Any] = set()

    # Pass 1: distinct (spatial, RF) tiling skeletons at top utilization/reward
    for c in ranked:
        if len(chosen) >= k:
            break
        if c["struct_sig"] not in used_structs:
            chosen.append(copy.deepcopy(c["tuples"]))
            chosen_sigs.add(c["sig"])
            used_structs.add(c["struct_sig"])

    # Pass 2: fill any remaining slots with next highest-scoring unique chromosomes
    for c in ranked:
        if len(chosen) >= k:
            break
        if c["sig"] not in chosen_sigs:
            chosen.append(copy.deepcopy(c["tuples"]))
            chosen_sigs.add(c["sig"])

    return chosen


def run_stage1_proxy_util(
    dimension: list[int],
    pop_size: int,
    episodes_per_init: int,
    traj_len: int,
    pe_power: float,
    wt_threshold: int,
    ot_threshold: int,
) -> tuple[list[list[tuple[int, int]]], dict[str, Any]]:
    """Plan 1A Stage 1: Utilization-aware reuse-proxy PPO at 0 Timeloop cost."""
    init_list = initial_input_list_from_dim(dimension)
    sample_tuples = build_init_tuples(init_list, PAPER_LOOP_ORDERINGS[0][0], False)
    state_size = len(assign_increasing_values(sample_tuples))

    acnet = ActorCriticNetwork(state_size, 3 * state_size).to(DEVICE)
    optimizer = optim.Adam(acnet.parameters(), lr=1e-3)

    pruned_pool: dict[str, dict[str, Any]] = {}
    fallback_pool: dict[str, dict[str, Any]] = {}
    max_util_seen = 0.0

    print(
        f"\n=== STAGE 1 (hybrid_proxy_util): 10 inits x {episodes_per_init} eps "
        f"x {traj_len} steps | pe_power={pe_power} | 0 Timeloop calls ===",
        flush=True,
    )

    for run_id, (loop_order, sort_asc) in enumerate(PAPER_LOOP_ORDERINGS):
        init_tuples = build_init_tuples(init_list, loop_order, sort_asc)
        for ep in range(episodes_per_init):
            traj = {"states": [], "actions": [], "act_probs": [], "rewards": []}
            cur_tuples = list(init_tuples)
            cur_state = tuples_to_state(cur_tuples)

            acnet.eval()
            with torch.no_grad():
                for _ in range(traj_len):
                    action, act_probs, _ = acnet.sample_action(cur_state)
                    nxt_tuples = swapTupleList(cur_tuples, action)
                    memmap = getmapping(nxt_tuples)
                    shaped_r, unpruned_r, pe_util, passed = util_aware_proxy_reward(
                        memmap, wt_threshold, ot_threshold, pe_power=pe_power
                    )
                    if pe_util > max_util_seen:
                        max_util_seen = pe_util

                    traj["states"].append(cur_state.squeeze(0).detach().cpu().tolist())
                    traj["actions"].append(list(action))
                    traj["act_probs"].append(list(act_probs))
                    traj["rewards"].append(shaped_r)

                    if passed or (len(pruned_pool) < pop_size and (len(fallback_pool) < 400 or pe_util >= max_util_seen - 1e-6)):
                        norm = normalize_tuples(nxt_tuples)
                        sig = tuple_sig(norm)
                        rec = {
                            "sig": sig,
                            "tuples": norm,
                            "pe_util": pe_util,
                            "score": shaped_r if passed else unpruned_r,
                            "struct_sig": structural_sig(memmap),
                        }
                        if passed:
                            prev = pruned_pool.get(sig)
                            if prev is None or rec["score"] > prev["score"]:
                                pruned_pool[sig] = rec
                        elif len(fallback_pool) < 2000 or pe_util >= max_util_seen - 1e-6:
                            prev = fallback_pool.get(sig)
                            if prev is None or (rec["pe_util"], rec["score"]) > (prev["pe_util"], prev["score"]):
                                fallback_pool[sig] = rec

                    cur_tuples = nxt_tuples
                    cur_state = tuples_to_state(cur_tuples)

            acnet.train()
            ppo_update(
                traj,
                acnet,
                optimizer,
                learning_traj=min(512, len(traj["states"])),
                batch_size=min(256, len(traj["states"])),
                n_epochs=3,
            )

        print(
            f"  [Stage1 Proxy] Init {run_id+1:2d}/10 done | unique_pruned={len(pruned_pool)} "
            f"| max_pe_util_seen={max_util_seen:.4f}",
            flush=True,
        )

    source_pool = pruned_pool if len(pruned_pool) >= pop_size else {**fallback_pool, **pruned_pool}
    seeds = select_diverse_top_k(source_pool, pop_size)

    seed_utils = [compute_pe_util(getmapping(s)) for s in seeds]
    n_full_util = sum(1 for u in seed_utils if u >= 0.9999)
    print(
        f"  [Stage1 Proxy Complete] Selected {len(seeds)} diverse seeds | "
        f"PE_util==1.0: {n_full_util}/{len(seeds)} | util_range=[{min(seed_utils):.3f}, {max(seed_utils):.3f}]",
        flush=True,
    )
    meta = {
        "episodes_per_init": episodes_per_init,
        "traj_len": traj_len,
        "pe_power": pe_power,
        "unique_pruned_candidates": len(pruned_pool),
        "selected_seed_count": len(seeds),
        "selected_seed_full_util_count": n_full_util,
        "selected_seed_min_util": min(seed_utils) if seed_utils else None,
        "selected_seed_max_util": max(seed_utils) if seed_utils else None,
    }
    return seeds, meta


def run_stage1_real_edp(
    dimension: list[int],
    evaluator: BudgetedAccelergy03Evaluator,
    stage1_budget: int,
    pop_size: int,
    steps_per_episode: int,
) -> tuple[list[list[tuple[int, int]]], dict[str, Any]]:
    """Plan 1B Stage 1: Short-horizon PPO trained directly on real Timeloop + Accelergy 0.3 EDP."""
    init_list = initial_input_list_from_dim(dimension)
    sample_tuples = build_init_tuples(init_list, PAPER_LOOP_ORDERINGS[0][0], False)
    state_size = len(assign_increasing_values(sample_tuples))

    acnet = ActorCriticNetwork(state_size, 3 * state_size).to(DEVICE)
    optimizer = optim.Adam(acnet.parameters(), lr=1e-3)

    print(
        f"\n=== STAGE 1 (hybrid_real_edp): Direct Accelergy 0.3 PPO | "
        f"budget={stage1_budget} unique evals | steps/ep={steps_per_episode} ===",
        flush=True,
    )

    ep_idx = 0
    episode_logs = []
    running_best_edp: float | None = None

    while evaluator.unique_evals < stage1_budget:
        loop_order, sort_asc = PAPER_LOOP_ORDERINGS[ep_idx % len(PAPER_LOOP_ORDERINGS)]
        # On later episodes, alternate between paper initializations and top cached states
        if ep_idx >= 4 and ep_idx % 2 == 1 and evaluator.best_record is not None:
            top_cands = evaluator.top_cached_tuples(min(5, pop_size))
            cur_tuples = copy.deepcopy(top_cands[(ep_idx // 2) % len(top_cands)])
        else:
            cur_tuples = build_init_tuples(init_list, loop_order, sort_asc)

        # Evaluate starting state (uses cache if already seen)
        init_res, _ = evaluator.evaluate(cur_tuples, stage="stage1_rl_init", gen=ep_idx)
        if init_res is not None:
            prev_edp = init_res["edp"]
            init_edp = init_res["edp"]
            if running_best_edp is None or init_edp < running_best_edp:
                running_best_edp = init_edp
        else:
            prev_edp = None
            init_edp = None

        cur_state = tuples_to_state(cur_tuples)
        traj = {"states": [], "actions": [], "act_probs": [], "rewards": []}

        ep_unique_target = min(steps_per_episode, stage1_budget - evaluator.unique_evals)
        ep_unique_done = 0
        raw_steps = 0
        max_raw_steps = max(ep_unique_target * 3, 10)

        acnet.eval()
        with torch.no_grad():
            while ep_unique_done < ep_unique_target and raw_steps < max_raw_steps and evaluator.unique_evals < stage1_budget:
                raw_steps += 1
                action, act_probs, _ = acnet.sample_action(cur_state)
                nxt_tuples = swapTupleList(cur_tuples, action)

                res, was_hit = evaluator.evaluate(nxt_tuples, stage="stage1_rl", gen=ep_idx)
                if not was_hit:
                    ep_unique_done += 1

                if res is None:
                    reward = -2.0
                else:
                    edp = res["edp"]
                    if init_edp is None:
                        init_edp = edp
                    if prev_edp is None:
                        prev_edp = edp
                    step_gain = math.log(prev_edp / edp)
                    global_gain = math.log(init_edp / edp)
                    best_bonus = 0.0
                    if running_best_edp is None or edp < running_best_edp * (1.0 - 1e-6):
                        running_best_edp = edp
                        best_bonus = 1.0
                    reward = float(np.clip(5.0 * step_gain + 3.0 * global_gain + best_bonus, -5.0, 5.0))
                    prev_edp = edp

                traj["states"].append(cur_state.squeeze(0).detach().cpu().tolist())
                traj["actions"].append(list(action))
                traj["act_probs"].append(list(act_probs))
                traj["rewards"].append(reward)

                cur_tuples = nxt_tuples
                cur_state = tuples_to_state(cur_tuples)

        acnet.train()
        if traj["states"]:
            n_tr = len(traj["states"])
            ppo_update(
                traj,
                acnet,
                optimizer,
                learning_traj=n_tr,
                batch_size=min(16, n_tr),
                n_epochs=4,
            )

        best_now = evaluator.best_record["edp"] if evaluator.best_record else None
        best_util = evaluator.best_record["utilization"] if evaluator.best_record else None
        print(
            f"  [Stage1 RL Ep {ep_idx:02d}] unique_evals={evaluator.unique_evals:3d}/{stage1_budget} "
            f"(hits={evaluator.cache_hits:3d}) | steps={len(traj['states']):2d} | "
            f"best_edp={best_now:.4e} | util={best_util:.3f}",
            flush=True,
        )
        episode_logs.append({
            "episode": ep_idx,
            "transitions": len(traj["states"]),
            "unique_evals_cum": evaluator.unique_evals,
            "best_edp_so_far": best_now,
        })
        ep_idx += 1

    seeds = evaluator.top_diverse_cached_tuples(pop_size)
    print(
        f"  [Stage1 Real-EDP Complete] Extracted top-{len(seeds)} cached seeds "
        f"(0 extra evals for Stage 2 Gen 0) | best_edp={evaluator.best_record['edp']:.4e}",
        flush=True,
    )
    meta = {
        "stage1_budget": stage1_budget,
        "steps_per_episode": steps_per_episode,
        "episodes_completed": ep_idx,
        "unique_evals_used": evaluator.unique_evals,
        "stage1_best_edp": evaluator.best_record["edp"] if evaluator.best_record else None,
        "episodes": episode_logs,
    }
    return seeds, meta


def run_stage2_gamma(
    dimension: list[int],
    evaluator: BudgetedAccelergy03Evaluator,
    initial_population: list[list[tuple[int, int]]] | None,
    pop_size: int,
    elite_ratio: float,
    parents_ratio: float,
    inject_ratio: float,
    warm_started: bool,
    warmup_gens: int,
    patience: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Uninterrupted GAMMA-LPF stage using GammaLPFEnv's exact validated operators
    through the shared cached, budget-capped Accelergy 0.3 evaluator.
    """
    gamma_env = GammaLPFEnv(
        in_config_dir=IN_CONFIG_DIR,
        fitness_obj=["edp"],
        report_dir=str(evaluator.tmp_dir / "gamma_unused"),
        use_pool=False,
        use_IO=True,
        debug=False,
        use_sparse=False,
    )
    gamma_env.set_dimension(dimension)

    num_injects = max(1, int(pop_size * inject_ratio))
    num_parents = max(1, min(pop_size, int(pop_size * parents_ratio)))
    num_elites = max(1, min(pop_size, int(pop_size * elite_ratio)))

    if initial_population is not None:
        pops = [normalize_tuples(x) for x in initial_population[:pop_size]]
        while len(pops) < pop_size:
            pops.append(normalize_tuples(gamma_env.init_random_indv()))
    else:
        pops = [normalize_tuples(gamma_env.init_random_indv()) for _ in range(pop_size)]

    def eval_pop(candidates: list[list[tuple[int, int]]], stage: str, gen: int) -> tuple[list[list[tuple[int, int]]], np.ndarray, list[dict[str, Any]]]:
        evaled_pops = []
        evaled_fits = []
        evaled_recs = []
        for indv in candidates:
            if evaluator.remaining <= 0 and not evaluator.has_cached(indv):
                break
            res, _ = evaluator.evaluate(indv, stage=stage, gen=gen)
            evaled_pops.append(indv)
            if res is None:
                evaled_fits.append([-np.inf])
            else:
                evaled_fits.append([-float(res["edp"])])
                evaled_recs.append(res)
        return evaled_pops, np.asarray(evaled_fits, dtype=np.float64), evaled_recs

    print(
        f"\n=== STAGE 2 (Uninterrupted GAMMA): pop={pop_size}, elites={num_elites}, "
        f"parents={num_parents}, injects={num_injects} | remaining_budget={evaluator.remaining} ===",
        flush=True,
    )

    # Evaluate Gen 0 (0 new Timeloop calls for hybrid_real_edp because seeds are cached)
    pops, fitness, gen0_recs = eval_pop(pops, stage="stage2_init", gen=-1)
    pops, fitness, parents, elites, elites_fitness, num_parents, num_elites = gamma_env.select_parents(
        pops, fitness, num_parents, num_elites, pop_size
    )

    init_best = -float(fitness[0, 0]) if len(fitness) > 0 and np.isfinite(fitness[0, 0]) else None
    print(
        f"  [Stage2 Init] unique_evals={evaluator.unique_evals:3d}/{evaluator.max_unique_evals} "
        f"(hits={evaluator.cache_hits:3d}) | init_best_edp={init_best:.4e}",
        flush=True,
    )

    gen_history: list[dict[str, Any]] = []
    g = 0
    best_ref = init_best
    flat_gens = 0

    while evaluator.remaining > 0:
        # When warm-started by RL, keep g=0 gentle (alpha=0.5) so crossover/mutation refines
        # rather than scrambling the RL population; native gamma_only keeps its standard alpha=1.0 on g=0.
        alpha = 0.5 if (warm_started or g > 0) else 1.0
        gamma_env.alpha, gamma_env.beta, gamma_env.gen = alpha, 0.5, g

        children = gamma_env.crossover(
            [None] * pop_size, parents=parents, num_injects=num_injects, alpha=alpha
        )
        mutated = [
            normalize_tuples(gamma_env.mutate_thread(ch, alpha=alpha, beta=0.5, gen=g))
            for ch in children
        ]

        evaled_children, child_fitness, child_recs = eval_pop(mutated, stage="stage2_ga", gen=g)
        if not evaled_children:
            break

        combined_pops = elites + evaled_children
        combined_fit = np.concatenate((elites_fitness, child_fitness), axis=0)

        pops, fitness, parents, elites, elites_fitness, num_parents, num_elites = gamma_env.select_parents(
            combined_pops, combined_fit, num_parents, num_elites, pop_size
        )

        valid_edps = [-float(f[0]) for f in fitness if np.isfinite(f[0])]
        gen_best = valid_edps[0] if valid_edps else None
        gen_med = float(np.median(valid_edps)) if valid_edps else None
        full_util_cnt = sum(1 for r in child_recs if r["utilization"] >= 0.9999)
        global_best = evaluator.best_record["edp"] if evaluator.best_record else gen_best
        global_util = evaluator.best_record["utilization"] if evaluator.best_record else 0.0
        elapsed = time.perf_counter() - evaluator.t0_wall

        print(
            f"  [Stage2 Gen {g:02d}] unique_evals={evaluator.unique_evals:3d}/{evaluator.max_unique_evals} "
            f"(hits={evaluator.cache_hits:3d}) | best_edp={global_best:.4e} | "
            f"pop_med={gen_med:.4e} | child_util100={full_util_cnt:2d}/{len(child_recs):<2d} | "
            f"best_util={global_util:.3f} | t={elapsed:.1f}s",
            flush=True,
        )

        gen_history.append({
            "gen": g,
            "unique_evals_cum": evaluator.unique_evals,
            "cache_hits_cum": evaluator.cache_hits,
            "global_best_edp": global_best,
            "pop_best_edp": gen_best,
            "pop_median_edp": gen_med,
            "children_evaluated": len(evaled_children),
            "children_util_100": full_util_cnt,
            "wall_s": round(elapsed, 3),
        })

        # Optional late-stage plateau early stopping (disabled by default when patience == 0)
        if patience > 0 and gen_best is not None:
            if best_ref is None or (best_ref - gen_best) / best_ref > 1e-3:
                best_ref = gen_best
                flat_gens = 0
            else:
                flat_gens += 1
            if g >= warmup_gens and flat_gens >= patience:
                print(
                    f"  [Stage2 Early Stop] Gen {g} >= warmup {warmup_gens} and "
                    f"{flat_gens} consecutive flat generations (<0.1% gain).",
                    flush=True,
                )
                break

        g += 1

    final_pop = []
    for indv, f in zip(pops, fitness):
        edp_val = -float(f[0]) if np.isfinite(f[0]) else None
        cached = evaluator.cache.get(tuple_sig(normalize_tuples(indv)))
        final_pop.append({
            "edp": edp_val,
            "energy_pJ": cached["energy_pJ"] if cached else None,
            "cycles": cached["cycles"] if cached else None,
            "utilization": cached["utilization"] if cached else None,
            "tuples": [[int(a), int(b)] for a, b in indv],
        })
    return final_pop, gen_history


def run_stage2_rl_eval(
    dimension: list[int],
    evaluator: BudgetedAccelergy03Evaluator,
    candidates: list[list[tuple[int, int]]],
    top_k: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate top-ranked Stage 1 PPO candidates directly in Timeloop + Accelergy 0.3
    (pure RL-only baseline with zero GAMMA evolution).
    """
    print(
        f"\n=== STAGE 2 (RL-Only Evaluation, Zero GAMMA): "
        f"candidates={len(candidates)} | budget={evaluator.remaining} ===",
        flush=True,
    )
    valid_recs: list[dict[str, Any]] = []

    for idx, cand in enumerate(candidates):
        if evaluator.remaining <= 0:
            break
        res, _ = evaluator.evaluate(cand, stage="stage2_rl_eval", gen=idx // 20)
        if res is not None:
            valid_recs.append(res)
        if evaluator.unique_evals > 0 and (evaluator.unique_evals % 20 == 0 or evaluator.remaining == 0):
            best = evaluator.best_record
            elapsed = time.perf_counter() - evaluator.t0_wall
            best_edp = best["edp"] if best else float("nan")
            best_util = best["utilization"] if best else 0.0
            print(
                f"  [RL Eval] unique_evals={evaluator.unique_evals:3d}/{evaluator.max_unique_evals} "
                f"(hits={evaluator.cache_hits:3d}) | best_edp={best_edp:.4e} | "
                f"best_util={best_util:.3f} | t={elapsed:.1f}s",
                flush=True,
            )

    # Safety fallback only if Stage 1 yielded fewer than budget unique chromosomes
    if evaluator.remaining > 0:
        gamma_env = GammaLPFEnv(
            in_config_dir=IN_CONFIG_DIR,
            fitness_obj=["edp"],
            report_dir=str(evaluator.tmp_dir / "gamma_unused"),
            use_pool=False,
            use_IO=True,
            debug=False,
            use_sparse=False,
        )
        gamma_env.set_dimension(dimension)
        while evaluator.remaining > 0:
            indv = normalize_tuples(gamma_env.init_random_indv())
            res, _ = evaluator.evaluate(indv, stage="stage2_rl_pad", gen=-1)
            if res is not None:
                valid_recs.append(res)

    valid_recs.sort(key=lambda r: r["edp"])
    final_pop = [
        {
            "edp": r["edp"],
            "energy_pJ": r["energy_pJ"],
            "cycles": r["cycles"],
            "utilization": r["utilization"],
            "tuples": [[int(a), int(b)] for a, b in r["tuples"]],
        }
        for r in valid_recs[:top_k]
    ]
    return final_pop, []


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-Stage RL+GAMMA runner (Timeloop + Accelergy 0.3)")
    parser.add_argument(
        "--mode",
        required=True,
        choices=["gamma_only", "hybrid_proxy_util", "hybrid_real_edp", "rl_only_proxy_util"],
    )
    parser.add_argument("--workload", default="baseline", choices=sorted(WORKLOADS.keys()))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--budget", type=int, default=420, help="Strict unique Timeloop+Accelergy 0.3 eval cap")
    parser.add_argument("--stage1-budget", type=int, default=120, help="Unique evals for Stage 1 in hybrid_real_edp")
    parser.add_argument("--stage1-steps-per-ep", type=int, default=15, help="Unique steps per PPO episode in hybrid_real_edp")
    parser.add_argument("--pop", type=int, default=20)
    parser.add_argument("--elite-ratio", type=float, default=0.25, help="Fraction of elites kept (0.25 -> 5/20)")
    parser.add_argument("--parents-ratio", type=float, default=0.5)
    parser.add_argument("--inject-ratio", type=float, default=0.1)
    parser.add_argument("--proxy-episodes", type=int, default=30, help="Episodes per init in hybrid_proxy_util")
    parser.add_argument("--proxy-traj-len", type=int, default=1024, help="Steps per episode in hybrid_proxy_util")
    parser.add_argument("--pe-power", type=float, default=4.0, help="PE utilization exponent in hybrid_proxy_util")
    parser.add_argument("--wt-threshold", type=int, default=375)
    parser.add_argument("--ot-threshold", type=int, default=216)
    parser.add_argument("--warmup-gens", type=int, default=10, help="Min gens before patience stop (if --patience > 0)")
    parser.add_argument("--patience", type=int, default=0, help="0 = fixed budget (default); >0 = stop after N flat gens")
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "results" / "experiments" / "two_stage_acc03"))
    args = parser.parse_args()

    set_seed(args.seed)
    dimension = WORKLOADS[args.workload]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tmp_dir = Path(f"/tmp/timeloop_two_stage_{args.mode}_{args.workload}_s{args.seed}_{os.getpid()}")

    t0_wall = time.perf_counter()
    t0_cpu = time.process_time()

    print("=" * 72, flush=True)
    print(f"TWO-STAGE RUNNER | mode={args.mode} | workload={args.workload} | seed={args.seed} | budget={args.budget}", flush=True)
    print(f"RL device={DEVICE} | dimension={dimension}", flush=True)
    print("=" * 72, flush=True)

    evaluator = BudgetedAccelergy03Evaluator(
        workload=args.workload,
        dimension=dimension,
        max_unique_evals=args.budget,
        tmp_dir=tmp_dir,
        t0_wall=t0_wall,
        t0_cpu=t0_cpu,
    )

    try:
        t_s1_start = time.perf_counter()
        stage1_meta: dict[str, Any] = {}
        init_pop: list[list[tuple[int, int]]] | None = None

        if args.mode == "gamma_only":
            stage1_meta = {"type": "none"}
        elif args.mode in ("hybrid_proxy_util", "rl_only_proxy_util"):
            req_k = args.budget if args.mode == "rl_only_proxy_util" else args.pop
            init_pop, stage1_meta = run_stage1_proxy_util(
                dimension=dimension,
                pop_size=req_k,
                episodes_per_init=args.proxy_episodes,
                traj_len=args.proxy_traj_len,
                pe_power=args.pe_power,
                wt_threshold=args.wt_threshold,
                ot_threshold=args.ot_threshold,
            )
        elif args.mode == "hybrid_real_edp":
            s1_cap = min(args.stage1_budget, max(args.pop, args.budget - args.pop))
            init_pop, stage1_meta = run_stage1_real_edp(
                dimension=dimension,
                evaluator=evaluator,
                stage1_budget=s1_cap,
                pop_size=args.pop,
                steps_per_episode=args.stage1_steps_per_ep,
            )

        t_s1_end = time.perf_counter()
        stage1_evals = evaluator.unique_evals

        if args.mode == "rl_only_proxy_util":
            final_pop, gen_history = run_stage2_rl_eval(
                dimension=dimension,
                evaluator=evaluator,
                candidates=init_pop or [],
                top_k=args.pop,
            )
        else:
            final_pop, gen_history = run_stage2_gamma(
                dimension=dimension,
                evaluator=evaluator,
                initial_population=init_pop,
                pop_size=args.pop,
                elite_ratio=args.elite_ratio,
                parents_ratio=args.parents_ratio,
                inject_ratio=args.inject_ratio,
                warm_started=(args.mode != "gamma_only"),
                warmup_gens=args.warmup_gens,
                patience=args.patience,
            )
        t_s2_end = time.perf_counter()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    wall_total = time.perf_counter() - t0_wall
    cpu_total = time.process_time() - t0_cpu
    best = evaluator.best_record

    out_folder = Path(args.out_dir) / args.mode
    out_folder.mkdir(parents=True, exist_ok=True)
    out_path = out_folder / f"{args.mode}_{args.workload}_seed{args.seed}_b{args.budget}_{stamp}.json"

    payload = {
        "experiment": {
            "name": f"two_stage_{args.mode}",
            "mode": args.mode,
            "workload_name": args.workload,
            "dimension": dimension,
            "seed": args.seed,
            "evaluator": "Timeloop + Accelergy 0.3 (40nm Aladdin + CACTI)",
            "rl_device": str(DEVICE),
            "budget_unique_evals": args.budget,
            "population": args.pop,
            "elite_ratio": args.elite_ratio,
            "parents_ratio": args.parents_ratio,
            "inject_ratio": args.inject_ratio,
            "warmup_gens": args.warmup_gens,
            "patience": args.patience,
        },
        "eval_stats": {
            "unique_timeloop_evals": evaluator.unique_evals,
            "stage1_unique_evals": stage1_evals,
            "stage2_unique_evals": evaluator.unique_evals - stage1_evals,
            "cache_hits": evaluator.cache_hits,
            "failures": evaluator.failures,
            "stage2_generations_completed": len(gen_history),
        },
        "timing_seconds": {
            "wall_total": round(wall_total, 3),
            "cpu_total": round(cpu_total, 3),
            "stage1_wall": round(t_s1_end - t_s1_start, 3),
            "stage2_wall": round(t_s2_end - t_s1_end, 3),
        },
        "stage1": stage1_meta,
        "final": {
            "best_edp": best["edp"] if best else None,
            "best_energy_pJ": best["energy_pJ"] if best else None,
            "best_cycles": best["cycles"] if best else None,
            "best_utilization": best["utilization"] if best else None,
            "best_eval_idx": best["eval_idx"] if best else None,
            "best_stage": best["stage"] if best else None,
            "best_gen": best["gen"] if best else None,
            "best_tuples": [[int(a), int(b)] for a, b in best["tuples"]] if best else None,
            "best_mapping": best["mapping"] if best else None,
        },
        "generation_history": gen_history,
        "final_population": final_pop,
        "trajectory": evaluator.trajectory,
    }

    out_path.write_text(json.dumps(payload, indent=2))
    print("\n" + "=" * 72, flush=True)
    print(f"COMPLETE | mode={args.mode} | workload={args.workload} | seed={args.seed}", flush=True)
    print(
        f"Best Accelergy 0.3 EDP: {best['edp']:.4e} (util={best['utilization']:.4f}, "
        f"found at eval #{best['eval_idx']} in {best['stage']})",
        flush=True,
    )
    print(
        f"Unique evals: {evaluator.unique_evals}/{args.budget} | Cache hits: {evaluator.cache_hits} | "
        f"Failures: {evaluator.failures} | Wall time: {wall_total:.1f}s ({wall_total/60:.1f} min)",
        flush=True,
    )
    print(f"Saved: {out_path}", flush=True)
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
