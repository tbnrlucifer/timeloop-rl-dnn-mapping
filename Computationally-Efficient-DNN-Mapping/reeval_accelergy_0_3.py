#!/usr/bin/env python3
"""Native Timeloop + Accelergy 0.3 reevaluation pass across all existing runs:
  - 25 Hybrid runs (Iter<=1, Iter<=2, Iter<=3)
  - 25 RL-only (120-eval) runs
  - 25 GAMMA-only (120-eval) runs
  - 10 RL-only (420-eval) runs (baseline, channel-heavy)
  - 10 GAMMA-only (420-eval) runs (baseline, channel-heavy)

Read-only on existing experiment JSONs. Writes outputs to:
  results/common_eval/accelergy_0_3/
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "gamma-timeloop").exists():
    ROOT = Path.home() / "timeloop-rl-dnn-mapping"

IN_CONFIG_DIR = str(ROOT / "gamma-timeloop" / "src" / "in_config_3d")
TMP_REPORT_DIR = Path("/tmp/timeloop_reeval_acc03")
OUT_DIR = ROOT / "results" / "common_eval" / "accelergy_0_3"

WORKLOADS = {
    "small":         [1, 16, 8, 32, 32, 32, 3, 3, 3],
    "baseline":      [1, 32, 16, 120, 120, 120, 3, 3, 3],
    "spatial-heavy": [1, 32, 16, 224, 224, 224, 3, 3, 3],
    "channel-heavy": [1, 128, 64, 56, 56, 56, 3, 3, 3],
    "pointwise":     [1, 64, 32, 112, 112, 112, 1, 1, 1],
}
WORKLOAD_ORDER = ["small", "baseline", "spatial-heavy", "channel-heavy", "pointwise"]
SEEDS = [1, 2, 3, 4, 42]

EXCLUDED_FILENAMES = {
    "rl_only_pointwise_seed1_20261021_111634.json",
    "rl_ga_lpf_pointwise_seed1_full_run_20261021_103707.json",
    "gamma_lpf_only_pointwise_seed1_20261021_110503.json",
}


def parse_tuples(val: Any) -> list[list[int]]:
    if isinstance(val, str):
        val = json.loads(val)
    return [[int(x[0]), int(x[1])] for x in val]


def safe_float(val: Any) -> float | None:
    try:
        x = float(val)
        return x if math.isfinite(x) and x > 0 else None
    except (TypeError, ValueError):
        return None


def tuple_sig(tuples: list[list[int]]) -> str:
    return json.dumps(tuples, separators=(",", ":"))


def geomean(vals: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def safe_wilcoxon(a: list[float], b: list[float], log_ratio: bool = False) -> tuple[float, float]:
    if not a or len(a) != len(b):
        return float("nan"), float("nan")
    diffs = [math.log(x / y) if log_ratio else (x - y) for x, y in zip(a, b)]
    if all(abs(d) <= 1e-12 for d in diffs):
        return 0.0, 1.0
    stat, pval = wilcoxon(diffs)
    return float(stat), float(pval)


def make_evaluator():
    sys.path.insert(0, str(ROOT / "gamma-timeloop" / "src"))
    sys.path.insert(0, str(ROOT / "Computationally-Efficient-DNN-Mapping"))
    from rl_script_fixed import format_mapping_dict, getmapping
    from timeloop_env import TimeloopEnv

    if TMP_REPORT_DIR.exists():
        shutil.rmtree(TMP_REPORT_DIR)
    TMP_REPORT_DIR.mkdir(parents=True, exist_ok=True)

    envs: dict[str, Any] = {}
    cache: dict[tuple[str, str], dict[str, Any]] = {}
    stats = {"hits": 0, "misses": 0, "failures": 0, "ert_verified": False}

    def get_env(wl: str):
        if wl not in envs:
            rdir = TMP_REPORT_DIR / wl
            rdir.mkdir(parents=True, exist_ok=True)
            env = TimeloopEnv(
                config_path=str(rdir),
                in_config_dir=IN_CONFIG_DIR,
                debug=False,
                use_sparse=False,
                use_IO=True,
            )
            env.create_pool_env(num_pools=1, dimension=WORKLOADS[wl], indv=None, use_IO=True)
            envs[wl] = env
        return envs[wl]

    def evaluate(wl: str, tuples: list[list[int]]) -> dict[str, Any] | None:
        sig = tuple_sig(tuples)
        if (wl, sig) in cache:
            stats["hits"] += 1
            return cache[(wl, sig)]

        stats["misses"] += 1
        env = get_env(wl)
        memmap = getmapping([tuple(x) for x in tuples])
        mapping_dict = format_mapping_dict(memmap)
        res = env.run_mapping_dict(
            dimension=WORKLOADS[wl],
            mapping=mapping_dict,
            pool_idx=0,
            fitness_obj=["edp"],
        )

        if not stats["ert_verified"]:
            ert_path = TMP_REPORT_DIR / wl / "pool-0" / "timeloop-model.ERT.yaml"
            if not ert_path.exists():
                raise RuntimeError(
                    f"ABORTING: {ert_path} was NOT generated! "
                    "Your timeloop-model binary is not invoking Accelergy 0.3."
                )
            head = "\n".join(ert_path.read_text().splitlines()[:10])
            if "version: 0.3" not in head and "version: '0.3'" not in head:
                raise RuntimeError(f"ABORTING: ERT is not version 0.3:\n{head}")
            stats["ert_verified"] = True
            print("[OK] Verified active evaluator: Timeloop + Accelergy 0.3 (ERT.yaml version: 0.3)", flush=True)

        if not res or safe_float(res.get("edp")) is None:
            stats["failures"] += 1
            return None

        entry = {
            "edp": float(res["edp"]),
            "energy_pJ": float(res["energy_pJ"]),
            "cycles": float(res["cycles"]),
            "utilization": float(res["utilization"]),
        }
        cache[(wl, sig)] = entry
        return entry

    return evaluate, stats


def eval_hybrid(evaluate, top_k_pat: int) -> list[dict[str, Any]]:
    rows = []
    files = sorted(
        p for p in (ROOT / "results/experiments/hybrid").glob("*.json")
        if p.name not in EXCLUDED_FILENAMES
    )
    print(f"\n=== 1. HYBRID (25 RUNS x Iter<=1,2,3 | top_k_pat={top_k_pat}) ===", flush=True)
    for idx_f, path in enumerate(files, 1):
        obj = json.loads(path.read_text())
        exp = obj["experiment"]
        wl = exp["workload_name"]
        seed = int(exp.get("experiment_seed", exp.get("seed")))

        seen_cum: dict[str, dict[str, Any]] = {}
        for it_idx, it in enumerate(obj.get("iterations") or [], 1):
            sel = (it.get("gamma") or {}).get("selected_for_ppo_feedback") or []
            for c in sel:
                edp = safe_float(c.get("edp"))
                if edp is None:
                    continue
                t = parse_tuples(c["tuples"])
                sig = tuple_sig(t)
                if sig not in seen_cum or edp < seen_cum[sig]["hist_edp"]:
                    seen_cum[sig] = {"hist_edp": edp, "tuples": t}

            ranked = sorted(seen_cum.values(), key=lambda x: x["hist_edp"])
            k = top_k_pat if it_idx in (1, 3) else 1
            cands = ranked[:k]

            evaled = []
            for r_i, c in enumerate(cands, 1):
                res = evaluate(wl, c["tuples"])
                if res:
                    evaled.append((r_i, c, res))
            if not evaled:
                continue

            hist1_res = evaled[0][2]
            best_rank, best_c, best_res = min(evaled, key=lambda x: x[2]["edp"])
            flip_gain = (hist1_res["edp"] - best_res["edp"]) / hist1_res["edp"] * 100.0

            rows.append({
                "arm": f"hybrid_iter{it_idx}",
                "workload": wl,
                "seed": seed,
                "original_env": "PAT",
                "historical_edp": best_c["hist_edp"],
                "acc03_edp": best_res["edp"],
                "acc03_energy_pJ": best_res["energy_pJ"],
                "acc03_cycles": best_res["cycles"],
                "acc03_utilization": best_res["utilization"],
                "scale_ratio_03_vs_hist": best_res["edp"] / best_c["hist_edp"],
                "chosen_hist_rank": best_rank,
                "rank_flip_gain_pct": flip_gain,
                "source_file": str(path.relative_to(ROOT)),
                "tuples": best_c["tuples"],
            })
            if it_idx == 3:
                flag = f" [FLIP #{best_rank}: -{flip_gain:.2f}%]" if best_rank != 1 else ""
                print(
                    f"  [{idx_f:02d}/{len(files):02d}] hybrid_iter3 {wl:13s} s={seed:<2d} "
                    f"PAT={best_c['hist_edp']:.4e} -> Acc0.3={best_res['edp']:.4e} "
                    f"(x{best_res['edp']/best_c['hist_edp']:.2f}){flag}",
                    flush=True,
                )
    return rows


def eval_baseline_dir(
    arm: str,
    folder: Path,
    list_key: str,
    orig_env: str,
    evaluate,
    top_k: int = 1,
) -> list[dict[str, Any]]:
    rows = []
    files = sorted(p for p in folder.glob("*.json") if p.name not in EXCLUDED_FILENAMES)
    print(f"\n=== {arm.upper()} ({len(files)} RUNS | orig={orig_env} | top_k={top_k}) ===", flush=True)
    for idx_f, path in enumerate(files, 1):
        obj = json.loads(path.read_text())
        exp = obj["experiment"]
        wl = exp["workload_name"]
        seed = int(exp["seed"])

        seen = set()
        uniq = []
        for c in obj.get(list_key) or []:
            edp = safe_float(c.get("edp"))
            if edp is None:
                continue
            t = parse_tuples(c["tuples"])
            sig = tuple_sig(t)
            if sig in seen:
                continue
            seen.add(sig)
            uniq.append({"hist_edp": edp, "tuples": t})
        uniq.sort(key=lambda x: x["hist_edp"])
        cands = uniq[:top_k]

        evaled = []
        for r_i, c in enumerate(cands, 1):
            res = evaluate(wl, c["tuples"])
            if res:
                evaled.append((r_i, c, res))
        if not evaled:
            continue

        hist1_res = evaled[0][2]
        best_rank, best_c, best_res = min(evaled, key=lambda x: x[2]["edp"])
        flip_gain = (hist1_res["edp"] - best_res["edp"]) / hist1_res["edp"] * 100.0
        ratio = best_res["edp"] / best_c["hist_edp"]

        rows.append({
            "arm": arm,
            "workload": wl,
            "seed": seed,
            "original_env": orig_env,
            "historical_edp": best_c["hist_edp"],
            "acc03_edp": best_res["edp"],
            "acc03_energy_pJ": best_res["energy_pJ"],
            "acc03_cycles": best_res["cycles"],
            "acc03_utilization": best_res["utilization"],
            "scale_ratio_03_vs_hist": ratio,
            "chosen_hist_rank": best_rank,
            "rank_flip_gain_pct": flip_gain,
            "source_file": str(path.relative_to(ROOT)),
            "tuples": best_c["tuples"],
        })
        flag = f" [FLIP #{best_rank}: -{flip_gain:.2f}%]" if best_rank != 1 else ""
        print(
            f"  [{idx_f:02d}/{len(files):02d}] {arm:14s} {wl:13s} s={seed:<2d} "
            f"hist={best_c['hist_edp']:.4e} -> Acc0.3={best_res['edp']:.4e} (x{ratio:.4f}){flag}",
            flush=True,
        )
    return rows


def paired_section(
    by_key: dict[tuple[str, str, int], dict[str, Any]],
    arm_a: str,
    arm_b: str,
    title: str,
    workloads: list[str],
) -> str:
    lines = [f"## {title}", ""]
    ratios, e_ratios, c_ratios, a_vals, b_vals = [], [], [], [], []
    per_wl = defaultdict(list)
    wins = ties = losses = 0

    for wl in workloads:
        for seed in SEEDS:
            ra = by_key.get((arm_a, wl, seed))
            rb = by_key.get((arm_b, wl, seed))
            if not ra or not rb:
                continue
            ea, eb = ra["acc03_edp"], rb["acc03_edp"]
            r = ea / eb
            er = ra["acc03_energy_pJ"] / rb["acc03_energy_pJ"]
            cr = ra["acc03_cycles"] / rb["acc03_cycles"]
            ratios.append(r); e_ratios.append(er); c_ratios.append(cr)
            a_vals.append(ea); b_vals.append(eb)
            per_wl[wl].append((ea, eb, r, er, cr))
            if abs(r - 1.0) <= 1e-6:
                ties += 1
            elif r < 1.0:
                wins += 1
            else:
                losses += 1

    gm, egm, cgm = geomean(ratios), geomean(e_ratios), geomean(c_ratios)
    w_raw, p_raw = safe_wilcoxon(a_vals, b_vals, log_ratio=False)
    w_log, p_log = safe_wilcoxon(a_vals, b_vals, log_ratio=True)

    lines.append(f"- **Pairs:** {len(ratios)}/{len(workloads)*len(SEEDS)} | **{arm_a} W/T/L:** `{wins} / {ties} / {losses}`")
    lines.append(
        f"- **Overall Geomean EDP Ratio:** `{gm:.4f}` (`{(1-gm)*100:+.2f}%` reduction) "
        f"| **Energy Red.:** `{(1-egm)*100:+.2f}%` | **Cycles Red.:** `{(1-cgm)*100:+.2f}%`"
    )
    lines.append(
        f"- **Wilcoxon signed-rank (two-sided):** raw `W={w_raw:.1f}, p={p_raw:.6g}` | "
        f"scale-invariant log-ratio `W={w_log:.1f}, p={p_log:.6g}`"
    )
    lines.append("")
    lines.append(f"| Workload | {arm_a} Geomean EDP | {arm_b} Geomean EDP | EDP Ratio | EDP Red. | Energy Red. | Cycles Red. | Wins |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for wl in workloads:
        items = per_wl[wl]
        if not items:
            continue
        ga = geomean([x[0] for x in items])
        gb = geomean([x[1] for x in items])
        gr = geomean([x[2] for x in items])
        ger = geomean([x[3] for x in items])
        gcr = geomean([x[4] for x in items])
        w = sum(1 for x in items if x[2] < 1.0 - 1e-6)
        t = sum(1 for x in items if abs(x[2] - 1.0) <= 1e-6)
        lines.append(
            f"| {wl} | {ga:.4e} | {gb:.4e} | {gr:.4f} | {(1-gr)*100:+.2f}% | "
            f"{(1-ger)*100:+.2f}% | {(1-gcr)*100:+.2f}% | {w}/{len(items)} ({t}t) |"
        )
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--top-k-pat",
        type=int,
        default=1,
        help="Top-K historical candidates to reevaluate for PAT-searched arms (default=1; use 5 for PAT->0.3 debiasing).",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    evaluate, stats = make_evaluator()

    all_rows: list[dict[str, Any]] = []
    all_rows.extend(eval_hybrid(evaluate, top_k_pat=args.top_k_pat))
    all_rows.extend(eval_baseline_dir("rl_only_120", ROOT / "results/experiments/rl_only", "evaluated_candidates", "Accelergy_0.3", evaluate, top_k=1))
    all_rows.extend(eval_baseline_dir("gamma_only_120", ROOT / "results/experiments/gamma_only", "final_population", "Accelergy_0.3", evaluate, top_k=1))
    all_rows.extend(eval_baseline_dir("rl_only_420", ROOT / "results/experiments/iso_budget_420/rl_only", "evaluated_candidates", "PAT", evaluate, top_k=args.top_k_pat))
    all_rows.extend(eval_baseline_dir("gamma_only_420", ROOT / "results/experiments/iso_budget_420/gamma_only", "final_population", "PAT", evaluate, top_k=args.top_k_pat))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_fields = [k for k in all_rows[0].keys() if k != "tuples"]
    with (OUT_DIR / "accelergy_0_3_all_winners.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=csv_fields)
        w.writeheader()
        for r in all_rows:
            w.writerow({k: r[k] for k in csv_fields})

    (OUT_DIR / "accelergy_0_3_all_winners.json").write_text(json.dumps(all_rows, indent=2))

    by_key = {(r["arm"], r["workload"], r["seed"]): r for r in all_rows}
    elapsed = time.perf_counter() - t0

    # Cross-machine parity check against juniors' native Accelergy 0.3 runs
    md = [
        "# Standardized Timeloop + Accelergy 0.3 Reevaluation Report (40nm Aladdin + CACTI)",
        "",
        f"- **Runtime:** `{elapsed:.1f}s` (`{elapsed/60:.1f} min`) | **New Timeloop+Accelergy 0.3 evals:** `{stats['misses']}` | **Cache hits:** `{stats['hits']}` | **Failures:** `{stats['failures']}` | `top_k_pat={args.top_k_pat}`",
        "",
        "## 1. Cross-Machine Parity Audit (Your Laptop Accelergy 0.3 vs. Juniors' Original Accelergy 0.3)",
        "",
        "| Arm (Original Accelergy 0.3) | Runs Checked | Max Rel Diff (%) | Mean Ratio (Yours / Junior) | Exact Match (<0.01%) |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in ["rl_only_120", "gamma_only_120"]:
        sub = [r for r in all_rows if r["arm"] == arm]
        diffs = [abs(r["acc03_edp"] - r["historical_edp"]) / r["historical_edp"] * 100.0 for r in sub]
        ratios = [r["scale_ratio_03_vs_hist"] for r in sub]
        exact = sum(1 for d in diffs if d < 0.01)
        md.append(f"| {arm} | {len(sub)} | {max(diffs):.6f}% | {sum(ratios)/len(ratios):.6f} | {exact}/{len(sub)} |")
    md.append("")

    # 5-workload comparisons
    md.append(paired_section(by_key, "hybrid_iter1", "rl_only_120", "2. Iso-Budget (120 Evals): Hybrid (Iter<=1) vs RL-only (120)", WORKLOAD_ORDER))
    md.append(paired_section(by_key, "hybrid_iter1", "gamma_only_120", "3. Iso-Budget (120 Evals): Hybrid (Iter<=1) vs GAMMA-only (120)", WORKLOAD_ORDER))
    md.append(paired_section(by_key, "hybrid_iter3", "rl_only_120", "4. Full Hybrid (Iter<=3, 400-420 Evals) vs RL-only (120)", WORKLOAD_ORDER))
    md.append(paired_section(by_key, "hybrid_iter3", "gamma_only_120", "5. Full Hybrid (Iter<=3, 400-420 Evals) vs GAMMA-only (120)", WORKLOAD_ORDER))
    md.append(paired_section(by_key, "rl_only_120", "gamma_only_120", "6. 120-Eval Baselines Head-to-Head: RL-only (120) vs GAMMA-only (120)", WORKLOAD_ORDER))

    # 420-eval iso-budget comparisons (baseline, channel-heavy)
    iso_wls = ["baseline", "channel-heavy"]
    md.append(paired_section(by_key, "hybrid_iter3", "gamma_only_420", "7. Iso-Budget Control (~420 Evals): Hybrid (Iter<=3) vs GAMMA-only (420)", iso_wls))
    md.append(paired_section(by_key, "hybrid_iter3", "rl_only_420", "8. Iso-Budget Control (~420 Evals): Hybrid (Iter<=3) vs RL-only (420)", iso_wls))
    md.append(paired_section(by_key, "gamma_only_420", "rl_only_420", "9. Iso-Budget Control (~420 Evals): GAMMA-only (420) vs RL-only (420)", iso_wls))

    # Robustness summary for 420-eval workloads
    md.append("## 10. Iso-Budget (~420 Evals) Seed Robustness Under Accelergy 0.3")
    md.append("")
    md.append("| Workload | Arm | Geomean EDP | Mean EDP | Std EDP | CV (%) | Min EDP | Max EDP |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for wl in iso_wls:
        for arm in ["hybrid_iter3", "gamma_only_420", "rl_only_420", "gamma_only_120", "rl_only_120"]:
            vals = [by_key[(arm, wl, s)]["acc03_edp"] for s in SEEDS if (arm, wl, s) in by_key]
            mean = sum(vals) / len(vals)
            std = math.sqrt(sum((v - mean) ** 2 for v in vals) / (len(vals) - 1))
            cv = std / mean * 100.0
            md.append(f"| {wl} | {arm} | {geomean(vals):.4e} | {mean:.4e} | {std:.2e} | {cv:.2f}% | {min(vals):.4e} | {max(vals):.4e} |")
    md.append("")

    report = "\n".join(md)
    (OUT_DIR / "accelergy_0_3_comparison_report.md").write_text(report)
    shutil.rmtree(TMP_REPORT_DIR, ignore_errors=True)

    print("\n" + report, flush=True)
    print(f"Saved all Accelergy 0.3 outputs to: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
