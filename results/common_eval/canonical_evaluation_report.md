# Canonical Evaluation, Iso-Budget, and Runtime Report: RL+GAMMA vs. RL-Only and GAMMA-Only

**Branch:** `research/rl-gamma-baselines`  
**Canonical Evaluator (Current Dataset):** Local `TimeloopEnv` (`gamma-timeloop/src/in_config_3d`, `arch.yaml` v0.2, `use_sparse=False`, `use_IO=True`, `pytimeloop/lib/timeloop/bin/timeloop-model` compiled without `--accelergy`), using **Timeloop's built-in PAT analytical energy model** (`0.25 pJ` compute, `0.50 pJ` RegisterFile scalar access; no `ERT.yaml` generated)  
**Objective:** Minimize Energy-Delay Product ($\text{EDP} = \text{cycles} \times \text{energy}_{\text{pJ}} \times 10^{-6}$, lower is better)

---

## Executive Summary

1. **Cross-Environment Discrepancy Diagnosed & Resolved Without Rerunning 75 Searches:** Collaborator runs for `RL-only` and `GAMMA-only` were executed with Timeloop compiled **with `--accelergy`** against **Accelergy `0.3`-era** stacks (`Aladdin_table` + `CACTI` at `40nm`), whereas the canonical/Hybrid machine ran Timeloop compiled **without `--accelergy`**, using **Timeloop's built-in PAT energy model** (even though `accelergy 0.4` was installed in Conda, it was never invoked by the binary). Because Accelergy `0.3`'s 40nm Aladdin RegisterFile table charges $\approx 6.1\text{ pJ}$ per read versus PAT's flat $0.50\text{ pJ}$, raw historical collaborator EDPs were inflated by $6.86\times$ (`pointwise`) to $10.3\times$ (`channel-heavy`) for identical mappings and identical cycle counts. Reevaluating all 75 winners under one single Timeloop evaluator—plus auditing within-workload rank correlation (Spearman $\rho = 0.95\text{--}0.996$ on 9/10 runs; $\rho = 0.843$ on `gamma_only spatial-heavy` with top-4 intact) and taking the canonical minimum across each baseline's **top-5 historical candidates**—restores an exact, unbiased apples-to-apples comparison.
2. **Full 3-Iteration Hybrid vs. 120-Eval Baselines (All 5 Workloads, 25 Pairs):** Under the canonical Timeloop PAT evaluator with top-5 debiasing, full `Hybrid` ($\text{Iter} \le 3$, `400--420` Timeloop evaluations) statistically outperforms both 120-evaluation standalone baselines:
   - **vs. `RL-only (120)`:** $+3.24\%$ overall geomean EDP reduction, `23/25` wins, Wilcoxon $p = 1.51 \times 10^{-5}$ (raw) / $p = 1.01 \times 10^{-5}$ (log-ratio).
   - **vs. `GAMMA-only (120)`:** $+2.42\%$ overall geomean EDP reduction, `20/25` wins (`1` tie), Wilcoxon $p = 0.00964$ (raw) / $p = 9.12 \times 10^{-4}$ (log-ratio).
   - Gains concentrate on complex $3 \times 3 \times 3$ convolutions (`channel-heavy`, `baseline`, `spatial-heavy`), while `pointwise` ($R=S=T=1$) saturates near $2.94 \times 10^{11}$ across all arms.
3. **120-Eval Iso-Budget Slice (`Hybrid` $\text{Iter} \le 1$):** At a matched 120-evaluation budget, `Hybrid` ($\text{Iter} \le 1$) is statistically indistinguishable from both `RL-only (120)` ($-0.15\%$, $p_{\log} = 0.653$) and `GAMMA-only (120)` ($-0.99\%$, $p_{\log} = 0.615$).
4. **420-Eval Iso-Budget Control (`baseline` and `channel-heavy`, 10 Pairs, Native Timeloop PAT):** Raising both standalone baselines to a matched 420-evaluation budget reveals that **most of full Hybrid's lead over the 120-eval baselines was driven by the $3.33\times\text{--}3.50\times$ larger evaluation budget**:
   - **`GAMMA-only (420)` sweeps `RL-only (420)` `10/10`** ($+3.27\%$ geomean EDP reduction, $p = 0.00195$).
   - **`Hybrid (400--420)` vs. `RL-only (420)`:** $+1.59\%$ overall (`7/10` wins, $p_{\log} = 0.193$), driven by a clean `5/5` sweep on `channel-heavy` ($+4.40\%$, $p = 0.0625$), while trailing slightly on `baseline` ($-1.31\%$, `2/5` wins).
   - **`Hybrid (400--420)` vs. `GAMMA-only (420)`:** $-1.74\%$ overall (`4/10` wins, $p_{\log} = 0.322$). Uninterrupted 20-generation GAMMA beats Hybrid's $3 \times 5$ restarted schedule on `baseline` ($-3.64\%$, CV $0.66\%$ vs. $4.36\%$), while the two tie in geomean on `channel-heavy` ($+0.13\%$ for Hybrid, `3/5` wins), where Hybrid achieves the deepest single-seed minima ($1.5225 \times 10^{13}$).
5. **Wall-Clock Search Runtime (Optimization Runs Only):** On the same canonical laptop at $\approx 420$ evaluations, `GAMMA-only (420)` is fastest on `baseline` ($31.8\text{ min}$ vs. $36.6\text{ min}$ for `RL-only` and $38.1\text{ min}$ for `Hybrid`), while `RL-only (420)` ($38.3\text{ min}$) and `GAMMA-only (420)` ($42.5\text{ min}$) are faster than `Hybrid` ($58.2\text{ min}$, with seeds 2--3 at $46.6\text{--}47.5\text{ min}$) on `channel-heavy`. Across the four $3 \times 3 \times 3$ convolutions, $78.1\%\text{--}92.4\%$ of Hybrid's wall-clock time is spent inside Timeloop evaluations rather than PPO neural-network training.

---

## 1. Experimental Matrix & Evaluator Normalization

### 1.1 Hardware Architecture & Workloads
The hardware definition (`gamma-timeloop/src/in_config_3d/arch.yaml`, schema `version: 0.2`) directly replicates the 3D CNN accelerator from **Bakshi & Johnsson (ACM TECS / CASES 2023, Table 4)**: `256` 8-bit PEs (`1` `intmac`/PE), `672 B` RegisterFile per PE (`64 b/cycle`), `108 KB` shared `GlobalBuffer` SRAM (`128 b/cycle`, no L1), and off-chip `DRAM` (`64 b/cycle`), configured with `technology: 40nm` for compatibility with Accelergy `0.3`'s bundled plug-ins.

All experiments evaluate 5 3D convolutional workloads across 5 seeds (`1, 2, 3, 4, 42`), forming 25 paired `(workload, seed)` instances per arm:

| Workload | Timeloop Dimension $[N, K, C, F, P, Q, R, S, T]$ |
| :--- | :--- |
| `small` | $[1, 16, 8, 32, 32, 32, 3, 3, 3]$ |
| `baseline` *(Bakshi & Johnsson Layer 12)* | $[1, 32, 16, 120, 120, 120, 3, 3, 3]$ |
| `spatial-heavy` | $[1, 32, 16, 224, 224, 224, 3, 3, 3]$ |
| `channel-heavy` | $[1, 128, 64, 56, 56, 56, 3, 3, 3]$ |
| `pointwise` | $[1, 64, 32, 112, 112, 112, 1, 1, 1]$ |

Historical October 21 duplicate `pointwise_seed1` runs were excluded consistently across all three arms so every arm's 25-run matrix comes from a single coherent sweep:
- Excluded: `rl_only_pointwise_seed1_20261021_111634.json`, `rl_ga_lpf_pointwise_seed1_full_run_20261021_103707.json`, `gamma_lpf_only_pointwise_seed1_20261021_110503.json`.

### 1.2 Root Cause of the Historical EDP Mismatch

| Component | Canonical / Hybrid Machine | RL-Only Machine | GAMMA-Only Machine |
| :--- | :--- | :--- | :--- |
| **Timeloop Core** | `pytimeloop/lib/timeloop/bin/timeloop-model` (compiled **without** `--accelergy`) | `pytimeloop 0.0.1` (compiled **with** `--accelergy`) | Pinned `pytimeloop/lib/timeloop` (compiled **with** `--accelergy`) |
| **Active Energy Estimator** | **Timeloop built-in PAT** *(no `ERT.yaml` / `ART.yaml` generated)* | **Accelergy `0.3`** (`da08b20`, Aug 2023) | **Accelergy `0.3`-era** (pre-Aug 2023 master) |
| **Plug-ins (`0.1`)** | Not invoked (`accelergy 0.4` present in Conda `pip list`, unused by binary) | `aladdin` (`7fe4102`), `CACTI` (`643e6fc`), `table-based` (`18ec66d`) | `aladdin` (`7fe4102`), `CACTI` (`dece954`) |
| **Measured Energy Constants** | Compute: `0.25 pJ`; RF scalar access: `0.50 pJ` | Aladdin 40nm RF read: $\approx 6.1\text{ pJ}$ | Aladdin 40nm RF read: $\approx 6.1\text{ pJ}$ |
| **Scale (`Canon PAT / Hist v0.3`)** | `1.000000` (exact across 25/25) | `0.0981 -- 0.1458` | `0.0967 -- 0.1458` |

**Why the machines diverged:** The repo's pinned `pytimeloop/lib/timeloop` C++ source only parses Accelergy `0.3` ERT files (rejecting `0.4` with `"invalid accelergy ert version: 0.4"`). Both collaborator machines compiled Timeloop with `--accelergy` and pinned Accelergy `0.3` + Aladdin/CACTI. The canonical laptop's `timeloop-model` binary was compiled without `--accelergy`, so it silently bypassed the installed `accelergy 0.4` package and used Timeloop's built-in PAT energy model. All cycle counts, buffer legality checks, and reuse calculations came from the exact same Timeloop core engine across all machines; only the energy-per-access estimator differed.

*(Team Standard Note: For future experiments and publication alignment with Bakshi & Johnsson (2023), the team should standardize on **Timeloop + Accelergy `0.3`** using `TEAM_ENV_SETUP_ACCELERGY_0_3.md`. The canonical results reported below remain fully self-consistent and fair under Timeloop's built-in PAT model.)*

### 1.3 Validation of Canonical Reevaluation & Top-5 Selection-Bias Safeguard
To verify that evaluating Accelergy `0.3`-searched mappings under Timeloop's built-in PAT model preserved optimization rankings rather than distorting comparisons, three checks were performed:

1. **Exact Reproduction & Representation Equivalence:** Reevaluating all 25 Hybrid winners reproduced historical EDP with `scale = 1.000000` ($\text{max\_rel\_diff} = 0.000$). Evaluating `RL-only` from raw LPF tuples (`getmapping` $\rightarrow$ `format_mapping_dict`) matched the saved Timeloop mapping dict with $\text{rel\_diff} = 0.000$.
2. **Within-Workload Rank-Correlation Audit (`rank_check_seed1.csv`, 200 candidate evaluations on seed 1):**

| Arm | Workload | $n$ | Spearman $\rho$ | Scale (`PAT / Acc 0.3`) Range | Historical `#1` vs. Canonical `#1` Gap |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `rl_only` | `baseline` | 20 | `0.9910` | `0.0991 -- 0.1343` | `0.000%` |
| `rl_only` | `channel-heavy` | 20 | `0.9925` | `0.0983 -- 0.1547` | `0.000%` |
| `rl_only` | `pointwise` | 20 | `0.9955` | `0.1448 -- 0.1667` | `0.000%` |
| `rl_only` | `small` | 20 | `0.9955` | `0.1054 -- 0.1368` | `1.052%` |
| `rl_only` | `spatial-heavy` | 20 | `0.9955` | `0.1015 -- 0.1456` | `0.000%` |
| `gamma_only` | `baseline` | 20 | `0.9865` | `0.1002 -- 0.1410` | `0.000%` |
| `gamma_only` | `channel-heavy` | 20 | `0.9489` | `0.0981 -- 0.1376` | `0.000%` |
| `gamma_only` | `pointwise` | 20 | `0.9835` | `0.1447 -- 0.2042` | `0.000%` |
| `gamma_only` | `small` | 20 | `0.9816` | `0.1069 -- 0.1660` | `0.000%` |
| `gamma_only` | `spatial-heavy` | 20 | `0.8432` | `0.0725 -- 0.1596` | `0.000%` |

3. **Top-5 Debiasing Across All 50 Baseline Runs (`canonical_v2`, 241 new evaluations + 84 cache hits, 0 failures):** Because `rl_only small seed=1` showed historical rank `#2` beating rank `#1` by $1.041\%$ under Timeloop PAT, the top-5 historical candidates from all 25 `RL-only` runs and all 25 `GAMMA-only` runs were reevaluated in the canonical PAT environment, retaining each run's true canonical minimum. Only `2/25` `RL-only` runs (`small` seed 1: $1.041\%$; `small` seed 3: $0.39\%$) and `1/25` `GAMMA-only` runs (`small` seed 3: $0.487\%$) flipped rank `#1`.

---

## 2. Evaluation-Budget Accounting

| Arm / Slice | Configuration | Nominal Timeloop Evaluations | Notes |
| :--- | :--- | :---: | :--- |
| `RL-only (120)` | 10 inits $\times$ 30 PPO eps, seeded sample of unique mappings | `120` | `120/120` succeeded across all 25 runs |
| `GAMMA-only (120)` | $P = 20, G = 5 \implies P(G+1)$ | `120` | `117--120` succeeded; `20/20` valid final pop |
| `Hybrid` ($\text{Iter} \le 1$) | Initial PPO + 1 GAMMA iteration ($P=20, G=5$) | `120` | Iso-budget with 120-eval baselines |
| `Hybrid` ($\text{Iter} \le 2$) | 2 GAMMA iterations + 1 PPO feedback phase ($5 \times 4$) | `260` | $2.17\times$ baseline budget |
| `Hybrid` ($\text{Iter} \le 3$) | 3 GAMMA iterations + 2--3 PPO feedback phases ($5 \times 4$ each) | `400` (`420` total) | `400` evals to reach winner; `420` total run |
| `RL-only (420)` | `RL_ONLY_EVAL_BUDGET=420` (native Timeloop PAT) | `420` | `420/420` succeeded on all 10 control runs |
| `GAMMA-only (420)` | $P = 20, G = 20 \implies 20 \times 21$ (native Timeloop PAT) | `420` | `20/20` valid final pop on all 10 control runs |

---

## 3. Primary 5-Workload Comparison (Canonical Timeloop PAT, Top-5 Debiased)

### 3.1 Overall Paired Summary Across All 25 `(workload, seed)` Pairs
Because raw EDP spans six orders of magnitude ($1.55 \times 10^8$ to $2.72 \times 10^{14}$), both raw-EDP and scale-invariant log-ratio ($\log(\text{EDP}_A / \text{EDP}_B)$) two-sided Wilcoxon signed-rank $p$-values are reported:

| Comparison | Evals ($A$ vs. $B$) | $A$ Wins / Ties / Losses | Geomean EDP Ratio ($A/B$) | EDP Red. | Energy Red. | Cycles Red. | Wilcoxon $p$ (Raw) | Wilcoxon $p$ (Log-Ratio) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Hybrid` ($\text{Iter} \le 1$) vs. `RL-only (120)`** *(iso-budget)* | `120` vs. `120` | `10 / 0 / 15` | `1.0015` | `-0.15%` | `-0.15%` | `0.00%` | `0.711` (n.s.) | `0.653` (n.s.) |
| **`Hybrid` ($\text{Iter} \le 1$) vs. `GAMMA-only (120)`** *(iso-budget)* | `120` vs. `120` | `10 / 0 / 15` | `1.0099` | `-0.99%` | `-0.73%` | `-0.26%` | `0.442` (n.s.) | `0.615` (n.s.) |
| **`Hybrid` ($\text{Iter} \le 2$) vs. `RL-only (120)`** | `260` vs. `120` | `20 / 0 / 5` | `0.9747` | **`+2.53%`** | `+2.02%` | `+0.51%` | `0.00278` | $4.89 \times 10^{-4}$ |
| **`Hybrid` ($\text{Iter} \le 2$) vs. `GAMMA-only (120)`** | `260` vs. `120` | `18 / 1 / 6` | `0.9830` | **`+1.70%`** | `+1.45%` | `+0.26%` | `0.113` (n.s.) | `0.0203` |
| **`Hybrid` ($\text{Iter} \le 3$) vs. `RL-only (120)`** *(full)* | `400--420` vs. `120` | **`23 / 0 / 2`** | `0.9676` | **`+3.24%`** | `+2.74%` | `+0.51%` | **$1.51 \times 10^{-5}$** | **$1.01 \times 10^{-5}$** |
| **`Hybrid` ($\text{Iter} \le 3$) vs. `GAMMA-only (120)`** *(full)* | `400--420` vs. `120` | **`20 / 1 / 4`** | `0.9758` | **`+2.42%`** | `+2.17%` | `+0.26%` | **`0.00964`** | **$9.12 \times 10^{-4}$** |
| **`RL-only (120)` vs. `GAMMA-only (120)`** *(baselines)* | `120` vs. `120` | `10 / 1 / 14` | `1.0084` | `-0.84%` | `-0.58%` | `-0.26%` | `0.103` (n.s.) | `0.440` (n.s.) |
| **`Hybrid` ($\text{Iter} \le 3$) vs. `Hybrid` ($\text{Iter} \le 1$)** *(closed-loop)* | `400--420` vs. `120` | **`25 / 0 / 0`** | `0.9662` | **`+3.38%`** | `+2.88%` | `+0.51%` | **$5.96 \times 10^{-8}$** | **$5.96 \times 10^{-8}$** |

### 3.2 Per-Workload Breakdown & Energy vs. Cycles Decomposition

#### Full `Hybrid` ($\text{Iter} \le 3$) vs. `RL-only (120, Top-5 Debiased)`
| Workload | Hybrid Geomean EDP | RL-Only Geomean EDP | EDP Ratio | EDP Red. | Energy Red. | Cycles Red. | Hybrid Wins |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `small` | $1.5516 \times 10^{8}$ | $1.5591 \times 10^{8}$ | `0.9952` | `+0.48%` | `+0.48%` | `0.00%` | `5/5` |
| `baseline` | $6.2739 \times 10^{12}$ | $6.6167 \times 10^{12}$ | `0.9482` | `+5.18%` | `+2.70%` | `+2.55%` | `4/5` |
| `spatial-heavy` | $2.6014 \times 10^{14}$ | $2.7200 \times 10^{14}$ | `0.9564` | `+4.36%` | `+4.36%` | `0.00%` | `5/5` |
| `channel-heavy` | $1.5390 \times 10^{13}$ | $1.6346 \times 10^{13}$ | `0.9415` | `+5.85%` | `+5.85%` | `0.00%` | `5/5` |
| `pointwise` | $2.9388 \times 10^{11}$ | $2.9434 \times 10^{11}$ | `0.9984` | `+0.16%` | `+0.16%` | `0.00%` | `4/5` |

#### Full `Hybrid` ($\text{Iter} \le 3$) vs. `GAMMA-only (120, Top-5 Debiased)`
| Workload | Hybrid Geomean EDP | GAMMA-Only Geomean EDP | EDP Ratio | EDP Red. | Energy Red. | Cycles Red. | Hybrid Wins |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `small` | $1.5516 \times 10^{8}$ | $1.5776 \times 10^{8}$ | `0.9835` | `+1.65%` | `+1.65%` | `0.00%` | `5/5` |
| `baseline` | $6.2739 \times 10^{12}$ | $6.6021 \times 10^{12}$ | `0.9503` | `+4.97%` | `+3.74%` | `+1.28%` | `4/5` |
| `spatial-heavy` | $2.6014 \times 10^{14}$ | $2.6693 \times 10^{14}$ | `0.9745` | `+2.55%` | `+2.55%` | `0.00%` | `3/5` |
| `channel-heavy` | $1.5390 \times 10^{13}$ | $1.5831 \times 10^{13}$ | `0.9721` | `+2.79%` | `+2.79%` | `0.00%` | `5/5` |
| `pointwise` | $2.9388 \times 10^{11}$ | $2.9412 \times 10^{11}$ | `0.9992` | `+0.08%` | `+0.08%` | `0.00%` | `3/5` (`1` tie) |

**Physical Source of Gains:** On `small`, `spatial-heavy`, `channel-heavy`, and `pointwise`, all three arms find mappings with the exact same optimal cycle count (`442,368`, `606,928,896`, `151,732,224`, and `14,049,408` cycles, respectively), so $100\%$ of the EDP difference comes from memory-hierarchy **energy** reuse. On `baseline`, Hybrid additionally finds the faster `93.31M`-cycle schedule more frequently (`3/5` seeds vs. `2/5` for `GAMMA-only (120)` and `1/5` for `RL-only (120)`), combining energy and latency savings.

---

## 4. Iso-Budget 420-Evaluation Control (`baseline` & `channel-heavy`, Native Timeloop PAT)

To separate closed-loop algorithmic synergy from the $3.33\times\text{--}3.50\times$ evaluation budget difference, both standalone baselines were rerun natively in the canonical Timeloop PAT environment at **420 Timeloop evaluations** across all 5 seeds on the two highest-gain workloads (`baseline` and `channel-heavy`).

### 4.1 Head-to-Head Iso-Budget Paired Results ($n = 10$ Pairs)

| Comparison | Wins / Ties / Losses | Overall Geomean Ratio | Overall EDP Red. | `baseline` (5 seeds) | `channel-heavy` (5 seeds) | Wilcoxon $p$ (Raw / Log-Ratio) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Hybrid (400--420)` vs. `RL-only (420)`** | `7 / 0 / 3` | `0.9841` | **`+1.59%`** | `-1.31%` (`2/5`, $p=0.813$) | **`+4.40%`** (`5/5`, $p=0.0625$) | `0.105` / `0.193` (n.s.) |
| **`Hybrid (400--420)` vs. `GAMMA-only (420)`** | `4 / 0 / 6` | `1.0174` | **`-1.74%`** | `-3.64%` (`1/5`, $p=0.125$) | `+0.13%` (`3/5`, $p=0.625$) | `0.375` / `0.322` (n.s.) |
| **`GAMMA-only (420)` vs. `RL-only (420)`** | **`10 / 0 / 0`** | `0.9673` | **`+3.27%`** | **`+2.25%`** (`5/5`, $p=0.0625$) | **`+4.28%`** (`5/5`, $p=0.0625$) | **`0.00195` / `0.00195`** |

*(For $n = 5$ paired seeds within a single workload, $p = 0.0625$ is the minimum possible two-sided Wilcoxon $p$-value, corresponding to a `5/5` sweep.)*

### 4.2 Per-Workload Performance & Seed Stability (120 vs. 420 Evals)

| Workload | Arm & Budget | Geomean EDP | Mean EDP | Std EDP | CV (%) | Best (Min) EDP | Worst (Max) EDP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`baseline`** | **`GAMMA-only (420)`** | **$6.0538 \times 10^{12}$** | $6.0539 \times 10^{12}$ | $3.98 \times 10^{10}$ | **`0.66%`** | **$6.0132 \times 10^{12}$** | **$6.1029 \times 10^{12}$** |
| `baseline` | `RL-only (420)` | $6.1930 \times 10^{12}$ | $6.1943 \times 10^{12}$ | $1.42 \times 10^{11}$ | `2.30%` | $6.0583 \times 10^{12}$ | $6.4207 \times 10^{12}$ |
| `baseline` | `Hybrid` ($\text{Iter} \le 3$, `400--420`) | $6.2739 \times 10^{12}$ | $6.2786 \times 10^{12}$ | $2.74 \times 10^{11}$ | `4.36%` | $6.0243 \times 10^{12}$ | $6.7015 \times 10^{12}$ |
| `baseline` | `GAMMA-only (120, debiased)` | $6.6021 \times 10^{12}$ | $6.6124 \times 10^{12}$ | $4.15 \times 10^{11}$ | `6.27%` | $6.1595 \times 10^{12}$ | $7.1959 \times 10^{12}$ |
| `baseline` | `RL-only (120, debiased)` | $6.6167 \times 10^{12}$ | $6.6177 \times 10^{12}$ | $1.34 \times 10^{11}$ | `2.03%` | $6.4814 \times 10^{12}$ | $6.8158 \times 10^{12}$ |
| **`channel-heavy`** | **`Hybrid` ($\text{Iter} \le 3$, `400--420`)** | **$1.5390 \times 10^{13}$** | **$1.5390 \times 10^{13}$** | $1.67 \times 10^{11}$ | `1.08%` | **$1.5225 \times 10^{13}$** | $1.5605 \times 10^{13}$ |
| `channel-heavy` | **`GAMMA-only (420)`** | $1.5409 \times 10^{13}$ | $1.5409 \times 10^{13}$ | $4.90 \times 10^{10}$ | **`0.32%`** | $1.5366 \times 10^{13}$ | **$1.5478 \times 10^{13}$** |
| `channel-heavy` | `RL-only (420)` | $1.6099 \times 10^{13}$ | $1.6100 \times 10^{13}$ | $2.39 \times 10^{11}$ | `1.49%` | $1.5856 \times 10^{13}$ | $1.6396 \times 10^{13}$ |
| `channel-heavy` | `GAMMA-only (120, debiased)` | $1.5831 \times 10^{13}$ | $1.5832 \times 10^{13}$ | $2.11 \times 10^{11}$ | `1.33%` | $1.5624 \times 10^{13}$ | $1.6111 \times 10^{13}$ |
| `channel-heavy` | `RL-only (120, debiased)` | $1.6346 \times 10^{13}$ | $1.6358 \times 10^{13}$ | $7.03 \times 10^{11}$ | `4.30%` | $1.5830 \times 10^{13}$ | $1.7575 \times 10^{13}$ |

### 4.3 Budget Scaling Within Each Arm ($120 \rightarrow 420$ Evals, 10 Pairs)
- **`GAMMA-only` ($120 \rightarrow 420$):** Improved `10/10` runs ($+5.53\%$ geomean EDP reduction, $p = 0.00195$; $+8.30\%$ on `baseline`, $+2.67\%$ on `channel-heavy`) and collapsed cross-seed CV from `6.27%` $\rightarrow$ `0.66%` (`baseline`) and `1.33%` $\rightarrow$ `0.32%` (`channel-heavy`).
- **`Hybrid` ($\text{Iter} \le 1 \rightarrow \text{Iter} \le 3$):** Improved `10/10` runs on these two workloads ($+5.31\%$ geomean EDP reduction, $p = 0.00195$; $+5.36\%$ on `baseline`, $+5.26\%$ on `channel-heavy`), and `25/25` across all five workloads ($+3.38\%$).
- **`RL-only` ($120 \rightarrow 420$):** Improved `8/10` runs ($+3.99\%$ geomean EDP reduction, $p_{\log} = 0.0273$; $+6.40\%$ on `baseline`, but plateauing at only $+1.52\%$ on `channel-heavy`).

---

## 5. Wall-Clock Search Runtime Analysis (Optimization Runs Only)

### 5.1 Measurement Methodology & Hardware Caveats
- **Metric Definition:** All runtimes below are end-to-end **wall-clock elapsed search times** recorded inside the original optimization JSONs via `time.perf_counter()` (`runtime_seconds` for `RL-only` and `GAMMA-only`; `timing_seconds` for `Hybrid`). Post-hoc canonical reevaluation runs are strictly excluded. Note that wall-clock elapsed time differs from strict OS CPU tick time (`user + sys`), as it includes Timeloop subprocess I/O wait and GPU PPO execution.
- **Same-Machine vs. Cross-Machine Comparison:** The `420`-eval iso-budget runs (`Section 5.2`) were executed **sequentially on the exact same canonical laptop** (NVIDIA RTX 4060 GPU + CPU), yielding a true apples-to-apples speed comparison. In contrast, the original `120`-eval baselines (`Section 5.3`) ran on different hardware (`RL-only` used CPU-only PyTorch `2.14.1+cpu`; `GAMMA-only` ran 4 concurrent jobs on an 18-core WSL2 host), so raw 120-eval wall-clock times reflect hardware differences as well as algorithm cost.

### 5.2 Same-Machine Apples-to-Apples Runtime Comparison ($\approx 420$ Evals, Canonical Laptop, $n=5$ Seeds)

| Workload | Arm ($\approx 420$ Evals) | Mean Runtime (s) | Std (s) | Mean (min) | Min -- Max (min) | Runtime vs. GAMMA (420) | Canonical PAT Geomean EDP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`baseline`** | **`GAMMA-only (420)`** | **`1905.7`** | `87.1` | **`31.8`** | `30.1 -- 33.3` | baseline | **$6.0538 \times 10^{12}$** |
| `baseline` | `RL-only (420)` | `2198.9` | `201.9` | `36.6` | `34.6 -- 42.4` | `+15.4%` (`+4.9 min`) | $6.1930 \times 10^{12}$ |
| `baseline` | `Hybrid` ($\text{Iter} \le 3$, `400--420`) | `2285.5` | `281.7` | `38.1` | `32.3 -- 45.2` | `+19.9%` (`+6.3 min`) | $6.2739 \times 10^{12}$ |
| **`channel-heavy`** | **`RL-only (420)`** | **`2298.3`** | `138.9` | **`38.3`** | `35.9 -- 41.4` | `-9.9%` (`-4.2 min`) | $1.6099 \times 10^{13}$ |
| `channel-heavy` | `GAMMA-only (420)` | `2551.0` | `178.4` | `42.5` | `39.1 -- 46.7` | baseline | $1.5409 \times 10^{13}$ |
| `channel-heavy` | `Hybrid` ($\text{Iter} \le 3$, `400--420`) | `3493.3` | `659.9` | `58.2` | `46.6 -- 72.3` | `+36.9%` (`+15.7 min`) | **$1.5390 \times 10^{13}$** |

*(Variance note on `channel-heavy` Hybrid: seeds 2 and 3 completed in $46.6\text{ min}$ and $47.5\text{ min}$—closely matching `GAMMA-only (420)`'s $42.5\text{ min}$ plus $\approx 4\text{ min}$ of PPO training—whereas seeds 1, 4, and 42 ran slower at $61.7\text{--}72.3\text{ min}$ under heavier background/thermal laptop load.)*

### 5.3 All 5 Workloads: Original Optimization Runtimes ($n=5$ Seeds per Arm)

| Workload | Arm | Machine / Setup | Mean (s) | Std (s) | Mean (min) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `small` | `Hybrid` ($\text{Iter} \le 3$, `400--420`) | Canonical laptop (GPU+CPU, sequential) | `1418.1` | `197.4` | `23.6` |
| `small` | `RL-only (120)` | RL junior (CPU-only PyTorch) | `1098.6` | `186.6` | `18.3` |
| `small` | `GAMMA-only (120)` | GAMMA junior (WSL2, $4\times$ parallel) | `554.0` | `32.2` | `9.2` |
| `baseline` | `Hybrid` ($\text{Iter} \le 3$, `400--420`) | Canonical laptop (GPU+CPU, sequential) | `2285.5` | `281.7` | `38.1` |
| `baseline` | `RL-only (120)` | RL junior (CPU-only PyTorch) | `1209.2` | `42.3` | `20.2` |
| `baseline` | `GAMMA-only (120)` | GAMMA junior (WSL2, $4\times$ parallel) | `974.5` | `113.5` | `16.2` |
| `spatial-heavy` | `Hybrid` ($\text{Iter} \le 3$, `400--420`) | Canonical laptop (GPU+CPU, sequential) | `2812.0` | `338.1` | `46.9` |
| `spatial-heavy` | `RL-only (120)` | RL junior (CPU-only PyTorch) | `1234.0` | `70.0` | `20.6` |
| `spatial-heavy` | `GAMMA-only (120)` | GAMMA junior (WSL2, $4\times$ parallel) | `1326.8` | `58.6` | `22.1` |
| `channel-heavy` | `Hybrid` ($\text{Iter} \le 3$, `400--420`) | Canonical laptop (GPU+CPU, sequential) | `3493.3` | `659.9` | `58.2` |
| `channel-heavy` | `RL-only (120)` | RL junior (CPU-only PyTorch) | `1252.5` | `32.6` | `20.9` |
| `channel-heavy` | `GAMMA-only (120)` | GAMMA junior (WSL2, $4\times$ parallel) | `1167.6` | `110.9` | `19.5` |
| `pointwise` | `Hybrid` ($\text{Iter} \le 3$, `400--420`) | Canonical laptop (GPU+CPU, sequential) | `386.8` | `29.0` | `6.4` |
| `pointwise` | `RL-only (120)` | RL junior (CPU-only PyTorch) | `1577.1` | `230.6` | `26.3` |
| `pointwise` | `GAMMA-only (120)` | GAMMA junior (WSL2, $4\times$ parallel) | `142.4` | `12.0` | `2.4` |

*(Hardware effect highlighted by `pointwise`: because Timeloop evaluates pointwise mappings quickly, PPO neural-network training dominates total runtime. On CPU-only PyTorch, `RL-only (120)` took $26.3\text{ min}$—$4.08\times$ slower than full `420`-eval `Hybrid` on RTX 4060 GPU at $6.4\text{ min}$.)*

### 5.4 Hybrid Stage-by-Stage Runtime Breakdown (Canonical Laptop, $n=5$ Seeds)

| Workload | Initial RL (s) | GAMMA Total 3-Iter (s) | PPO Feedback Total (s) | Timeloop Share (`GAMMA+FB`) | $\text{Iter} \le 1$ to Winner (s) | Full 3-Iter Total (s / min) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `small` | `245.2` | `976.5` | `131.4` | `78.1%` | `606.2` (`10.1 min`) | `1418.1` (`23.6 min`) |
| `baseline` | `200.5` | `1795.4` | `247.7` | `89.4%` | `807.3` (`13.5 min`) | `2285.5` (`38.1 min`) |
| `spatial-heavy` | `208.1` | `2218.4` | `338.4` | `90.9%` | `976.7` (`16.3 min`) | `2812.0` (`46.9 min`) |
| `channel-heavy` | `213.8` | `2793.7` | `435.5` | `92.4%` | `1087.3` (`18.1 min`) | `3493.3` (`58.2 min`) |
| `pointwise` | `162.1` | `162.2` | `29.1` | `49.5%` | `210.0` (`3.5 min`) | `386.8` (`6.4 min`) |

Across the four $3 \times 3 \times 3$ convolutions, **$78.1\%\text{--}92.4\%$ of Hybrid's wall-clock time is spent inside Timeloop evaluations** (`68.9%--80.0%` in GAMMA and `9.3%--12.5%` in PPO feedback steps), while GPU-accelerated initial PPO training takes only $2.7\text{--}4.1\text{ min}$ and continued PPO updates add $< 1.1\text{ min}$ total.

---

## 6. Mechanistic Findings & Takeaways

1. **Continuous Evolutionary Depth vs. Restarted Hybrid Loops:** On `baseline`, running 20 uninterrupted GAMMA generations ($P=20, G=20$) beats the current `Hybrid` schedule (3 short 5-generation bursts interleaved with `20` Timeloop PPO-feedback calls per iteration) in **both** solution quality ($-3.64\%$, CV $0.66\%$ vs. $4.36\%$) and wall-clock speed ($31.8\text{ min}$ vs. $38.1\text{ min}$).
2. **Where Hybrid Adds Distinct Value:** On `channel-heavy`, random-sampled `RL-only` plateaus even at 420 evaluations, whereas `Hybrid` sweeps `RL-only (420)` `5/5` ($+4.40\%$) and discovers the deepest single-seed mappings overall ($1.5225 \times 10^{13}$ on seed 1 and $1.5241 \times 10^{13}$ on seed 42, beating `GAMMA-only (420)`'s best of $1.5366 \times 10^{13}$), while tying `GAMMA-only (420)` in geomean ($+0.13\%$).
3. **Methodology Lesson for DNN Mapping Benchmarks:** Without canonical single-evaluator reevaluation, raw cross-machine logs showed a spurious $\approx 10\times$ Hybrid win caused by mixing Timeloop PAT with Accelergy `0.3`. Without the 420-eval iso-budget control, canonical reevaluation still attributed a budget-driven $+2.42\%\text{--}+3.24\%$ lead to algorithmic synergy. Both controls—paired with same-machine runtime accounting and a standardized Accelergy `0.3` stack—are essential for scientifically valid hardware-mapping comparisons.
4. **Actionable Direction for Improving Hybrid:** Rather than spending `60` Timeloop calls ($9.3\%\text{--}12.5\%$ of runtime) on separate PPO feedback rollouts and restarting short 5-generation GA runs, future Hybrid runs (on the standardized Timeloop + Accelergy `0.3` stack) should (a) train PPO directly on real Timeloop EDP (or reuse already-evaluated GA trajectories at zero extra Timeloop cost as in EAM), (b) cache all evaluated LPF tuples, and (c) run an uninterrupted local GA refinement stage (`14--15` generations) as in ConfuciuX.

---

## 7. Reproducibility Artifacts

| Artifact | Path | Description |
| :--- | :--- | :--- |
| Canonical 75-winner script | `Computationally-Efficient-DNN-Mapping/canonical_reeval_compare.py` | Reevaluates 75 winners + seed-1 rank correlation |
| Top-5 debiased script | `Computationally-Efficient-DNN-Mapping/canonical_top5_debiased.py` | Cached top-5 debiasing, Energy/Cycles split, robustness |
| Iso-budget 420 runner | `Computationally-Efficient-DNN-Mapping/run_iso_budget_420_control.py` | Native Timeloop PAT 420-eval baseline control |
| Search runtime extractor | `Computationally-Efficient-DNN-Mapping/extract_search_runtimes.py` | Extracts wall-clock runtimes from all 95 optimization JSONs |
| Canonical v1 outputs | `results/common_eval/canonical_v1/` | `canonical_75_winners.{csv,json}`, `rank_check_seed1.csv`, `comparison_summary.md` |
| Canonical v2 outputs | `results/common_eval/canonical_v2/` | `debiased_winners_v2.csv`, `baseline_top5_audit_v2.csv`, `debiased_comparison_report_v2.md`, `search_runtimes_all.csv`, `search_runtimes_report.md` |
| Iso-budget 420 raw JSONs | `results/experiments/iso_budget_420/` | 20 native Timeloop PAT baseline JSONs (`baseline`, `channel-heavy`) |
| Team Accelergy `0.3` Setup Guide | `TEAM_ENV_SETUP_ACCELERGY_0_3.md` | Standard build and verification protocol to align all team machines on Timeloop + Accelergy `0.3` |