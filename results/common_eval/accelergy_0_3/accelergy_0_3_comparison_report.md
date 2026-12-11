# Standardized Timeloop + Accelergy 0.3 Reevaluation Report (40nm Aladdin + CACTI)

- **Runtime:** `612.7s` (`10.2 min`) | **New Timeloop+Accelergy 0.3 evals:** `136` | **Cache hits:** `9` | **Failures:** `0` | `top_k_pat=1`

## 1. Cross-Machine Parity Audit (Your Laptop Accelergy 0.3 vs. Juniors' Original Accelergy 0.3)

| Arm (Original Accelergy 0.3) | Runs Checked | Max Rel Diff (%) | Mean Ratio (Yours / Junior) | Exact Match (<0.01%) |
|---|---:|---:|---:|---:|
| rl_only_120 | 25 | 0.000000% | 1.000000 | 25/25 |
| gamma_only_120 | 25 | 0.000000% | 1.000000 | 25/25 |

## 2. Iso-Budget (120 Evals): Hybrid (Iter<=1) vs RL-only (120)

- **Pairs:** 25/25 | **hybrid_iter1 W/T/L:** `8 / 0 / 17`
- **Overall Geomean EDP Ratio:** `1.0023` (`-0.23%` reduction) | **Energy Red.:** `-0.23%` | **Cycles Red.:** `-0.00%`
- **Wilcoxon signed-rank (two-sided):** raw `W=127.0, p=0.35252` | scale-invariant log-ratio `W=128.0, p=0.366585`

| Workload | hybrid_iter1 Geomean EDP | rl_only_120 Geomean EDP | EDP Ratio | EDP Red. | Energy Red. | Cycles Red. | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| small | 1.4781e+09 | 1.4747e+09 | 1.0024 | -0.24% | -0.24% | +0.00% | 1/5 (0t) |
| baseline | 6.6122e+13 | 6.5630e+13 | 1.0075 | -0.75% | -0.75% | +0.00% | 1/5 (0t) |
| spatial-heavy | 2.6621e+15 | 2.6653e+15 | 0.9988 | +0.12% | +0.12% | +0.00% | 2/5 (0t) |
| channel-heavy | 1.6347e+14 | 1.6393e+14 | 0.9972 | +0.28% | +0.28% | +0.00% | 3/5 (0t) |
| pointwise | 2.0320e+12 | 2.0202e+12 | 1.0058 | -0.58% | -0.58% | -0.00% | 1/5 (0t) |

## 3. Iso-Budget (120 Evals): Hybrid (Iter<=1) vs GAMMA-only (120)

- **Pairs:** 25/25 | **hybrid_iter1 W/T/L:** `12 / 0 / 13`
- **Overall Geomean EDP Ratio:** `1.0062` (`-0.62%` reduction) | **Energy Red.:** `-0.36%` | **Cycles Red.:** `-0.26%`
- **Wilcoxon signed-rank (two-sided):** raw `W=147.0, p=0.691519` | scale-invariant log-ratio `W=145.0, p=0.652841`

| Workload | hybrid_iter1 Geomean EDP | gamma_only_120 Geomean EDP | EDP Ratio | EDP Red. | Energy Red. | Cycles Red. | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| small | 1.4781e+09 | 1.4853e+09 | 0.9952 | +0.48% | +0.48% | +0.00% | 3/5 (0t) |
| baseline | 6.6122e+13 | 6.5271e+13 | 1.0130 | -1.30% | -0.00% | -1.30% | 3/5 (0t) |
| spatial-heavy | 2.6621e+15 | 2.6481e+15 | 1.0053 | -0.53% | -0.53% | +0.00% | 2/5 (0t) |
| channel-heavy | 1.6347e+14 | 1.6170e+14 | 1.0109 | -1.09% | -1.09% | +0.00% | 3/5 (0t) |
| pointwise | 2.0320e+12 | 2.0183e+12 | 1.0067 | -0.67% | -0.67% | -0.00% | 1/5 (0t) |

## 4. Full Hybrid (Iter<=3, 400-420 Evals) vs RL-only (120)

- **Pairs:** 25/25 | **hybrid_iter3 W/T/L:** `22 / 0 / 3`
- **Overall Geomean EDP Ratio:** `0.9817` (`+1.83%` reduction) | **Energy Red.:** `+1.32%` | **Cycles Red.:** `+0.51%`
- **Wilcoxon signed-rank (two-sided):** raw `W=33.0, p=0.000187874` | scale-invariant log-ratio `W=20.0, p=2.21133e-05`

| Workload | hybrid_iter3 Geomean EDP | rl_only_120 Geomean EDP | EDP Ratio | EDP Red. | Energy Red. | Cycles Red. | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| small | 1.4682e+09 | 1.4747e+09 | 0.9956 | +0.44% | +0.44% | +0.00% | 5/5 (0t) |
| baseline | 6.3232e+13 | 6.5630e+13 | 0.9635 | +3.65% | +1.13% | +2.55% | 4/5 (0t) |
| spatial-heavy | 2.6110e+15 | 2.6653e+15 | 0.9796 | +2.04% | +2.04% | +0.00% | 4/5 (0t) |
| channel-heavy | 1.5940e+14 | 1.6393e+14 | 0.9724 | +2.76% | +2.76% | +0.00% | 5/5 (0t) |
| pointwise | 2.0158e+12 | 2.0202e+12 | 0.9978 | +0.22% | +0.22% | -0.00% | 4/5 (0t) |

## 5. Full Hybrid (Iter<=3, 400-420 Evals) vs GAMMA-only (120)

- **Pairs:** 25/25 | **hybrid_iter3 W/T/L:** `20 / 1 / 4`
- **Overall Geomean EDP Ratio:** `0.9855` (`+1.45%` reduction) | **Energy Red.:** `+1.20%` | **Cycles Red.:** `+0.26%`
- **Wilcoxon signed-rank (two-sided):** raw `W=68.0, p=0.00963503` | scale-invariant log-ratio `W=42.0, p=0.000631332`

| Workload | hybrid_iter3 Geomean EDP | gamma_only_120 Geomean EDP | EDP Ratio | EDP Red. | Energy Red. | Cycles Red. | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| small | 1.4682e+09 | 1.4853e+09 | 0.9885 | +1.15% | +1.15% | +0.00% | 5/5 (0t) |
| baseline | 6.3232e+13 | 6.5271e+13 | 0.9688 | +3.12% | +1.87% | +1.28% | 4/5 (0t) |
| spatial-heavy | 2.6110e+15 | 2.6481e+15 | 0.9860 | +1.40% | +1.40% | +0.00% | 3/5 (0t) |
| channel-heavy | 1.5940e+14 | 1.6170e+14 | 0.9858 | +1.42% | +1.42% | +0.00% | 5/5 (0t) |
| pointwise | 2.0158e+12 | 2.0183e+12 | 0.9987 | +0.13% | +0.13% | -0.00% | 3/5 (1t) |

## 6. 120-Eval Baselines Head-to-Head: RL-only (120) vs GAMMA-only (120)

- **Pairs:** 25/25 | **rl_only_120 W/T/L:** `11 / 1 / 13`
- **Overall Geomean EDP Ratio:** `1.0039` (`-0.39%` reduction) | **Energy Red.:** `-0.13%` | **Cycles Red.:** `-0.26%`
- **Wilcoxon signed-rank (two-sided):** raw `W=114.0, p=0.303681` | scale-invariant log-ratio `W=145.0, p=0.886403`

| Workload | rl_only_120 Geomean EDP | gamma_only_120 Geomean EDP | EDP Ratio | EDP Red. | Energy Red. | Cycles Red. | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| small | 1.4747e+09 | 1.4853e+09 | 0.9928 | +0.72% | +0.72% | +0.00% | 4/5 (1t) |
| baseline | 6.5630e+13 | 6.5271e+13 | 1.0055 | -0.55% | +0.74% | -1.30% | 3/5 (0t) |
| spatial-heavy | 2.6653e+15 | 2.6481e+15 | 1.0065 | -0.65% | -0.65% | +0.00% | 2/5 (0t) |
| channel-heavy | 1.6393e+14 | 1.6170e+14 | 1.0137 | -1.37% | -1.37% | +0.00% | 1/5 (0t) |
| pointwise | 2.0202e+12 | 2.0183e+12 | 1.0009 | -0.09% | -0.09% | +0.00% | 1/5 (0t) |

## 7. Iso-Budget Control (~420 Evals): Hybrid (Iter<=3) vs GAMMA-only (420)

- **Pairs:** 10/10 | **hybrid_iter3 W/T/L:** `4 / 0 / 6`
- **Overall Geomean EDP Ratio:** `1.0162` (`-1.62%` reduction) | **Energy Red.:** `-0.31%` | **Cycles Red.:** `-1.30%`
- **Wilcoxon signed-rank (two-sided):** raw `W=13.0, p=0.160156` | scale-invariant log-ratio `W=12.0, p=0.130859`

| Workload | hybrid_iter3 Geomean EDP | gamma_only_420 Geomean EDP | EDP Ratio | EDP Red. | Energy Red. | Cycles Red. | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 6.3232e+13 | 6.1307e+13 | 1.0314 | -3.14% | -0.51% | -2.62% | 1/5 (0t) |
| channel-heavy | 1.5940e+14 | 1.5922e+14 | 1.0012 | -0.12% | -0.12% | +0.00% | 3/5 (0t) |

## 8. Iso-Budget Control (~420 Evals): Hybrid (Iter<=3) vs RL-only (420)

- **Pairs:** 10/10 | **hybrid_iter3 W/T/L:** `7 / 0 / 3`
- **Overall Geomean EDP Ratio:** `0.9973` (`+0.27%` reduction) | **Energy Red.:** `+1.24%` | **Cycles Red.:** `-0.98%`
- **Wilcoxon signed-rank (two-sided):** raw `W=15.0, p=0.232422` | scale-invariant log-ratio `W=21.0, p=0.556641`

| Workload | hybrid_iter3 Geomean EDP | rl_only_420 Geomean EDP | EDP Ratio | EDP Red. | Energy Red. | Cycles Red. | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 6.3232e+13 | 6.1872e+13 | 1.0220 | -2.20% | +0.41% | -2.62% | 2/5 (0t) |
| channel-heavy | 1.5940e+14 | 1.6380e+14 | 0.9732 | +2.68% | +2.07% | +0.63% | 5/5 (0t) |

## 9. Iso-Budget Control (~420 Evals): GAMMA-only (420) vs RL-only (420)

- **Pairs:** 10/10 | **gamma_only_420 W/T/L:** `9 / 0 / 1`
- **Overall Geomean EDP Ratio:** `0.9814` (`+1.86%` reduction) | **Energy Red.:** `+1.55%` | **Cycles Red.:** `+0.31%`
- **Wilcoxon signed-rank (two-sided):** raw `W=1.0, p=0.00390625` | scale-invariant log-ratio `W=1.0, p=0.00390625`

| Workload | gamma_only_420 Geomean EDP | rl_only_420 Geomean EDP | EDP Ratio | EDP Red. | Energy Red. | Cycles Red. | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 6.1307e+13 | 6.1872e+13 | 0.9909 | +0.91% | +0.91% | +0.00% | 4/5 (0t) |
| channel-heavy | 1.5922e+14 | 1.6380e+14 | 0.9721 | +2.79% | +2.18% | +0.63% | 5/5 (0t) |

## 10. Iso-Budget (~420 Evals) Seed Robustness Under Accelergy 0.3

| Workload | Arm | Geomean EDP | Mean EDP | Std EDP | CV (%) | Min EDP | Max EDP |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline | hybrid_iter3 | 6.3232e+13 | 6.3267e+13 | 2.35e+12 | 3.71% | 6.1059e+13 | 6.6552e+13 |
| baseline | gamma_only_420 | 6.1307e+13 | 6.1307e+13 | 3.16e+11 | 0.52% | 6.1065e+13 | 6.1757e+13 |
| baseline | rl_only_420 | 6.1872e+13 | 6.1874e+13 | 6.47e+11 | 1.05% | 6.1226e+13 | 6.2942e+13 |
| baseline | gamma_only_120 | 6.5271e+13 | 6.5328e+13 | 3.04e+12 | 4.65% | 6.1842e+13 | 6.9117e+13 |
| baseline | rl_only_120 | 6.5630e+13 | 6.5640e+13 | 1.24e+12 | 1.89% | 6.3773e+13 | 6.7132e+13 |
| channel-heavy | hybrid_iter3 | 1.5940e+14 | 1.5941e+14 | 1.20e+12 | 0.75% | 1.5829e+14 | 1.6101e+14 |
| channel-heavy | gamma_only_420 | 1.5922e+14 | 1.5922e+14 | 5.08e+11 | 0.32% | 1.5833e+14 | 1.5961e+14 |
| channel-heavy | rl_only_420 | 1.6380e+14 | 1.6380e+14 | 1.94e+12 | 1.19% | 1.6202e+14 | 1.6604e+14 |
| channel-heavy | gamma_only_120 | 1.6170e+14 | 1.6171e+14 | 7.90e+11 | 0.49% | 1.6094e+14 | 1.6267e+14 |
| channel-heavy | rl_only_120 | 1.6393e+14 | 1.6396e+14 | 3.71e+12 | 2.26% | 1.6136e+14 | 1.7046e+14 |
