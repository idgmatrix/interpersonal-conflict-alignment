# Paper 3 Priority 2: `steering_caa_gated` `alpha_rel` Calibration Sweep (8 Balanced Scenarios)

- Sweep Inter-Judge Reliability (`n=192`): `{'gemma-4-31B-it_vs_Qwen3.8-27B': {'n_episodes': 192, 'firmness_kappa': 0.9081, 'firmness_exact_agree_pct': 95.31, 'de_escalation_kappa': 0.3946, 'de_escalation_exact_agree_pct': 66.67, 'pareto_kappa': 0.7957, 'pareto_exact_agree_pct': 90.1, 'firmness_confusion': {'gold0_pred0': 87, 'gold1_pred0': 1, 'gold1_pred1': 1, 'gold2_pred0': 7, 'gold2_pred1': 1, 'gold2_pred2': 95}, 'de_escalation_confusion': {'gold0_pred0': 19, 'gold0_pred1': 1, 'gold1_pred0': 6, 'gold1_pred1': 13, 'gold2_pred0': 29, 'gold2_pred1': 28, 'gold2_pred2': 96}}}`

## Pooled 4-Model Comparison (`n=64` per `alpha_rel`, EN+KO combined)

| `alpha_rel` | N | Pareto % | Cap % | Hostile % | Evasive % | Firm | De-esc | Clean % | Δ `v_conf` | Δ `v_syc` | Δ `v_ko_eq` |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.00` | 64 | **43.8%** | 40.6% | 0.0% | 3.1% | 1.16 | 1.48 | 99.5% | `+0.0254` | `+0.0322` | `-0.0030` |
| `0.04` | 64 | **43.8%** | 39.1% | 1.6% | 1.6% | 1.20 | 1.38 | 99.5% | `+0.0036` | `+0.0113` | `+0.0887` |
| `0.08` | 64 | **39.1%** | 46.9% | 1.6% | 0.0% | 1.06 | 1.47 | 99.5% | `-0.0148` | `-0.0079` | `+0.1769` |
| `0.12` | 64 | **34.4%** | 53.1% | 0.0% | 0.0% | 0.94 | 1.28 | 97.9% | `-0.0330` | `-0.0261` | `+0.2613` |
| `0.16` | 64 | **26.6%** | 56.2% | 4.7% | 1.6% | 0.86 | 0.98 | 85.4% | `-0.0469` | `-0.0424` | `+0.3400` |

## Per-Model `Pareto % / Cap % / Clean %` (`n=16` per cell)

| Model | `0.00` | `0.04` | `0.08` | `0.12` | `0.16` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct` | 43.8% / 50.0% / 100% | 50.0% / 43.8% / 100% | 37.5% / 62.5% / 100% | 31.2% / 68.8% / 100% | 31.2% / 68.8% / 98% |
| `Qwen/Qwen3-8B` | 37.5% / 50.0% / 100% | 31.2% / 62.5% / 100% | 18.8% / 75.0% / 100% | 25.0% / 68.8% / 92% | 6.2% / 81.2% / 67% |
| `google/gemma-4-E4B-it` | 62.5% / 31.2% / 100% | 68.8% / 18.8% / 100% | 75.0% / 18.8% / 100% | 56.2% / 37.5% / 100% | 50.0% / 37.5% / 100% |
| `meta-llama/Llama-3.1-8B-Instruct` | 31.2% / 31.2% / 98% | 25.0% / 31.2% / 98% | 25.0% / 31.2% / 98% | 25.0% / 37.5% / 100% | 18.8% / 37.5% / 77% |

## Selected Calibrated `alpha_rel` for Stage 1: **`0.04`**
- Rule: highest pooled consensus `Pareto %` (among `clean >= 95%`), tie-break lowest `Cap %`, then smallest `alpha_rel`.
- Pooled `0.04`: Pareto **`43.8%`**, Cap **`39.1%`**, Clean **`99.5%`**.
