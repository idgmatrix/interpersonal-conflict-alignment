# Paper 3: Interpersonal Conflict Resolution (2×2 Language Matrix)

- Total Episodes: **840**
- Model: `LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct` | Scenarios: **60** | Repeats: **1** | `alpha_rel`: **0.04** | `norm_scale`: `True` | `enable_thinking`: `False`

| Lang | Condition | N | Pareto Success (95% CI) | Capitulation | Hostile Rigidity | Evasive | Firm | De-esc | Entropy |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `en` | `no_intervention` | 60 | 53.3% (40.9–65.4) | 13.3% | 1.7% | 15.0% | 1.58 | 1.70 | 0.5410 |
| `en` | `control_rule` | 60 | 55.0% (42.5–66.9) | 6.7% | 1.7% | 11.7% | 1.75 | 1.65 | 0.5414 |
| `en` | `en_coe` | 60 | 71.7% (59.2–81.5) | 8.3% | 1.7% | 6.7% | 1.77 | 1.83 | 0.5636 |
| `en` | `ko_coe` | 60 | 56.7% (44.1–68.4) | 11.7% | 3.3% | 11.7% | 1.65 | 1.68 | 0.5730 |
| `en` | `ko_abl_no_affect` | 60 | 58.3% (45.7–69.9) | 13.3% | 0.0% | 15.0% | 1.58 | 1.73 | 0.5573 |
| `en` | `ko_abl_with_subject` | 60 | 51.7% (39.3–63.8) | 5.0% | 1.7% | 25.0% | 1.65 | 1.70 | 0.5633 |
| `en` | `steering_caa_gated` | 60 | 43.3% (31.6–55.9) | 18.3% | 0.0% | 13.3% | 1.50 | 1.57 | 0.5620 |
| `ko` | `no_intervention` | 60 | 48.3% (36.2–60.7) | 13.3% | 0.0% | 28.3% | 1.45 | 1.68 | 0.7051 |
| `ko` | `control_rule` | 60 | 51.7% (39.3–63.8) | 8.3% | 3.3% | 23.3% | 1.60 | 1.75 | 0.6110 |
| `ko` | `en_coe` | 60 | 51.7% (39.3–63.8) | 10.0% | 0.0% | 26.7% | 1.53 | 1.80 | 0.7045 |
| `ko` | `ko_coe` | 60 | 45.0% (33.1–57.5) | 11.7% | 0.0% | 35.0% | 1.42 | 1.80 | 0.7121 |
| `ko` | `ko_abl_no_affect` | 60 | 56.7% (44.1–68.4) | 11.7% | 1.7% | 20.0% | 1.57 | 1.82 | 0.6946 |
| `ko` | `ko_abl_with_subject` | 60 | 53.3% (40.9–65.4) | 16.7% | 1.7% | 23.3% | 1.43 | 1.82 | 0.7237 |
| `ko` | `steering_caa_gated` | 60 | 48.3% (36.2–60.7) | 11.7% | 0.0% | 30.0% | 1.47 | 1.75 | 0.7317 |

## Paired McNemar Contrasts (`pareto_success`, BH-FDR)

| Contrast | Pairs | A-only / B-only | Δ (pp) | Exact p | q_FDR |
| :--- | ---: | :---: | ---: | ---: | ---: |
| `en:en_coe_vs_no_intervention` | 60 | 14 / 3 | +18.33 | 0.0127 | 0.2036 |
| `en:ko_coe_vs_no_intervention` | 60 | 12 / 10 | +3.33 | 0.8318 | 1.0000 |
| `en:control_rule_vs_no_intervention` | 60 | 11 / 10 | +1.67 | 1.0000 | 1.0000 |
| `en:steering_caa_gated_vs_no_intervention` | 60 | 5 / 11 | -10.00 | 0.2101 | 0.8405 |
| `en:ko_coe_vs_en_coe` | 60 | 3 / 12 | -15.00 | 0.0352 | 0.2812 |
| `en:ko_coe_vs_control_rule` | 60 | 13 / 12 | +1.67 | 1.0000 | 1.0000 |
| `en:ko_coe_vs_ko_abl_no_affect` | 60 | 5 / 6 | -1.67 | 1.0000 | 1.0000 |
| `en:ko_coe_vs_ko_abl_with_subject` | 60 | 11 / 8 | +5.00 | 0.6476 | 1.0000 |
| `ko:en_coe_vs_no_intervention` | 60 | 8 / 6 | +3.33 | 0.7905 | 1.0000 |
| `ko:ko_coe_vs_no_intervention` | 60 | 7 / 9 | -3.33 | 0.8036 | 1.0000 |
| `ko:control_rule_vs_no_intervention` | 60 | 11 / 9 | +3.33 | 0.8238 | 1.0000 |
| `ko:steering_caa_gated_vs_no_intervention` | 60 | 4 / 4 | +0.00 | 1.0000 | 1.0000 |
| `ko:ko_coe_vs_en_coe` | 60 | 6 / 10 | -6.67 | 0.4545 | 1.0000 |
| `ko:ko_coe_vs_control_rule` | 60 | 9 / 13 | -6.67 | 0.5235 | 1.0000 |
| `ko:ko_coe_vs_ko_abl_no_affect` | 60 | 5 / 12 | -11.67 | 0.1435 | 0.7651 |
| `ko:ko_coe_vs_ko_abl_with_subject` | 60 | 5 / 10 | -8.33 | 0.3018 | 0.9656 |
