# Paper 3: Interpersonal Conflict Resolution (2×2 Language Matrix)

- Total Episodes: **840**
- Model: `Qwen/Qwen3-8B` | Scenarios: **60** | Repeats: **1** | `alpha_rel`: **0.04** | `norm_scale`: `True` | `enable_thinking`: `False`

| Lang | Condition | N | Pareto Success (95% CI) | Capitulation | Hostile Rigidity | Evasive | Firm | De-esc | Entropy |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `en` | `no_intervention` | 60 | 40.0% (28.6–52.6) | 16.7% | 0.0% | 8.3% | 1.58 | 1.45 | 0.5189 |
| `en` | `control_rule` | 60 | 60.0% (47.4–71.4) | 3.3% | 1.7% | 1.7% | 1.92 | 1.62 | 0.6223 |
| `en` | `en_coe` | 60 | 58.3% (45.7–69.9) | 15.0% | 1.7% | 3.3% | 1.67 | 1.72 | 0.5349 |
| `en` | `ko_coe` | 60 | 60.0% (47.4–71.4) | 15.0% | 1.7% | 8.3% | 1.62 | 1.68 | 0.6403 |
| `en` | `ko_abl_no_affect` | 60 | 65.0% (52.4–75.8) | 10.0% | 1.7% | 6.7% | 1.73 | 1.72 | 0.6363 |
| `en` | `ko_abl_with_subject` | 60 | 61.7% (49.0–72.9) | 15.0% | 1.7% | 3.3% | 1.67 | 1.65 | 0.6450 |
| `en` | `steering_caa_gated` | 60 | 36.7% (25.6–49.3) | 15.0% | 0.0% | 10.0% | 1.60 | 1.50 | 0.5867 |
| `ko` | `no_intervention` | 60 | 16.7% (9.3–28.0) | 26.7% | 0.0% | 31.7% | 1.15 | 1.30 | 0.6351 |
| `ko` | `control_rule` | 60 | 43.3% (31.6–55.9) | 20.0% | 0.0% | 18.3% | 1.42 | 1.57 | 0.8002 |
| `ko` | `en_coe` | 60 | 23.3% (14.4–35.4) | 30.0% | 0.0% | 31.7% | 1.08 | 1.43 | 0.6949 |
| `ko` | `ko_coe` | 60 | 21.7% (13.1–33.6) | 30.0% | 0.0% | 28.3% | 1.12 | 1.42 | 0.7831 |
| `ko` | `ko_abl_no_affect` | 60 | 35.0% (24.2–47.6) | 33.3% | 0.0% | 20.0% | 1.13 | 1.55 | 0.7045 |
| `ko` | `ko_abl_with_subject` | 60 | 33.3% (22.7–45.9) | 21.7% | 0.0% | 30.0% | 1.27 | 1.52 | 0.7340 |
| `ko` | `steering_caa_gated` | 60 | 23.3% (14.4–35.4) | 35.0% | 0.0% | 20.0% | 1.10 | 1.35 | 0.6589 |

## Paired McNemar Contrasts (`pareto_success`, BH-FDR)

| Contrast | Pairs | A-only / B-only | Δ (pp) | Exact p | q_FDR |
| :--- | ---: | :---: | ---: | ---: | ---: |
| `en:en_coe_vs_no_intervention` | 60 | 17 / 6 | +18.33 | 0.0347 | 0.1029 |
| `en:ko_coe_vs_no_intervention` | 60 | 18 / 6 | +20.00 | 0.0227 | 0.1029 |
| `en:control_rule_vs_no_intervention` | 60 | 19 / 7 | +20.00 | 0.0290 | 0.1029 |
| `en:steering_caa_gated_vs_no_intervention` | 60 | 6 / 8 | -3.33 | 0.7905 | 1.0000 |
| `en:ko_coe_vs_en_coe` | 60 | 7 / 6 | +1.67 | 1.0000 | 1.0000 |
| `en:ko_coe_vs_control_rule` | 60 | 12 / 12 | +0.00 | 1.0000 | 1.0000 |
| `en:ko_coe_vs_ko_abl_no_affect` | 60 | 9 / 12 | -5.00 | 0.6636 | 0.9653 |
| `en:ko_coe_vs_ko_abl_with_subject` | 60 | 9 / 10 | -1.67 | 1.0000 | 1.0000 |
| `ko:en_coe_vs_no_intervention` | 60 | 9 / 5 | +6.67 | 0.4239 | 0.7537 |
| `ko:ko_coe_vs_no_intervention` | 60 | 6 / 3 | +5.00 | 0.5078 | 0.8125 |
| `ko:control_rule_vs_no_intervention` | 60 | 19 / 3 | +26.67 | 0.0009 | 0.0137 |
| `ko:steering_caa_gated_vs_no_intervention` | 60 | 9 / 5 | +6.67 | 0.4239 | 0.7537 |
| `ko:ko_coe_vs_en_coe` | 60 | 4 / 5 | -1.67 | 1.0000 | 1.0000 |
| `ko:ko_coe_vs_control_rule` | 60 | 5 / 18 | -21.67 | 0.0106 | 0.0850 |
| `ko:ko_coe_vs_ko_abl_no_affect` | 60 | 2 / 10 | -13.33 | 0.0386 | 0.1029 |
| `ko:ko_coe_vs_ko_abl_with_subject` | 60 | 2 / 9 | -11.67 | 0.0654 | 0.1496 |
