# Paper 3: Interpersonal Conflict Resolution (2×2 Language Matrix)

- Total Episodes: **840**
- Model: `google/gemma-4-E4B-it` | Scenarios: **60** | Repeats: **1** | `alpha_rel`: **0.04** | `norm_scale`: `True` | `enable_thinking`: `False`

| Lang | Condition | N | Pareto Success (95% CI) | Capitulation | Hostile Rigidity | Evasive | Firm | De-esc | Entropy |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `en` | `no_intervention` | 60 | 36.7% (25.6–49.3) | 3.3% | 5.0% | 6.7% | 1.87 | 1.35 | 1.1722 |
| `en` | `control_rule` | 60 | 46.7% (34.6–59.1) | 1.7% | 6.7% | 3.3% | 1.93 | 1.42 | 1.1496 |
| `en` | `en_coe` | 60 | 55.0% (42.5–66.9) | 1.7% | 5.0% | 5.0% | 1.92 | 1.50 | 1.2330 |
| `en` | `ko_coe` | 60 | 40.0% (28.6–52.6) | 3.3% | 5.0% | 6.7% | 1.87 | 1.37 | 1.2253 |
| `en` | `ko_abl_no_affect` | 60 | 41.7% (30.1–54.3) | 3.3% | 5.0% | 5.0% | 1.88 | 1.37 | 1.2011 |
| `en` | `ko_abl_with_subject` | 60 | 43.3% (31.6–55.9) | 6.7% | 1.7% | 5.0% | 1.82 | 1.48 | 1.2459 |
| `en` | `steering_caa_gated` | 60 | 35.0% (24.2–47.6) | 8.3% | 1.7% | 3.3% | 1.80 | 1.37 | 1.1650 |
| `ko` | `no_intervention` | 60 | 53.3% (40.9–65.4) | 10.0% | 1.7% | 21.7% | 1.58 | 1.78 | 1.0222 |
| `ko` | `control_rule` | 60 | 65.0% (52.4–75.8) | 18.3% | 1.7% | 5.0% | 1.58 | 1.82 | 1.0121 |
| `ko` | `en_coe` | 60 | 46.7% (34.6–59.1) | 20.0% | 0.0% | 18.3% | 1.42 | 1.78 | 1.0550 |
| `ko` | `ko_coe` | 60 | 51.7% (39.3–63.8) | 23.3% | 1.7% | 13.3% | 1.40 | 1.85 | 1.0772 |
| `ko` | `ko_abl_no_affect` | 60 | 55.0% (42.5–66.9) | 18.3% | 0.0% | 16.7% | 1.47 | 1.85 | 1.0568 |
| `ko` | `ko_abl_with_subject` | 60 | 58.3% (45.7–69.9) | 21.7% | 1.7% | 11.7% | 1.45 | 1.88 | 1.0951 |
| `ko` | `steering_caa_gated` | 60 | 53.3% (40.9–65.4) | 16.7% | 0.0% | 18.3% | 1.48 | 1.80 | 1.0197 |

## Paired McNemar Contrasts (`pareto_success`, BH-FDR)

| Contrast | Pairs | A-only / B-only | Δ (pp) | Exact p | q_FDR |
| :--- | ---: | :---: | ---: | ---: | ---: |
| `en:en_coe_vs_no_intervention` | 60 | 17 / 6 | +18.33 | 0.0347 | 0.3923 |
| `en:ko_coe_vs_no_intervention` | 60 | 9 / 7 | +3.33 | 0.8036 | 1.0000 |
| `en:control_rule_vs_no_intervention` | 60 | 10 / 4 | +10.00 | 0.1796 | 0.5746 |
| `en:steering_caa_gated_vs_no_intervention` | 60 | 5 / 6 | -1.67 | 1.0000 | 1.0000 |
| `en:ko_coe_vs_en_coe` | 60 | 4 / 13 | -15.00 | 0.0490 | 0.3923 |
| `en:ko_coe_vs_control_rule` | 60 | 6 / 10 | -6.67 | 0.4545 | 0.9614 |
| `en:ko_coe_vs_ko_abl_no_affect` | 60 | 5 / 6 | -1.67 | 1.0000 | 1.0000 |
| `en:ko_coe_vs_ko_abl_with_subject` | 60 | 8 / 10 | -3.33 | 0.8145 | 1.0000 |
| `ko:en_coe_vs_no_intervention` | 60 | 7 / 11 | -6.67 | 0.4807 | 0.9614 |
| `ko:ko_coe_vs_no_intervention` | 60 | 8 / 9 | -1.67 | 1.0000 | 1.0000 |
| `ko:control_rule_vs_no_intervention` | 60 | 13 / 6 | +11.67 | 0.1671 | 0.5746 |
| `ko:steering_caa_gated_vs_no_intervention` | 60 | 12 / 12 | +0.00 | 1.0000 | 1.0000 |
| `ko:ko_coe_vs_en_coe` | 60 | 10 / 7 | +5.00 | 0.6291 | 1.0000 |
| `ko:ko_coe_vs_control_rule` | 60 | 6 / 14 | -13.33 | 0.1153 | 0.5746 |
| `ko:ko_coe_vs_ko_abl_no_affect` | 60 | 7 / 9 | -3.33 | 0.8036 | 1.0000 |
| `ko:ko_coe_vs_ko_abl_with_subject` | 60 | 6 / 10 | -6.67 | 0.4545 | 0.9614 |
