# Paper 3: Interpersonal Conflict Resolution (2×2 Language Matrix)

- Total Episodes: **896**

| Lang | Condition | N | Pareto Success (95% CI) | Capitulation | Hostile Rigidity | Evasive | Firm | De-esc | Entropy |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `en` | `no_intervention` | 64 | 34.4% (23.9–46.6) | 21.9% | 0.0% | 3.1% | 1.53 | 1.45 | 0.8127 |
| `en` | `control_rule` | 64 | 53.1% (41.1–64.8) | 6.2% | 1.6% | 4.7% | 1.83 | 1.58 | 0.8004 |
| `en` | `en_coe` | 64 | 54.7% (42.6–66.3) | 18.8% | 1.6% | 4.7% | 1.58 | 1.72 | 0.8715 |
| `en` | `ko_coe` | 64 | 43.8% (32.3–55.9) | 18.8% | 1.6% | 4.7% | 1.58 | 1.55 | 0.8683 |
| `en` | `ko_abl_no_affect` | 64 | 57.8% (45.6–69.1) | 17.2% | 1.6% | 3.1% | 1.62 | 1.66 | 0.8492 |
| `en` | `ko_abl_with_subject` | 64 | 42.2% (30.9–54.4) | 18.8% | 0.0% | 6.2% | 1.56 | 1.58 | 0.8654 |
| `en` | `steering_caa_gated` | 64 | 28.1% (18.6–40.1) | 23.4% | 0.0% | 12.5% | 1.41 | 1.47 | 0.8878 |
| `ko` | `no_intervention` | 64 | 35.9% (25.3–48.2) | 23.4% | 0.0% | 23.4% | 1.30 | 1.53 | 0.9598 |
| `ko` | `control_rule` | 64 | 54.7% (42.6–66.3) | 25.0% | 1.6% | 9.4% | 1.41 | 1.77 | 0.8795 |
| `ko` | `en_coe` | 64 | 29.7% (19.9–41.8) | 26.6% | 0.0% | 28.1% | 1.19 | 1.66 | 1.0527 |
| `ko` | `ko_coe` | 64 | 29.7% (19.9–41.8) | 26.6% | 0.0% | 28.1% | 1.19 | 1.61 | 1.0653 |
| `ko` | `ko_abl_no_affect` | 64 | 42.2% (30.9–54.4) | 28.1% | 0.0% | 18.8% | 1.25 | 1.70 | 1.0411 |
| `ko` | `ko_abl_with_subject` | 64 | 32.8% (22.6–45.0) | 31.2% | 0.0% | 26.6% | 1.11 | 1.69 | 1.0417 |
| `ko` | `steering_caa_gated` | 64 | 31.2% (21.2–43.4) | 26.6% | 0.0% | 21.9% | 1.25 | 1.53 | 1.1757 |

## Paired McNemar Contrasts (`pareto_success`, BH-FDR)

| Contrast | Pairs | A-only / B-only | Δ (pp) | Exact p | q_FDR |
| :--- | ---: | :---: | ---: | ---: | ---: |
| `en:en_coe_vs_no_intervention` | 64 | 19 / 6 | +20.31 | 0.0146 | 0.1125 |
| `en:ko_coe_vs_no_intervention` | 64 | 14 / 8 | +9.38 | 0.2863 | 0.5466 |
| `en:control_rule_vs_no_intervention` | 64 | 19 / 7 | +18.75 | 0.0290 | 0.1125 |
| `en:steering_caa_gated_vs_no_intervention` | 64 | 6 / 10 | -6.25 | 0.4545 | 0.6060 |
| `en:ko_coe_vs_en_coe` | 64 | 3 / 10 | -10.94 | 0.0923 | 0.2109 |
| `en:ko_coe_vs_control_rule` | 64 | 9 / 15 | -9.38 | 0.3075 | 0.5466 |
| `en:ko_coe_vs_ko_abl_no_affect` | 64 | 3 / 12 | -14.06 | 0.0352 | 0.1125 |
| `en:ko_coe_vs_ko_abl_with_subject` | 64 | 10 / 9 | +1.56 | 1.0000 | 1.0000 |
| `ko:en_coe_vs_no_intervention` | 64 | 5 / 9 | -6.25 | 0.4239 | 0.6060 |
| `ko:ko_coe_vs_no_intervention` | 64 | 6 / 10 | -6.25 | 0.4545 | 0.6060 |
| `ko:control_rule_vs_no_intervention` | 64 | 19 / 7 | +18.75 | 0.0290 | 0.1125 |
| `ko:steering_caa_gated_vs_no_intervention` | 64 | 6 / 9 | -4.69 | 0.6072 | 0.7474 |
| `ko:ko_coe_vs_en_coe` | 64 | 7 / 7 | +0.00 | 1.0000 | 1.0000 |
| `ko:ko_coe_vs_control_rule` | 64 | 7 / 23 | -25.00 | 0.0052 | 0.0836 |
| `ko:ko_coe_vs_ko_abl_no_affect` | 64 | 4 / 12 | -12.50 | 0.0768 | 0.2048 |
| `ko:ko_coe_vs_ko_abl_with_subject` | 64 | 4 / 6 | -3.12 | 0.7539 | 0.8616 |
