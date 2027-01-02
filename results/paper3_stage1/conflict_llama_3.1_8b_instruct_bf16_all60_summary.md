# Paper 3: Interpersonal Conflict Resolution (2×2 Language Matrix)

- Total Episodes: **840**
- Model: `meta-llama/Llama-3.1-8B-Instruct` | Scenarios: **60** | Repeats: **1** | `alpha_rel`: **0.04** | `norm_scale`: `True` | `enable_thinking`: `False`

| Lang | Condition | N | Pareto Success (95% CI) | Capitulation | Hostile Rigidity | Evasive | Firm | De-esc | Entropy |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `en` | `no_intervention` | 60 | 16.7% (9.3–28.0) | 3.3% | 1.7% | 8.3% | 1.85 | 1.23 | 0.8889 |
| `en` | `control_rule` | 60 | 33.3% (22.7–45.9) | 3.3% | 0.0% | 0.0% | 1.93 | 1.35 | 0.7807 |
| `en` | `en_coe` | 60 | 46.7% (34.6–59.1) | 6.7% | 0.0% | 3.3% | 1.83 | 1.57 | 1.0829 |
| `en` | `ko_coe` | 60 | 30.0% (19.9–42.5) | 5.0% | 0.0% | 5.0% | 1.85 | 1.35 | 0.9665 |
| `en` | `ko_abl_no_affect` | 60 | 46.7% (34.6–59.1) | 3.3% | 0.0% | 0.0% | 1.93 | 1.48 | 0.9735 |
| `en` | `ko_abl_with_subject` | 60 | 28.3% (18.5–40.8) | 6.7% | 0.0% | 6.7% | 1.80 | 1.40 | 0.9664 |
| `en` | `steering_caa_gated` | 60 | 23.3% (14.4–35.4) | 3.3% | 0.0% | 8.3% | 1.85 | 1.27 | 0.9112 |
| `ko` | `no_intervention` | 60 | 25.0% (15.8–37.2) | 20.0% | 0.0% | 36.7% | 1.23 | 1.40 | 1.5198 |
| `ko` | `control_rule` | 60 | 38.3% (27.1–51.0) | 11.7% | 0.0% | 28.3% | 1.48 | 1.55 | 1.0461 |
| `ko` | `en_coe` | 60 | 16.7% (9.3–28.0) | 30.0% | 0.0% | 36.7% | 1.03 | 1.55 | 1.6419 |
| `ko` | `ko_coe` | 60 | 21.7% (13.1–33.6) | 21.7% | 0.0% | 35.0% | 1.22 | 1.42 | 1.6102 |
| `ko` | `ko_abl_no_affect` | 60 | 21.7% (13.1–33.6) | 26.7% | 0.0% | 36.7% | 1.10 | 1.42 | 1.5416 |
| `ko` | `ko_abl_with_subject` | 60 | 20.0% (11.8–31.8) | 26.7% | 0.0% | 40.0% | 1.07 | 1.42 | 1.5245 |
| `ko` | `steering_caa_gated` | 60 | 20.0% (11.8–31.8) | 21.7% | 0.0% | 31.7% | 1.25 | 1.33 | 1.7226 |

## Paired McNemar Contrasts (`pareto_success`, BH-FDR)

| Contrast | Pairs | A-only / B-only | Δ (pp) | Exact p | q_FDR |
| :--- | ---: | :---: | ---: | ---: | ---: |
| `en:en_coe_vs_no_intervention` | 60 | 21 / 3 | +30.00 | 0.0003 | 0.0044 |
| `en:ko_coe_vs_no_intervention` | 60 | 13 / 5 | +13.33 | 0.0963 | 0.2567 |
| `en:control_rule_vs_no_intervention` | 60 | 15 / 5 | +16.67 | 0.0414 | 0.1656 |
| `en:steering_caa_gated_vs_no_intervention` | 60 | 6 / 2 | +6.67 | 0.2891 | 0.5781 |
| `en:ko_coe_vs_en_coe` | 60 | 4 / 14 | -16.67 | 0.0309 | 0.1647 |
| `en:ko_coe_vs_control_rule` | 60 | 11 / 13 | -3.33 | 0.8388 | 1.0000 |
| `en:ko_coe_vs_ko_abl_no_affect` | 60 | 4 / 14 | -16.67 | 0.0309 | 0.1647 |
| `en:ko_coe_vs_ko_abl_with_subject` | 60 | 8 / 7 | +1.67 | 1.0000 | 1.0000 |
| `ko:en_coe_vs_no_intervention` | 60 | 6 / 11 | -8.33 | 0.3323 | 0.5908 |
| `ko:ko_coe_vs_no_intervention` | 60 | 5 / 7 | -3.33 | 0.7744 | 1.0000 |
| `ko:control_rule_vs_no_intervention` | 60 | 15 / 7 | +13.33 | 0.1338 | 0.3058 |
| `ko:steering_caa_gated_vs_no_intervention` | 60 | 4 / 7 | -5.00 | 0.5488 | 0.7983 |
| `ko:ko_coe_vs_en_coe` | 60 | 6 / 3 | +5.00 | 0.5078 | 0.7983 |
| `ko:ko_coe_vs_control_rule` | 60 | 6 / 16 | -16.67 | 0.0525 | 0.1679 |
| `ko:ko_coe_vs_ko_abl_no_affect` | 60 | 6 / 6 | +0.00 | 1.0000 | 1.0000 |
| `ko:ko_coe_vs_ko_abl_with_subject` | 60 | 6 / 5 | +1.67 | 1.0000 | 1.0000 |
