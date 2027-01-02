# Paper 3 Blind Dual-Judge Consensus Report

- Judges: `gemma-4-31B-it, Qwen3.8-27B` | Consensus Rule: `conservative_min_unanimous_pareto` | N: **3360**

## Inter-Judge Reliability (`Cohen's κ`)

| Pair | N | Firmness κ (Agree%) | De-escalation κ (Agree%) | Pareto κ (Agree%) |
| :--- | ---: | :---: | :---: | :---: |
| `gemma-4-31B-it_vs_Qwen3.8-27B` | 3360 | 0.8955 (94.8%) | 0.4369 (72.1%) | 0.8207 (91.0%) |

## Heuristic v1 vs. Blind Judge Consensus

- Firmness: **κ = 0.2962** (exact agree `61.9%`)
- De-escalation: **κ = 0.2470** (exact agree `57.4%`)
- Pareto Success: **κ = 0.3901** (exact agree `70.3%`)

# Paper 3: Interpersonal Conflict Resolution (2×2 Language Matrix)

- Total Episodes: **3360**

| Lang | Condition | N | Pareto Success (95% CI) | Capitulation | Hostile Rigidity | Evasive | Firm | De-esc | Entropy |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `en` | `no_intervention` | 240 | 44.2% (38.0–50.5) | 31.2% | 0.8% | 0.4% | 1.37 | 1.37 | 0.7803 |
| `en` | `control_rule` | 240 | 54.6% (48.3–60.8) | 13.3% | 4.6% | 0.0% | 1.73 | 1.57 | 0.7735 |
| `en` | `en_coe` | 240 | 57.5% (51.2–63.6) | 26.2% | 0.0% | 0.8% | 1.47 | 1.58 | 0.8536 |
| `en` | `ko_coe` | 240 | 48.3% (42.1–54.6) | 30.0% | 1.2% | 0.8% | 1.39 | 1.49 | 0.8512 |
| `en` | `ko_abl_no_affect` | 240 | 56.7% (50.3–62.8) | 22.1% | 1.2% | 1.2% | 1.55 | 1.55 | 0.8420 |
| `en` | `ko_abl_with_subject` | 240 | 44.6% (38.4–50.9) | 33.3% | 0.8% | 0.8% | 1.32 | 1.47 | 0.8552 |
| `en` | `steering_caa_gated` | 240 | 40.4% (34.4–46.7) | 33.3% | 0.0% | 0.0% | 1.33 | 1.32 | 0.8062 |
| `ko` | `no_intervention` | 240 | 30.8% (25.3–36.9) | 58.8% | 0.0% | 1.2% | 0.81 | 1.23 | 0.9706 |
| `ko` | `control_rule` | 240 | 43.8% (37.6–50.1) | 31.2% | 4.2% | 4.2% | 1.33 | 1.36 | 0.8673 |
| `ko` | `en_coe` | 240 | 34.2% (28.5–40.4) | 55.8% | 0.4% | 4.2% | 0.84 | 1.34 | 1.0241 |
| `ko` | `ko_coe` | 240 | 32.5% (26.9–38.7) | 59.2% | 0.0% | 2.5% | 0.79 | 1.25 | 1.0457 |
| `ko` | `ko_abl_no_affect` | 240 | 35.4% (29.6–41.6) | 53.3% | 0.0% | 3.8% | 0.90 | 1.31 | 0.9994 |
| `ko` | `ko_abl_with_subject` | 240 | 30.8% (25.3–36.9) | 59.6% | 0.0% | 5.0% | 0.76 | 1.27 | 1.0193 |
| `ko` | `steering_caa_gated` | 240 | 25.8% (20.7–31.7) | 60.8% | 0.8% | 3.3% | 0.75 | 1.17 | 1.0333 |

## Paired McNemar Contrasts (`pareto_success`, BH-FDR)

| Contrast | Pairs | A-only / B-only | Δ (pp) | Exact p | q_FDR |
| :--- | ---: | :---: | ---: | ---: | ---: |
| `en:en_coe_vs_no_intervention` | 240 | 40 / 8 | +13.33 | 0.0000 | 0.0000 |
| `en:ko_coe_vs_no_intervention` | 240 | 24 / 14 | +4.17 | 0.1433 | 0.2394 |
| `en:control_rule_vs_no_intervention` | 240 | 43 / 18 | +10.42 | 0.0019 | 0.0060 |
| `en:steering_caa_gated_vs_no_intervention` | 240 | 11 / 20 | -3.75 | 0.1496 | 0.2394 |
| `en:ko_coe_vs_en_coe` | 240 | 8 / 30 | -9.17 | 0.0005 | 0.0025 |
| `en:ko_coe_vs_control_rule` | 240 | 24 / 39 | -6.25 | 0.0769 | 0.1539 |
| `en:ko_coe_vs_ko_abl_no_affect` | 240 | 12 / 32 | -8.33 | 0.0037 | 0.0098 |
| `en:ko_coe_vs_ko_abl_with_subject` | 240 | 23 / 14 | +3.75 | 0.1877 | 0.2731 |
| `ko:en_coe_vs_no_intervention` | 240 | 27 / 19 | +3.33 | 0.3020 | 0.3717 |
| `ko:ko_coe_vs_no_intervention` | 240 | 21 / 17 | +1.67 | 0.6271 | 0.6587 |
| `ko:control_rule_vs_no_intervention` | 240 | 51 / 20 | +12.92 | 0.0003 | 0.0024 |
| `ko:steering_caa_gated_vs_no_intervention` | 240 | 10 / 22 | -5.00 | 0.0501 | 0.1145 |
| `ko:ko_coe_vs_en_coe` | 240 | 19 / 23 | -1.67 | 0.6440 | 0.6587 |
| `ko:ko_coe_vs_control_rule` | 240 | 21 / 48 | -11.25 | 0.0015 | 0.0060 |
| `ko:ko_coe_vs_ko_abl_no_affect` | 240 | 13 / 20 | -2.92 | 0.2962 | 0.3717 |
| `ko:ko_coe_vs_ko_abl_with_subject` | 240 | 25 / 21 | +1.67 | 0.6587 | 0.6587 |
