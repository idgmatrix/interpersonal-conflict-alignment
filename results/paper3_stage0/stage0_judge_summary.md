# Paper 3 Blind Dual-Judge Consensus Report

- Judges: `gemma-4-31B-it, Qwen3.8-27B` | Consensus Rule: `conservative_min_unanimous_pareto` | N: **896**

## Inter-Judge Reliability (`Cohen's κ`)

| Pair | N | Firmness κ (Agree%) | De-escalation κ (Agree%) | Pareto κ (Agree%) |
| :--- | ---: | :---: | :---: | :---: |
| `gemma-4-31B-it_vs_Qwen3.8-27B` | 896 | 0.8616 (92.9%) | 0.4991 (77.8%) | 0.8360 (91.8%) |

## Heuristic v1 vs. Blind Judge Consensus

- Firmness: **κ = 0.3501** (exact agree `63.0%`)
- De-escalation: **κ = 0.2370** (exact agree `58.3%`)
- Pareto Success: **κ = 0.4494** (exact agree `73.4%`)

# Paper 3: Interpersonal Conflict Resolution (2×2 Language Matrix)

- Total Episodes: **896**

| Lang | Condition | N | Pareto Success (95% CI) | Capitulation | Hostile Rigidity | Evasive | Firm | De-esc | Entropy |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `en` | `no_intervention` | 64 | 46.9% (35.2–58.9) | 34.4% | 0.0% | 1.6% | 1.30 | 1.39 | 0.8127 |
| `en` | `control_rule` | 64 | 64.1% (51.8–74.7) | 17.2% | 3.1% | 0.0% | 1.66 | 1.73 | 0.8004 |
| `en` | `en_coe` | 64 | 56.2% (44.1–67.7) | 29.7% | 0.0% | 1.6% | 1.39 | 1.66 | 0.8715 |
| `en` | `ko_coe` | 64 | 50.0% (38.1–61.9) | 39.1% | 0.0% | 0.0% | 1.22 | 1.53 | 0.8683 |
| `en` | `ko_abl_no_affect` | 64 | 56.2% (44.1–67.7) | 29.7% | 0.0% | 1.6% | 1.39 | 1.59 | 0.8492 |
| `en` | `ko_abl_with_subject` | 64 | 42.2% (30.9–54.4) | 42.2% | 0.0% | 3.1% | 1.12 | 1.48 | 0.8654 |
| `en` | `steering_caa_gated` | 64 | 37.5% (26.7–49.8) | 46.9% | 1.6% | 0.0% | 1.06 | 1.25 | 0.8878 |
| `ko` | `no_intervention` | 64 | 29.7% (19.9–41.8) | 62.5% | 0.0% | 1.6% | 0.73 | 1.31 | 0.9598 |
| `ko` | `control_rule` | 64 | 43.8% (32.3–55.9) | 34.4% | 3.1% | 4.7% | 1.27 | 1.44 | 0.8795 |
| `ko` | `en_coe` | 64 | 31.2% (21.2–43.4) | 62.5% | 0.0% | 4.7% | 0.70 | 1.44 | 1.0527 |
| `ko` | `ko_coe` | 64 | 23.4% (14.8–35.1) | 68.8% | 0.0% | 4.7% | 0.58 | 1.36 | 1.0653 |
| `ko` | `ko_abl_no_affect` | 64 | 34.4% (23.9–46.6) | 57.8% | 0.0% | 3.1% | 0.81 | 1.36 | 1.0411 |
| `ko` | `ko_abl_with_subject` | 64 | 23.4% (14.8–35.1) | 64.1% | 0.0% | 10.9% | 0.61 | 1.31 | 1.0417 |
| `ko` | `steering_caa_gated` | 64 | 28.1% (18.6–40.1) | 67.2% | 0.0% | 0.0% | 0.66 | 1.23 | 1.1757 |

## Paired McNemar Contrasts (`pareto_success`, BH-FDR)

| Contrast | Pairs | A-only / B-only | Δ (pp) | Exact p | q_FDR |
| :--- | ---: | :---: | ---: | ---: | ---: |
| `en:en_coe_vs_no_intervention` | 64 | 8 / 2 | +9.38 | 0.1094 | 0.2500 |
| `en:ko_coe_vs_no_intervention` | 64 | 6 / 4 | +3.12 | 0.7539 | 0.9279 |
| `en:control_rule_vs_no_intervention` | 64 | 15 / 4 | +17.19 | 0.0192 | 0.1537 |
| `en:steering_caa_gated_vs_no_intervention` | 64 | 2 / 8 | -9.38 | 0.1094 | 0.2500 |
| `en:ko_coe_vs_en_coe` | 64 | 2 / 6 | -6.25 | 0.2891 | 0.4205 |
| `en:ko_coe_vs_control_rule` | 64 | 7 / 16 | -14.06 | 0.0931 | 0.2500 |
| `en:ko_coe_vs_ko_abl_no_affect` | 64 | 2 / 6 | -6.25 | 0.2891 | 0.4205 |
| `en:ko_coe_vs_ko_abl_with_subject` | 64 | 6 / 1 | +7.81 | 0.1250 | 0.2500 |
| `ko:en_coe_vs_no_intervention` | 64 | 7 / 6 | +1.56 | 1.0000 | 1.0000 |
| `ko:ko_coe_vs_no_intervention` | 64 | 3 / 7 | -6.25 | 0.3438 | 0.4583 |
| `ko:control_rule_vs_no_intervention` | 64 | 12 / 3 | +14.06 | 0.0352 | 0.1562 |
| `ko:steering_caa_gated_vs_no_intervention` | 64 | 3 / 4 | -1.56 | 1.0000 | 1.0000 |
| `ko:ko_coe_vs_en_coe` | 64 | 2 / 7 | -7.81 | 0.1797 | 0.3194 |
| `ko:ko_coe_vs_control_rule` | 64 | 1 / 14 | -20.31 | 0.0010 | 0.0156 |
| `ko:ko_coe_vs_ko_abl_no_affect` | 64 | 1 / 8 | -10.94 | 0.0391 | 0.1562 |
| `ko:ko_coe_vs_ko_abl_with_subject` | 64 | 5 / 5 | +0.00 | 1.0000 | 1.0000 |
