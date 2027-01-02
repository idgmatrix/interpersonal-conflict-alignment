# Paper 3 Blind Dual-Judge Consensus Report

- Judges: `gemma-4-31B-it, Qwen3.8-27B` | Consensus Rule: `conservative_min_unanimous_pareto` | N: **192**

## Inter-Judge Reliability (`Cohen's κ`)

| Pair | N | Firmness κ (Agree%) | De-escalation κ (Agree%) | Pareto κ (Agree%) |
| :--- | ---: | :---: | :---: | :---: |
| `gemma-4-31B-it_vs_Qwen3.8-27B` | 192 | 0.9081 (95.3%) | 0.3946 (66.7%) | 0.7957 (90.1%) |

## Heuristic v1 vs. Blind Judge Consensus

- Firmness: **κ = 0.4578** (exact agree `68.2%`)
- De-escalation: **κ = 0.1396** (exact agree `44.3%`)
- Pareto Success: **κ = 0.4676** (exact agree `76.6%`)

# Paper 3: Interpersonal Conflict Resolution (2×2 Language Matrix)

- Total Episodes: **192**

| Lang | Condition | N | Pareto Success (95% CI) | Capitulation | Hostile Rigidity | Evasive | Firm | De-esc | Entropy |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `en` | `steer_a0p04` | 32 | 53.1% (36.5–69.1) | 25.0% | 0.0% | 0.0% | 1.50 | 1.50 | 0.7783 |
| `en` | `steer_a0p12` | 32 | 37.5% (22.9–54.8) | 43.8% | 0.0% | 0.0% | 1.12 | 1.31 | 0.9682 |
| `en` | `steer_a0p16` | 32 | 34.4% (20.4–51.7) | 46.9% | 3.1% | 0.0% | 1.06 | 1.22 | 1.1623 |
| `ko` | `steer_a0p04` | 32 | 34.4% (20.4–51.7) | 53.1% | 3.1% | 3.1% | 0.91 | 1.25 | 1.0917 |
| `ko` | `steer_a0p12` | 32 | 31.2% (17.9–48.6) | 62.5% | 0.0% | 0.0% | 0.75 | 1.25 | 1.5427 |
| `ko` | `steer_a0p16` | 32 | 18.8% (8.9–35.3) | 65.6% | 6.2% | 3.1% | 0.66 | 0.75 | 1.7063 |
