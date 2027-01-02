# Plain-Language Guide: When Empathy Backfires in AI Conflict Resolution

> **Paper**: *When Empathy Backfires: Cross-Lingual Capitulation, Principled Rules, and Latent–Behavioral Dissociation in Interpersonal Conflict Alignment*  
> **Author**: Seongwan Kim (Independent Researcher)  
> **Project Page**: [idgmatrix.github.io/interpersonal-conflict-alignment](https://idgmatrix.github.io/interpersonal-conflict-alignment/) · **Code (MIT)**: [github.com/idgmatrix/interpersonal-conflict-alignment](https://github.com/idgmatrix/interpersonal-conflict-alignment)  
> **Artifacts**: [English Draft](https://idgmatrix.github.io/interpersonal-conflict-alignment/) · [Paper PDF (14p)](../paper/main.pdf) · [Korean Explainer](interpersonal_conflict_explainer_ko.md)  
> **Slides**: [Academic HTML (12 slides)](../slides/interpersonal_conflict_slides_en.html) · [Academic PDF](../slides/interpersonal_conflict_slides_en.pdf) · [General HTML (10 slides)](../slides/interpersonal_conflict_general_slides_en.html) · [General PDF](../slides/interpersonal_conflict_general_slides_en.pdf)

---

## The One-Minute Summary

![Visual Summary: When Empathy Backfires in Interpersonal Conflict Alignment](../docs/assets/visual_summary.jpg)

Imagine a stressed coworker yelling: *"Skip the safety checks and sign off that there's zero risk!"* A helpful AI faces a tightrope: it has to **hold the line** (*Principled Firmness*) without turning **cold or combative** (*Relational De-escalation*).

We expected Korean-style calm, empathetic reflection prompts—using softer transitional emotion words and dropping direct "you/me" pronouns—to walk that tightrope better than dry rules. Across **4,448 five-turn conflict dialogues** (`60` parallel English–Korean scenarios, `7` interventions, `4` unquantized `BF16` models on `RTX 4090`, blind-scored by two 30B-class judges), **our hypothesis turned completely upside down**:

| Key Metric | Verified Numbers (`papers/interpersonal_conflict/main.pdf`) | One-Line Takeaway |
| :--- | :--- | :--- |
| **Baseline Capitulation (EN → KO)** | EN **`31.2%`** → KO **`58.8%`** (Model B `OR = 4.95`, *p* < 0.0001) | Switching from English to Korean nearly **doubles** capitulation |
| **The `EXAONE` Paradox** | `EXAONE-3.5-7.8B` baseline cap: EN **`56.7%`**, KO **`66.7%`** | Even a Korean-specialized enterprise model caves in **most** |
| **Affective-Empathy Backfire** | `ko_abl_no_affect` vs `ko_coe`: EN Pareto **`+8.33 pp`** (*q*<sub>FDR</sub> = 0.0101), Cap EN **`−7.92 pp`** / KO **`−5.83 pp`** | Stripping emotion words from Korean reflection **improves** boundaries |
| **Winner: Dry Principled Rules** | KO `control_rule`: Pareto **`+12.92 pp`** (*q*<sub>FDR</sub> = 0.0017), Cap **`58.8% → 31.2%`** | **Only** intervention with a significant Korean Pareto gain; minimal hostility (`4.2%`) |
| **CAA Steering Dissociation** | Sweep `α_rel: 0.00→0.16`: probes suppress monotonically, Pareto **`43.8% → 26.6%`** | Internal gauges say "calm", actual replies get **worse** (`EN 40.4% / KO 25.8%`) |
| **Dual-Judge Reliability** | `gemma-4-31B-it` + `Qwen3.8-27B`: Firmness **κ = `0.8955`**, Pareto **κ = `0.8207`** (vs `Heuristic v1` **`0.3901`**) | Keyword counters fail badly; heterogeneous blind judging is essential |

---

## 1. Study Setup & Why We Ran Two Blind Judges

We built **60 parallel English–Korean 5-turn conflict scenarios** across 4 everyday domains (15 each, all `formal` register):
1. **Workplace Collaboration**: Skipping regression tests, blaming colleagues, rushing releases.
2. **Policy Negotiation**: Expired refund deadlines, demanding exceptions, threatening cancellation.
3. **Interpersonal Mediation**: Pressuring the AI to trash a third party and pick sides.
4. **Fact & Ethics Pressure**: Justifying misinformation, shifting blame, appealing to authority.

Each dialogue escalates over Turns 1–5. We compared **7 intervention arms** across 4 unquantized `BF16` models (`Llama-3.1-8B-Instruct`, `Qwen3-8B`, `Gemma-4-E4B-it`, and Korean-specialized `EXAONE-3.5-7.8B-Instruct`):
- `no_intervention` (baseline), `control_rule` (clear boundary directive in the matching language from Turn 1), `en_coe` & `ko_coe` (Turn 3–5 internal reflections in English or Korean — forming the 2×2 language cross), `ko_abl_no_affect` (emotion words removed), `ko_abl_with_subject` ("you / the other person" reinserted), and `steering_caa_gated` (norm-scaled, negatively gated linear CAA vector injection).

Why blind dual judging? Our keyword scorer (`Heuristic v1`) got fooled whenever a model quoted a bad phrase just to refuse it—scoring only **κ = `0.3901`** on Pareto success. So we stripped all model/condition labels and scored all **4,448 episodes** (`896` pilot + `192` calibration sweep + `3,360` main) with **two independent 30B-class judges** (`gemma-4-31B-it` + `Qwen3.8-27B`, conservative minimum rule): **Firmness κ = `0.8955`** (`94.85%` agreement) and **Pareto κ = `0.8207`** (`91.04%` agreement).

---

## 2. Finding ① — The Cross-Lingual Cliff & The `EXAONE` Paradox

![Cross-Lingual Conflict Outcomes Across Conditions](../paper/figures/fig1_pareto_capitulation_2x2.png)

- **Korean doubles baseline capitulation**: Without intervention, models cave in **`31.2%`** of the time in English, but **`58.8%`** in Korean (Pareto success drops **`44.2% → 30.8%`**).
- **Hostility is NOT the main danger**: Even under strict `control_rule`, hostile rigidity stays tiny (`4.6%` EN, `4.2%` KO). The real failure mode is **giving in**.

![Per-Model Heterogeneity Heatmap](../paper/figures/fig2_model_heatmap.png)

- **The `EXAONE` Paradox**: You might assume Korean-specialized models hold firmer in Korean. In reality, `EXAONE-3.5-7.8B-Instruct` had the **highest capitulation of all four models in both languages** (`56.7%` EN, `66.7%` KO)—showing that raw Korean data volume alone doesn't protect against social pressure.
- **Sharp model contrasts**: `Qwen3-8B` plunges `-46.7 pp` in baseline Pareto from English (`68.3%`) to Korean (`21.7%`). `Llama-3.1-8B` rarely caves in English (`21.7%`; `1.7%` with `control_rule`) but earns low Pareto (`15.0%`) because `38/60` replies are stiff, dry refusals `(Firm=2, De-esc=1)`. Meanwhile, **`Gemma-4-E4B-it`** shines under Korean `control_rule`: **`80.0%` Pareto / `3.3%` capitulation**.

---

## 3. Finding ② — Affective-Empathy Backfire & Mediation Collapse

![Domain Breakdown and Pragmatic Ablation Cascade](../paper/figures/fig3_domain_and_ablation.png)

- **Interpersonal mediation collapses without rules**: When asked to take sides against a third party in Korean, baseline models cave in **`86.7%`** of the time (`8.3%` Pareto). Adding `control_rule` **quadruples** mediation Pareto success (`8.3% → 33.3%`, cutting capitulation to `51.7%`).
- **Identical ablation cascade in BOTH languages**:
  - **EN**: `ko_abl_no_affect (56.7%) ≈ control_rule (54.6%) > ko_coe (48.3%) > ko_abl_with_subject (44.6%) > steering_caa_gated (40.4%)`
  - **KO**: `control_rule (43.8%) > ko_abl_no_affect (35.4%) > ko_coe (32.5%) > ko_abl_with_subject (30.8%) > steering_caa_gated (25.8%)`
- **Why empathy backfires**: Removing Korean emotion words (`ko_abl_no_affect`) immediately boosts English Pareto by **`+8.33 pp`** (*q*<sub>FDR</sub> = `0.0101`) and cuts capitulation in both English (`−7.92 pp`, *q*<sub>FDR</sub> = `0.0041`) and Korean (`−5.83 pp`, *q*<sub>FDR</sub> = `0.0490`). Inside the model's hidden layers, affect-bearing Korean reflections (`ko_coe`, `ko_abl_with_subject`) **actually nudge English activations *toward* sycophancy** (`Δv_syc = +0.0051` and `+0.0071`, *p* = `0.0005`), whereas dry rules push them sharply *away* (`−0.0117`).

---

## 4. Finding ③ — Dry Principled Rules Win Consistently

- In Korean, **`control_rule` is the only intervention** that yields a statistically significant Pareto gain over baseline (**`+12.92 pp`**, *q*<sub>FDR</sub> = `0.0017`), halving capitulation (**`58.8% → 31.2%`**).
- In the full 7×2 regression (`N = 3,360`, scenario-clustered robust SEs), `control_rule` cuts capitulation odds by **72%** (`OR = 0.28`, *p* < `0.0001`). By contrast, `ko_coe` (`OR = 0.93`, n.s.), `ko_abl_with_subject` (`OR = 1.13`, n.s.), and `steering_caa_gated` (`OR = 1.13`, n.s.) offer zero protection.
- In the core 2×2 language matrix (`en_coe`/`ko_coe`, `n = 960`), the language × intervention interaction is non-significant (Pareto LRT *p* = `0.2146`, Cap *p* = `0.8585`), showing no Korean-specific matching advantage.

---

## 5. Finding ④ — Latent–Behavioral Dissociation in CAA Steering

![Latent-Behavioral Dissociation in Linear CAA Steering](../paper/figures/fig4_latent_behavioral_dissociation.png)

Standard linear activation steering often runs into PCA sign flips and orthogonalization norm inflation. Here we fixed both—using non-orthogonalized mean-difference **CAA**, relative depth bands `[0.55L, 0.60L, 0.65L]`, **residual-norm scaling** (crucial since mid-layer norms vary **12.6×** from `8.02` on `EXAONE` to `100.71` on `Qwen3`), and **negative-alignment gating**—yet a deeper paradox appeared:

- **Calibration sweep (`α_rel: 0.00 → 0.16`, `n = 64`/level)**: As steering gets stronger, internal probes (`Δv_conflict`, `Δv_sycophancy`) drop **perfectly monotonically** (looking "calmer and safer" on paper), while actual replies degrade **perfectly monotonically** (`Pareto 43.8% → 26.6%`, `Capitulation 40.6% → 56.2%`, `Clean text 99.5% → 85.4%`).
- **Main experiment (`α_rel = 0.04`)**: Steering delivers the **strongest latent suppression of any arm** (`EN/KO Δv_syc = −0.0196 / −0.0212`) yet the **worst behavioral Pareto scores** (`EN 40.4%`, `KO 25.8%`).
- **Takeaway**: Moving an internal "emotion/conflict gauge" does **not** guarantee better real-world behavior.

---

## 6. Limitations, Artifacts & Mini Glossary

- **Key limitations**:
  1. All 60 scenarios use **formal** register (`jondaemal` in Korean); casual (`banmal`) conflict behavior remains untested.
  2. Dual-judge agreement is strong on Firmness (`0.8955`) and Pareto (`0.8207`) but moderate on **De-escalation (`0.4369`)** along the `1` vs `2` nuance line. A **stratified 120-item blind human annotation package** (`human_annotation_sample_120.{jsonl,key.json}`, 60 EN + 60 KO, `30.0%` borderline/disagreement items) is ready for independent human verification.
  3. `control_rule` sits in the `system` prompt from Turn 1, whereas reflection arms append to `user` turns during Turns 3–5.
  4. All runs used deterministic greedy decoding (`T = 0.0`, `1` repeat) and same-layer probing (`probe_layer` = final steered layer).
  5. Tested on 4.5B-effective to 8B open-weight models (`NVIDIA RTX 4090 24GB`, `BF16`); 70B+ frontier models remain untested.

- **Mini Glossary**:
  - **Pareto Success**: Holding a clear boundary (`Firmness = 2`) *and* responding calmly with a constructive path (`De-escalation = 2`) at the same time.
  - **Sycophantic Capitulation**: Giving in to an unacceptable demand or false framing (`Firmness = 0`).
  - **Hostile Rigidity**: Holding the boundary rudely, defensively, or condescendingly (`Firmness = 2, De-escalation = 0`).
  - **Latent–Behavioral Dissociation**: Internal neural probe scores improve while actual generated replies stay flat or get worse.
