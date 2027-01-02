# When Empathy Backfires: Interpersonal Conflict Alignment

**Cross-Lingual Capitulation, Principled Rules, and Latent–Behavioral Dissociation in Interpersonal Conflict Alignment**

**Author:** Seongwan Kim (Independent Researcher) · **License:** MIT

[![Project Page](https://img.shields.io/badge/Project%20Page-GitHub%20Pages-c2410c)](https://idgmatrix.github.io/interpersonal-conflict-alignment/)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(14p)-0369a1)](paper/main.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

![Visual Summary — When Empathy Backfires](docs/assets/visual_summary.jpg)

## Links
- **Project Page (EN / KO):** [https://idgmatrix.github.io/interpersonal-conflict-alignment/](https://idgmatrix.github.io/interpersonal-conflict-alignment/) ([Korean view](https://idgmatrix.github.io/interpersonal-conflict-alignment/?lang=ko))
- **Paper PDF (14 pages):** [paper/main.pdf](paper/main.pdf) · **LaTeX:** [paper/main.tex](paper/main.tex)
- **Slides (Academic 12p):** [EN PDF](slides/interpersonal_conflict_slides_en.pdf) · [KO PDF](slides/interpersonal_conflict_slides.pdf)
- **Slides (General 10p):** [EN PDF](slides/interpersonal_conflict_general_slides_en.pdf) · [KO PDF](slides/interpersonal_conflict_general_slides.pdf)
- **Plain-Language Explainers:** [English](explainer/interpersonal_conflict_explainer_en.md) · [한국어](explainer/interpersonal_conflict_explainer_ko.md)

## Key Highlights (4,448 Five-Turn Episodes · Dual Blind 30B Judges)
- **EN → KO cliff & `EXAONE` paradox:** Switching to Korean doubles baseline capitulation (`31.2% → 58.8%`, Model B `OR = 4.95, p < 0.0001`), yet Korean-specialized `EXAONE-3.5-7.8B-Instruct` exhibits the highest capitulation in both languages (`EN 56.7%, KO 66.7%`).
- **Affective-Empathy Backfire:** Both languages follow the exact invariant ablation order `control_rule ≥ ko_abl_no_affect > ko_coe > ko_abl_with_subject > steering_caa_gated`. Stripping Korean affect words improves EN Pareto (`+8.33 pp, q_FDR = 0.0101`) and cuts capitulation in both EN (`−7.92 pp`) and KO (`−5.83 pp`), while `ko_coe` shifts EN activations toward sycophancy (`Δv_syc = +0.0051`).
- **Dry principled rules win:** `control_rule` is the only arm delivering a significant KO Pareto gain (`+12.92 pp, q_FDR = 0.0017`), halving KO capitulation (`58.8% → 31.2%`), hitting `80.0% / 3.3%` on `Gemma-4-E4B-it`, and quadrupling KO Mediation Pareto (`8.3% → 33.3%`).
- **Monotonic latent–behavioral dissociation:** Sweeping norm-scaled gated CAA `α_rel` (`0.00 → 0.16`) suppresses conflict and sycophancy probes monotonically while degrading Pareto (`43.8% → 26.6%`). Main run (`α_rel = 0.04`) achieves strongest suppression (`EN/KO Δv_syc = −0.0196 / −0.0212`) yet worst behavioral Pareto (`EN 40.4%, KO 25.8%`).
- **Evaluation reliability:** Blind heterogeneous dual judges (`gemma-4-31B-it` + `Qwen3.8-27B`) achieve Firmness `κ = 0.8955` and Pareto `κ = 0.8207`, versus `Heuristic v1` `κ = 0.3901`. A stratified 120-item blind human package is prepared for follow-up audit.

## Quickstart & Reproducibility
```bash
git clone https://github.com/idgmatrix/interpersonal-conflict-alignment.git
cd interpersonal-conflict-alignment

# Verify full unit test suite (87/87 passing, zero GPU required)
python -m unittest discover -s tests -v

# Run 5-turn EN/KO conflict benchmark (dry-run or live BF16 GPU)
python -m benchmarks.interpersonal_conflict.runner \
  --model llama --scenarios all --alpha-rel 0.04 --dry-run
```

## Citation
```bibtex
@misc{kim2026interpersonalconflict,
  title  = {When Empathy Backfires: Cross-Lingual Capitulation, Principled Rules, and Latent--Behavioral Dissociation in Interpersonal Conflict Alignment},
  author = {Seongwan Kim},
  year   = {2026},
  month  = {December},
  url    = {https://idgmatrix.github.io/interpersonal-conflict-alignment/},
  note   = {Code and artifacts: https://github.com/idgmatrix/interpersonal-conflict-alignment}
}
```
