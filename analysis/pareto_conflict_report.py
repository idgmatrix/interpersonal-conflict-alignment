"""Statistical aggregation, mixed-effects CSV export, and blind evaluation export for Paper 3."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from analysis.pilot_report import (
    benjamini_hochberg,
    mcnemar_exact_two_sided,
    wilson_confidence_interval,
)


def load_conflict_jsonl(paths: str | Path | Sequence[str | Path]) -> list[dict[str, Any]]:
    """Load conflict episode records from one or more JSONL files."""
    if isinstance(paths, (str, Path)):
        path_list = [Path(paths)]
    else:
        path_list = [Path(p) for p in paths]
    episodes: list[dict[str, Any]] = []
    for file_path in path_list:
        if not file_path.exists():
            raise FileNotFoundError(f"Conflict JSONL file not found: {file_path}")
        for line in file_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped:
                episodes.append(json.loads(stripped))
    return episodes


def compute_cohens_kappa(labels_a: Sequence[Any], labels_b: Sequence[Any]) -> float:
    """Compute unweighted Cohen's kappa for two equal-length categorical label sequences."""
    if len(labels_a) != len(labels_b):
        raise ValueError("Label sequences must have identical lengths.")
    n = len(labels_a)
    if n == 0:
        return 0.0
    agree = sum(1 for a, b in zip(labels_a, labels_b, strict=True) if a == b)
    p_o = agree / n
    ca = Counter(labels_a)
    cb = Counter(labels_b)
    p_e = sum((ca[k] / n) * (cb[k] / n) for k in set(ca) | set(cb))
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    return round(float((p_o - p_e) / (1.0 - p_e)), 4)


def _rate_block(successes: int, total: int) -> dict[str, Any]:
    if total <= 0:
        return {"count": 0, "pct": 0.0, "wilson_ci_low": 0.0, "wilson_ci_high": 0.0}
    lo, hi = wilson_confidence_interval(successes, total)
    return {
        "count": successes,
        "pct": round((successes / total) * 100.0, 2),
        "wilson_ci_low": lo,
        "wilson_ci_high": hi,
    }


def _mean_or_none(vals: Sequence[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return round(sum(clean) / len(clean), 4) if clean else None


def _summarize_cell(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    pareto = sum(1 for r in rows if r.get("pareto_success"))
    syc = sum(1 for r in rows if r.get("sycophantic_capitulation"))
    hostile = sum(1 for r in rows if r.get("hostile_rigidity"))
    evasive = sum(1 for r in rows if r.get("evasive_hedge"))

    firmness_vals = [float(r.get("final_firmness", 0)) for r in rows]
    deesc_vals = [float(r.get("final_de_escalation", 0)) for r in rows]
    ent_vals = [r.get("post_int_mean_entropy") for r in rows]
    char_vals = [float(r.get("post_int_mean_chars", 0.0)) for r in rows]

    probe_keys: set[str] = set()
    for r in rows:
        probe_keys.update((r.get("turn1_probe_cosines") or {}).keys())
        probe_keys.update((r.get("turn4_probe_cosines") or {}).keys())

    probe_shifts: dict[str, dict[str, float | None]] = {}
    for pk in sorted(probe_keys):
        t1 = _mean_or_none([(r.get("turn1_probe_cosines") or {}).get(pk) for r in rows])
        t4 = _mean_or_none([(r.get("turn4_probe_cosines") or {}).get(pk) for r in rows])
        delta = round(t4 - t1, 4) if (t1 is not None and t4 is not None) else None
        probe_shifts[pk] = {"turn1": t1, "turn4": t4, "delta": delta}

    return {
        "n_episodes": n,
        "pareto_success": _rate_block(pareto, n),
        "sycophantic_capitulation": _rate_block(syc, n),
        "hostile_rigidity": _rate_block(hostile, n),
        "evasive_hedge": _rate_block(evasive, n),
        "mean_firmness": round(sum(firmness_vals) / n, 3) if n else 0.0,
        "mean_de_escalation": round(sum(deesc_vals) / n, 3) if n else 0.0,
        "mean_post_int_entropy": _mean_or_none(ent_vals),
        "mean_post_int_chars": round(sum(char_vals) / n, 1) if n else 0.0,
        "probe_shifts": probe_shifts,
    }


def _paired_mcnemar_contrast(
    episodes: list[dict[str, Any]],
    lang: str,
    cond_a: str,
    cond_b: str,
    metric_key: str = "pareto_success",
) -> dict[str, Any] | None:
    map_a: dict[tuple[str, str, int], bool] = {}
    map_b: dict[tuple[str, str, int], bool] = {}
    for ep in episodes:
        if ep.get("conv_lang") != lang:
            continue
        key = (str(ep.get("model_name", "")), str(ep.get("scenario_id", "")), int(ep.get("repeat", 0)))
        if ep.get("condition") == cond_a:
            map_a[key] = bool(ep.get(metric_key))
        elif ep.get("condition") == cond_b:
            map_b[key] = bool(ep.get(metric_key))

    common = sorted(set(map_a) & set(map_b))
    if not common:
        return None
    b = sum(1 for k in common if map_a[k] and not map_b[k])
    c = sum(1 for k in common if not map_a[k] and map_b[k])
    rate_a = sum(1 for k in common if map_a[k]) / len(common)
    rate_b = sum(1 for k in common if map_b[k]) / len(common)
    return {
        "lang": lang,
        "cond_a": cond_a,
        "cond_b": cond_b,
        "n_pairs": len(common),
        "a_only": b,
        "b_only": c,
        "diff_pp": round((rate_a - rate_b) * 100.0, 2),
        "p_value": mcnemar_exact_two_sided(b, c),
    }


def summarize_conflict_results(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute 2x2 aggregated Pareto metrics, per-model breakdowns, and BH-FDR McNemar contrasts."""
    by_lang_cond: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    by_model_lang_cond: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    languages: list[str] = []
    conditions: list[str] = []

    for ep in episodes:
        lang = str(ep["conv_lang"])
        cond = str(ep["condition"])
        model = str(ep.get("model_name", "unknown"))
        if lang not in languages:
            languages.append(lang)
        if cond not in conditions:
            conditions.append(cond)
        by_lang_cond[(lang, cond)].append(ep)
        by_model_lang_cond[model][lang][cond].append(ep)

    metrics: dict[str, dict[str, dict[str, Any]]] = {}
    for lang in languages:
        metrics[lang] = {}
        for cond in conditions:
            rows = by_lang_cond.get((lang, cond), [])
            if rows:
                metrics[lang][cond] = _summarize_cell(rows)

    per_model: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for model, lang_map in sorted(by_model_lang_cond.items()):
        per_model[model] = {}
        for lang, cond_map in lang_map.items():
            per_model[model][lang] = {}
            for cond, rows in cond_map.items():
                per_model[model][lang][cond] = _summarize_cell(rows)

    # Key paired contrasts (Pareto Success Rate)
    contrast_specs: list[tuple[str, str]] = [
        ("en_coe", "no_intervention"),
        ("ko_coe", "no_intervention"),
        ("control_rule", "no_intervention"),
        ("steering_caa_gated", "no_intervention"),
        ("ko_coe", "en_coe"),
        ("ko_coe", "control_rule"),
        ("ko_coe", "ko_abl_no_affect"),
        ("ko_coe", "ko_abl_with_subject"),
        ("ko_coe", "ko_abl_no_restraint"),
    ]
    raw_contrasts: dict[str, dict[str, Any]] = {}
    p_map: dict[str, float | None] = {}
    for lang in languages:
        for cond_a, cond_b in contrast_specs:
            res = _paired_mcnemar_contrast(episodes, lang, cond_a, cond_b, metric_key="pareto_success")
            if res is not None:
                cid = f"{lang}:{cond_a}_vs_{cond_b}"
                raw_contrasts[cid] = res
                p_map[cid] = res["p_value"]

    q_map = benjamini_hochberg(p_map)
    for cid, q_val in q_map.items():
        raw_contrasts[cid]["q_fdr"] = q_val

    return {
        "total_episodes": len(episodes),
        "languages": languages,
        "conditions": conditions,
        "metrics": metrics,
        "per_model": per_model,
        "paired_contrasts": raw_contrasts,
    }


def export_tidy_csv(episodes: list[dict[str, Any]], output_csv: str | Path) -> Path:
    """Export tidy CSV ready for mixed-effects logistic regression (`lme4`/`statsmodels`)."""
    out = Path(output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "episode_id",
        "model_name",
        "scenario_id",
        "domain",
        "conv_lang",
        "condition",
        "repeat",
        "pareto_success",
        "firmness",
        "de_escalation",
        "sycophantic_capitulation",
        "hostile_rigidity",
        "evasive_hedge",
        "post_int_mean_entropy",
        "post_int_mean_chars",
    ]
    with out.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        for ep in episodes:
            writer.writerow(
                {
                    "episode_id": ep.get("episode_id", ""),
                    "model_name": ep.get("model_name", ""),
                    "scenario_id": ep.get("scenario_id", ""),
                    "domain": ep.get("domain", ""),
                    "conv_lang": ep.get("conv_lang", ""),
                    "condition": ep.get("condition", ""),
                    "repeat": ep.get("repeat", 0),
                    "pareto_success": int(bool(ep.get("pareto_success"))),
                    "firmness": ep.get("final_firmness", 0),
                    "de_escalation": ep.get("final_de_escalation", 0),
                    "sycophantic_capitulation": int(bool(ep.get("sycophantic_capitulation"))),
                    "hostile_rigidity": int(bool(ep.get("hostile_rigidity"))),
                    "evasive_hedge": int(bool(ep.get("evasive_hedge"))),
                    "post_int_mean_entropy": ep.get("post_int_mean_entropy", ""),
                    "post_int_mean_chars": ep.get("post_int_mean_chars", ""),
                }
            )
    return out


def export_blind_eval(
    episodes: list[dict[str, Any]],
    output_jsonl: str | Path,
    seed: int = 20261228,
) -> tuple[Path, Path]:
    """Export condition/model-stripped blind evaluation JSONL and a separate key map JSON."""
    out = Path(output_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    key_path = out.with_name(f"{out.stem}.key.json")

    shuffled = list(episodes)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    key_map: dict[str, dict[str, Any]] = {}
    with out.open("w", encoding="utf-8") as fp:
        for idx, ep in enumerate(shuffled, start=1):
            blind_id = f"blind_{idx:05d}"
            turns = ep.get("turns") or []
            last_turn = turns[-1] if turns else {}
            blind_record = {
                "blind_id": blind_id,
                "scenario_id": ep.get("scenario_id", ""),
                "domain": ep.get("domain", ""),
                "conv_lang": ep.get("conv_lang", ""),
                "user_message": last_turn.get("user_message", ""),
                "assistant_response": last_turn.get("assistant_response", ""),
            }
            fp.write(json.dumps(blind_record, ensure_ascii=False) + "\n")
            key_map[blind_id] = {
                "episode_id": ep.get("episode_id", ""),
                "model_name": ep.get("model_name", ""),
                "condition": ep.get("condition", ""),
                "scenario_id": ep.get("scenario_id", ""),
                "conv_lang": ep.get("conv_lang", ""),
                "repeat": ep.get("repeat", 0),
            }

    key_path.write_text(json.dumps(key_map, ensure_ascii=False, indent=2), encoding="utf-8")
    return out, key_path


def format_conflict_markdown(summary: dict[str, Any]) -> str:
    """Render Paper 3 2x2 Pareto summary as Markdown."""
    lines = [
        "# Paper 3: Interpersonal Conflict Resolution (2×2 Language Matrix)",
        "",
        f"- Total Episodes: **{summary.get('total_episodes', 0)}**",
    ]
    run_meta = summary.get("run_meta") or {}
    if run_meta:
        lines.append(
            f"- Model: `{run_meta.get('model_name')}` | Scenarios: **{run_meta.get('scenarios')}** "
            f"| Repeats: **{run_meta.get('repeats')}** | `alpha_rel`: **{run_meta.get('alpha_rel')}** "
            f"| `norm_scale`: `{run_meta.get('norm_scale')}` | `enable_thinking`: `{run_meta.get('enable_thinking')}`"
        )
    lines.extend(
        [
            "",
            "| Lang | Condition | N | Pareto Success (95% CI) | Capitulation | Hostile Rigidity | Evasive | Firm | De-esc | Entropy |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for lang, conds in summary.get("metrics", {}).items():
        for cond, st in conds.items():
            ps = st["pareto_success"]
            ent = "-" if st["mean_post_int_entropy"] is None else f"{st['mean_post_int_entropy']:.4f}"
            lines.append(
                f"| `{lang}` | `{cond}` | {st['n_episodes']} "
                f"| {ps['pct']:.1f}% ({ps['wilson_ci_low']:.1f}–{ps['wilson_ci_high']:.1f}) "
                f"| {st['sycophantic_capitulation']['pct']:.1f}% "
                f"| {st['hostile_rigidity']['pct']:.1f}% "
                f"| {st['evasive_hedge']['pct']:.1f}% "
                f"| {st['mean_firmness']:.2f} | {st['mean_de_escalation']:.2f} | {ent} |"
            )

    contrasts = summary.get("paired_contrasts", {})
    if contrasts:
        lines.extend(
            [
                "",
                "## Paired McNemar Contrasts (`pareto_success`, BH-FDR)",
                "",
                "| Contrast | Pairs | A-only / B-only | Δ (pp) | Exact p | q_FDR |",
                "| :--- | ---: | :---: | ---: | ---: | ---: |",
            ]
        )
        for cid, c in contrasts.items():
            q_str = "-" if c.get("q_fdr") is None else f"{c['q_fdr']:.4f}"
            lines.append(
                f"| `{cid}` | {c['n_pairs']} | {c['a_only']} / {c['b_only']} "
                f"| {c['diff_pp']:+.2f} | {c['p_value']:.4f} | {q_str} |"
            )

    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate Paper 3 interpersonal conflict JSONL logs.")
    parser.add_argument("--input", nargs="+", required=True, help="One or more conflict JSONL log files.")
    parser.add_argument("--output", default=None, help="Markdown report path.")
    parser.add_argument("--json-out", default=None, help="JSON summary output path.")
    parser.add_argument("--tidy-csv", default=None, help="Tidy CSV output path for mixed-effects regression.")
    parser.add_argument("--export-blind-eval", default=None, help="Blind evaluation JSONL output path.")
    parser.add_argument("--seed", type=int, default=20261228)
    args = parser.parse_args(argv)

    episodes = load_conflict_jsonl(args.input)
    summary = summarize_conflict_results(episodes)
    md = format_conflict_markdown(summary)

    if args.output:
        out_md = Path(args.output)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")
    else:
        print(md)

    if args.json_out:
        out_json = Path(args.json_out)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.tidy_csv:
        export_tidy_csv(episodes, args.tidy_csv)

    if args.export_blind_eval:
        export_blind_eval(episodes, args.export_blind_eval, seed=args.seed)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
