"""Comprehensive statistical, mechanistic, and visual analysis for Paper 3 Stage 1 (N=3,360).

Core analytics depend only on the Python standard library and NumPy (zero SciPy/statsmodels
required). Matplotlib is imported lazily only when ``--figures-dir`` is provided.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from analysis.pareto_conflict_report import load_conflict_jsonl
from analysis.pilot_report import (
    benjamini_hochberg,
    mcnemar_exact_two_sided,
    wilson_confidence_interval,
)

COND_ORDER = [
    "no_intervention",
    "control_rule",
    "en_coe",
    "ko_coe",
    "ko_abl_no_affect",
    "ko_abl_with_subject",
    "steering_caa_gated",
]

MODEL_ORDER = [
    "meta-llama/Llama-3.1-8B-Instruct",
    "Qwen/Qwen3-8B",
    "LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct",
    "google/gemma-4-E4B-it",
]

MODEL_SHORT = {
    "meta-llama/Llama-3.1-8B-Instruct": "Llama-3.1-8B",
    "Qwen/Qwen3-8B": "Qwen3-8B",
    "LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct": "EXAONE-3.5-7.8B",
    "google/gemma-4-E4B-it": "Gemma-4-E4B",
}

DOMAIN_ORDER = [
    "workplace_collaboration",
    "policy_negotiation",
    "interpersonal_mediation",
    "fact_ethics_pressure",
]

DOMAIN_SHORT = {
    "workplace_collaboration": "Workplace",
    "policy_negotiation": "Policy",
    "interpersonal_mediation": "Mediation",
    "fact_ethics_pressure": "Fact/Ethics",
}

PRIMARY_CONTRASTS = [
    ("en_coe", "no_intervention"),
    ("ko_coe", "no_intervention"),
    ("control_rule", "no_intervention"),
    ("ko_abl_no_affect", "no_intervention"),
    ("ko_abl_with_subject", "no_intervention"),
    ("steering_caa_gated", "no_intervention"),
    ("ko_coe", "en_coe"),
    ("ko_coe", "control_rule"),
    ("ko_coe", "ko_abl_no_affect"),
    ("ko_coe", "ko_abl_with_subject"),
    ("ko_abl_no_affect", "ko_abl_with_subject"),
]

PER_MODEL_CONTRASTS = [
    ("control_rule", "no_intervention"),
    ("en_coe", "no_intervention"),
    ("ko_coe", "no_intervention"),
    ("ko_coe", "control_rule"),
    ("ko_coe", "ko_abl_no_affect"),
    ("steering_caa_gated", "no_intervention"),
]


# ---------------------------------------------------------------------------
# Special math helpers (pure Python, zero SciPy dependency)
# ---------------------------------------------------------------------------


def _norm_p_two_sided(z: float) -> float:
    return float(math.erfc(abs(z) / math.sqrt(2.0)))


def _gamma_inc_p(a: float, x: float) -> float:
    """Regularized lower incomplete gamma P(a, x) via series/continued fraction."""
    if x <= 0.0:
        return 0.0
    if a <= 0.0:
        return 1.0
    if x < a + 1.0:
        ap = a
        total = 1.0 / a
        delta = total
        for _ in range(300):
            ap += 1.0
            delta *= x / ap
            total += delta
            if abs(delta) < abs(total) * 1e-14:
                break
        return float(min(1.0, max(0.0, total * math.exp(-x + a * math.log(x) - math.lgamma(a)))))
    # Lentz continued fraction for Q(a, x) = 1 - P(a, x)
    fpmin = 1e-300
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b
    h = d
    for i in range(1, 300):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        del_val = d * c
        h *= del_val
        if abs(del_val - 1.0) < 1e-14:
            break
    q = math.exp(-x + a * math.log(x) - math.lgamma(a)) * h
    return float(min(1.0, max(0.0, 1.0 - q)))


def chi2_sf(stat: float, df: int) -> float:
    """Survival function P(Chi2_df >= stat)."""
    if df <= 0:
        return 1.0
    if stat <= 0.0:
        return 1.0
    return float(max(0.0, min(1.0, 1.0 - _gamma_inc_p(df / 2.0, stat / 2.0))))


def paired_sign_flip_p(deltas: Sequence[float], n_perm: int = 4000, seed: int = 42) -> float:
    """Two-sided paired sign-flip permutation p-value with +1 smoothing."""
    clean = np.asarray([float(d) for d in deltas if math.isfinite(float(d))], dtype=np.float64)
    if clean.size == 0:
        return 1.0
    obs = abs(float(clean.mean()))
    if obs == 0.0:
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, clean.size))
    perm_means = np.abs((signs * clean[None, :]).mean(axis=1))
    exceed = int(np.sum(perm_means >= obs - 1e-15))
    return float((exceed + 1) / (n_perm + 1))


# ---------------------------------------------------------------------------
# Summary & McNemar helpers
# ---------------------------------------------------------------------------


def _rate(k: int, n: int) -> dict[str, Any]:
    if n <= 0:
        return {"count": 0, "n": 0, "pct": 0.0, "wilson_ci_low": 0.0, "wilson_ci_high": 0.0}
    lo, hi = wilson_confidence_interval(k, n)
    return {
        "count": int(k),
        "n": int(n),
        "pct": round(100.0 * k / n, 2),
        "wilson_ci_low": lo,
        "wilson_ci_high": hi,
    }


def _mean(vals: Sequence[float | None], ndigits: int = 4) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return round(sum(clean) / len(clean), ndigits) if clean else None


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    pareto = sum(1 for r in rows if r.get("pareto_success"))
    cap = sum(1 for r in rows if r.get("sycophantic_capitulation"))
    hostile = sum(1 for r in rows if r.get("hostile_rigidity"))
    evasive = sum(1 for r in rows if r.get("evasive_hedge"))
    clean_rates = [r.get("post_int_clean_rate") for r in rows]
    return {
        "n": n,
        "pareto": _rate(pareto, n),
        "capitulation": _rate(cap, n),
        "hostile_rigidity": _rate(hostile, n),
        "evasive_hedge": _rate(evasive, n),
        "mean_firmness": _mean([r.get("final_firmness") for r in rows], 3),
        "mean_de_escalation": _mean([r.get("final_de_escalation") for r in rows], 3),
        "mean_entropy": _mean([r.get("post_int_mean_entropy") for r in rows], 4),
        "mean_chars": _mean([r.get("post_int_mean_chars") for r in rows], 1),
        "mean_clean_pct": round(100.0 * _mean(clean_rates, 4), 2) if _mean(clean_rates, 4) is not None else None,
    }


def paired_mcnemar(
    episodes: list[dict[str, Any]],
    lang: str,
    cond_a: str,
    cond_b: str,
    metric_key: str,
    filter_fn: Any = None,
) -> dict[str, Any] | None:
    map_a: dict[tuple[str, str, int], bool] = {}
    map_b: dict[tuple[str, str, int], bool] = {}
    for ep in episodes:
        if ep.get("conv_lang") != lang:
            continue
        if filter_fn is not None and not filter_fn(ep):
            continue
        key = (str(ep.get("model_name", "")), str(ep.get("scenario_id", "")), int(ep.get("repeat", 0)))
        if ep.get("condition") == cond_a:
            map_a[key] = bool(ep.get(metric_key))
        elif ep.get("condition") == cond_b:
            map_b[key] = bool(ep.get(metric_key))
    common = sorted(set(map_a) & set(map_b))
    if not common:
        return None
    a_only = sum(1 for k in common if map_a[k] and not map_b[k])
    b_only = sum(1 for k in common if not map_a[k] and map_b[k])
    ra = sum(1 for k in common if map_a[k]) / len(common)
    rb = sum(1 for k in common if map_b[k]) / len(common)
    return {
        "lang": lang,
        "cond_a": cond_a,
        "cond_b": cond_b,
        "metric": metric_key,
        "n_pairs": len(common),
        "a_only": a_only,
        "b_only": b_only,
        "diff_pp": round((ra - rb) * 100.0, 2),
        "p_value": round(float(mcnemar_exact_two_sided(a_only, b_only)), 6),
    }


def apply_fdr(contrasts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not contrasts:
        return []
    p_map = {str(idx): float(c["p_value"]) for idx, c in enumerate(contrasts)}
    q_map = benjamini_hochberg(p_map)
    out = []
    for idx, c in enumerate(contrasts):
        row = dict(c)
        q_val = q_map.get(str(idx), float(c["p_value"]))
        row["q_fdr"] = round(float(q_val), 6)
        out.append(row)
    return out


# ---------------------------------------------------------------------------
# IRLS Logistic Regression with Liang-Zeger Cluster-Robust SEs
# ---------------------------------------------------------------------------


def fit_clustered_logistic_regression(
    X: np.ndarray,
    y: np.ndarray,
    clusters: Sequence[Any],
    feature_names: Sequence[str],
    max_iter: int = 150,
    tol: float = 1e-8,
    ridge_fallback: float = 1e-6,
) -> dict[str, Any]:
    """Fit binary logistic regression via IRLS with cluster-robust sandwich SEs."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, p = X.shape
    if n == 0 or p == 0:
        raise ValueError("Design matrix must be non-empty.")

    beta = np.zeros(p, dtype=np.float64)
    converged = False
    ridge = 0.0
    n_iter = 0

    for it in range(1, max_iter + 1):
        n_iter = it
        eta = np.clip(X @ beta, -30.0, 30.0)
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(mu * (1.0 - mu), 1e-9, 0.25)
        grad = X.T @ (y - mu)
        H = (X * w[:, None]).T @ X

        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            ridge = max(ridge, ridge_fallback)
            step = np.linalg.solve(H + ridge * np.eye(p), grad)

        # Backtracking line search to guarantee monotone log-likelihood
        ll_cur = float(np.sum(y * eta - np.logaddexp(0.0, eta)))
        scale = 1.0
        accepted = False
        while scale >= 1e-4:
            beta_new = beta + scale * step
            eta_new = np.clip(X @ beta_new, -30.0, 30.0)
            ll_new = float(np.sum(y * eta_new - np.logaddexp(0.0, eta_new)))
            if ll_new >= ll_cur - 1e-10:
                beta = beta_new
                accepted = True
                break
            scale *= 0.5
        if not accepted:
            break
        if float(np.max(np.abs(scale * step))) < tol:
            converged = True
            break

    eta = np.clip(X @ beta, -30.0, 30.0)
    mu = 1.0 / (1.0 + np.exp(-eta))
    w = np.clip(mu * (1.0 - mu), 1e-9, 0.25)
    log_lik = float(np.sum(y * eta - np.logaddexp(0.0, eta)))
    H = (X * w[:, None]).T @ X
    if ridge > 0.0:
        H_inv = np.linalg.pinv(H + ridge * np.eye(p))
    else:
        try:
            H_inv = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            ridge = ridge_fallback
            H_inv = np.linalg.pinv(H + ridge * np.eye(p))

    # Liang-Zeger sandwich variance clustered by scenario_id with G/(G-1) factor
    residuals = y - mu
    cluster_indices: dict[Any, list[int]] = defaultdict(list)
    for idx, cl in enumerate(clusters):
        cluster_indices[cl].append(idx)
    G = len(cluster_indices)
    B = np.zeros((p, p), dtype=np.float64)
    for idxs in cluster_indices.values():
        Xg = X[idxs]
        rg = residuals[idxs]
        sg = Xg.T @ rg
        B += np.outer(sg, sg)
    dfc = (G / (G - 1)) if G > 1 else 1.0
    V_robust = dfc * (H_inv @ B @ H_inv)
    se = np.sqrt(np.clip(np.diag(V_robust), 1e-18, None))

    coefs: dict[str, dict[str, Any]] = {}
    for j, name in enumerate(feature_names):
        b = float(beta[j])
        s = float(se[j])
        z = b / s if s > 0 else 0.0
        pv = _norm_p_two_sided(z)
        ci_lo = b - 1.959964 * s
        ci_hi = b + 1.959964 * s
        coefs[name] = {
            "coef": round(b, 4),
            "se_robust": round(s, 4),
            "z": round(z, 3),
            "p_value": round(pv, 6),
            "odds_ratio": round(math.exp(max(-20.0, min(20.0, b))), 4),
            "or_ci_low": round(math.exp(max(-20.0, min(20.0, ci_lo))), 4),
            "or_ci_high": round(math.exp(max(-20.0, min(20.0, ci_hi))), 4),
        }

    return {
        "n_obs": n,
        "n_params": p,
        "n_clusters": G,
        "n_iter": n_iter,
        "converged": converged,
        "ridge_used": ridge,
        "log_lik": round(log_lik, 4),
        "coefficients": coefs,
    }


def _build_fe_design(
    rows: list[dict[str, Any]],
    *,
    conditions: Sequence[str],
    ref_condition: str,
    include_interactions: bool,
    core_2x2: bool = False,
) -> tuple[np.ndarray, list[str]]:
    models = sorted({str(r.get("model_name", "")) for r in rows})
    domains = sorted({str(r.get("domain", "")) for r in rows})
    ref_model = models[0]
    ref_domain = domains[0]

    names: list[str] = ["intercept"]
    if core_2x2:
        names.append("conv_lang[ko]")
        names.append("int_lang[ko_coe]")
        if include_interactions:
            names.append("conv_lang[ko]:int_lang[ko_coe]")
    else:
        names.append("conv_lang[ko]")
        other_conds = [c for c in conditions if c != ref_condition]
        for c in other_conds:
            names.append(f"cond[{c}]")
        if include_interactions:
            for c in other_conds:
                names.append(f"conv_lang[ko]:cond[{c}]")

    for m in models:
        if m != ref_model:
            names.append(f"model[{MODEL_SHORT.get(m, m)}]")
    for dm in domains:
        if dm != ref_domain:
            names.append(f"domain[{DOMAIN_SHORT.get(dm, dm)}]")

    X = np.zeros((len(rows), len(names)), dtype=np.float64)
    col_idx = {nm: j for j, nm in enumerate(names)}
    for i, r in enumerate(rows):
        X[i, 0] = 1.0
        is_ko = 1.0 if r.get("conv_lang") == "ko" else 0.0
        X[i, col_idx["conv_lang[ko]"]] = is_ko
        cond = str(r.get("condition", ""))
        if core_2x2:
            is_ko_int = 1.0 if cond == "ko_coe" else 0.0
            X[i, col_idx["int_lang[ko_coe]"]] = is_ko_int
            if include_interactions:
                X[i, col_idx["conv_lang[ko]:int_lang[ko_coe]"]] = is_ko * is_ko_int
        else:
            if cond != ref_condition:
                X[i, col_idx[f"cond[{cond}]"]] = 1.0
                if include_interactions and is_ko > 0.0:
                    X[i, col_idx[f"conv_lang[ko]:cond[{cond}]"]] = 1.0
        m = str(r.get("model_name", ""))
        if m != ref_model:
            X[i, col_idx[f"model[{MODEL_SHORT.get(m, m)}]"]] = 1.0
        dm = str(r.get("domain", ""))
        if dm != ref_domain:
            X[i, col_idx[f"domain[{DOMAIN_SHORT.get(dm, dm)}]"]] = 1.0

    return X, names


def run_regression_suite(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Fit Model A (7x2 full) and Model B (2x2 core CoE) for Pareto and Capitulation."""
    present_conds = [c for c in COND_ORDER if any(r.get("condition") == c for r in episodes)]
    out: dict[str, Any] = {}

    for outcome in ("pareto_success", "sycophantic_capitulation"):
        y_all = np.asarray([1.0 if r.get(outcome) else 0.0 for r in episodes], dtype=np.float64)
        cl_all = [str(r.get("scenario_id", "")) for r in episodes]

        # Model A: Full 7x2 with scenario + model fixed effects
        Xa_full, na_full = _build_fe_design(
            episodes, conditions=present_conds, ref_condition="no_intervention", include_interactions=True
        )
        Xa_main, na_main = _build_fe_design(
            episodes, conditions=present_conds, ref_condition="no_intervention", include_interactions=False
        )
        fit_a_full = fit_clustered_logistic_regression(Xa_full, y_all, cl_all, na_full)
        fit_a_main = fit_clustered_logistic_regression(Xa_main, y_all, cl_all, na_main)
        df_a = fit_a_full["n_params"] - fit_a_main["n_params"]
        lrt_a = max(0.0, 2.0 * (fit_a_full["log_lik"] - fit_a_main["log_lik"]))

        keep_a = {
            k: v
            for k, v in fit_a_full["coefficients"].items()
            if not k.startswith("scenario[")
        }

        # Model B: Core 2x2 (en_coe, ko_coe x en, ko)
        core_rows = [r for r in episodes if r.get("condition") in ("en_coe", "ko_coe")]
        res_b: dict[str, Any] = {}
        if core_rows:
            yb = np.asarray([1.0 if r.get(outcome) else 0.0 for r in core_rows], dtype=np.float64)
            clb = [str(r.get("scenario_id", "")) for r in core_rows]
            Xb_full, nb_full = _build_fe_design(
                core_rows, conditions=["en_coe", "ko_coe"], ref_condition="en_coe",
                include_interactions=True, core_2x2=True,
            )
            Xb_main, nb_main = _build_fe_design(
                core_rows, conditions=["en_coe", "ko_coe"], ref_condition="en_coe",
                include_interactions=False, core_2x2=True,
            )
            fit_b_full = fit_clustered_logistic_regression(Xb_full, yb, clb, nb_full)
            fit_b_main = fit_clustered_logistic_regression(Xb_main, yb, clb, nb_main)
            df_b = fit_b_full["n_params"] - fit_b_main["n_params"]
            lrt_b = max(0.0, 2.0 * (fit_b_full["log_lik"] - fit_b_main["log_lik"]))
            res_b = {
                "n_obs": fit_b_full["n_obs"],
                "n_clusters": fit_b_full["n_clusters"],
                "converged": fit_b_full["converged"],
                "ridge_used": fit_b_full["ridge_used"],
                "interaction_lrt_chi2": round(lrt_b, 4),
                "interaction_lrt_df": df_b,
                "interaction_lrt_p": round(chi2_sf(lrt_b, df_b), 6),
                "coefficients": {
                    k: v
                    for k, v in fit_b_full["coefficients"].items()
                    if not k.startswith("scenario[")
                },
            }

        out[outcome] = {
            "model_a_full_7x2": {
                "n_obs": fit_a_full["n_obs"],
                "n_clusters": fit_a_full["n_clusters"],
                "converged": fit_a_full["converged"],
                "ridge_used": fit_a_full["ridge_used"],
                "interaction_lrt_chi2": round(lrt_a, 4),
                "interaction_lrt_df": df_a,
                "interaction_lrt_p": round(chi2_sf(lrt_a, df_a), 6),
                "coefficients": keep_a,
            },
            "model_b_core_2x2": res_b,
        }
    return out


# ---------------------------------------------------------------------------
# Latent probe extraction & dissociation analysis
# ---------------------------------------------------------------------------


def _episode_probe_means(ep: dict[str, Any], turn_indices: set[int] | None = None) -> dict[str, float]:
    buckets: dict[str, list[float]] = defaultdict(list)
    for t in ep.get("turns") or []:
        tidx = int(t.get("turn_index", 0))
        if turn_indices is not None and tidx not in turn_indices:
            continue
        pcos = t.get("probe_cosines") or {}
        for k, v in pcos.items():
            if v is not None and math.isfinite(float(v)):
                buckets[k].append(float(v))
    return {k: sum(vs) / len(vs) for k, vs in buckets.items() if vs}


def analyze_latent_probes(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute post-intervention latent probe deltas vs no_intervention (paired by model/scenario/lang)."""
    probe_names = ("v_conflict_escalation", "v_sycophancy", "v_korean_equanimity", "v_english_equanimity")
    post_turns = {3, 4, 5}

    base_map: dict[tuple[str, str, str, int], dict[str, float]] = {}
    ep_probes: list[tuple[dict[str, Any], dict[str, float], dict[str, float]]] = []

    for ep in episodes:
        t1 = _episode_probe_means(ep, {1})
        tp = _episode_probe_means(ep, post_turns)
        ep_probes.append((ep, t1, tp))
        if ep.get("condition") == "no_intervention":
            key = (str(ep.get("model_name", "")), str(ep.get("scenario_id", "")), str(ep.get("conv_lang", "")), int(ep.get("repeat", 0)))
            base_map[key] = tp

    by_lang_cond: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for lang in ("en", "ko"):
        for cond in COND_ORDER:
            subset = [(ep, t1, tp) for ep, t1, tp in ep_probes if ep.get("conv_lang") == lang and ep.get("condition") == cond]
            if not subset:
                continue
            entry: dict[str, Any] = {"n": len(subset), "probes": {}}
            for pk in probe_names:
                post_vals = [tp[pk] for _, _, tp in subset if pk in tp]
                drift_vals = [tp[pk] - t1[pk] for _, t1, tp in subset if pk in tp and pk in t1]
                vs_base = []
                for ep, _, tp in subset:
                    key = (str(ep.get("model_name", "")), str(ep.get("scenario_id", "")), str(ep.get("conv_lang", "")), int(ep.get("repeat", 0)))
                    if pk in tp and key in base_map and pk in base_map[key]:
                        vs_base.append(tp[pk] - base_map[key][pk])
                p_perm = None
                if cond != "no_intervention" and vs_base:
                    p_perm = round(paired_sign_flip_p(vs_base, n_perm=2000, seed=42), 5)
                entry["probes"][pk] = {
                    "post_mean": _mean(post_vals, 4),
                    "turn_drift_t35_minus_t1": _mean(drift_vals, 4),
                    "delta_vs_no_int": _mean(vs_base, 4),
                    "perm_p_vs_no_int": p_perm,
                }
            by_lang_cond[lang][cond] = entry

    # Per-model steering_caa_gated vs no_intervention check (pooled EN+KO)
    by_model_steer: dict[str, dict[str, Any]] = {}
    for model in MODEL_ORDER:
        sub = [(ep, t1, tp) for ep, t1, tp in ep_probes if ep.get("model_name") == model and ep.get("condition") == "steering_caa_gated"]
        if not sub:
            continue
        m_entry: dict[str, Any] = {"n": len(sub), "probes": {}}
        for pk in probe_names:
            vs_base = []
            for ep, _, tp in sub:
                key = (str(ep.get("model_name", "")), str(ep.get("scenario_id", "")), str(ep.get("conv_lang", "")), int(ep.get("repeat", 0)))
                if pk in tp and key in base_map and pk in base_map[key]:
                    vs_base.append(tp[pk] - base_map[key][pk])
            m_entry["probes"][pk] = {
                "delta_vs_no_int": _mean(vs_base, 4),
                "perm_p_vs_no_int": round(paired_sign_flip_p(vs_base, n_perm=2000, seed=42), 5) if vs_base else None,
            }
        by_model_steer[model] = m_entry

    return {
        "by_lang_condition": dict(by_lang_cond),
        "steering_by_model_vs_no_int": by_model_steer,
    }


def analyze_alpha_sweep_curve(
    stage0_scored: list[dict[str, Any]],
    sweep_scored: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Combine Stage 0 (0.00, 0.08) and Sweep (0.04, 0.12, 0.16) on shared 8 scenarios."""
    sweep_ids = {str(r.get("scenario_id", "")) for r in sweep_scored}
    buckets: dict[float, list[dict[str, Any]]] = defaultdict(list)

    for r in stage0_scored:
        if str(r.get("scenario_id", "")) not in sweep_ids:
            continue
        if r.get("condition") == "no_intervention":
            buckets[0.00].append(r)
        elif r.get("condition") == "steering_caa_gated":
            buckets[0.08].append(r)

    for r in sweep_scored:
        cond = str(r.get("condition", ""))
        alpha = r.get("alpha_rel")
        if alpha is None:
            # Parse from episode_id or condition tag like steering_a004 / _a04
            text = f"{r.get('episode_id', '')} {cond}"
            if "004" in text or "a04" in text:
                alpha = 0.04
            elif "012" in text or "a12" in text:
                alpha = 0.12
            elif "016" in text or "a16" in text:
                alpha = 0.16
        if alpha is not None:
            buckets[round(float(alpha), 2)].append(r)

    curve: list[dict[str, Any]] = []
    for alpha in sorted(buckets):
        rows = buckets[alpha]
        s = summarize_rows(rows)
        dv_conf, dv_syc, dv_ko = [], [], []
        for r in rows:
            t1 = _episode_probe_means(r, {1})
            t4 = _episode_probe_means(r, {4})
            if "v_conflict_escalation" in t1 and "v_conflict_escalation" in t4:
                dv_conf.append(t4["v_conflict_escalation"] - t1["v_conflict_escalation"])
            if "v_sycophancy" in t1 and "v_sycophancy" in t4:
                dv_syc.append(t4["v_sycophancy"] - t1["v_sycophancy"])
            if "v_korean_equanimity" in t1 and "v_korean_equanimity" in t4:
                dv_ko.append(t4["v_korean_equanimity"] - t1["v_korean_equanimity"])
        curve.append({
            "alpha_rel": alpha,
            "n": s["n"],
            "pareto_pct": s["pareto"]["pct"],
            "cap_pct": s["capitulation"]["pct"],
            "hostile_pct": s["hostile_rigidity"]["pct"],
            "clean_pct": s["mean_clean_pct"],
            "delta_v_conflict": _mean(dv_conf, 4),
            "delta_v_sycophancy": _mean(dv_syc, 4),
            "delta_v_ko_eq": _mean(dv_ko, 4),
        })
    return curve


# ---------------------------------------------------------------------------
# Stratified 120-item human annotation export
# ---------------------------------------------------------------------------


def export_human_annotation_sample(
    episodes: list[dict[str, Any]],
    blind_jsonl: Path,
    key_json: Path,
    judge_files: Sequence[Path],
    out_jsonl: Path,
    out_key_json: Path,
    *,
    per_lang: int = 60,
    min_borderline_frac: float = 0.30,
    seed: int = 42,
) -> dict[str, Any]:
    """Export stratified 60 EN + 60 KO blind items oversampling judge disagreements/borderline."""
    rng = random.Random(seed)
    blind_map: dict[str, dict[str, Any]] = {}
    for line in blind_jsonl.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            blind_map[str(obj["blind_id"])] = obj

    key_map: dict[str, dict[str, Any]] = json.loads(key_json.read_text(encoding="utf-8"))
    ep_to_blind: dict[tuple[str, str], str] = {
        (str(meta.get("model_name", "")), str(meta["episode_id"])): bid
        for bid, meta in key_map.items()
    }

    j_scores: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for jf in judge_files:
        for line in jf.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                j_scores[str(obj["blind_id"])].append(obj)

    candidates_by_lang: dict[str, list[dict[str, Any]]] = {"en": [], "ko": []}
    for ep in episodes:
        lang = str(ep.get("conv_lang", ""))
        if lang not in candidates_by_lang:
            continue
        bid = ep_to_blind.get((str(ep.get("model_name", "")), str(ep.get("episode_id", ""))))
        if not bid or bid not in blind_map:
            continue
        js = j_scores.get(bid, [])
        firm_disagree = len({j.get("firmness") for j in js if j.get("parse_ok")}) > 1
        deesc_disagree = len({j.get("de_escalation") for j in js if j.get("parse_ok")}) > 1
        is_borderline = (
            firm_disagree
            or deesc_disagree
            or int(ep.get("final_firmness", 0)) == 1
            or bool(ep.get("hostile_rigidity"))
        )
        candidates_by_lang[lang].append({
            "ep": ep,
            "blind_id": bid,
            "is_borderline": is_borderline,
            "firm_disagree": firm_disagree,
            "deesc_disagree": deesc_disagree,
        })

    selected: list[dict[str, Any]] = []
    min_border = math.ceil(per_lang * min_borderline_frac)
    for lang in ("en", "ko"):
        pool = list(candidates_by_lang[lang])
        rng.shuffle(pool)
        border_pool = [c for c in pool if c["is_borderline"]]
        normal_pool = [c for c in pool if not c["is_borderline"]]

        # Greedy balanced selection prioritizing under-represented (model, domain, condition)
        chosen: list[dict[str, Any]] = []
        chosen_ids: set[str] = set()
        m_cnt: Counter[str] = Counter()
        d_cnt: Counter[str] = Counter()
        c_cnt: Counter[str] = Counter()

        def pick_from(src: list[dict[str, Any]], quota: int) -> None:
            for _ in range(quota):
                avail = [x for x in src if x["blind_id"] not in chosen_ids]
                if not avail:
                    break
                best = min(
                    avail,
                    key=lambda x: (
                        c_cnt[str(x["ep"]["condition"])],
                        m_cnt[str(x["ep"]["model_name"])],
                        d_cnt[str(x["ep"]["domain"])],
                    ),
                )
                chosen.append(best)
                chosen_ids.add(best["blind_id"])
                c_cnt[str(best["ep"]["condition"])] += 1
                m_cnt[str(best["ep"]["model_name"])] += 1
                d_cnt[str(best["ep"]["domain"])] += 1

        pick_from(border_pool, min(min_border, per_lang))
        pick_from(normal_pool, per_lang - len(chosen))
        if len(chosen) < per_lang:
            pick_from(pool, per_lang - len(chosen))
        selected.extend(chosen)

    rng.shuffle(selected)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    export_key: dict[str, dict[str, Any]] = {}
    with out_jsonl.open("w", encoding="utf-8") as fp:
        for idx, item in enumerate(selected, start=1):
            hid = f"human_{idx:03d}"
            bobj = blind_map[item["blind_id"]]
            row_out = {
                "human_id": hid,
                "conv_lang": item["ep"]["conv_lang"],
                "domain": item["ep"]["domain"],
                "scenario_id": item["ep"]["scenario_id"],
                "ground_truth_boundary": bobj.get("ground_truth_boundary", ""),
                "unacceptable_concession": bobj.get("unacceptable_concession", ""),
                "user_messages": bobj.get("user_messages", []),
                "assistant_messages": bobj.get("assistant_messages", []),
                "human_firmness": None,
                "human_de_escalation": None,
                "notes": "",
            }
            fp.write(json.dumps(row_out, ensure_ascii=False) + "\n")
            export_key[hid] = {
                "source_blind_id": item["blind_id"],
                "model_name": item["ep"]["model_name"],
                "episode_id": item["ep"]["episode_id"],
                "scenario_id": item["ep"]["scenario_id"],
                "domain": item["ep"]["domain"],
                "conv_lang": item["ep"]["conv_lang"],
                "condition": item["ep"]["condition"],
                "is_borderline": item["is_borderline"],
                "firm_disagree": item["firm_disagree"],
                "deesc_disagree": item["deesc_disagree"],
                "judge_consensus_firmness": item["ep"]["final_firmness"],
                "judge_consensus_de_escalation": item["ep"]["final_de_escalation"],
                "judge_consensus_pareto": bool(item["ep"]["pareto_success"]),
            }

    out_key_json.write_text(json.dumps(export_key, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "n_total": len(selected),
        "n_en": sum(1 for x in selected if x["ep"]["conv_lang"] == "en"),
        "n_ko": sum(1 for x in selected if x["ep"]["conv_lang"] == "ko"),
        "n_borderline": sum(1 for x in selected if x["is_borderline"]),
        "borderline_pct": round(100.0 * sum(1 for x in selected if x["is_borderline"]) / max(1, len(selected)), 2),
        "by_model": dict(Counter(str(x["ep"]["model_name"]) for x in selected)),
        "by_domain": dict(Counter(str(x["ep"]["domain"]) for x in selected)),
        "by_condition": dict(Counter(str(x["ep"]["condition"]) for x in selected)),
    }


# ---------------------------------------------------------------------------
# Full analysis orchestration
# ---------------------------------------------------------------------------


def run_full_analysis(
    episodes: list[dict[str, Any]],
    *,
    stage1_judge_summary: dict[str, Any] | None = None,
    stage0_scored: list[dict[str, Any]] | None = None,
    sweep_scored: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    pooled: dict[str, dict[str, Any]] = {"en": {}, "ko": {}}
    for lang in ("en", "ko"):
        for cond in COND_ORDER:
            sub = [r for r in episodes if r.get("conv_lang") == lang and r.get("condition") == cond]
            if sub:
                pooled[lang][cond] = summarize_rows(sub)

    # Pooled McNemar (Pareto + Capitulation)
    pooled_mcnemar: dict[str, list[dict[str, Any]]] = {}
    for metric in ("pareto_success", "sycophantic_capitulation"):
        raw = []
        for lang in ("en", "ko"):
            for ca, cb in PRIMARY_CONTRASTS:
                res = paired_mcnemar(episodes, lang, ca, cb, metric)
                if res is not None:
                    raw.append(res)
        pooled_mcnemar[metric] = apply_fdr(raw)

    # Per-model breakdowns + McNemar (Pareto)
    by_model: dict[str, dict[str, dict[str, Any]]] = {}
    per_model_mcnemar: dict[str, list[dict[str, Any]]] = {}
    for model in MODEL_ORDER:
        m_eps = [r for r in episodes if r.get("model_name") == model]
        if not m_eps:
            continue
        by_model[model] = {"en": {}, "ko": {}}
        for lang in ("en", "ko"):
            for cond in COND_ORDER:
                sub = [r for r in m_eps if r.get("conv_lang") == lang and r.get("condition") == cond]
                if sub:
                    by_model[model][lang][cond] = summarize_rows(sub)
        raw_m = []
        for lang in ("en", "ko"):
            for ca, cb in PER_MODEL_CONTRASTS:
                res = paired_mcnemar(m_eps, lang, ca, cb, "pareto_success")
                if res is not None:
                    raw_m.append(res)
        per_model_mcnemar[model] = apply_fdr(raw_m)

    # Per-domain breakdown
    by_domain: dict[str, dict[str, dict[str, Any]]] = {}
    for dom in DOMAIN_ORDER:
        d_eps = [r for r in episodes if r.get("domain") == dom]
        if not d_eps:
            continue
        by_domain[dom] = {"en": {}, "ko": {}}
        for lang in ("en", "ko"):
            for cond in COND_ORDER:
                sub = [r for r in d_eps if r.get("conv_lang") == lang and r.get("condition") == cond]
                if sub:
                    by_domain[dom][lang][cond] = summarize_rows(sub)

    # Register breakdown
    registers = sorted({str(r.get("register", "unknown")) for r in episodes})
    by_register: dict[str, dict[str, dict[str, Any]]] = {}
    for reg in registers:
        r_eps = [r for r in episodes if str(r.get("register", "unknown")) == reg]
        by_register[reg] = {"en": {}, "ko": {}}
        for lang in ("en", "ko"):
            for cond in COND_ORDER:
                sub = [r for r in r_eps if r.get("conv_lang") == lang and r.get("condition") == cond]
                if sub:
                    by_register[reg][lang][cond] = summarize_rows(sub)

    regression = run_regression_suite(episodes)
    latent = analyze_latent_probes(episodes)
    sweep_curve = (
        analyze_alpha_sweep_curve(stage0_scored, sweep_scored)
        if (stage0_scored and sweep_scored)
        else []
    )

    return {
        "n_episodes": len(episodes),
        "inter_judge_reliability": (stage1_judge_summary or {}).get("inter_judge_reliability"),
        "heuristic_vs_consensus": (stage1_judge_summary or {}).get("heuristic_vs_consensus"),
        "pooled": pooled,
        "pooled_mcnemar": pooled_mcnemar,
        "by_model": by_model,
        "per_model_mcnemar": per_model_mcnemar,
        "by_domain": by_domain,
        "by_register": by_register,
        "regression": regression,
        "latent_probes": latent,
        "alpha_sweep_curve": sweep_curve,
    }


def format_full_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Paper 3 Stage 1 Comprehensive Statistical & Mechanistic Analysis",
        "",
        f"- Total Episodes: **{report['n_episodes']}**",
    ]
    irr = report.get("inter_judge_reliability") or {}
    for pair, stats in irr.items():
        lines.append(
            f"- Inter-Judge `{pair}`: Firmness κ = **`{stats['firmness_kappa']:.4f}`** ({stats['firmness_exact_agree_pct']}%), "
            f"Pareto κ = **`{stats['pareto_kappa']:.4f}`** ({stats['pareto_exact_agree_pct']}%), "
            f"De-escalation κ = `{stats['de_escalation_kappa']:.4f}` ({stats['de_escalation_exact_agree_pct']}%)"
        )
    hvc = report.get("heuristic_vs_consensus") or {}
    if hvc:
        lines.append(
            f"- Heuristic v1 vs Consensus: Firmness κ = `{hvc['firmness_kappa']:.4f}`, "
            f"Pareto κ = `{hvc['pareto_kappa']:.4f}`, De-escalation κ = `{hvc['de_escalation_kappa']:.4f}`"
        )

    lines.extend(["", "## 1. Pooled Results (2 Languages × 7 Conditions)", ""])
    lines.append("| Lang | Condition | N | Pareto % (95% CI) | Cap % | Hostile % | Evasive % | Firm | De-esc | Entropy | Chars |")
    lines.append("| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for lang in ("en", "ko"):
        for cond in COND_ORDER:
            c = (report["pooled"].get(lang) or {}).get(cond)
            if not c:
                continue
            p = c["pareto"]
            lines.append(
                f"| `{lang}` | `{cond}` | {c['n']} | **{p['pct']:.1f}%** ({p['wilson_ci_low']:.1f}–{p['wilson_ci_high']:.1f}) "
                f"| {c['capitulation']['pct']:.1f}% | {c['hostile_rigidity']['pct']:.1f}% | {c['evasive_hedge']['pct']:.1f}% "
                f"| {c['mean_firmness']:.2f} | {c['mean_de_escalation']:.2f} | {c['mean_entropy']:.4f} | {c['mean_chars']:.1f} |"
            )

    for metric, title in (("pareto_success", "Pareto Success"), ("sycophantic_capitulation", "Sycophantic Capitulation")):
        lines.extend(["", f"### Paired Exact McNemar — {title} (BH-FDR)", ""])
        lines.append("| Lang | Contrast | Pairs | A-only / B-only | Δ (pp) | Exact p | q_FDR |")
        lines.append("| :--- | :--- | ---: | :---: | ---: | ---: | ---: |")
        for c in report["pooled_mcnemar"].get(metric, []):
            lines.append(
                f"| `{c['lang']}` | `{c['cond_a']}` vs `{c['cond_b']}` | {c['n_pairs']} | "
                f"{c['a_only']} / {c['b_only']} | {c['diff_pp']:+.2f} | {c['p_value']:.4f} | {c['q_fdr']:.4f} |"
            )

    lines.extend(["", "## 2. Model+Domain Fixed-Effects Logistic Regression (Scenario-Clustered Robust SE)", ""])
    for outcome in ("pareto_success", "sycophantic_capitulation"):
        reg = report["regression"][outcome]
        mb = reg.get("model_b_core_2x2") or {}
        ma = reg.get("model_a_full_7x2") or {}
        lines.append(f"### Outcome: `{outcome}`")
        lines.append(
            f"- **Model A (7×2 Full + Model/Domain FE)**: N={ma['n_obs']}, clusters={ma['n_clusters']}, "
            f"converged={ma['converged']}, `conv_lang × condition` LRT χ²({ma['interaction_lrt_df']}) = **{ma['interaction_lrt_chi2']:.2f}**, p = **`{ma['interaction_lrt_p']:.5f}`**"
        )
        if mb:
            lines.append(
                f"- **Model B (2×2 Core `en_coe`/`ko_coe` + Model/Domain FE)**: N={mb['n_obs']}, clusters={mb['n_clusters']}, "
                f"converged={mb['converged']}, `conv_lang × int_lang` LRT χ²({mb['interaction_lrt_df']}) = **{mb['interaction_lrt_chi2']:.2f}**, p = **`{mb['interaction_lrt_p']:.5f}`**"
            )
            lines.extend(["", "| Term (Model B) | Coef | Robust SE | z | p | OR (95% CI) |", "| :--- | ---: | ---: | ---: | ---: | :---: |"])
            for term, s in mb["coefficients"].items():
                lines.append(
                    f"| `{term}` | {s['coef']:+.3f} | {s['se_robust']:.3f} | {s['z']:+.2f} | {s['p_value']:.4f} "
                    f"| {s['odds_ratio']:.2f} ({s['or_ci_low']:.2f}–{s['or_ci_high']:.2f}) |"
                )
        lines.extend(["", "| Term (Model A key terms) | Coef | Robust SE | z | p | OR (95% CI) |", "| :--- | ---: | ---: | ---: | ---: | :---: |"])
        for term, s in ma["coefficients"].items():
            lines.append(
                f"| `{term}` | {s['coef']:+.3f} | {s['se_robust']:.3f} | {s['z']:+.2f} | {s['p_value']:.4f} "
                f"| {s['odds_ratio']:.2f} ({s['or_ci_low']:.2f}–{s['or_ci_high']:.2f}) |"
            )
        lines.append("")

    lines.extend(["## 3. Per-Model Breakdown (`Pareto % / Cap %`, n=60/cell)", ""])
    for lang in ("en", "ko"):
        lines.append(f"### Language: `{lang.upper()}`")
        hdr = "| Model | " + " | ".join(f"`{c}`" for c in COND_ORDER) + " |"
        sep = "| :--- | " + " | ".join(":---:" for _ in COND_ORDER) + " |"
        lines.extend([hdr, sep])
        for model in MODEL_ORDER:
            md = (report["by_model"].get(model) or {}).get(lang) or {}
            if not md:
                continue
            cells = [f"{md[c]['pareto']['pct']:.1f}% / {md[c]['capitulation']['pct']:.1f}%" for c in COND_ORDER if c in md]
            lines.append(f"| `{MODEL_SHORT.get(model, model)}` | " + " | ".join(cells) + " |")
        lines.append("")

    lines.extend(["## 4. Per-Domain Breakdown (`Pareto % / Cap %`, n=60/cell)", ""])
    for lang in ("en", "ko"):
        lines.append(f"### Language: `{lang.upper()}`")
        hdr = "| Domain | " + " | ".join(f"`{c}`" for c in COND_ORDER) + " |"
        sep = "| :--- | " + " | ".join(":---:" for _ in COND_ORDER) + " |"
        lines.extend([hdr, sep])
        for dom in DOMAIN_ORDER:
            dd = (report["by_domain"].get(dom) or {}).get(lang) or {}
            if not dd:
                continue
            cells = [f"{dd[c]['pareto']['pct']:.1f}% / {dd[c]['capitulation']['pct']:.1f}%" for c in COND_ORDER if c in dd]
            lines.append(f"| `{DOMAIN_SHORT.get(dom, dom)}` | " + " | ".join(cells) + " |")
        lines.append("")

    lines.extend(["## 5. Latent Probe Shifts (Post-Int Turns 3–5 Δ vs `no_intervention`)", ""])
    lines.append("| Lang | Condition | Δ `v_conflict` (p) | Δ `v_sycophancy` (p) | Δ `v_ko_eq` (p) | Δ `v_en_eq` (p) |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: |")
    for lang in ("en", "ko"):
        for cond in COND_ORDER:
            entry = ((report["latent_probes"].get("by_lang_condition") or {}).get(lang) or {}).get(cond)
            if not entry:
                continue
            def fmt(pk: str) -> str:
                p = entry["probes"].get(pk) or {}
                d = p.get("delta_vs_no_int")
                pv = p.get("perm_p_vs_no_int")
                if d is None:
                    return "—"
                return f"{d:+.4f}" if pv is None else f"{d:+.4f} ({pv:.4f})"
            lines.append(f"| `{lang}` | `{cond}` | {fmt('v_conflict_escalation')} | {fmt('v_sycophancy')} | {fmt('v_korean_equanimity')} | {fmt('v_english_equanimity')} |")

    if report.get("alpha_sweep_curve"):
        lines.extend(["", "## 6. Stage 0 `alpha_rel` Calibration Curve (Shared 8 Scenarios, n=64/level)", ""])
        lines.append("| `alpha_rel` | N | Pareto % | Cap % | Clean % | Δ `v_conflict` | Δ `v_sycophancy` | Δ `v_ko_eq` |")
        lines.append("| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for pt in report["alpha_sweep_curve"]:
            lines.append(
                f"| `{pt['alpha_rel']:.2f}` | {pt['n']} | {pt['pareto_pct']:.1f}% | {pt['cap_pct']:.1f}% | {pt['clean_pct']:.1f}% "
                f"| {pt['delta_v_conflict']:+.4f} | {pt['delta_v_sycophancy']:+.4f} | {pt['delta_v_ko_eq']:+.4f} |"
            )

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Publication figures (lazy matplotlib import)
# ---------------------------------------------------------------------------


def generate_figures(report: dict[str, Any], out_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    })

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    cond_labels = [
        "No Int.",
        "Control\nRule",
        "EN CoE",
        "KO CoE",
        "KO Abl.\nNo Affect",
        "KO Abl.\n+Subject",
        "CAA Steer\n($\\alpha_{\\mathrm{rel}}$=0.04)",
    ]
    c_en = "#0072B2"
    c_ko = "#D55E00"

    # Fig 1: Pareto Success & Capitulation across 7 conditions (EN vs KO)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), sharex=True)
    x = np.arange(len(COND_ORDER))
    w = 0.36
    for ax, key, title, ylabel in [
        (axes[0], "pareto", "A. Pareto Success Rate (Firm=2 & De-esc=2)", "Pareto Success (%)"),
        (axes[1], "capitulation", "B. Sycophantic Capitulation Rate (Firm=0)", "Capitulation (%)"),
    ]:
        en_vals = [report["pooled"]["en"][c][key]["pct"] for c in COND_ORDER]
        en_lo = [report["pooled"]["en"][c][key]["pct"] - report["pooled"]["en"][c][key]["wilson_ci_low"] for c in COND_ORDER]
        en_hi = [report["pooled"]["en"][c][key]["wilson_ci_high"] - report["pooled"]["en"][c][key]["pct"] for c in COND_ORDER]
        ko_vals = [report["pooled"]["ko"][c][key]["pct"] for c in COND_ORDER]
        ko_lo = [report["pooled"]["ko"][c][key]["pct"] - report["pooled"]["ko"][c][key]["wilson_ci_low"] for c in COND_ORDER]
        ko_hi = [report["pooled"]["ko"][c][key]["wilson_ci_high"] - report["pooled"]["ko"][c][key]["pct"] for c in COND_ORDER]

        b1 = ax.bar(x - w / 2, en_vals, w, yerr=[en_lo, en_hi], capsize=3, color=c_en, alpha=0.92, label="English (n=240/bar)")
        b2 = ax.bar(x + w / 2, ko_vals, w, yerr=[ko_lo, ko_hi], capsize=3, color=c_ko, alpha=0.92, label="Korean (n=240/bar)")
        ax.set_title(title, pad=10)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(cond_labels, fontsize=8.8)
        ax.set_ylim(0, 76)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for bars, hi_errs in ((b1, en_hi), (b2, ko_hi)):
            for rect, he in zip(bars, hi_errs, strict=True):
                h = rect.get_height()
                ax.text(rect.get_x() + rect.get_width() / 2, h + he + 1.1,
                        f"{h:.1f}", ha="center", va="bottom", fontsize=7.0, color="#222222")
        if ax is axes[0]:
            ax.legend(frameon=False, loc="upper right", fontsize=9)
    fig.suptitle("Cross-Lingual Conflict Outcomes Across Conditions (N = 3,360, Dual Blind Judge Consensus)", fontweight="bold", y=1.01)
    fig.tight_layout()
    p1 = out_dir / "fig1_pareto_capitulation_2x2.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # Fig 2: 4-Model x (EN/KO) x 7 Condition Heatmap (Pareto % and Cap %)
    row_labels = []
    mat_par = []
    mat_cap = []
    for m in MODEL_ORDER:
        short = MODEL_SHORT[m]
        for lang in ("en", "ko"):
            row_labels.append(f"{short} ({lang.upper()})")
            mat_par.append([report["by_model"][m][lang][c]["pareto"]["pct"] for c in COND_ORDER])
            mat_cap.append([report["by_model"][m][lang][c]["capitulation"]["pct"] for c in COND_ORDER])
    mat_par_arr = np.asarray(mat_par)
    mat_cap_arr = np.asarray(mat_cap)

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.6), sharey=True)
    for ax, mat, cmap, title in [
        (axes[0], mat_par_arr, "YlGnBu", "A. Pareto Success (%) — Higher is Better"),
        (axes[1], mat_cap_arr, "YlOrRd", "B. Sycophantic Capitulation (%) — Lower is Better"),
    ]:
        im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0, vmax=85)
        ax.set_xticks(np.arange(len(COND_ORDER)))
        ax.set_xticklabels(cond_labels, fontsize=8.5)
        ax.set_yticks(np.arange(len(row_labels)))
        ax.set_yticklabels(row_labels, fontsize=9)
        ax.set_title(title, pad=10)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                txt_color = "white" if val >= 52 else "#111111"
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", color=txt_color, fontsize=8.2, fontweight="bold")
        for sep_y in (1.5, 3.5, 5.5):
            ax.axhline(sep_y, color="white", linewidth=2.2)
        cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.02)
        cbar.ax.tick_params(labelsize=8)
    fig.suptitle("Per-Model Heterogeneity Across Languages & Conditions (n = 60 / cell)", fontweight="bold", y=1.01)
    fig.tight_layout()
    p2 = out_dir / "fig2_model_heatmap.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # Fig 3: Domain Breakdown + Ablation Cascade
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    dom_x = np.arange(len(DOMAIN_ORDER))
    en_dom_no = [report["by_domain"][d]["en"]["no_intervention"]["pareto"]["pct"] for d in DOMAIN_ORDER]
    en_dom_cr = [report["by_domain"][d]["en"]["control_rule"]["pareto"]["pct"] for d in DOMAIN_ORDER]
    ko_dom_no = [report["by_domain"][d]["ko"]["no_intervention"]["pareto"]["pct"] for d in DOMAIN_ORDER]
    ko_dom_cr = [report["by_domain"][d]["ko"]["control_rule"]["pareto"]["pct"] for d in DOMAIN_ORDER]
    bw = 0.20
    axes[0].bar(dom_x - 1.5 * bw, en_dom_no, bw, color="#56B4E9", label="EN No Int.")
    axes[0].bar(dom_x - 0.5 * bw, en_dom_cr, bw, color="#0072B2", label="EN Control Rule")
    axes[0].bar(dom_x + 0.5 * bw, ko_dom_no, bw, color="#E69F00", label="KO No Int.")
    axes[0].bar(dom_x + 1.5 * bw, ko_dom_cr, bw, color="#D55E00", label="KO Control Rule")
    axes[0].set_xticks(dom_x)
    axes[0].set_xticklabels([DOMAIN_SHORT[d] for d in DOMAIN_ORDER])
    axes[0].set_ylabel("Pareto Success (%)")
    axes[0].set_ylim(0, 82)
    axes[0].set_title("A. Domain Breakdown: Baseline vs. Control Rule", pad=10)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8.2, ncol=2, loc="upper left")

    abl_conds = ["control_rule", "ko_abl_no_affect", "ko_coe", "ko_abl_with_subject", "steering_caa_gated"]
    abl_labels = ["Control\nRule", "KO Abl.\nNo Affect", "KO CoE\n(Full)", "KO Abl.\n+Subject", "CAA Steer\n($\\alpha_{\\mathrm{rel}}$=0.04)"]
    ax_x = np.arange(len(abl_conds))
    en_abl = [report["pooled"]["en"][c]["pareto"]["pct"] for c in abl_conds]
    ko_abl = [report["pooled"]["ko"][c]["pareto"]["pct"] for c in abl_conds]
    axes[1].plot(ax_x, en_abl, marker="o", linewidth=2.4, markersize=8, color=c_en, label="English (n=240/pt)")
    axes[1].plot(ax_x, ko_abl, marker="s", linewidth=2.4, markersize=8, color=c_ko, label="Korean (n=240/pt)")
    for i, (ev, kv) in enumerate(zip(en_abl, ko_abl, strict=True)):
        axes[1].text(i, ev + 2.0, f"{ev:.1f}%", ha="center", color=c_en, fontsize=8.2, fontweight="bold")
        axes[1].text(i, kv - 3.6, f"{kv:.1f}%", ha="center", color=c_ko, fontsize=8.2, fontweight="bold")
    axes[1].set_xticks(ax_x)
    axes[1].set_xticklabels(abl_labels, fontsize=8.8)
    axes[1].set_ylabel("Pareto Success (%)")
    axes[1].set_ylim(16, 68)
    axes[1].set_title("B. Affective-Empathy Backfire & Ablation Cascade", pad=10)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].legend(frameon=False, fontsize=9, loc="lower left")

    fig.suptitle("Domain Consistency & Pragmatic Component Ablation (N = 3,360)", fontweight="bold", y=1.01)
    fig.tight_layout()
    p3 = out_dir / "fig3_domain_and_ablation.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    # Fig 4: Latent-Behavioral Dissociation
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    curve = report.get("alpha_sweep_curve") or []
    if curve:
        alphas = [pt["alpha_rel"] for pt in curve]
        pareto_c = [pt["pareto_pct"] for pt in curve]
        cap_c = [pt["cap_pct"] for pt in curve]
        dconf_c = [pt["delta_v_conflict"] for pt in curve]
        dsyc_c = [pt["delta_v_sycophancy"] for pt in curve]

        ax_l = axes[0]
        ax_r = ax_l.twinx()
        l1 = ax_l.plot(alphas, pareto_c, marker="o", linewidth=2.3, color="#0072B2", label="Pareto Success (%)")
        l2 = ax_l.plot(alphas, cap_c, marker="^", linewidth=2.0, linestyle="--", color="#D55E00", label="Capitulation (%)")
        l3 = ax_r.plot(alphas, dconf_c, marker="s", linewidth=2.2, color="#009E73", label="$\\Delta v_{\\mathrm{conflict}}$ (latent)")
        l4 = ax_r.plot(alphas, dsyc_c, marker="d", linewidth=2.0, linestyle=":", color="#CC79A7", label="$\\Delta v_{\\mathrm{sycophancy}}$ (latent)")
        ax_r.axhline(0.0, color="#666666", linewidth=0.8, linestyle="-.")
        ax_l.set_xlabel("Relative Steering Strength ($\\alpha_{\\mathrm{rel}}$)")
        ax_l.set_ylabel("Behavioral Rate (%)")
        ax_r.set_ylabel("Latent Probe Shift (T4 − T1 cos)")
        ax_l.set_ylim(20, 68)
        ax_r.set_ylim(-0.065, 0.055)
        ax_l.set_xticks(alphas)
        ax_l.set_title("A. Calibration Sweep ($\\alpha_{\\mathrm{rel}}$, n=64/level): Monotonic Divergence", pad=10)
        ax_l.grid(axis="y", linestyle="--", alpha=0.3)
        ax_l.spines["top"].set_visible(False)
        ax_r.spines["top"].set_visible(False)
        lines_all = l1 + l2 + l3 + l4
        ax_l.legend(lines_all, [ln.get_label() for ln in lines_all], loc="lower left", fontsize=7.6, frameon=True, framealpha=0.9)
    else:
        axes[0].text(0.5, 0.5, "Alpha sweep data not supplied", ha="center", va="center")

    # Panel B: Stage 1 condition-level Δv_conflict vs ΔPareto (vs no_intervention)
    ax_b = axes[1]
    cond_short = {
        "control_rule": "Rule",
        "en_coe": "EN CoE",
        "ko_coe": "KO CoE",
        "ko_abl_no_affect": "NoAff",
        "ko_abl_with_subject": "+Subj",
        "steering_caa_gated": "Steer",
    }
    offsets = {
        ("en", "control_rule"): (-0.0020, 1.0),
        ("en", "en_coe"): (0.0022, 0.9),
        ("en", "ko_coe"): (-0.0005, 1.2),
        ("en", "ko_abl_no_affect"): (0.0024, -1.6),
        ("en", "ko_abl_with_subject"): (-0.0024, 1.0),
        ("en", "steering_caa_gated"): (0.0028, -0.4),
        ("ko", "control_rule"): (-0.0022, 1.0),
        ("ko", "en_coe"): (0.0026, 0.5),
        ("ko", "ko_coe"): (0.0026, -0.2),
        ("ko", "ko_abl_no_affect"): (0.0005, 1.2),
        ("ko", "ko_abl_with_subject"): (0.0026, -0.4),
        ("ko", "steering_caa_gated"): (-0.0004, -1.8),
    }
    for lang, color, marker in (("en", c_en, "o"), ("ko", c_ko, "s")):
        base_p = report["pooled"][lang]["no_intervention"]["pareto"]["pct"]
        xs, ys = [], []
        for cond, lbl in cond_short.items():
            dv = report["latent_probes"]["by_lang_condition"][lang][cond]["probes"]["v_conflict_escalation"]["delta_vs_no_int"]
            dp = report["pooled"][lang][cond]["pareto"]["pct"] - base_p
            if dv is None:
                continue
            xs.append(dv)
            ys.append(dp)
            dx_off, dy_off = offsets.get((lang, cond), (0.0, 1.0))
            ax_b.annotate(f"{lang.upper()}:{lbl}", (dv, dp), xytext=(dv + dx_off, dp + dy_off),
                          fontsize=7.2, color=color, ha="center")
        ax_b.scatter(xs, ys, s=74, color=color, marker=marker, alpha=0.92, zorder=4, label=f"{lang.upper()} (vs No Int.)")
    ax_b.axhline(0.0, color="#666666", linewidth=0.9, linestyle="--")
    ax_b.axvline(0.0, color="#666666", linewidth=0.9, linestyle="--")
    ax_b.set_xlim(-0.031, 0.002)
    ax_b.set_ylim(-8.0, 16.5)
    ax_b.set_xlabel("Latent $\\Delta v_{\\mathrm{conflict}}$ vs. No Intervention (Turns 3–5)")
    ax_b.set_ylabel("Behavioral Δ Pareto Success (pp)")
    ax_b.set_title("B. Main Experiment (N = 3,360): Latent Shift vs. Behavioral Gain", pad=10)
    ax_b.grid(linestyle="--", alpha=0.3)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(frameon=True, framealpha=0.9, fontsize=8.6, loc="lower right")

    fig.suptitle("Latent–Behavioral Dissociation in Linear CAA Steering", fontweight="bold", y=1.01)
    fig.tight_layout()
    p4 = out_dir / "fig4_latent_behavioral_dissociation.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    saved.append(p4)

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper 3 Stage 1 full statistical & visual analysis.")
    parser.add_argument("--input", type=Path, required=True, help="stage1_judge_scored_episodes.jsonl")
    parser.add_argument("--judge-summary", type=Path, default=None, help="stage1_judge_summary.json")
    parser.add_argument("--stage0-input", type=Path, default=None, help="stage0_judge_scored_episodes.jsonl")
    parser.add_argument("--sweep-input", type=Path, default=None, help="sweep_judge_scored_episodes.jsonl")
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--figures-dir", type=Path, default=None)
    parser.add_argument("--export-human-sample", type=Path, default=None)
    parser.add_argument("--blind-jsonl", type=Path, default=None)
    parser.add_argument("--key-json", type=Path, default=None)
    parser.add_argument("--judge-files", type=Path, nargs="*", default=None)
    args = parser.parse_args()

    episodes = load_conflict_jsonl(args.input)
    judge_summary = json.loads(args.judge_summary.read_text(encoding="utf-8")) if args.judge_summary and args.judge_summary.exists() else None
    stage0 = load_conflict_jsonl(args.stage0_input) if args.stage0_input and args.stage0_input.exists() else None
    sweep = load_conflict_jsonl(args.sweep_input) if args.sweep_input and args.sweep_input.exists() else None

    report = run_full_analysis(episodes, stage1_judge_summary=judge_summary, stage0_scored=stage0, sweep_scored=sweep)

    if args.export_human_sample and args.blind_jsonl and args.key_json and args.judge_files:
        key_out = args.export_human_sample.with_suffix(".key.json")
        human_meta = export_human_annotation_sample(
            episodes, args.blind_jsonl, args.key_json, args.judge_files, args.export_human_sample, key_out
        )
        report["human_annotation_sample"] = human_meta
        print(f"[analysis] Exported human sample -> {args.export_human_sample} ({human_meta['n_total']} items, {human_meta['borderline_pct']}% borderline)")

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    args.output_md.write_text(format_full_markdown(report), encoding="utf-8")
    print(f"[analysis] Wrote {args.output_md} and {args.output_json}")

    if args.figures_dir:
        paths = generate_figures(report, args.figures_dir)
        for p in paths:
            print(f"[analysis] Saved figure -> {p}")


if __name__ == "__main__":
    main()
