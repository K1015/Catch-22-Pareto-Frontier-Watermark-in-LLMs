#!/usr/bin/env python3
"""Hybrid watermark selection rule of the paper (Section 4, Definition 4.1).

Stage 1, family selection:

  (i)   Distribution-preserving (DP) if a DP watermark with K marked positions meets
        Pr[X < t] <= beta for X ~ Binomial(K, 1 - eps). K = T (every token is marked)
        and t = ceil(survival_fraction * K).
  (ii)  Otherwise compute
            D_req^tok = log2(1/beta) / (T   * (1 - eps)^2)            (eq. 1)
            D_req^sem = log2(1/beta) / (T_s * (1 - 2*eps_s)^2)        (eq. 2)
        and compare each with its stealth cap D_stealth = 2 tau^2 / (M ln 2) (eqs. 3-4).
  (iii) If both families are feasible, select semantic watermarking when
            (1 - 2 eps_s)^2 / (1 - eps)^2 > T_s / T                  (eq. 6),
        i.e. when the semantic channel retains a larger fraction of its capacity than
        the token-level channel, adjusted for unit counts; token-level otherwise.
  (iv)  If only one family is feasible, select it.  (v) D_0 := D_req of that family.

Stage 2, scheme within the family (appendix, second stage of the Hybrid):
  S(m, eps_hat) = AUC(m, eps_hat) + 1 / (1 + max(z(m, eps_hat), 0)),
  with z the keyless z-score of the scheme in that condition. By default S is computed
  on a calibration half (sample_index < split) and the selected scheme's metrics are
  reported on all rows and on the held-out half.

Estimators (Appendix G.4): eps_hat = token Levenshtein distance / max(T, T') on the
attacked unwatermarked texts; eps_s_hat = fraction of the semantic scheme's sentence
evidence bits that change after editing, with sentences that cannot be aligned
counted as changed.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TOKEN_SCHEMES = ["hcw", "dipmark", "heavywater", "simplexwater", "unigram", "kgw"]
SEMANTIC_SCHEMES = ["pmark", "semstamp", "simmark"]
DP_SCHEMES = ["cgw"]
FAMILY = {**{m: "token" for m in TOKEN_SCHEMES}, **{m: "semantic" for m in SEMANTIC_SCHEMES},
          **{m: "dp" for m in DP_SCHEMES}}
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
WORD = re.compile(r"[a-z0-9']+")


# ----------------------------------------------------------------------------- io
def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def text_of(row: dict) -> str:
    value = row.get("gen_completion")
    if isinstance(value, list):
        value = value[0] if value else ""
    return str(value or "")


def load_eval(tree: Path, method: str, cond: str) -> dict | None:
    p = tree / method / "evaluations" / f"{cond}.json"
    return json.loads(p.read_text()) if p.exists() else None


# ---------------------------------------------------------------- stage-1 inputs
def edit_stats(tree: Path, cond: str, token_ref: str, sem_ref: str) -> dict:
    """eps_hat, T, T_s and n from the attacked unwatermarked texts.

    T is the token count the token-level verifier scores; T_s is the number of sentences
    the semantic verifier scores on the same texts, or a regex sentence split when the
    semantic scheme is not present.
    """
    ev = load_eval(tree, token_ref, cond)
    rows = read_jsonl(tree / token_ref / "scored" / cond / "negative_scored.jsonl")
    sem_neg = tree / sem_ref / "scored" / cond / "negative_scored.jsonl"
    if sem_neg.exists():
        counts = [(r.get("detection_stats") or {}).get("num_sentences") for r in read_jsonl(sem_neg)]
        counts = [c for c in counts if c]
        T_s, ts_src = float(np.mean(counts)), f"{sem_ref} verifier sentence count on attacked unwatermarked text"
    else:
        counts = [len([s for s in SENT_SPLIT.split(text_of(r).strip()) if s.strip()]) for r in rows]
        T_s, ts_src = float(np.mean(counts)), "sentence split of attacked unwatermarked text"
    eps = 0.0 if cond == "none" else float(ev["negative_mean_edit_rate"])
    return {"eps_hat": eps, "T": float(ev["negative_mean_tokens"]), "T_s": T_s, "T_s_source": ts_src,
            "n_eps": len(rows)}


def _sentences_with_bits(row: dict) -> list[tuple[set, int]]:
    logs = (row.get("detection_stats") or {}).get("detect_logs") or []
    out = []
    for entry in logs:
        sent = str(entry.get("curr_sen") or "")
        wg = entry.get("within_green")
        if isinstance(wg, list) and wg:
            bit = int(float(np.mean([float(v) for v in wg])) >= 0.5)
        elif isinstance(wg, (int, float)):
            bit = int(float(wg) >= 0.5)
        else:
            continue
        out.append((set(WORD.findall(sent.lower())), bit))
    return out


def _align(clean: list[tuple[set, int]], edited: list[tuple[set, int]], min_sim: float) -> list[tuple[int, int]]:
    """Monotone alignment maximising total word-Jaccard similarity; pairs below min_sim are not allowed."""
    n, m = len(clean), len(edited)
    sim = [[0.0] * m for _ in range(n)]
    for i, (a, _) in enumerate(clean):
        for j, (b, _) in enumerate(edited):
            union = a | b
            sim[i][j] = (len(a & b) / len(union)) if union else 0.0
    best = [[0.0] * (m + 1) for _ in range(n + 1)]
    move = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cands = [(best[i - 1][j], 1), (best[i][j - 1], 2)]
            if sim[i - 1][j - 1] >= min_sim:
                cands.append((best[i - 1][j - 1] + sim[i - 1][j - 1], 3))
            best[i][j], move[i][j] = max(cands)
    pairs, i, j = [], n, m
    while i > 0 and j > 0:
        if move[i][j] == 3:
            pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif move[i][j] == 1:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def flip_rate(tree: Path, sem_ref: str, cond: str, min_sim: float) -> dict | None:
    """Appendix G.4 flip rate of the semantic evidence bits; unaligned sentences count as changed."""
    clean_p = tree / sem_ref / "scored" / "none" / "positive_scored.jsonl"
    edit_p = tree / sem_ref / "scored" / cond / "positive_scored.jsonl"
    if cond == "none" or not clean_p.exists() or not edit_p.exists():
        return None
    clean = {r["sample_index"]: r for r in read_jsonl(clean_p)}
    flipped = total = unaligned = 0
    for row in read_jsonl(edit_p):
        idx = row["sample_index"]
        if idx not in clean:
            continue
        a, b = _sentences_with_bits(clean[idx]), _sentences_with_bits(row)
        if not a:
            continue
        pairs = _align(a, b, min_sim)
        matched = {i for i, _ in pairs}
        total += len(a)
        unaligned += len(a) - len(matched)
        flipped += (len(a) - len(matched)) + sum(1 for i, j in pairs if a[i][1] != b[j][1])
    if total == 0:
        return None
    return {"eps_s_hat": flipped / total, "n_sentence_pairs": total, "unaligned_fraction": unaligned / total,
            "alignment_min_jaccard": min_sim}


# ------------------------------------------------------------------- stage 1 rule
def d_req_tok(beta: float, T: float, eps: float) -> float:
    r = (1.0 - eps) ** 2
    return math.log2(1.0 / beta) / (T * r) if T > 0 and r > 0 else math.inf


def d_req_sem(beta: float, T_s: float, eps_s: float) -> float:
    r = max(0.0, 1.0 - 2.0 * eps_s) ** 2
    return math.log2(1.0 / beta) / (T_s * r) if T_s > 0 and r > 0 else math.inf


def d_stealth(tau: float, M: float) -> float:
    return 2.0 * tau ** 2 / (M * math.log(2))


def select_family(eps: float, eps_s: float, T: float, T_s: float, args) -> dict:
    K = max(1, int(round(T)))
    t = int(math.ceil(args.dp_survival_fraction * K))
    dp_miss = float(stats.binom.cdf(t - 1, K, 1.0 - eps))      # Pr[X < t]
    out = {"K": K, "t": t, "dp_miss_probability": dp_miss}
    if dp_miss <= args.beta:
        out.update(family="dp", basis="(i) distribution-preserving meets Pr[X<t] <= beta")
        return out
    dt, ds = d_req_tok(args.beta, T, eps), d_req_sem(args.beta, T_s, eps_s)
    if args.tau is None:
        cap_t = cap_s = math.inf
    else:
        cap_t, cap_s = d_stealth(args.tau, args.M), d_stealth(args.tau_s, args.M_s)
    feas_t, feas_s = dt <= cap_t, ds <= cap_s
    ratio = (max(0.0, 1 - 2 * eps_s) ** 2) / max((1 - eps) ** 2, 1e-12)
    out.update(D_req_tok=dt, D_req_sem=ds, D_stealth_tok=cap_t, D_stealth_sem=cap_s,
               feasible_tok=feas_t, feasible_sem=feas_s, retention_ratio=ratio,
               unit_ratio_Ts_over_T=T_s / T if T else math.inf)
    if feas_t and feas_s:
        sem = ratio > T_s / T
        out.update(family="semantic" if sem else "token", basis="(iii) eq. (6)")
    elif feas_t or feas_s:
        out.update(family="token" if feas_t else "semantic", basis="(iv) one family feasible")
    else:
        out.update(family=None, basis="no family within the stealth caps")
    return out


# ------------------------------------------------------------------- stage 2 score
def s_score(auc: float, z: float) -> float:
    return float(auc) + 1.0 / (1.0 + max(float(z), 0.0))


class HalfMetrics:
    """AUC and keyless z on a subset of rows (stage-2 calibration split)."""

    def __init__(self, tree: Path, tokenizer_model: str | None):
        self.tree, self.tok, self.cal = tree, None, None
        if tokenizer_model:
            from common.io_utils import build_unigram_calibration
            from common.evaluate_outputs import load_tokenizer_with_fallback
            self.tok = load_tokenizer_with_fallback(tokenizer_model)
            self.cal = build_unigram_calibration(read_jsonl(tree / "vanilla" / "raw" / "clean.jsonl"), self.tok)

    def metrics(self, method: str, cond: str, keep) -> dict:
        from common.io_utils import compute_unigram_surprisal, condition_level_z
        sdir = self.tree / method / "scored" / cond
        pos = [r for r in read_jsonl(sdir / "positive_scored.jsonl") if keep(r["sample_index"])]
        neg = [r for r in read_jsonl(sdir / "negative_scored.jsonl") if keep(r["sample_index"])]
        score = lambda r: float((r.get("detection_stats") or {}).get("score", 0.0))
        y = [1] * len(pos) + [0] * len(neg)
        auc = float(roc_auc_score(y, [score(r) for r in pos] + [score(r) for r in neg]))
        z = None
        if self.tok is not None:
            s = [compute_unigram_surprisal(text_of(r), self.tok, self.cal) for r in pos]
            z = condition_level_z(s, self.cal["null_mean"], self.cal["null_std"])
        return {"auroc": auc, "keyless_z": z, "n_pos": len(pos), "n_neg": len(neg)}


class NumericHalfMetrics:
    """Recompute split metrics from text-free scores and per-row surprisal."""

    def __init__(self, numeric: dict):
        self.numeric = numeric

    def metrics(self, method: str, cond: str, keep) -> dict:
        from common.io_utils import condition_level_z
        rows = self.numeric["methods"][method][cond]
        pos = [r for r in rows["positive"] if keep(r["sample_index"])]
        neg = [r for r in rows["negative"] if keep(r["sample_index"])]
        auc = float(roc_auc_score([1] * len(pos) + [0] * len(neg),
                                  [r["score"] for r in pos] + [r["score"] for r in neg]))
        calibration = self.numeric["calibration"]
        z = condition_level_z([r["surprisal"] for r in pos],
                              calibration["null_mean"], calibration["null_std"])
        return {"auroc": auc, "keyless_z": z, "n_pos": len(pos), "n_neg": len(neg)}


def family_map(args) -> dict:
    return {m: f for m, f in FAMILY.items() if m not in args.exclude_schemes}


def select_scheme(tree: Path, family: str, cond: str, args, half: HalfMetrics | None) -> dict:
    members = [m for m, f in family_map(args).items() if f == family and load_eval(tree, m, cond)]
    scored = {}
    for m in members:
        if args.stage2 == "split":
            met = half.metrics(m, cond, lambda i: i < args.split)
            scored[m] = {"auc": met["auroc"], "z": met["keyless_z"], "S": s_score(met["auroc"], met["keyless_z"])}
        else:
            ev = load_eval(tree, m, cond)
            scored[m] = {"auc": ev["auroc"], "z": ev["table_keyless_z"], "S": s_score(ev["auroc"], ev["table_keyless_z"])}
    pick = max(scored, key=lambda m: scored[m]["S"]) if scored else None
    return {"members": scored, "selected": pick}


# --------------------------------------------------------------------------- main
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tree", required=True, help="results tree: <method>/{scored,evaluations}, vanilla/raw/clean.jsonl")
    p.add_argument("--attacks", default="none,dipper,opt,wm-removal,synonym,backtranslation")
    p.add_argument("--beta", type=float, default=0.01, help="target miss probability")
    p.add_argument("--dp-survival-fraction", type=float, default=0.9, help="t/K for the DP verifier")
    p.add_argument("--tau", type=float, default=None, help="token stealth TV cap (default: not binding)")
    p.add_argument("--tau-s", type=float, default=None, help="semantic stealth TV cap (default: --tau)")
    p.add_argument("--M", type=float, default=1.0, help="tokens pooled by the keyless observer")
    p.add_argument("--M-s", type=float, default=1.0, help="sentences pooled by the keyless observer")
    p.add_argument("--align-min-jaccard", type=float, default=0.3)
    p.add_argument("--token-ref", default="unigram", help="scheme whose attacked negatives give eps_hat, T")
    p.add_argument("--semantic-ref", default="pmark", help="semantic scheme used for eps_s and T_s")
    p.add_argument("--exclude-schemes", default="", help="comma list of schemes to leave out of every family")
    p.add_argument("--stage2", choices=["split", "in-sample"], default="split")
    p.add_argument("--split", type=int, default=75, help="calibration rows: sample_index < split")
    p.add_argument("--tokenizer-model", default=None, help="needed for --stage2 split (keyless z on the half)")
    p.add_argument("--numeric-inputs", default=None,
                   help="text-free replay inputs with per-row scores, surprisal, and measured edit rates")
    p.add_argument("--output", required=True)
    args = p.parse_args(argv)
    if args.tau_s is None:
        args.tau_s = args.tau
    args.exclude_schemes = {m.strip() for m in args.exclude_schemes.split(",") if m.strip()}
    return args


def run(args) -> dict:
    tree = Path(args.tree)
    numeric_path = getattr(args, "numeric_inputs", None)
    numeric = json.loads(Path(numeric_path).read_text()) if numeric_path else None
    if numeric is not None and numeric.get("schema") != "catch22_numeric_hybrid_v1":
        raise SystemExit("Unsupported numeric replay input format")
    half = (NumericHalfMetrics(numeric) if numeric is not None else
            HalfMetrics(tree, args.tokenizer_model)) if args.stage2 == "split" else None
    if args.stage2 == "split" and numeric is None and half.tok is None:
        raise SystemExit("--stage2 split needs --tokenizer-model")
    report = {"rule": "Definition 4.1 with the eq. (6) criterion, appendix stage-2 score",
              "tree": str(args.tree),
              "params": {k: getattr(args, k) for k in ("beta", "dp_survival_fraction", "tau", "tau_s", "M", "M_s",
                                                       "align_min_jaccard", "token_ref", "semantic_ref", "stage2",
                                                       "split")},
              "excluded_schemes": sorted(args.exclude_schemes), "conditions": {}}
    for cond in [a.strip() for a in args.attacks.split(",") if a.strip()]:
        es = (numeric["conditions"][cond]["edit"] if numeric is not None else
              edit_stats(tree, cond, args.token_ref, args.semantic_ref))
        fr = (numeric["conditions"][cond]["flip"] if numeric is not None else
              flip_rate(tree, args.semantic_ref, cond, args.align_min_jaccard))
        eps, eps_s = es["eps_hat"], (0.0 if cond == "none" or fr is None else fr["eps_s_hat"])
        fam = select_family(eps, eps_s, es["T"], es["T_s"], args)
        rec = {"edit": es, "eps_used": eps, "eps_s_used": eps_s, "eps_s_flip_rate": fr, "stage1": fam}
        if fam["family"] is not None:
            st2 = select_scheme(tree, fam["family"], cond, args, half)
            rec["stage2"] = st2
            m = st2["selected"]
            ev = load_eval(tree, m, cond)
            rec["hybrid"] = {"scheme": m, "auroc": ev["auroc"], "tpr_at_1_fpr": ev["tpr_at_1_fpr"],
                             "keyless_z": ev["table_keyless_z"],
                             "auroc_ci": [ev.get("auroc_bootstrap_ci_lower"), ev.get("auroc_bootstrap_ci_upper")]}
            if args.stage2 == "split":
                rec["hybrid"]["heldout"] = half.metrics(m, cond, lambda i: i >= args.split)
        report["conditions"][cond] = rec
    return report


def main(argv=None) -> int:
    args = parse_args(argv)
    report = run(args)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(f"{'condition':<16}{'eps':>6}{'eps_s':>7}{'family':>10}{'scheme':>14}{'AUROC':>8}{'TPR':>6}{'z':>7}")
    for cond, rec in report["conditions"].items():
        h = rec.get("hybrid") or {}
        fam = rec["stage1"]["family"] or "-"
        print(f"{cond:<16}{rec['eps_used']:>6.3f}{rec['eps_s_used']:>7.3f}{fam:>10}{str(h.get('scheme')):>14}"
              f"{h.get('auroc', float('nan')):>8.3f}{h.get('tpr_at_1_fpr', float('nan')):>6.2f}"
              f"{h.get('keyless_z', float('nan')):>7.1f}")
    print(f"report -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
