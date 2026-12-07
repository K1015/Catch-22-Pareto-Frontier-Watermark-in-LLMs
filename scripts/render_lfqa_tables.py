#!/usr/bin/env python3
"""Render the LFQA result tables (Llama-2-7B and Mistral-7B) with the Hybrid row.

Reads <results>/{llama2,mistral7b}_entropy_strata/{low,high}/<method>/evaluations/*.json and
the Hybrid reports written by scripts/run_hybrid_experiment.sh. Writes Markdown and LaTeX.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONDS = ["none", "dipper", "opt", "wm-removal", "synonym", "backtranslation"]
COND_LABEL = {"none": "No attack", "dipper": "DIPPER", "opt": "OPT-2.7B", "wm-removal": "WM-removal",
              "synonym": "Synonym", "backtranslation": "Back-trans."}
METHODS = [("kgw", "KGW", "B"), ("unigram", "Unigram", "B"), ("hcw", "HCW", "F"), ("simplexwater", "SimplexWater", "F"),
           ("pmark", "PMark", "S"), ("cgw", "CGW", "D")]
ARMS = [("llama2", "low", "llama2_entropy_strata/low", "llama2_low"),
        ("llama2", "high", "llama2_entropy_strata/high", "llama2_high"),
        ("mistral", "low", "mistral7b_entropy_strata/low", "mistral_low"),
        ("mistral", "high", "mistral7b_entropy_strata/high", "mistral_high")]
MODEL_LABEL = {"llama2": "Llama-2-7B", "mistral": "Mistral-7B"}
SHORT = {"kgw": "KGW", "unigram": "Unigram", "hcw": "HCW", "simplexwater": "SimplexWater", "pmark": "PMark",
         "cgw": "CGW", "dipmark": "DiPMark", "heavywater": "HeavyWater", "semstamp": "SemStamp", "simmark": "SimMark"}
ABBREV = {"kgw": "K", "unigram": "U", "hcw": "H", "simplexwater": "SW", "pmark": "P", "cgw": "C"}


def prob(x, nd):
    """Probability-like value with the leading zero dropped (.976, 1.000)."""
    if x is None:
        return "--"
    s = f"{x:.{nd}f}"
    return s[1:] if s.startswith("0.") else s


def f3(x):
    return prob(x, 3)


def f2(x):
    return prob(x, 2)


def fz(x):
    return "--" if x is None else f"{x:.1f}"


def load(tree: Path, method: str, cond: str):
    p = tree / method / "evaluations" / f"{cond}.json"
    return json.loads(p.read_text()) if p.exists() else None


def cell(ev):
    if not ev:
        return "--"
    s = f"{f3(ev['auroc'])} / {f2(ev['tpr_at_1_fpr'])} / {fz(ev['table_keyless_z'])}"
    if ev.get("auroc_bootstrap_ci_lower") is not None:
        s += f" <br><sub>[{f3(ev['auroc_bootstrap_ci_lower'])}, {f3(ev['auroc_bootstrap_ci_upper'])}]</sub>"
    return s


def hybrid_report(hdir: Path, arm: str):
    p = hdir / arm / "paper_rule.json"
    return json.loads(p.read_text()) if p.exists() else None


def hybrid_cell(rep, cond):
    h = ((rep or {}).get("conditions", {}).get(cond) or {}).get("hybrid")
    if not h:
        return "--"
    return f"{SHORT.get(h['scheme'], h['scheme'])} {f3(h['auroc'])} / {f2(h['tpr_at_1_fpr'])} / {fz(h['keyless_z'])}"


def render_md(results: Path, hdir: Path) -> str:
    md = ["# LFQA results: Llama-2-7B and Mistral-7B\n",
          "Cells: **AUROC / TPR@1%FPR / keyless z**, with the AUROC 95% paired-bootstrap interval in brackets "
          "(2000 resamples over prompts). Each cell compares 150 watermarked with 150 unwatermarked completions "
          "of the same prompts.\n",
          "**Prompts.** The prompt sets are drawn from LFQA (Krishna et al., 2023), using the 487 LFQA prompts in "
          "`data/LFQA_v2/reserve.jsonl`. For each model, the prompts are ranked by the next-token entropy of the "
          "base model's unwatermarked completion; the 150 lowest-entropy prompts form the low-entropy set and the "
          "150 highest the high-entropy set (`data/LFQA_entropy*/`, `scripts/select_entropy_strata.py`). The sets "
          "are fixed before any watermarked text is generated. Attacks use the frozen attack profiles in "
          "`experiments/attack_profiles/`.\n",
          "**Keyless z-test.** As described in the paper's appendix (Detectability metrics), the keyless detector "
          "tests the deviation of observed token statistics from their expected values under the null. A unigram "
          "model p̂ (add-one smoothing) is fitted on the unwatermarked completions of the same prompts; each text "
          "has mean surprisal s(x) = −(1/|x|) Σ log p̂(x_t); with μ₀, σ₀ the mean and standard deviation of s over "
          "the unwatermarked completions, z = (mean_i s(y_i) − μ₀)/(σ₀/√N) over the N watermarked texts of the "
          "condition (`common/evaluate_outputs.py`, metric `legacy-unigram`).\n",
          "**Hybrid.** The selection rule of Section 4 (`common/paper_hybrid_rule.py`): the family is chosen from "
          "the measured edit rate ε̂ and semantic flip rate ε̂_s by Definition 4.1 with the criterion of eq. (6), "
          "and the scheme within the family by the appendix score S = AUC + 1/(1 + max(z, 0)), computed on rows "
          "0–74. The cell shows the selected scheme and its metrics.\n"]
    for model in ("llama2", "mistral"):
        for _, arm_name, sub, arm_key in [a for a in ARMS if a[0] == model]:
            tree = results / sub
            eps = {c: (load(tree, "unigram", c) or {}).get("negative_mean_edit_rate") for c in CONDS}
            md.append(f"\n## {MODEL_LABEL[model]}, LFQA {arm_name}-entropy set\n")
            md.append("Measured edit rate ε̂: " + ", ".join(
                f"{COND_LABEL[c]} {eps[c]:.3f}" for c in CONDS if c != "none" and eps[c] is not None) + ".\n")
            md.append("| Method | " + " | ".join(COND_LABEL[c] for c in CONDS) + " |")
            md.append("|---|" + "---|" * len(CONDS))
            for m, label, fam in METHODS:
                if (tree / m / "evaluations").is_dir():
                    md.append(f"| {label}<sup>{fam}</sup> | " + " | ".join(cell(load(tree, m, c)) for c in CONDS) + " |")
            rep = hybrid_report(hdir, arm_key)
            md.append("| **Hybrid**⋆ | " + " | ".join(hybrid_cell(rep, c) for c in CONDS) + " |")
    md.append("\nSuperscripts: B biased, F bias-free, S semantic, D distribution-preserving, ⋆ Hybrid.\n")
    return "\n".join(md) + "\n"


def latex_table(model, arm_name, tree, hdir, arm_key) -> str:
    eps = {c: (load(tree, "unigram", c) or {}).get("negative_mean_edit_rate") for c in CONDS}

    def lc(auroc, tpr, z, tag=None):
        head = f3(auroc) + (f"$^{{\\text{{{tag}}}}}$" if tag else "")
        return f"{head} & {f2(tpr)} & {fz(z)}"

    lines = [r"\begin{table*}[t]", r"\centering\small\setlength{\tabcolsep}{2.5pt}",
             rf"\caption{{{MODEL_LABEL[model]}, LFQA {arm_name}-entropy prompt set ($n=150$ per class). "
             r"AUC, TPR at 1\% FPR, and keyless $z$. Hybrid$^\star$: selection rule of Section~4; superscript = "
             r"selected scheme (C CGW, K KGW, U Unigram, H HCW, SW SimplexWater, P PMark).}",
             r"\begin{tabular}{l" + "ccc" * len(CONDS) + "}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{COND_LABEL[c]}"
                                + (rf" ($\hat\varepsilon={eps[c]:.2f}$)" if c != "none" and eps[c] else "") + "}"
                                for c in CONDS) + r" \\",
             "Method & " + " & ".join(["AUC & TPR & $z$"] * len(CONDS)) + r" \\", r"\midrule"]
    for m, label, fam in METHODS:
        if (tree / m / "evaluations").is_dir():
            cells = []
            for c in CONDS:
                ev = load(tree, m, c)
                cells.append(lc(ev["auroc"], ev["tpr_at_1_fpr"], ev["table_keyless_z"]) if ev else r"\multicolumn{3}{c}{--}")
            lines.append(f"{label}$^{{\\text{{{fam}}}}}$ & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    rep = hybrid_report(hdir, arm_key)
    cells = []
    for c in CONDS:
        h = ((rep or {}).get("conditions", {}).get(c) or {}).get("hybrid")
        cells.append(lc(h["auroc"], h["tpr_at_1_fpr"], h["keyless_z"], ABBREV.get(h["scheme"], h["scheme"]))
                     if h else r"\multicolumn{3}{c}{--}")
    lines.append(r"\textbf{Hybrid}$^\star$ & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines)


def render_hybrid_md(hdir: Path) -> str:
    md = ["# Hybrid selection on the LFQA prompt sets\n",
          "Rule: Section 4 of the paper, `common/paper_hybrid_rule.py`. Stage 1 chooses the family: "
          "distribution-preserving when Pr[X < t] <= beta for X ~ Binomial(K, 1 - eps) (K = T, t = 0.9 K); otherwise "
          "D_req^tok = log2(1/beta)/(T(1-eps)^2) and D_req^sem = log2(1/beta)/(T_s(1-2 eps_s)^2) are computed and the "
          "semantic family is chosen when (1-2 eps_s)^2/(1-eps)^2 > T_s/T (eq. 6). Stage 2 chooses the scheme within "
          "the family by S = AUC + 1/(1 + max(z, 0)) on rows 0-74. beta = 0.01.\n",
          "Inputs: eps = token edit rate of the attacked unwatermarked texts; eps_s = Appendix G.4 flip rate of the "
          "PMark sentence evidence bits (unaligned sentences counted as changed); T = tokens scored by the token-level "
          "verifier; T_s = sentences scored by the semantic verifier.\n"]
    for model in ("llama2", "mistral"):
        for _, arm_name, _, arm_key in [a for a in ARMS if a[0] == model]:
            rep = hybrid_report(hdir, arm_key)
            if not rep:
                continue
            md.append(f"\n## {MODEL_LABEL[model]}, LFQA {arm_name}-entropy set\n")
            md.append("| Condition | eps | eps_s | T | T_s | (1-2eps_s)^2/(1-eps)^2 | T_s/T | Family | Scheme | AUROC | TPR@1% | z |")
            md.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
            for c in CONDS:
                rec = rep["conditions"].get(c)
                if not rec:
                    continue
                s1, h, e = rec["stage1"], rec.get("hybrid") or {}, rec["edit"]
                ratio = s1.get("retention_ratio")
                unit = s1.get("unit_ratio_Ts_over_T")
                fam = {"dp": "distribution-preserving", "token": "token-level", "semantic": "semantic"}.get(s1["family"], "--")
                md.append(f"| {COND_LABEL[c]} | {rec['eps_used']:.3f} | {rec['eps_s_used']:.3f} | {e['T']:.0f} | {e['T_s']:.1f} | "
                          f"{'--' if ratio is None else f'{ratio:.2f}'} | {'--' if unit is None else f'{unit:.3f}'} | {fam} | "
                          f"{SHORT.get(h.get('scheme'), h.get('scheme'))} | {f3(h.get('auroc'))} | {f2(h.get('tpr_at_1_fpr'))} | {fz(h.get('keyless_z'))} |")
    return "\n".join(md) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="artifacts/results")
    ap.add_argument("--hybrid-dir", default=None, help="default: <results>/hybrid_paper_rule")
    ap.add_argument("--out-md", default="reports/lfqa_tables.md")
    ap.add_argument("--out-tex", default="reports/lfqa_tables.tex")
    ap.add_argument("--out-hybrid", default="reports/hybrid_selection.md")
    args = ap.parse_args()
    results = Path(args.results)
    hdir = Path(args.hybrid_dir) if args.hybrid_dir else results / "hybrid_paper_rule"
    Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_md).write_text(render_md(results, hdir))
    tex = [latex_table(model, arm_name, results / sub, hdir, key) for model, arm_name, sub, key in ARMS]
    Path(args.out_tex).write_text("\n\n".join(tex) + "\n")
    Path(args.out_hybrid).write_text(render_hybrid_md(hdir))
    print(f"wrote {args.out_md}, {args.out_tex} and {args.out_hybrid}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
