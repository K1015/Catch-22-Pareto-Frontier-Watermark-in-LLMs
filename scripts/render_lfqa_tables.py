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
    md = ["# Watermark detection results\n",
          "The tables show AUROC for each method and edit condition. "
          "The Hybrid row uses the method selected for that condition.\n",
          "See [hybrid selection results](hybrid_selection.md) for the selected methods, "
          "TPR at 1% FPR, and keyless z.\n"]
    labels = ["Clean" if condition == "none" else COND_LABEL[condition] for condition in CONDS]
    for model, arm_name, sub, arm_key in ARMS:
        table = results / sub
        md.append(f"\n## {MODEL_LABEL[model]}: {arm_name}-entropy prompts\n")
        md.append("| Method | " + " | ".join(labels) + " |")
        md.append("| --- | " + " | ".join(["---"] * len(CONDS)) + " |")
        for method, label, _ in METHODS:
            if (table / method / "evaluations").is_dir():
                values = [load(table, method, condition) for condition in CONDS]
                md.append(f"| {label} | " + " | ".join(
                    f"{ev['auroc']:.3f}" if ev else "--" for ev in values) + " |")
        report = hybrid_report(hdir, arm_key)
        values = [((report or {}).get("conditions", {}).get(condition) or {}).get("hybrid")
                  for condition in CONDS]
        md.append("| **Hybrid** | " + " | ".join(
            f"{value['auroc']:.3f}" if value else "--" for value in values) + " |")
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
    md = ["# Hybrid selection results\n",
          "Each row gives the selected watermark method and its detection metrics. "
          "TPR is measured at a 1% false-positive rate. "
          "Keyless z is the reported keyless detection statistic.\n"]
    for model, arm_name, _, arm_key in ARMS:
        report = hybrid_report(hdir, arm_key)
        if not report:
            continue
        md.append(f"\n## {MODEL_LABEL[model]}: {arm_name}-entropy prompts\n")
        md.append("| Condition | Selected method | AUROC | TPR at 1% FPR | Keyless z |")
        md.append("| --- | --- | --- | --- | --- |")
        for condition in CONDS:
            hybrid = (report["conditions"].get(condition) or {}).get("hybrid")
            if not hybrid:
                continue
            label = "Clean" if condition == "none" else COND_LABEL[condition]
            method = SHORT.get(hybrid["scheme"], hybrid["scheme"])
            md.append(f"| {label} | {method} | {hybrid['auroc']:.3f} | "
                      f"{hybrid['tpr_at_1_fpr']:.2f} | {hybrid['keyless_z']:.1f} |")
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
