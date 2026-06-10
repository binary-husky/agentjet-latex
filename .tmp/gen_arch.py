#!/usr/bin/env python3
"""Generate architecture diagram for the agentjet-latex LaTeX paper project."""

import argparse
import base64
import json
import os
import urllib.request
from pathlib import Path

API_KEY = "sk-zka6D5MixmsYcdZIsJDU2s6anyOVZCT1qZ3VYrMU9zQXJ3ma"
GEN_SERVICE_URL = "http://192.168.4.254:29928/v1/images/generations"

PROMPT = (
    "A clean, professional, flat-style project structure / architecture diagram "
    "for a LaTeX research-paper repository titled 'agentjet-latex'. "
    "Title at the top: 'agentjet-latex Project Architecture (COLM 2025 tech report)'. "
    "Use a soft academic color palette (deep blue, teal, amber, slate gray, white background) "
    "with rounded rectangles, thin connecting lines, subtle drop shadows, and clear sans-serif labels. "
    "Organize the diagram into six horizontal layers from top to bottom, each layer is a labeled band:\n"
    "Layer 1 - Build Pipeline: a single box 'compile.sh' that runs 'xelatex + bibtex + xelatex' "
    "and outputs 'agentjet_tech_report.pdf'.\n"
    "Layer 2 - Main Entry: one central box 'agentjet_tech_report.tex' "
    "(documentclass article, uses colm2025_conference style, packages: xelatex, CJK, tikz, algorithm, tcolorbox).\n"
    "Layer 3 - Paper Body sec/ (input from root): seven connected boxes "
    "sec_intro (Introduction), sec_related (Related Work), sec_agentjet (Swarm Architecture), "
    "sec_capabilities (Capabilities), sec_experiments (Multi-Agent / Multi-Model / Multi-Task), "
    "sec_auto_research (Automated Research + A3R + Vibe Training), "
    "sec_conclusion (Conclusion) and a side box sec_appendix (Appendix). "
    "Under sec_experiments show four sub-experiments: "
    "sec_experiment_shared_param_multiagent, sec_experiment_nonshared_param_multiagent, "
    "sec_experiment_cocktail_training, sec_experiment_regular_multiturn. "
    "Also show supporting files sec_swarm, sec_swarm_training, sec_timeline, sec_vibe_rl, sec_implementation.\n"
    "Layer 4 - Figures and Data fig/: a row of grouped boxes showing "
    "fig/ (architecture.png, system_arch.png, fault_tolerance.png, debugging.png, multi_model.png, "
    "cocktail_vs_separate, framework_ablation, benchmark_stability, spy_game_rl, "
    "werewolf_training, timeline_merging, KL stage1), "
    "fig_group_2/ (swarm_academic_paper, swarm_coordinated_rl, token_and_text_level_timeline_merge - cropped PDFs), "
    "fig_group_3/ (overwatch offline/rolling screenshots). Each group has its own sub-box. "
    "Also include the .py plotting scripts (plot_*.py, fetch_*.py) and CSV data files in fig/.\n"
    "Layer 5 - Case Studies and Sub-projects: three boxes side by side. "
    "(a) aime_exp - AIME 2023 case study: sec_aime_exp.tex, aime_results_table.tex, "
    "aime_eval.csv, aime_summary.csv, plot_aime.py, fig_aime_pass1/avg.png. "
    "(b) auto_research_kl - KL loss ablation (A3R - KL loss type ablation): "
    "main_research_agent (plan.md, plan_v2.md, progress.md, final_report.md, plot_kl_loss_type_comparison.py, "
    "kl_loss_type_comparison.png, research_results.png) plus exp_stage_1/blueprints+results and "
    "exp_stage_2/blueprints+results. "
    "(c) agentjet_sourcecode_and_docs - placeholder note 'see GitHub repository for full code and docs'.\n"
    "Layer 6 - Style and Bibliography (bottom band): colm2025_conference.bst, colm2025_conference.sty, "
    "natbib.sty, fancyhdr.sty, neurips_2023.sty, math_commands.tex, references.bib.\n"
    "Add thin arrows from Layer 1 (compile.sh) into Layer 2 (main .tex) and from Layer 2 into Layer 3 (sec/ files). "
    "Add an arrow from Layer 3 to Layer 4 (sections reference figures via includegraphics). "
    "Add arrows from Layer 4 to Layer 5 (case studies feed their figures back into sec/ files). "
    "Add a soft return arrow from Layer 6 (style/bib) up to Layer 2 (main .tex uses those styles).\n"
    "On the right side add a small vertical legend titled 'Legend' showing: "
    "folder = blue folder icon, .tex file = orange document icon, "
    ".pdf/.png figure = green image icon, .py script = purple code icon, "
    ".bib/.sty/.bst = gray settings icon.\n"
    "Aspect ratio 16:9, 2048x1152, high resolution, white background, modern technical illustration style, "
    "suitable for an academic paper supplementary figure."
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--api-key", default=API_KEY)
    p.add_argument("--gen-service-url", default=GEN_SERVICE_URL)
    p.add_argument("--prompt", default=PROMPT)
    a = p.parse_args()

    req = urllib.request.Request(
        a.gen_service_url,
        data=json.dumps({
            "model": "gpt-image-2-vip",
            "prompt": a.prompt,
            "size": "2048x1152",
            "response_format": "url",
        }).encode(),
        headers={"Authorization": f"Bearer {a.api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            body = r.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise SystemExit(f"HTTPError {e.code}: {body[:1500]}")
    print(f"[debug] response ({len(body)} bytes): {body[:600]}")
    try:
        payload = json.loads(body)
    except json.JSONDecodeError as e:
        raise SystemExit(f"JSONDecodeError: {e}\nbody: {body[:1500]}")
    if "data" not in payload:
        raise SystemExit(f"No 'data' in response: {body[:1500]}")
    item = payload["data"][0]

    out_dir = Path("/home/fuqingxu/cc-workspace/agentjet_latex/.imac/generated_figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "arch.jpg"

    if item.get("url"):
        with urllib.request.urlopen(item["url"], timeout=600) as r:
            out.write_bytes(r.read())
    elif item.get("b64_json"):
        out.write_bytes(base64.b64decode(item["b64_json"]))
    else:
        raise SystemExit(f"Unexpected response item: {item}")

    print(str(out))


if __name__ == "__main__":
    main()
