"""
Benchmark report generator for text-to-SQL evaluation results.

Scans results/ for eval_*.json files and produces a Markdown comparison
report saved to results/poc_report.md.
"""

import json
import sys
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
OUTPUT_FILE = RESULTS_DIR / "poc_report.md"


def discover_results(results_dir: Path) -> list[Path]:
    """Return sorted list of eval_*.json files."""
    files = sorted(results_dir.glob("eval_*.json"))
    if not files:
        print(f"No eval_*.json files found in {results_dir}", file=sys.stderr)
    return files


def load_report(path: Path) -> dict | None:
    """Load the report section from an evaluation JSON file."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data.get("report")
    except (json.JSONDecodeError, OSError) as exc:
        print(f"Warning: could not read {path.name}: {exc}", file=sys.stderr)
        return None


def build_markdown(reports: list[dict]) -> str:
    """Build the full Markdown report string."""
    lines: list[str] = []

    lines.append("# Text-to-SQL Benchmark Report\n")

    # --- Summary table ---
    lines.append("## Summary\n")
    lines.append(
        "| Model | Total | Correct | Accuracy | Tokens/sec | Time (s) |"
    )
    lines.append(
        "|-------|------:|--------:|---------:|-----------:|---------:|"
    )
    for r in reports:
        label = r.get('label', r.get('model', 'Unknown'))
        total = r.get('total_samples', r.get('total', 0))
        lines.append(
            f"| {label} "
            f"| {total} "
            f"| {r['correct']} "
            f"| {r['accuracy']:.2%} "
            f"| {r.get('avg_tokens_per_sec', 0):.1f} "
            f"| {r.get('total_time_sec', 0):.1f} |"
        )
    lines.append("")

    # --- Per-model analysis ---
    lines.append("## Per-Model Analysis\n")
    for r in reports:
        label = r.get('label', r.get('model', 'Unknown'))
        total = r.get('total_samples', r.get('total', 0))
        lines.append(f"### {label}\n")
        lines.append(f"- **Accuracy:** {r['accuracy']:.2%}")
        lines.append(f"- **Correct / Total:** {r['correct']} / {total}")
        tok = r.get("avg_tokens_per_sec", 0)
        if tok:
            lines.append(f"- **Avg tokens/sec:** {tok:.1f}")
        t = r.get("total_time_sec", 0)
        if t:
            lines.append(f"- **Total eval time:** {t:.1f}s")
        lines.append("")

    # --- Best model highlight ---
    if reports:
        best = max(reports, key=lambda r: r["accuracy"])
        best_label = best.get('label', best.get('model', 'Unknown'))
        lines.append("## Best Result\n")
        lines.append(
            f"**{best_label}** achieved the highest accuracy "
            f"at **{best['accuracy']:.2%}**.\n"
        )

    # --- Conclusions placeholder ---
    lines.append("## Conclusions\n")
    lines.append("<!-- TODO: Add qualitative analysis and next steps -->\n")

    return "\n".join(lines)


def main() -> None:
    paths = discover_results(RESULTS_DIR)
    if not paths:
        sys.exit(1)

    reports = []
    for p in paths:
        r = load_report(p)
        if r:
            reports.append(r)

    if not reports:
        print("No valid reports found.", file=sys.stderr)
        sys.exit(1)

    md = build_markdown(reports)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(md, encoding="utf-8")
    print(f"Report saved to {OUTPUT_FILE}\n")
    print(md)


if __name__ == "__main__":
    main()
