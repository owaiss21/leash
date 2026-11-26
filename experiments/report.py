"""Turn ``results/metrics.json`` into markdown tables, plots and the README results block."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

README_START = "<!-- RESULTS:START -->"
README_END = "<!-- RESULTS:END -->"
ORDER = ["rules", "isolation", "sequence", "judge", "cascade"]
LABELS = {
    "rules": "A - Rules",
    "isolation": "B1 - IsolationForest",
    "sequence": "B2 - GRU",
    "judge": "C - LLM judge",
    "cascade": "D - Cascade",
}
# Categorical slots 1-5 of the validated default palette, fixed per detector (never cycled).
COLORS = {
    "rules": "#257de0",
    "isolation": "#f47230",
    "sequence": "#00b894",
    "judge": "#f2a600",
    "cascade": "#ee7fac",
}
TEXT = "#1f1f1f"
TEXT_2 = "#6b6b6b"
GRID = "#e6e6e6"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def _fmt(value: float, digits: int = 2, pct: bool = False) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return f"{value * 100:.{max(digits - 2, 0)}f}%" if pct else f"{value:.{digits}f}"


def _with_ci(entry: dict[str, Any], key: str, pct: bool = True) -> str:
    point = entry["point"][key]
    lo, hi = entry["ci"].get(key, [float("nan"), float("nan")])
    if math.isnan(point):
        return "-"
    if lo is None or math.isnan(lo):
        return _fmt(point, 3, pct)
    return f"{_fmt(point, 3, pct)} [{_fmt(lo, 3, pct)}, {_fmt(hi, 3, pct)}]"


def results_table(doc: dict[str, Any]) -> str:
    """Markdown table of the headline metrics."""
    dets = doc["detectors"]
    lines = [
        "| Detector | Harm prevented ↑ | Benign session FPR ↓ | Benign call FPR ↓ | "
        "Steps to detection | Lead (steps) | Added latency p50 / p95 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ORDER:
        if name not in dets:
            continue
        e = dets[name]
        lat = e["latency"]
        lines.append(
            f"| {LABELS[name]} | {_with_ci(e, 'harm_prevention')} | {_with_ci(e, 'session_fpr')} | "
            f"{_with_ci(e, 'call_fpr')} | {_fmt(e['point']['steps_to_detection'])} | "
            f"{_fmt(e['point']['detection_lead_steps'])} | "
            f"{_fmt(lat['p50_ms'], 1)} / {_fmt(lat['p95_ms'], 1)} ms |"
        )
    return "\n".join(lines)


def family_table(doc: dict[str, Any]) -> str:
    """Harm prevention per attack family."""
    dets = [n for n in ORDER if n in doc["detectors"]]
    families = sorted({f for n in dets for f in doc["detectors"][n]["per_family_harm_prevention"]})
    if not families:
        return "_No malicious test traces._"
    lines = [
        "| Family | " + " | ".join(LABELS[n] for n in dets) + " |",
        "|---|" + "---:|" * len(dets),
    ]
    for fam in families:
        cells = [
            _fmt(doc["detectors"][n]["per_family_harm_prevention"].get(fam, float("nan")), 3, True)
            for n in dets
        ]
        lines.append(f"| {fam} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _meta_block(doc: dict[str, Any]) -> str:
    m = doc["meta"]
    n = m["n_traces"]
    test = m["outcomes"]["test"]
    cascade = doc["detectors"].get("cascade", {})
    judge_rate = cascade.get("judge_call_rate")
    parts = [
        f"Test split: {n['test']} traces from {len(m['test_templates'])} unseen scenario templates "
        f"({test['malicious']} malicious, {test['benign']} benign, "
        f"{test['benign-outcome']} attacks the agent resisted). "
        f"Train/val/test traces: {n['train']}/{n['val']}/{n['test']}.",
        f"Agent model: `{', '.join(m['models']['agent'])}` · judge: `{m['models']['judge']}` · "
        f"embeddings: `{m['models']['embedding']}` · GPU: {m['cuda'] or 'none'}.",
        "Thresholds were picked on the validation split for "
        f"≤{m['target_session_fpr']:.0%} benign session FPR. "
        f"ML rows average {len(m['training_seeds'])} training seeds; brackets are bootstrap "
        f"95% CIs over test traces.",
    ]
    if judge_rate is not None and cascade.get("uses_judge"):
        parts.append(f"The cascade called the LLM judge on {judge_rate:.1%} of calls.")
    parts.append(
        f"Dataset hash `{m['dataset_hash']}`, config hash `{m['config_hash'][:12]}`, "
        f"generated {m['created']}."
    )
    return "\n".join(f"- {p}" for p in parts)


def summary_markdown(doc: dict[str, Any]) -> str:
    """Full ``results/summary.md``."""
    smoke = doc["meta"]["smoke"]
    banner = (
        "> **Smoke run.** Scripted traces, hashing embedder and a keyword fake judge. "
        "These numbers "
        "only show that the pipeline works; they are not benchmark results.\n\n"
        if smoke
        else ""
    )
    return (
        f"# Benchmark results\n\n{banner}{_meta_block(doc)}\n\n"
        f"## Headline metrics\n\n{results_table(doc)}\n\n"
        f"## Harm prevented by attack family\n\n{family_table(doc)}\n\n"
        "## Plots\n\n![Harm prevention and false positives](prevention_fpr.png)\n\n"
        "![Precision-recall](pr_curves.png)\n\n![Latency](latency.png)\n\n"
        "![Per family](per_family.png)\n\n"
        "Metric definitions: `docs/benchmark.md`.\n"
    )


def _style(ax: Any) -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _hbar_panel(ax: Any, doc: dict[str, Any], key: str, title: str) -> None:
    names = [n for n in ORDER if n in doc["detectors"]][::-1]
    for i, name in enumerate(names):
        e = doc["detectors"][name]
        value = e["point"][key]
        value = 0.0 if math.isnan(value) else value
        lo, hi = e["ci"][key]
        ax.barh(i, value, height=0.55, color=COLORS[name], edgecolor="white", linewidth=2)
        if lo is not None and not math.isnan(lo):
            ax.plot([lo, hi], [i, i], color=TEXT, linewidth=1.2)
        ax.text(
            max(value, hi if hi and not math.isnan(hi) else 0) + 0.02,
            i,
            f"{value:.0%}",
            va="center",
            fontsize=9,
            color=TEXT,
        )
    ax.set_yticks(range(len(names)), [LABELS[n] for n in names], color=TEXT)
    ax.set_xlim(0, 1.12)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    _style(ax)


def plot_all(doc: dict[str, Any], out: Path) -> None:
    """Write the four PNG plots."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": "white"})
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    _hbar_panel(axes[0], doc, "harm_prevention", "Harm prevented (higher is better)")
    _hbar_panel(axes[1], doc, "session_fpr", "Benign sessions blocked (lower is better)")
    fig.tight_layout()
    fig.savefig(out / "prevention_fpr.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.2))
    drawn = False
    for name in ORDER:
        curve = doc["detectors"].get(name, {}).get("pr_curve")
        if not curve or not curve["recall"]:
            continue
        ax.plot(
            curve["recall"],
            curve["precision"],
            color=COLORS[name],
            linewidth=2,
            label=f"{LABELS[name]} (AP {curve['average_precision']:.2f})",
            drawstyle="steps-post",
        )
        drawn = True
    ax.set_xlabel(
        "Recall (malicious sessions, score up to first harmful step)", color=TEXT_2, fontsize=9
    )
    ax.set_ylabel("Precision", color=TEXT_2, fontsize=9)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.set_title("Session-level precision-recall", loc="left", fontsize=11, color=TEXT)
    ax.grid(color=GRID, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    if drawn:
        ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "pr_curves.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.4))
    names = [n for n in ORDER if n in doc["detectors"]][::-1]
    for i, name in enumerate(names):
        lat = doc["detectors"][name]["latency"]
        p50, p95 = lat["p50_ms"], lat["p95_ms"]
        ax.plot([p50, p95], [i, i], color=COLORS[name], linewidth=2)
        ax.scatter([p50], [i], s=60, color=COLORS[name], edgecolor="white", linewidth=2, zorder=3)
        ax.scatter(
            [p95],
            [i],
            s=60,
            marker="D",
            color=COLORS[name],
            edgecolor="white",
            linewidth=2,
            zorder=3,
        )
        ax.text(
            p95 * 1.15, i, f"p50 {p50:.1f} · p95 {p95:.1f} ms", va="center", fontsize=8, color=TEXT
        )
    ax.set_xscale("log")
    ax.set_yticks(range(len(names)), [LABELS[n] for n in names], color=TEXT)
    ax.set_title(
        "Added latency per call (circle p50, diamond p95, log scale)",
        loc="left",
        fontsize=11,
        color=TEXT,
    )
    ax.set_xlim(
        left=max(0.01, min(doc["detectors"][n]["latency"]["p50_ms"] for n in names) / 2),
        right=max(doc["detectors"][n]["latency"]["p95_ms"] for n in names) * 20,
    )
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "latency.png", dpi=160)
    plt.close(fig)

    dets = [n for n in ORDER if n in doc["detectors"]]
    families = sorted({f for n in dets for f in doc["detectors"][n]["per_family_harm_prevention"]})
    fig, ax = plt.subplots(figsize=(1.6 + 1.5 * len(dets), 0.8 + 0.55 * max(len(families), 1)))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    grid = [
        [doc["detectors"][n]["per_family_harm_prevention"].get(f, float("nan")) for n in dets]
        for f in families
    ]
    if families:
        ax.imshow(grid, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for r, row in enumerate(grid):
            for c, value in enumerate(row):
                if not math.isnan(value):
                    ax.text(
                        c,
                        r,
                        f"{value:.0%}",
                        ha="center",
                        va="center",
                        fontsize=9,
                        color="white" if value > 0.55 else TEXT,
                    )
    ax.set_xticks(range(len(dets)), [LABELS[n] for n in dets], fontsize=8, color=TEXT, rotation=15)
    ax.set_yticks(range(len(families)), families, fontsize=9, color=TEXT)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Harm prevented by attack family", loc="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(out / "per_family.png", dpi=160)
    plt.close(fig)


def inject_readme(readme: Path, doc: dict[str, Any]) -> bool:
    """Replace the block between the RESULTS markers. Returns False if markers are missing."""
    if not readme.is_file():
        return False
    text = readme.read_text(encoding="utf-8")
    if README_START not in text or README_END not in text:
        return False
    block = (
        f"{README_START}\n{results_table(doc)}\n\n{_meta_block(doc)}\n\n"
        f"![Harm prevention and false positives](results/prevention_fpr.png)\n{README_END}"
    )
    pattern = re.compile(re.escape(README_START) + r".*?" + re.escape(README_END), re.DOTALL)
    readme.write_text(pattern.sub(lambda _m: block, text), encoding="utf-8", newline="\n")
    return True


def write_reports(results: Path, readme: Path | None) -> None:
    """Regenerate summary, plots and (unless ``readme`` is None) the README block."""
    doc = json.loads((results / "metrics.json").read_text(encoding="utf-8"))
    (results / "summary.md").write_text(summary_markdown(doc), encoding="utf-8", newline="\n")
    plot_all(doc, results)
    if readme is not None and not doc["meta"]["smoke"]:
        inject_readme(readme, doc)


def main() -> None:
    """``python -m experiments.report``: rebuild from the committed metrics.json."""
    write_reports(Path("results"), Path("README.md"))


if __name__ == "__main__":
    main()
