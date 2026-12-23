"""Build the two report figures as SVG, in the same visual language as make_charts.py
(no plotting dependency: the SVG is written by hand).

    python scripts/make_report_figures.py     # writes docs/images/*.svg

Figure 1 - the gap between the weights and the product: the raw model (best-of-1,
filters off, 240 poems) vs the production pipeline (strict metered decoder, best-of-4
+ rerank, 150 poems). Numbers are from logs/probes recorded 16-18 Oct 2026 and are
traceable in reports/TECHNICAL_REPORT.md §3.

Figure 2 - raw invented-word rate, the one weight-level metric that kept separating
models: pretrain corpus v1 -> v2, a bigger model on the same corpus, and the
self-distilled weights that were never promoted. TECHNICAL_REPORT.md §4.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "images"

INK = "#241a20"
MUTED = "#8a7480"
GRID = "#eadfe4"
BG = "#fffaf8"
RAW = "#8a7480"
PROD = "#b4415f"
ACCENT2 = "#5c7d8a"
FONT = "Georgia, serif"


def svg(width: int, height: int, body: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" font-family="{FONT}">\n'
            f'<rect width="{width}" height="{height}" fill="{BG}"/>\n{body}</svg>\n')


def hbar_frame(width: int, height: int, title: str, subtitle: str, left: int,
               x_max: int, tick_step: int) -> tuple[str, callable, callable]:
    """Shared axes for the horizontal bar charts. Returns (svg_open, px(), bar_rows)."""
    top, bottom, right = 86, 46, 40
    plot_w = width - left - right
    parts = [
        f'<text x="{left}" y="36" font-size="20" fill="{INK}" font-weight="bold">{title}</text>',
        f'<text x="{left}" y="58" font-size="12.5" fill="{MUTED}">{subtitle}</text>',
    ]
    ticks = list(range(0, x_max + 1, tick_step))
    for t in ticks:
        x = left + t / x_max * plot_w
        parts.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{height - bottom}" '
                     f'stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{x:.1f}" y="{height - bottom + 18}" font-size="11.5" '
                     f'fill="{MUTED}" text-anchor="middle">{t}%</text>')
    header = f'<rect width="{width}" height="{height}" fill="{BG}"/>\n' + "\n".join(parts)
    return header, lambda v: left + v / x_max * plot_w, None


def fig_baseline_vs_production() -> str:
    """Paired bars: the raw model vs the production pipeline on the four headline metrics."""
    w, h, left = 800, 356, 190
    head, px, _ = hbar_frame(w, h, "Raw model vs. production pipeline",
                             "Raw = best-of-1, filters off, free sampling (240 poems).",
                             left, 100, 25)
    body = [head,
            f'<text x="{left}" y="74" font-size="12.5" fill="{MUTED}">'
            f'Production = strict metered decoder + best-of-4 + rerank (150 poems).</text>']
    rows = [  # (label, raw, production) - measured, see TECHNICAL_REPORT.md §3
        ("exact 5-7-5", 0, 100),
        ("invented words", 24, 0),
        ("content repeats", 26, 0),
        ("seed word present", 93, 100),
    ]
    plot_w = w - left - 40
    y = 104
    bh, pair_gap, group_gap = 16, 5, 26
    for label, raw, prod in rows:
        body.append(f'<text x="{left - 12}" y="{y + bh + pair_gap + 4:.1f}" font-size="13" '
                    f'fill="{INK}" text-anchor="end">{label}</text>')
        for offset, (val, color) in enumerate(((raw, RAW), (prod, PROD))):
            by = y + offset * (bh + pair_gap)
            if val > 0:
                bw = val / 100 * plot_w
                body.append(f'<rect x="{left}" y="{by}" width="{bw:.1f}" height="{bh}" '
                            f'rx="2" fill="{color}"/>')
                lx = left + bw + 7
                anchor, label_color = "start", INK
            else:
                lx, anchor, label_color = left + 7, "start", MUTED
            body.append(f'<text x="{lx:.1f}" y="{by + bh - 4:.1f}" font-size="11.5" '
                        f'fill="{label_color}" text-anchor="{anchor}">{val}%</text>')
        y += bh + pair_gap + group_gap
    # legend, bottom right (top right would collide with the title)
    lx = w - 40 - 176
    for i, (name, color) in enumerate((("raw model", RAW), ("production", PROD))):
        sx = lx + i * 92
        body.append(f'<rect x="{sx}" y="{h - 16}" width="11" height="11" rx="2" fill="{color}"/>')
        body.append(f'<text x="{sx + 16}" y="{h - 6}" font-size="12" fill="{INK}">{name}</text>')
    return svg(w, h, "\n".join(body) + "\n")


def fig_invented_words() -> str:
    """Single-series bars: raw invented-word rate across the four weight variants."""
    w, h, left = 800, 366, 300
    head, px, _ = hbar_frame(w, h, "What actually moved the weights",
                             "Invented words in raw samples - share of poems (n=240 per model) with",
                             left, 40, 10)
    body = [head,
            f'<text x="{left}" y="74" font-size="12.5" fill="{MUTED}">'
            f'at least one word absent from the training corpus. Filters off, best-of-1.</text>']
    rows = [  # (label, note, value, color) - TECHNICAL_REPORT.md §4
        ("pretrain v1 · 15.4M tok", "", 34, RAW),
        ("pretrain v2 · 54.35M tok (live)", "corpus 3.5× · invented words −10 pts", 24, PROD),
        ("33.65M params · same corpus", "better val loss, worse raw output", 32, RAW),
        ("self-distilled · offline", "never promoted (repeats rose)", 18, ACCENT2),
    ]
    plot_w = w - left - 40
    y = 104
    bh, gap = 22, 44
    for label, note, val, color in rows:
        body.append(f'<text x="{left - 12}" y="{y + bh - 6:.1f}" font-size="13" '
                    f'fill="{INK}" text-anchor="end">{label}</text>')
        if note:  # sits under the label in the left gutter, out of the bars' way
            body.append(f'<text x="{left - 12}" y="{y + bh + 10:.1f}" font-size="11" '
                        f'fill="{MUTED}" text-anchor="end">{note}</text>')
        bw = val / 40 * plot_w
        body.append(f'<rect x="{left}" y="{y}" width="{bw:.1f}" height="{bh}" rx="2" fill="{color}"/>')
        body.append(f'<text x="{left + bw + 7:.1f}" y="{y + bh - 6:.1f}" font-size="13" '
                    f'fill="{INK}" font-weight="bold">{val}%</text>')
        y += bh + gap
    return svg(w, h, "\n".join(body) + "\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, build in (("baseline_vs_production.svg", fig_baseline_vs_production),
                        ("invented_words.svg", fig_invented_words)):
        path = OUT / name
        path.write_text(build(), encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
