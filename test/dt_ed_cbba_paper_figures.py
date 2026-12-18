"""Figures of the DT-ED-CBBA paper, drawn from the formal trials.

The data comes from test/dt_ed_cbba_paper_stats.py (the same code that writes
paper_stats.json), so the figures and Table I always share one source.

  fig2_validity.pdf     valid runs against packet loss, one panel per team size
                        (full text width)
  fig3_link_bytes.pdf   mean link-attempt MB against loss, 24 robots, both graphs
                        (column width)
  fig4_composition.pdf  link-attempt MB by message type, 24 robots, minimum
                        connected range, 30% and 60% loss (column width)

The event-trigger raster is drawn by test/dt_ed_cbba_trigger_figure.py, which
imports the style defined here.

Usage: python test/dt_ed_cbba_paper_figures.py [RESULTS_DIR] [OUT_DIR]
Defaults: RESULTS_DIR = results/dt_ed_cbba/formal, OUT_DIR = RESULTS_DIR/figures
Requires Matplotlib.
"""

import importlib.util
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "dt_ed_cbba_paper_stats", ROOT / "test" / "dt_ed_cbba_paper_stats.py")
stats = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stats)

# IEEE two-column widths in inches.
COLUMN, TEXT = 3.5, 7.16

# Colour follows the communication mechanism: orange for change-triggered state
# messages, green for anything sent on a fixed schedule, blue for targeted repair
# and grey for the every-round reference. The three hues pass the dataviz
# palette validator (all-pairs CVD and normal-vision checks); grey is context only.
ORANGE, GREEN, BLUE, GREY = "#ea6733", "#1aae79", "#2977d5", "#3f4652"
INK, MUTED, RULE, GRID = "#1f2430", "#4a5260", "#c3c8cf", "#e7e9ed"

NAME = dict(standard="Standard CBBA", ed="Plain ED-CBBA",
            refresh="Periodic rebroadcast", dt="DT-ED-CBBA")
STYLE = dict(
    standard=dict(color=GREY, marker="D", ms=3.4, ls=(0, (3, 1.6))),
    ed=dict(color=ORANGE, marker="s", ms=4.0, ls="-"),
    refresh=dict(color=GREEN, marker="^", ms=4.6, ls="-"),
    dt=dict(color=BLUE, marker="o", ms=4.4, ls="-"),
)
ORDER = ("standard", "refresh", "ed", "dt")   # drawing order: DT on top
LEGEND_ORDER = ("standard", "ed", "refresh", "dt")
PARTS = (("State messages", ("state",), ORANGE),
         ("Digests", ("digest",), GREEN),
         ("Repair requests and responses", ("request", "repair"), BLUE))

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 7.5, "axes.titlesize": 7.8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.2,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": RULE, "axes.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "axes.titlelocation": "left", "axes.titlepad": 4,
    "xtick.major.size": 2.5, "xtick.major.width": 0.7, "ytick.major.size": 0,
    "ytick.major.pad": 3, "legend.frameon": False, "legend.handlelength": 2.0,
    "legend.columnspacing": 1.2, "legend.handletextpad": 0.5,
    "lines.linewidth": 1.5, "lines.markeredgecolor": "white", "lines.markeredgewidth": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def wilson(k, n, z=1.959964):
    """95% Wilson score interval for k successes in n runs, in percent."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z / (1 + z * z / n) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return 100 * max(0.0, centre - half), 100 * min(1.0, centre + half)


def handle(m, **over):
    s = dict(STYLE[m], **over)
    return Line2D([], [], lw=1.5, mec="white", mew=0.6, **s)


def fig2_validity(data, out):
    """Minimum-connected-range validity with 95% Wilson bands, one panel per size.

    On the complete graph every method except plain ED-CBBA was valid in every
    run; the figure shows plain ED-CBBA there as a dashed line and checks that
    claim, which the caption makes, against the data.
    """
    xs = [100 * x for x in data["losses"]]
    panels = {(p["topology"], p["size"]): p for p in data["panels"]}
    for (topology, size), panel in panels.items():
        if topology == "full":
            for m in ("standard", "refresh", "dt"):
                cell = panel["methods"][m]
                if cell["valid"] != cell["runs"]:
                    raise ValueError(f"{m} not always valid on the complete graph, {size} robots")
    fig, axes = plt.subplots(1, 3, figsize=(TEXT, 1.95), sharey=True)
    for i, (a, size) in enumerate(zip(axes, (6, 12, 24))):
        for m in ORDER:
            cell = panels["threshold", size]["methods"][m]
            frac = [100 * v / n for v, n in zip(cell["valid"], cell["runs"])]
            if m != "standard":   # standard CBBA is the every-round reference line
                lo, hi = zip(*(wilson(v, n) for v, n in zip(cell["valid"], cell["runs"])))
                a.fill_between(xs, lo, hi, color=STYLE[m]["color"], alpha=0.10, lw=0, zorder=1)
            a.plot(xs, frac, **STYLE[m], zorder=4 if m == "dt" else 3)
        ed_full = panels["full", size]["methods"]["ed"]
        a.plot(xs, [100 * v / n for v, n in zip(ed_full["valid"], ed_full["runs"])],
               color=ORANGE, ls=(0, (2.2, 1.6)), lw=1.1, marker="s", ms=3.4, mfc="white",
               mec=ORANGE, mew=0.9, zorder=2)
        a.set_title(f"({'abc'[i]}) {size} robots")
        a.set_xticks(xs)
        a.set_xlim(-3, 63)
        a.set_ylim(-4, 104)
        a.yaxis.set_major_locator(FixedLocator([0, 25, 50, 75, 100]))
        a.set_xlabel("Packet loss (%)")
        a.tick_params(axis="y", labelleft=True)
    axes[0].set_ylabel("Valid allocations (%)")
    handles = [handle(m) for m in LEGEND_ORDER] + [
        Line2D([], [], color=ORANGE, ls=(0, (2.2, 1.6)), lw=1.1, marker="s", ms=3.4,
               mfc="white", mec=ORANGE, mew=0.9)]
    labels = [NAME[m] for m in LEGEND_ORDER] + ["Plain ED-CBBA, complete graph"]
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(w_pad=1.4)
    fig.savefig(out)
    plt.close(fig)


def fig3_link_bytes(data, out):
    xs = [100 * x for x in data["losses"]]
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 2.05), sharey=True)
    titles = dict(threshold="(a) Minimum connected range", full="(b) Complete graph")
    for a, panel in zip(axes, data["panels"]):
        for m in ORDER:
            a.plot(xs, panel["methods"][m], **STYLE[m], zorder=4 if m == "dt" else 3)
        a.set_title(titles[panel["topology"]])
        a.set_yscale("log")
        a.set_xticks([0, 20, 40, 60])
        a.set_xlim(-4, 64)
        a.set_xlabel("Packet loss (%)")
        a.tick_params(axis="y", labelleft=True)
    axes[0].set_ylim(0.8, 70)
    axes[0].yaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50]))
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0].yaxis.set_minor_formatter(NullFormatter())
    for a in axes:
        a.yaxis.set_minor_locator(FixedLocator([]))
    axes[0].set_ylabel("Link-attempt MB per run")
    fig.legend([handle(m) for m in LEGEND_ORDER], [NAME[m] for m in LEGEND_ORDER],
               loc="upper center", ncol=2, bbox_to_anchor=(0.53, 1.19))
    fig.tight_layout(w_pad=0.9)
    fig.savefig(out)
    plt.close(fig)


def fig4_composition(data, out):
    """Horizontal stacked bars, so full method names fit at column width."""
    panels = data["panels"]
    totals = [sum(b[f"{k}_mb"] for _, keys, _ in PARTS for k in keys)
              for p in panels for b in p["bars"]]
    fig, axes = plt.subplots(2, 1, figsize=(COLUMN, 2.25), sharex=True)
    for i, (a, panel) in enumerate(zip(axes, panels)):
        bars = panel["bars"]
        y = list(range(len(bars)))[::-1]   # first method on top
        left = [0.0] * len(bars)
        for label, keys, colour in PARTS:
            w = [sum(b[f"{k}_mb"] for k in keys) for b in bars]
            a.barh(y, w, 0.64, left=left, color=colour, label=label,
                   edgecolor="white", linewidth=0.5, zorder=2)
            left = [lo + wi for lo, wi in zip(left, w)]
        for yy, b, end in zip(y, bars, left):
            a.annotate(f"{b['valid']}/{b['runs']}", (end, yy), xytext=(3, 0),
                       textcoords="offset points", ha="left", va="center",
                       fontsize=7, color=INK)
        a.set_yticks(y, [NAME[b["method"]] for b in bars])
        a.set_title(f"({'ab'[i]}) {round(100 * panel['loss'])}% loss")
        a.tick_params(axis="y", length=0, pad=4)
        a.grid(visible=False, axis="y")
        a.grid(visible=True, axis="x")
        a.spines["left"].set_visible(True)
        a.spines["bottom"].set_visible(i == len(axes) - 1)
        if i < len(axes) - 1:
            a.tick_params(axis="x", length=0)
        a.set_xlim(0, max(totals) * 1.2)
    axes[-1].set_xlabel("Link-attempt MB per run")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.55, 1.07),
               handlelength=1.1, columnspacing=1.0)
    fig.tight_layout(h_pad=1.4)
    fig.savefig(out)
    plt.close(fig)


def main(argv):
    results_dir = Path(argv[1]) if len(argv) > 1 else ROOT / "results/dt_ed_cbba/formal"
    out_dir = Path(argv[2]) if len(argv) > 2 else results_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    data = stats.compute(results_dir)
    for name, draw in (("fig2_validity", fig2_validity), ("fig3_link_bytes", fig3_link_bytes),
                       ("fig4_composition", fig4_composition)):
        path = out_dir / f"{name}.pdf"
        draw(data[name], path)
        print(f"wrote {path}")


if __name__ == "__main__":
    main(sys.argv)
