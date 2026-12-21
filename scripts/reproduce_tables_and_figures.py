#!/usr/bin/env python3
"""Regenerate quantitative tables, CSV mirrors, and figures from aggregate results.

This script requires no raw datasets and no GPU. Reading solely from the
privacy-safe aggregate score JSONs in ``results/``, it reproduces:
- Main-paper Tables 1--2 and quantitative Figures 1--2.
- Technical Appendix quantitative Tables S1 and S5--S16, companion CSV files,
  and Figure S1.
- A console verification report checking headline numerical claims across all
  four studies (Frozen-CLIP CrisisMMD, Full-Encoder CLIP Fine-Tuning, Zero-Shot
  Qwen3-VL-8B-Instruct, and MVSA-Single).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import shutil
from statistics import mean, stdev
import subprocess
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

EVENTS = [
    "california_wildfires",
    "hurricane_harvey",
    "hurricane_irma",
    "hurricane_maria",
    "iraq_iran_earthquake",
    "mexico_earthquake",
    "srilanka_floods",
]
EVENT_NAME = {
    "california_wildfires": "California wildfires",
    "hurricane_harvey": "Hurricane Harvey",
    "hurricane_irma": "Hurricane Irma",
    "hurricane_maria": "Hurricane Maria",
    "iraq_iran_earthquake": "Iraq--Iran earthquake",
    "mexico_earthquake": "Mexico earthquake",
    "srilanka_floods": "Sri Lanka floods",
}
EVENT_SHORT = {
    "california_wildfires": "California",
    "hurricane_harvey": "Harvey",
    "hurricane_irma": "Irma",
    "hurricane_maria": "Maria",
    "iraq_iran_earthquake": "Iraq--Iran",
    "mexico_earthquake": "Mexico",
    "srilanka_floods": "Sri Lanka",
}
TASKS = ["informative", "humanitarian5"]
TASK_NAME = {"informative": "Informative", "humanitarian5": "Humanitarian-5"}
METHODS = [
    "q0",
    "direct_joint_natural_erm",
    "anchored_rank8_natural_erm",
    "cross_conditioned_natural_erm",
    "direct_joint_event_relation_groupdro",
]
METHOD_NAME = {
    "q0": r"\(q_0\)",
    "direct_joint_natural_erm": "Direct",
    "anchored_rank8_natural_erm": "Rank-8",
    "cross_conditioned_natural_erm": "Cross",
    "direct_joint_event_relation_groupdro": "GroupDRO",
    "agreed_fusion_natural_erm": "Agreement head",
}
POP = {
    "full": "full",
    "agreement": "natural_agreement",
    "disagreement": "natural_disagreement",
}

FIG_BLUE = "#235784"
FIG_ORANGE = "#A34521"
DARK = "#222222"
MID = "#6B7280"
LIGHT = "#D8DADD"
PALE = "#F1F2F3"
WHITE = "#FFFFFF"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "results",
        help="Root directory containing frozen_clip/, full_clip/, qwen3vl/, and mvsa_single/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "generated",
        help="Destination directory for generated .tex, .csv, and .pdf files.",
    )
    parser.add_argument(
        "--usetex",
        choices=("auto", "true", "false"),
        default="auto",
        help="Use LaTeX (newtxtext/newtxmath) for Matplotlib labels when available.",
    )
    return parser.parse_args()


def _detect_usetex(mode: str) -> bool:
    if mode == "true":
        return True
    if mode == "false":
        return False
    if shutil.which("latex") is None or shutil.which("kpsewhich") is None:
        return False
    try:
        probe = subprocess.run(
            ["kpsewhich", "newtxtext.sty"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return probe.returncode == 0 and bool(probe.stdout.strip())
    except OSError:
        return False


def _configure_matplotlib(use_tex: bool) -> None:
    base: dict[str, Any] = {
        "font.family": "serif",
        "font.size": 9.6,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.6,
        "xtick.labelsize": 9.3,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.6,
        "axes.linewidth": 0.75,
        "lines.linewidth": 1.0,
        "figure.facecolor": WHITE,
        "axes.facecolor": WHITE,
        "text.color": "#000000",
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
    if use_tex:
        base.update(
            {
                "text.usetex": True,
                "text.latex.preamble": r"\usepackage{newtxtext,newtxmath}",
            }
        )
    else:
        base.update(
            {
                "text.usetex": False,
                "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                "mathtext.fontset": "stix",
            }
        )
    mpl.rcParams.update(base)


def _signed_raw(value: float, digits: int = 4) -> str:
    if abs(value) < 0.5 * 10 ** (-digits):
        return f"{0:.{digits}f}"
    return f"{value:+.{digits}f}"


def _signed(value: float, digits: int = 4) -> str:
    return rf"\({_signed_raw(value, digits)}\)"


def _fmt_ci(bounds: list[float], digits: int = 4) -> str:
    lo = _signed_raw(float(bounds[0]), digits)
    hi = _signed_raw(float(bounds[1]), digits)
    return rf"\([{lo},{hi}]\)"


def _format_mean_sd(values: list[float]) -> str:
    return rf"\({_signed_raw(mean(values))} \pm {stdev(values):.4f}\)"


class ArtifactBuilder:
    def __init__(self, results_dir: Path, output_dir: Path, *, use_tex: bool) -> None:
        self.results_dir = results_dir.resolve()
        self.out = output_dir.resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.use_tex = use_tex

        fc = self.results_dir / "frozen_clip"
        self.populations = json.loads((fc / "population_tables.json").read_text(encoding="utf-8"))["data"]
        self.cells = json.loads((fc / "cell_metrics.json").read_text(encoding="utf-8"))["data"]
        self.summaries = json.loads((fc / "event_and_task_summaries.json").read_text(encoding="utf-8"))["data"]
        self.rankings = json.loads((fc / "rankings_and_reversals.json").read_text(encoding="utf-8"))["data"]
        self.primary_inf = json.loads((fc / "primary_inference.json").read_text(encoding="utf-8"))["data"]

        self.pop_by_key = {(x["task"], x["outer_event"]): x for x in self.populations}
        self.cells_by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for cell in self.cells:
            self.cells_by_key[(cell["task"], cell["outer_event"])].append(cell)
        for key in self.cells_by_key:
            self.cells_by_key[key].sort(key=lambda x: x["seed"])
        self.event_summary = {
            (x["task"], x["outer_event"]): x for x in self.summaries["event_seed_averaged"]
        }
        self.task_summary = {x["task"]: x for x in self.summaries["task_equal_event"]}

        self.e2e_init = json.loads(
            (self.results_dir / "full_clip" / "initial_scores.json").read_text(encoding="utf-8")
        )
        self.e2e_rep = json.loads(
            (self.results_dir / "full_clip" / "repeat_scores.json").read_text(encoding="utf-8")
        )
        self.e2e_sel = json.loads(
            (self.results_dir / "full_clip" / "selection.json").read_text(encoding="utf-8")
        )["selected"]
        self.qwen = json.loads(
            (self.results_dir / "qwen3vl" / "scores.json").read_text(encoding="utf-8")
        )
        self.mvsa = json.loads(
            (self.results_dir / "mvsa_single" / "scores.json").read_text(encoding="utf-8")
        )

    def _write_text(self, name: str, text: str) -> None:
        (self.out / name).write_text(text.rstrip() + "\n", encoding="utf-8")

    def _write_csv(self, name: str, rows: list[dict[str, Any]]) -> None:
        with (self.out / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def _val(method: dict[str, Any], pop: str, metric: str) -> float:
        return float(method["populations"][pop][metric])

    @staticmethod
    def _smean(method: dict[str, Any], pop: str, metric: str) -> float:
        return float(method["populations"][pop][metric]["mean"])

    def _cell_effects(self, task: str, event: str, pop: str, metric: str) -> list[float]:
        effects = []
        for cell in self.cells_by_key[(task, event)]:
            methods = cell["raw_native_methods"]
            effects.append(
                self._val(methods["direct_joint_natural_erm"], pop, metric)
                - self._val(methods["q0"], pop, metric)
            )
        return effects

    def _reversal_records(self, tolerance: float) -> tuple[list[dict[str, Any]], dict[str, tuple[int, int]]]:
        records = []
        summary = {}
        for task in TASKS:
            pair_events = 0
            event_count = 0
            for item in self.rankings["event_seed_averaged"]:
                if item["task"] != task:
                    continue
                event_has = False
                for pair in item["pairwise_orders"]:
                    full = float(pair["full_left_minus_right_nll"])
                    agreement = float(pair["agreement_left_minus_right_nll"])
                    rev = abs(full) >= tolerance and abs(agreement) >= tolerance and full * agreement < 0
                    if rev:
                        pair_events += 1
                        event_has = True
                    records.append(
                        {
                            "task": task,
                            "event": item["outer_event"],
                            "left": pair["left"],
                            "right": pair["right"],
                            "tolerance": tolerance,
                            "full_left_minus_right": full,
                            "agreement_left_minus_right": agreement,
                            "reversal": int(rev),
                        }
                    )
                event_count += int(event_has)
            summary[task] = (pair_events, event_count)
        return records, summary

    # ------------------------------------------------------------------
    # Main-Paper Tables 1--2 and Figures 1--2
    # ------------------------------------------------------------------

    def make_main_tables(self) -> None:
        _, rev_005 = self._reversal_records(0.005)
        t1_lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"{\small",
            r"\begin{tabular}{lrrr}",
            r"\toprule",
            r"Task & Removed & Event range & Reversed \\",
            r"\midrule",
        ]
        for task in TASKS:
            removed = sum(
                int(self.pop_by_key[(task, e)]["natural_disagreement_row_count"])
                for e in EVENTS
            )
            total = sum(int(self.pop_by_key[(task, e)]["full_row_count"]) for e in EVENTS)
            rates = [100.0 * float(self.pop_by_key[(task, e)]["disagreement_rate"]) for e in EVENTS]
            _, rev_events = rev_005[task]
            t1_lines.append(
                f"{TASK_NAME[task]} & {removed:,} ({100.0 * removed / total:.1f}\\%) & "
                f"{min(rates):.1f}--{max(rates):.1f}\\% & {rev_events}/{len(EVENTS)} " + r"\\"
            )
        t1_lines += [
            r"\bottomrule",
            r"\end{tabular}",
            r"}",
            r"\caption{Population restriction and strict full-joint NLL reversals among five forecasts.}",
            r"\label{tab:ordering}",
            r"\end{table}",
        ]
        self._write_text("main_table1_ordering.tex", "\n".join(t1_lines))

        t2_lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\begin{tabular}{lrrr}",
            r"\toprule",
            r"Model & \(\Delta_{\mathrm{full}}\) & \(\Delta_A\) & \(\Delta_D\) \\",
        ]
        for task in TASKS:
            t2_lines += [
                r"\midrule",
                rf"\multicolumn{{4}}{{l}}{{{TASK_NAME[task]}}} \\",
            ]
            raw = self.task_summary[task]["equal_event_metrics"]["raw_native_methods"]
            q0 = raw["q0"]
            for method in [
                "direct_joint_natural_erm",
                "anchored_rank8_natural_erm",
                "cross_conditioned_natural_erm",
                "direct_joint_event_relation_groupdro",
            ]:
                diffs = [
                    self._smean(raw[method], POP[p], "joint_nll")
                    - self._smean(q0, POP[p], "joint_nll")
                    for p in ("full", "agreement", "disagreement")
                ]
                t2_lines.append(
                    f"{METHOD_NAME[method]:<8} & {_signed(diffs[0])} & {_signed(diffs[1])} & {_signed(diffs[2])} "
                    + r"\\"
                )
        t2_lines += [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Equal-event full-joint NLL differences relative to \(q_0\).}",
            r"\label{tab:secondary}",
            r"\end{table}",
        ]
        self._write_text("main_table2_model_contrasts.tex", "\n".join(t2_lines))

    def make_main_figure1(self) -> None:
        fig, axes = plt.subplots(
            1, 2, figsize=(7.15, 3.26), sharex=True, sharey=True, gridspec_kw={"wspace": 0.10}
        )
        y_event = np.arange(len(EVENTS))[::-1] + 1
        y_mean = 0
        ev_labels = [
            EVENT_NAME[e] if self.use_tex else EVENT_NAME[e].replace("--", "\u2013")
            for e in EVENTS
        ]

        for idx, task in enumerate(TASKS):
            ax = axes[idx]
            ax.set_axisbelow(True)
            a_values = np.array(
                [mean(self._cell_effects(task, e, POP["agreement"], "joint_nll")) for e in EVENTS]
            )
            d_values = np.array(
                [mean(self._cell_effects(task, e, POP["disagreement"], "joint_nll")) for e in EVENTS]
            )
            for y, a_d, d_d in zip(y_event, a_values, d_values):
                ax.plot([a_d, d_d], [y, y], color=WHITE, linewidth=1.9, solid_capstyle="round", zorder=2)
                ax.plot([a_d, d_d], [y, y], color=LIGHT, linewidth=1.05, solid_capstyle="round", zorder=3)
            ax.scatter(
                a_values, y_event, s=30, marker="o", facecolor=FIG_BLUE, edgecolor=WHITE,
                linewidth=0.60, zorder=5, label="Agreement",
            )
            ax.scatter(
                d_values, y_event, s=36, marker=">", facecolor=FIG_ORANGE, edgecolor=WHITE,
                linewidth=0.60, zorder=5, label="Disagreement",
            )
            mean_a, mean_d = float(np.mean(a_values)), float(np.mean(d_values))
            ax.plot([mean_a, mean_d], [y_mean, y_mean], color=WHITE, linewidth=2.0, solid_capstyle="round", zorder=2)
            ax.plot([mean_a, mean_d], [y_mean, y_mean], color=MID, linewidth=1.10, solid_capstyle="round", zorder=3)
            ax.scatter(mean_a, y_mean, s=36, marker="o", facecolor=WHITE, edgecolor=FIG_BLUE, linewidth=0.85, zorder=5)
            ax.scatter(mean_d, y_mean, s=42, marker=">", facecolor=WHITE, edgecolor=FIG_ORANGE, linewidth=0.85, zorder=5)
            ax.annotate(
                f"${mean_a:+.3f}$", xy=(mean_a, y_mean), xytext=(-7, 0),
                textcoords="offset points", ha="right", va="center", fontsize=9.3, color=FIG_BLUE,
            )
            ax.annotate(
                f"${mean_d:+.3f}$", xy=(mean_d, y_mean), xytext=(7, 0),
                textcoords="offset points", ha="left", va="center", fontsize=9.3, color=FIG_ORANGE,
            )
            ax.axvline(0, color="#000000", linewidth=0.65, zorder=-1)
            ax.axhline(0.52, color=LIGHT, linewidth=0.65, linestyle=(0, (3, 2)))
            ax.set_xlim(-0.42, 0.68)
            ax.set_ylim(-0.72, 7.72)
            title_str = (
                rf"\textbf{{({chr(ord('a') + idx)})  {TASK_NAME[task]}}}"
                if self.use_tex
                else f"({chr(ord('a') + idx)})  {TASK_NAME[task]}"
            )
            ax.set_title(
                title_str,
                loc="left",
                pad=17,
                fontweight="normal" if self.use_tex else "bold",
            )
            ax.text(
                1.0, 1.02,
                r"$\Delta_A<0,\ \Delta_D>0$ in 7/7 events $\cdot$ $p_{\mathrm{Holm}}=0.0156$",
                transform=ax.transAxes, ha="right", va="bottom", color="#4B5563", fontsize=9.1,
            )
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#000000")
            ax.spines["bottom"].set_linewidth(0.75)
            ax.tick_params(axis="y", length=0, labelcolor="#000000")
            ax.tick_params(axis="x", colors="#000000")
            ax.grid(axis="x", color=PALE, linewidth=0.7, zorder=0)
            for tick_value, gridline in zip(ax.get_xticks(), ax.get_xgridlines()):
                if np.isclose(tick_value, 0):
                    gridline.set_visible(False)

        axes[0].set_yticks(list(y_event) + [y_mean])
        axes[0].set_yticklabels(ev_labels + ["Equal-event mean"], color="#000000")
        axes[1].tick_params(axis="y", labelleft=False)
        for ax in axes:
            ax.set_xlabel(r"$\Delta_R=L_R^J(\mathrm{Direct})-L_R^J(q_0)$ (nats)")
            ax.text(
                0.01, -0.285, r"$\leftarrow$ Direct lower NLL",
                transform=ax.transAxes, ha="left", va="top", fontsize=9.1, color="#4B5563",
            )
            ax.text(
                0.99, -0.285, r"$q_0$ lower NLL $\rightarrow$",
                transform=ax.transAxes, ha="right", va="top", fontsize=9.1, color="#4B5563",
            )

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles, labels, loc="upper center", bbox_to_anchor=(0.56, 1.02),
            ncol=2, frameon=False, handletextpad=0.45, columnspacing=1.5,
        )
        fig.subplots_adjust(left=0.23, right=0.99, bottom=0.26, top=0.79)
        fig.savefig(self.out / "main_figure1_event_paired_reversals.pdf", bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)

    def make_main_figure2(self) -> None:
        decomp = []
        for task in TASKS:
            for stratum, pop in [("A", POP["agreement"]), ("D", POP["disagreement"])]:
                rel = mean([mean(self._cell_effects(task, e, pop, "relation_mass_nll")) for e in EVENTS])
                cond = mean([mean(self._cell_effects(task, e, pop, "conditional_pair_nll")) for e in EVENTS])
                tot = mean([mean(self._cell_effects(task, e, pop, "joint_nll")) for e in EVENTS])
                decomp.append({"stratum": stratum, "relation": rel, "residual": cond, "total": tot})

        paths_a, paths_d = [], []
        for event in EVENTS:
            m = self.event_summary[("humanitarian5", event)]["metrics"]
            raw = m["raw_native_methods"]
            ctrl = m["descriptive_projection_controls"]["direct_joint_natural_erm"]
            q0_a = self._smean(raw["q0"], POP["agreement"], "joint_nll")
            q0_d = self._smean(raw["q0"], POP["disagreement"], "joint_nll")
            paths_a.append(
                [
                    self._smean(raw["direct_joint_natural_erm"], POP["agreement"], "joint_nll") - q0_a,
                    self._smean(ctrl["q0_marginal_kl_projection"], POP["agreement"], "joint_nll") - q0_a,
                    self._smean(ctrl["q0_marginal_and_trace_kl_projection"], POP["agreement"], "joint_nll") - q0_a,
                ]
            )
            paths_d.append(
                [
                    self._smean(raw["direct_joint_natural_erm"], POP["disagreement"], "joint_nll") - q0_d,
                    self._smean(ctrl["q0_marginal_kl_projection"], POP["disagreement"], "joint_nll") - q0_d,
                    self._smean(ctrl["q0_marginal_and_trace_kl_projection"], POP["disagreement"], "joint_nll") - q0_d,
                ]
            )
        arr_a = np.array(paths_a, dtype=float)
        arr_d = np.array(paths_d, dtype=float)
        mean_a = arr_a.mean(axis=0)
        mean_d = arr_d.mean(axis=0)

        fig = plt.figure(figsize=(7.15, 3.44))
        gs = fig.add_gridspec(1, 3, width_ratios=[1.32, 1.0, 1.0], wspace=0.39)
        ax0 = fig.add_subplot(gs[0, 0])
        ax1 = fig.add_subplot(gs[0, 1])
        ax2 = fig.add_subplot(gs[0, 2], sharex=ax1)

        labels = ["Informative A", "Informative D", "Humanitarian-5 A", "Humanitarian-5 D"]
        y = np.arange(4)[::-1] * 1.15
        for ypos, row in zip(y, decomp):
            color = FIG_BLUE if row["stratum"] == "A" else FIG_ORANGE
            rel, res, tot = row["relation"], row["residual"], row["total"]
            ax0.annotate(
                "", xy=(rel, ypos), xytext=(0, ypos),
                arrowprops={
                    "arrowstyle": "-|>,head_length=0.55,head_width=0.28",
                    "color": color, "linewidth": 2.0, "mutation_scale": 9,
                    "shrinkA": 0, "shrinkB": 3.8,
                },
            )
            ax0.plot([rel, tot], [ypos, ypos], color=MID, linewidth=0.85, linestyle=(0, (2, 1.5)), zorder=2)
            ax0.scatter(rel, ypos, s=30, marker="o", facecolor=color, edgecolor=WHITE, linewidth=0.60, zorder=3)
            ax0.scatter(tot, ypos, s=40, marker="D", facecolor=WHITE, edgecolor=DARK, linewidth=0.9, zorder=4)
            op = "+" if res >= 0 else "-"
            eq = rf"${rel:+.4f} {op} {abs(res):.4f} \approx {tot:+.4f}$"
            ax0.text(
                -0.242, ypos + 0.30, eq, va="center", ha="left", fontsize=9.5, color=DARK, zorder=5,
                bbox={"boxstyle": "square,pad=0.06", "facecolor": WHITE, "edgecolor": "none", "alpha": 0.96},
            )
        ax0.axvline(0, color="#000000", linewidth=0.65, zorder=0.8)
        ax0.set_yticks(y)
        ax0.set_yticklabels(labels)
        ax0.set_ylim(-0.40, 3.96)
        ax0.set_xlim(-0.25, 0.52)
        ax0.set_xlabel(r"$\Delta_R$ (nats)")
        ax0.set_title(
            r"\textbf{(a)  Equal-Event Decomposition}" if self.use_tex else "(a)  Equal-Event Decomposition",
            loc="left", pad=12, fontweight="normal" if self.use_tex else "bold",
        )
        ax0.spines[["top", "right", "left"]].set_visible(False)
        ax0.spines["bottom"].set_color("#000000")
        ax0.spines["bottom"].set_linewidth(0.75)
        ax0.tick_params(axis="y", length=0, labelcolor="#000000")
        ax0.tick_params(axis="x", colors="#000000")
        ax0.set_axisbelow(True)
        ax0.grid(axis="x", color=PALE, linewidth=0.7, zorder=0.2)

        x = np.arange(3)
        for row_a, row_d in zip(arr_a, arr_d):
            ax1.plot(x, row_a, color=LIGHT, linewidth=0.75, zorder=1)
            ax1.scatter(x, row_a, s=15, marker="o", facecolor=WHITE, edgecolor=FIG_BLUE, linewidth=0.60, zorder=2)
            ax2.plot(x, row_d, color=LIGHT, linewidth=0.75, zorder=1)
            ax2.scatter(x, row_d, s=18, marker=">", facecolor=WHITE, edgecolor=FIG_ORANGE, linewidth=0.60, zorder=2)
        ax1.plot(x, mean_a, color=FIG_BLUE, linewidth=1.9, marker="D", markersize=5.2, zorder=4)
        ax2.plot(x, mean_d, color=FIG_ORANGE, linewidth=1.9, marker="D", markersize=5.2, zorder=4)

        lbox = {"facecolor": WHITE, "edgecolor": "none", "alpha": 0.86, "pad": 0.08}
        for idx, val in enumerate(mean_a):
            offsets = [(24, -9), (24, -8), (-22, 12)]
            ax1.annotate(
                f"${val:+.3f}$", (idx, val), xytext=offsets[idx], textcoords="offset points",
                ha="center", va="center", fontsize=9.5, color=FIG_BLUE, bbox=lbox, zorder=6,
            )
        for idx, val in enumerate(mean_d):
            offsets = [(25, 8), (22, 10), (-11, 20)]
            ax2.annotate(
                f"${val:+.3f}$", (idx, val), xytext=offsets[idx], textcoords="offset points",
                ha="center", va="center", fontsize=9.5, color=FIG_ORANGE, bbox=lbox, zorder=6,
            )

        ax1.set_title(
            r"\textbf{(b)  Agreement ($\Delta_A$)}" if self.use_tex else "(b)  Agreement ($\\Delta_A$)",
            loc="left", pad=12, fontweight="normal" if self.use_tex else "bold",
        )
        ax2.set_title(
            r"\textbf{(c)  Disagreement ($\Delta_D$)}" if self.use_tex else "(c)  Disagreement ($\\Delta_D$)",
            loc="left", pad=12, fontweight="normal" if self.use_tex else "bold",
        )
        ax1.set_ylabel(r"$\Delta_A$ (nats)")
        ax2.set_ylabel(r"$\Delta_D$ (nats)")
        for ax in (ax1, ax2):
            ax.axhspan(-0.005, 0.005, color=mpl.colors.to_rgba(MID, 0.12), zorder=0)
            ax.axhline(0, color="#000000", linewidth=0.65, zorder=0.8)
            ax.set_xticks(x)
            ax.set_xticklabels(["Raw", "$Q_M$", "$Q_{M,\\tau}$"])
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines["bottom"].set_color("#000000")
            ax.spines["left"].set_color("#000000")
            ax.tick_params(axis="both", colors="#000000")
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=PALE, linewidth=0.7, zorder=0.2)
        ax1.set_ylim(-0.36, 0.11)
        ax2.set_ylim(-0.06, 0.35)
        ax1.text(
            0.03, 0.98, r"$\Delta_A \leq -0.005$:" + "\n" + r"7/7 $\rightarrow$ 7/7 $\rightarrow$ 0/7",
            transform=ax1.transAxes, ha="left", va="top", color="#4B5563", fontsize=9.5, linespacing=1.05,
            zorder=5, bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.92, "pad": 0.15},
        )
        ax2.text(
            0.97, 0.98, r"$\Delta_D \geq +0.005$:" + "\n" + r"7/7 $\rightarrow$ 7/7 $\rightarrow$ 4/7",
            transform=ax2.transAxes, ha="right", va="top", color="#4B5563", fontsize=9.5, linespacing=1.05,
            zorder=5, bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.92, "pad": 0.15},
        )
        fig.subplots_adjust(left=0.145, right=0.995, bottom=0.17, top=0.89)
        fig.savefig(self.out / "main_figure2_relation_mass_diagnosis.pdf", bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)

    # ------------------------------------------------------------------
    # Technical Appendix Tables S1, S5--S16 and Figure S1
    # ------------------------------------------------------------------

    def make_appendix_primary_artifacts(self) -> None:
        # Table S1: Event composition
        rows_s1 = []
        lines = [
            r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{lrrr}", r"\toprule",
            r"Event & Posts & Info.\ \(D\) (\%) & Hum.-5 \(D\) (\%) \\", r"\midrule",
        ]
        totals = {"posts": 0, "informative": 0, "humanitarian5": 0}
        info_rates, hum_rates = [], []
        for event in EVENTS:
            info = self.pop_by_key[("informative", event)]
            hum = self.pop_by_key[("humanitarian5", event)]
            n = int(info["full_row_count"])
            di, dh = int(info["natural_disagreement_row_count"]), int(hum["natural_disagreement_row_count"])
            ri, rh = float(info["disagreement_rate"]), float(hum["disagreement_rate"])
            info_rates.append(ri)
            hum_rates.append(rh)
            totals["posts"] += n
            totals["informative"] += di
            totals["humanitarian5"] += dh
            lines.append(
                f"{EVENT_SHORT[event]} & {n:,} & {di:,} ({100*ri:.1f}\\%) & {dh:,} ({100*rh:.1f}\\%) " + r"\\"
            )
            rows_s1.append(
                {
                    "event": event, "posts": n,
                    "informative_disagreement": di, "informative_disagreement_rate": ri,
                    "humanitarian5_disagreement": dh, "humanitarian5_disagreement_rate": rh,
                }
            )
        pi = totals["informative"] / totals["posts"]
        ph = totals["humanitarian5"] / totals["posts"]
        lines += [
            r"\midrule",
            f"Total & {totals['posts']:,} & {totals['informative']:,} ({100*pi:.1f}\\%) & {totals['humanitarian5']:,} ({100*ph:.1f}\\%) " + r"\\",
            f"Equal-event & --- & {100*mean(info_rates):.1f}\\% & {100*mean(hum_rates):.1f}\\% " + r"\\",
            r"\bottomrule", r"\end{tabular}",
            r"\caption{Retained posts and naturally disagreeing native-label pairs (\(D=\{Y^t\ne Y^v\}\)) by disaster after cross-event duplicate removal.}",
            r"\label{tab:supp:event-counts}", r"\end{table}",
        ]
        self._write_text("table_event_composition.tex", "\n".join(lines))
        self._write_csv("event_composition.csv", rows_s1)

        # Table S5: Per-event primary effects
        rows_s5 = []
        lines = [
            r"\begin{table*}[t]", r"\centering", r"\small", r"\begin{tabular}{llrrrrr}", r"\toprule",
            r"Task & Held-out event & \(N_A\) & \(N_D\) & \(\Delta_A\) & \(\Delta_D\) & \(\Delta_{\mathrm{full}}\) \\",
            r"\midrule",
        ]
        for t_idx, task in enumerate(TASKS):
            if t_idx:
                lines.append(r"\midrule")
            ev_da, ev_dd, ev_df = [], [], []
            for event in EVENTS:
                pop = self.pop_by_key[(task, event)]
                da = self._cell_effects(task, event, POP["agreement"], "joint_nll")
                dd = self._cell_effects(task, event, POP["disagreement"], "joint_nll")
                df = self._cell_effects(task, event, POP["full"], "joint_nll")
                ev_da.append(mean(da))
                ev_dd.append(mean(dd))
                ev_df.append(mean(df))
                lines.append(
                    f"{TASK_NAME[task]} & {EVENT_NAME[event]} & {pop['natural_agreement_row_count']:,} & "
                    f"{pop['natural_disagreement_row_count']:,} & {_format_mean_sd(da)} & "
                    f"{_format_mean_sd(dd)} & {_format_mean_sd(df)} " + r"\\"
                )
                rows_s5.append(
                    {
                        "task": task, "event": event,
                        "n_agreement": pop["natural_agreement_row_count"],
                        "n_disagreement": pop["natural_disagreement_row_count"],
                        "delta_agreement_mean": mean(da), "delta_agreement_seed_sd": stdev(da),
                        "delta_disagreement_mean": mean(dd), "delta_disagreement_seed_sd": stdev(dd),
                        "delta_full_mean": mean(df), "delta_full_seed_sd": stdev(df),
                    }
                )
            lines.append(
                f"{TASK_NAME[task]} & Equal-event mean & --- & --- & "
                f"{_signed(mean(ev_da))} & {_signed(mean(ev_dd))} & {_signed(mean(ev_df))} " + r"\\"
            )
        lines += [
            r"\bottomrule", r"\end{tabular}",
            r"\caption{Complete event-level Direct--\(q_0\) full-joint NLL contrasts (three-seed mean \(\pm\) sample SD; negative values favor Direct).}",
            r"\label{tab:supp:primary-events}", r"\end{table*}",
        ]
        self._write_text("table_primary_effects.tex", "\n".join(lines))
        self._write_csv("primary_effects.csv", rows_s5)

        # Table S6: All-model risk levels
        rows_s6 = []
        lines = [
            r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{lrrr}", r"\toprule",
            r"Forecast & Full & Agreement & Disagreement \\", r"\midrule",
        ]
        for t_idx, task in enumerate(TASKS):
            if t_idx:
                lines.append(r"\midrule")
            lines.append(rf"\multicolumn{{4}}{{l}}{{\emph{{{TASK_NAME[task]}}}}} \\")
            raw = self.task_summary[task]["equal_event_metrics"]["raw_native_methods"]
            for method in METHODS:
                vals = [self._smean(raw[method], POP[p], "joint_nll") for p in ("full", "agreement", "disagreement")]
                lines.append(f"{METHOD_NAME[method]} & {vals[0]:.4f} & {vals[1]:.4f} & {vals[2]:.4f} " + r"\\")
                rows_s6.append(
                    {
                        "task": task, "method": method,
                        "full_joint_nll": vals[0], "agreement_joint_nll": vals[1], "disagreement_joint_nll": vals[2],
                    }
                )
        lines += [
            r"\bottomrule", r"\end{tabular}",
            r"\caption{Equal-event full-joint NLL levels across raw native-pair forecasts (three seeds averaged within each event, seven events weighted equally).}",
            r"\label{tab:supp:all-model-risks}", r"\end{table}",
        ]
        self._write_text("table_all_model_risks.tex", "\n".join(lines))
        self._write_csv("all_model_risks.csv", rows_s6)

        # Table S7: Tie-band sensitivity
        rows_s7 = []
        lines = [
            r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{lrrr}", r"\toprule",
            r"Task & Tie band & Pair--events & Events \\", r"\midrule",
        ]
        for tol in (0.0, 0.001, 0.005, 0.010):
            _, summ = self._reversal_records(tol)
            for task in TASKS:
                pairs, evs = summ[task]
                lines.append(f"{TASK_NAME[task]} & {tol:.3f} & {pairs}/70 & {evs}/7 " + r"\\")
                rows_s7.append(
                    {"task": task, "tolerance": tol, "reversed_pair_events": pairs, "events_with_reversal": evs}
                )
        lines += [
            r"\bottomrule", r"\end{tabular}",
            r"\caption{Sensitivity of strict full-joint model-order reversals to the tie band (in nats; prespecified band: 0.005) across 10 unordered forecast pairs and seven events.}",
            r"\label{tab:supp:reversal-tolerance}", r"\end{table}",
        ]
        self._write_text("table_reversal_tolerance.tex", "\n".join(lines))
        self._write_csv("reversal_tolerance.csv", rows_s7)

        # Table S8: Exact per-event decomposition
        rows_s8 = []
        keys_s8 = [
            "agreement_joint", "agreement_mass", "agreement_conditional",
            "disagreement_joint", "disagreement_mass", "disagreement_conditional",
        ]
        lines = [
            r"\begin{table*}[t]", r"\centering", r"\small", r"\begin{tabular}{llrrrrrr}", r"\toprule",
            r"Task & Held-out event & \(\Delta L_A^J\) & \(\Delta M_A\) & \(\Delta C_A\) & \(\Delta L_D^J\) & \(\Delta M_D\) & \(\Delta C_D\) \\",
            r"\midrule",
        ]
        for t_idx, task in enumerate(TASKS):
            if t_idx:
                lines.append(r"\midrule")
            task_rows = []
            for event in EVENTS:
                vals = []
                row: dict[str, Any] = {"task": task, "event": event}
                for rel, pop in (("agreement", POP["agreement"]), ("disagreement", POP["disagreement"])):
                    for metric, short in (
                        ("joint_nll", "joint"),
                        ("relation_mass_nll", "mass"),
                        ("conditional_pair_nll", "conditional"),
                    ):
                        eff = mean(self._cell_effects(task, event, pop, metric))
                        vals.append(eff)
                        row[f"{rel}_{short}"] = eff
                lines.append(
                    f"{TASK_NAME[task]} & {EVENT_NAME[event]} & " + " & ".join(_signed(v) for v in vals) + " " + r"\\"
                )
                rows_s8.append(row)
                task_rows.append(row)
            lines.append(
                f"{TASK_NAME[task]} & Equal-event mean & "
                + " & ".join(_signed(mean([r[k] for r in task_rows])) for k in keys_s8)
                + " " + r"\\"
            )
        lines += [
            r"\bottomrule", r"\end{tabular}",
            r"\caption{Event-level exact log-loss accounting for Direct minus \(q_0\). Within each relation \(R\in\{A,D\}\), \(\Delta L_R^J=\Delta M_R+\Delta C_R\) before display rounding.}",
            r"\label{tab:supp:decomposition}", r"\end{table*}",
        ]
        self._write_text("table_decomposition.tex", "\n".join(lines))
        self._write_csv("decomposition.csv", rows_s8)

        # Table S9: Minimum-KL projection paths
        rows_s9 = []
        keys_s9 = [
            "agreement_raw", "agreement_match_m", "agreement_match_m_trace",
            "disagreement_raw", "disagreement_match_m", "disagreement_match_m_trace",
        ]
        lines = [
            r"\begin{table*}[t]", r"\centering", r"\small", r"\begin{tabular}{llrrrrrr}", r"\toprule",
            r"& & \multicolumn{3}{c}{Agreement contrast (\(\Delta_A\))} & \multicolumn{3}{c}{Disagreement contrast (\(\Delta_D\))} \\",
            r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
            r"Task & Held-out event & Raw & Match \(M\) & Match \(M,\tau_A\) & Raw & Match \(M\) & Match \(M,\tau_A\) \\",
            r"\midrule",
        ]
        for t_idx, task in enumerate(TASKS):
            if t_idx:
                lines.append(r"\midrule")
            task_rows = []
            for event in EVENTS:
                metrics = self.event_summary[(task, event)]["metrics"]
                raw = metrics["raw_native_methods"]
                ctrl = metrics["descriptive_projection_controls"]["direct_joint_natural_erm"]
                vals = []
                row = {"task": task, "event": event}
                for rel, pop in (("agreement", POP["agreement"]), ("disagreement", POP["disagreement"])):
                    q0_nll = self._smean(raw["q0"], pop, "joint_nll")
                    cands = [
                        self._smean(raw["direct_joint_natural_erm"], pop, "joint_nll"),
                        self._smean(ctrl["q0_marginal_kl_projection"], pop, "joint_nll"),
                        self._smean(ctrl["q0_marginal_and_trace_kl_projection"], pop, "joint_nll"),
                    ]
                    effs = [c - q0_nll for c in cands]
                    vals.extend(effs)
                    for suffix, eff in zip(("raw", "match_m", "match_m_trace"), effs):
                        row[f"{rel}_{suffix}"] = eff
                lines.append(
                    f"{TASK_NAME[task]} & {EVENT_NAME[event]} & " + " & ".join(_signed(v) for v in vals) + " " + r"\\"
                )
                rows_s9.append(row)
                task_rows.append(row)
            lines.append(
                f"{TASK_NAME[task]} & Equal-event mean & "
                + " & ".join(_signed(mean([r[k] for r in task_rows])) for k in keys_s9)
                + " " + r"\\"
            )
        lines += [
            r"\bottomrule", r"\end{tabular}",
            r"\caption{Complete Direct--\(q_0\) full-joint NLL contrasts along the two independently computed minimum-KL projection controls.}",
            r"\label{tab:supp:projection-paths}", r"\end{table*}",
        ]
        self._write_text("table_projection_paths.tex", "\n".join(lines))
        self._write_csv("projection_paths.csv", rows_s9)

        # Tables S10, S11, S12: Classification, marginal/calibration, agreement compatibility
        class_rows, prob_rows = [], []
        class_lines = [
            r"\begin{table*}[t]", r"\centering", r"\small", r"\begin{tabular}{llrrrrrr}", r"\toprule",
            r"Task & Forecast & Pair Acc. & Pair F1 & Text Acc. & Text F1 & Image Acc. & Image F1 \\", r"\midrule",
        ]
        prob_lines = [
            r"\begin{table*}[t]", r"\centering", r"\small", r"\begin{tabular}{llrrrrrrr}", r"\toprule",
            r"Task & Forecast & Text NLL & Image NLL & Rel.\ Acc. & Rel.\ F1 & Brier & ECE & MCE \\", r"\midrule",
        ]
        for t_idx, task in enumerate(TASKS):
            if t_idx:
                class_lines.append(r"\midrule")
                prob_lines.append(r"\midrule")
            raw = self.task_summary[task]["equal_event_metrics"]["raw_native_methods"]
            for method in METHODS:
                full = raw[method]["populations"]["full"]
                c_vals = [
                    full["pair_accuracy"]["mean"], full["pair_macro_f1_fixed_k_squared"]["mean"],
                    full["text_accuracy"]["mean"], full["text_macro_f1_fixed_k"]["mean"],
                    full["image_accuracy"]["mean"], full["image_macro_f1_fixed_k"]["mean"],
                ]
                p_vals = [
                    full["text_nll"]["mean"], full["image_nll"]["mean"],
                    full["relation_accuracy"]["mean"], full["relation_macro_f1_fixed_2"]["mean"],
                    full["agreement_brier"]["mean"], full["agreement_ece"]["mean"], full["agreement_mce"]["mean"],
                ]
                class_lines.append(f"{TASK_NAME[task]} & {METHOD_NAME[method]} & " + " & ".join(f"{x:.4f}" for x in c_vals) + " " + r"\\")
                prob_lines.append(f"{TASK_NAME[task]} & {METHOD_NAME[method]} & " + " & ".join(f"{x:.4f}" for x in p_vals) + " " + r"\\")
                class_rows.append(
                    dict(zip(["task", "method", "pair_accuracy", "pair_macro_f1", "text_accuracy", "text_macro_f1", "image_accuracy", "image_macro_f1"], [task, method, *c_vals]))
                )
                prob_rows.append(
                    dict(zip(["task", "method", "text_nll", "image_nll", "relation_accuracy", "relation_macro_f1", "agreement_brier", "agreement_ece", "agreement_mce"], [task, method, *p_vals]))
                )
        class_lines += [
            r"\bottomrule", r"\end{tabular}",
            r"\caption{Equal-event complete-population classification outcomes (macro-F1 averaged over the fixed \(K^2\) or \(K\) support).}",
            r"\label{tab:supp:classification}", r"\end{table*}",
        ]
        prob_lines += [
            r"\bottomrule", r"\end{tabular}",
            r"\caption{Equal-event native-marginal NLL and binary agreement-relation outcomes (\(\tau_A(q)\) scored against \(\mathbf{1}_A\) on the complete population).}",
            r"\label{tab:supp:marginal-calibration}", r"\end{table*}",
        ]
        self._write_text("table_classification.tex", "\n".join(class_lines))
        self._write_text("table_marginal_calibration.tex", "\n".join(prob_lines))
        self._write_csv("classification.csv", class_rows)
        self._write_csv("marginal_calibration.csv", prob_rows)

        compat_rows = []
        comp_lines = [
            r"\begin{table*}[t]", r"\centering", r"\small", r"\begin{tabular}{lrrrrrr}", r"\toprule",
            r"& \multicolumn{3}{c}{Informative} & \multicolumn{3}{c}{Humanitarian-5} \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
            r"Forecast & Cond.\ NLL & Accuracy & Macro-F1 & Cond.\ NLL & Accuracy & Macro-F1 \\",
            r"\midrule",
        ]
        info_c = self.task_summary["informative"]["equal_event_metrics"]["agreement_compatibility"]
        hum_c = self.task_summary["humanitarian5"]["equal_event_metrics"]["agreement_compatibility"]
        for method in METHODS + ["agreed_fusion_natural_erm"]:
            im, hm = info_c[method], hum_c[method]
            inll, iacc, if1 = im["conditional_kway_nll"]["mean"], im["accuracy"]["mean"], im["macro_f1_fixed_k"]["mean"]
            hnll, hacc, hf1 = hm["conditional_kway_nll"]["mean"], hm["accuracy"]["mean"], hm["macro_f1_fixed_k"]["mean"]
            comp_lines.append(
                f"{METHOD_NAME[method]} & {inll:.4f} & {iacc:.4f} & {if1:.4f} & {hnll:.4f} & {hacc:.4f} & {hf1:.4f} " + r"\\"
            )
            for t_name, nll_v, acc_v, f1_v in (("informative", inll, iacc, if1), ("humanitarian5", hnll, hacc, hf1)):
                compat_rows.append({"task": t_name, "method": method, "conditional_nll": nll_v, "accuracy": acc_v, "macro_f1": f1_v})
        comp_lines += [
            r"\bottomrule", r"\end{tabular}",
            r"\caption{Equal-event agreement-conditioned \(K\)-way evaluation on agreement rows (\(A\)).}",
            r"\label{tab:supp:agreement-compatibility}", r"\end{table*}",
        ]
        self._write_text("table_agreement_compatibility.tex", "\n".join(comp_lines))
        self._write_csv("agreement_compatibility.csv", compat_rows)

    def make_appendix_figure_s1(self) -> None:
        teal, plum = "#176B63", "#6D467B"
        tile_bg, tile_edge = "#F3F4F6", "#DFE2E6"
        items = {(x["task"], x["outer_event"]): x for x in self.rankings["event_seed_averaged"]}
        first = items[("informative", EVENTS[0])]["pairwise_orders"]
        pairs = [(x["left"], x["right"]) for x in first]
        fig_name = {
            "q0": r"$q_0$",
            "direct_joint_natural_erm": "Direct",
            "anchored_rank8_natural_erm": "Rank-8",
            "cross_conditioned_natural_erm": "Cross",
            "direct_joint_event_relation_groupdro": "GroupDRO",
        }
        sep = r" vs.\ " if self.use_tex else " vs. "
        pair_labels = [f"{fig_name[l]}{sep}{fig_name[r]}" for l, r in pairs]
        short_events = [
            EVENT_SHORT[e] if self.use_tex else EVENT_SHORT[e].replace("--", "\u2013")
            for e in EVENTS
        ]

        fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.48), sharey=True, gridspec_kw={"wspace": 0.08})
        n_rows, n_cols = len(pairs), len(EVENTS)
        cell_w, cell_h = 0.89, 0.86

        for idx, (ax, task) in enumerate(zip(axes, TASKS)):
            matrix = np.zeros((n_rows, n_cols), dtype=int)
            for col, event in enumerate(EVENTS):
                lookup = {(x["left"], x["right"]): x for x in items[(task, event)]["pairwise_orders"]}
                for row, pair in enumerate(pairs):
                    x = lookup[pair]
                    full = float(x["full_left_minus_right_nll"])
                    agreement = float(x["agreement_left_minus_right_nll"])
                    if abs(full) >= 0.005 and abs(agreement) >= 0.005 and full * agreement < 0:
                        matrix[row, col] = 1 if full < 0 else -1

            for row in range(n_rows):
                yc = n_rows - 1 - row
                for col in range(n_cols):
                    val = matrix[row, col]
                    fc, ec = (teal, teal) if val == 1 else (plum, plum) if val == -1 else (tile_bg, tile_edge)
                    ax.add_patch(
                        Rectangle((col - cell_w / 2, yc - cell_h / 2), cell_w, cell_h, facecolor=fc, edgecolor=ec, linewidth=0.55, zorder=2)
                    )
                    if val != 0:
                        arrow = (
                            (r"$\boldsymbol{\rightarrow}$" if val == 1 else r"$\boldsymbol{\leftarrow}$")
                            if self.use_tex
                            else ("\u2192" if val == 1 else "\u2190")
                        )
                        ax.text(col, yc, arrow, ha="center", va="center", fontsize=10.0, color=WHITE, fontweight="bold", zorder=3)

            ax.set_xlim(-0.52, n_cols - 0.48)
            ax.set_ylim(-0.52, n_rows - 0.48)
            ax.set_xticks(range(n_cols))
            ax.set_xticklabels(short_events, rotation=32, ha="right", color="#000000")
            ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
            ax.tick_params(axis="both", length=0)
            p_let = chr(ord("a") + idx)
            ax.set_title(
                rf"\textbf{{({p_let})  {TASK_NAME[task]}}}" if self.use_tex else f"({p_let})  {TASK_NAME[task]}",
                loc="left", pad=7, color="#000000", fontweight="normal" if self.use_tex else "bold",
            )

        axes[0].set_yticks([n_rows - 1 - r for r in range(n_rows)])
        axes[0].set_yticklabels(pair_labels, color="#000000")
        axes[1].tick_params(axis="y", labelleft=False)
        fig.subplots_adjust(left=0.22, right=0.99, bottom=0.18, top=0.91)
        fig.savefig(self.out / "figure_reversal_inventory.pdf", bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)

    def make_appendix_generalizability_tables(self) -> None:
        # Table S13: Full-encoder CLIP fine-tuning
        csv_e2e = []
        lines = [
            r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3.6pt}",
            r"\begin{tabular}{lllrrrrrr}", r"\toprule",
            r"Held-out event & Val. & Ep. & \(\Delta_{\mathrm{full}}\) & \(\Delta_A\) & \(\Delta M_A\) & \(\Delta C_A\) & \(\Delta_D\) & \(\Delta_{\mathrm{F1}}\) \\",
            r"\midrule",
        ]
        for run_idx, (run_label, bundle) in enumerate(
            [("Initial execution", self.e2e_init), ("Independent repeat execution", self.e2e_rep)]
        ):
            if run_idx:
                lines.append(r"\midrule")
            lines.append(rf"\multicolumn{{9}}{{l}}{{\emph{{{run_label}}}}} \\")
            ev_map = bundle["event_seed_averaged"]
            for event in EVENTS:
                sel_e = self.e2e_sel[event]
                val_ev = EVENT_SHORT[sel_e["q0"]["validation_event"]]
                ep_q0 = int(sel_e["q0"]["chosen"]["epoch"])
                ep_dir = int(sel_e["direct"]["chosen"]["epoch"])
                d, q = ev_map[event]["direct"], ev_map[event]["q0"]
                dfull = d["full"]["joint_nll"] - q["full"]["joint_nll"]
                da = d["natural_agreement"]["joint_nll"] - q["natural_agreement"]["joint_nll"]
                dma = d["natural_agreement"]["relation_mass_nll"] - q["natural_agreement"]["relation_mass_nll"]
                dca = d["natural_agreement"]["conditional_pair_nll"] - q["natural_agreement"]["conditional_pair_nll"]
                dd = d["natural_disagreement"]["joint_nll"] - q["natural_disagreement"]["joint_nll"]
                df1 = d["full"]["pair_macro_f1_fixed_k_squared"] - q["full"]["pair_macro_f1_fixed_k_squared"]
                lines.append(
                    f"{EVENT_SHORT[event]} & {val_ev} & {ep_q0}/{ep_dir} & {_signed(dfull)} & "
                    f"{_signed(da)} & {_signed(dma)} & {_signed(dca)} & {_signed(dd)} & {_signed(df1)} " + r"\\"
                )
                csv_e2e.append(
                    {
                        "run": "initial" if run_idx == 0 else "repeat", "event": event,
                        "val_event": sel_e["q0"]["validation_event"], "ep_q0": ep_q0, "ep_direct": ep_dir,
                        "delta_full": dfull, "delta_agreement": da, "delta_agreement_mass": dma,
                        "delta_agreement_cond": dca, "delta_disagreement": dd, "delta_full_macro_f1": df1,
                    }
                )
            eq = bundle["equal_event_seed_averaged"]
            inf = bundle["uncertainty"]["inference"]
            eq_dfull = eq["direct"]["full"]["joint_nll"] - eq["q0"]["full"]["joint_nll"]
            eq_da = eq["direct"]["natural_agreement"]["joint_nll"] - eq["q0"]["natural_agreement"]["joint_nll"]
            eq_dma = eq["direct"]["natural_agreement"]["relation_mass_nll"] - eq["q0"]["natural_agreement"]["relation_mass_nll"]
            eq_dca = eq["direct"]["natural_agreement"]["conditional_pair_nll"] - eq["q0"]["natural_agreement"]["conditional_pair_nll"]
            eq_dd = eq["direct"]["natural_disagreement"]["joint_nll"] - eq["q0"]["natural_disagreement"]["joint_nll"]
            eq_df1 = eq["direct"]["full"]["pair_macro_f1_fixed_k_squared"] - eq["q0"]["full"]["pair_macro_f1_fixed_k_squared"]
            dfull_disp = _signed(eq_dfull, digits=5 if 0.0 < abs(eq_dfull) < 5e-5 else 4)
            lines.append(
                f"Equal-event mean & --- & --- & {dfull_disp} & {_signed(eq_da)} & "
                f"{_signed(eq_dma)} & {_signed(eq_dca)} & {_signed(eq_dd)} & {_signed(eq_df1)} " + r"\\"
            )
            lines.append(
                r"95\% CI & --- & --- & "
                f"{_fmt_ci(inf['full']['joint_nll']['paired_event_bootstrap_ci95'])} & "
                f"{_fmt_ci(inf['natural_agreement']['joint_nll']['paired_event_bootstrap_ci95'])} & "
                r"--- & --- & "
                f"{_fmt_ci(inf['natural_disagreement']['joint_nll']['paired_event_bootstrap_ci95'])} & --- \\"
            )
        lines += [
            r"\bottomrule", r"\end{tabular}",
            r"\caption{Full-encoder CLIP ViT-L/14 fine-tuning on Humanitarian-5 (Direct minus \(q_0\)).}",
            r"\label{tab:supp:e2e-clip}", r"\end{table*}",
        ]
        self._write_text("table_e2e_clip.tex", "\n".join(lines))
        self._write_csv("e2e_clip.csv", csv_e2e)

        # Tables S14 & S15: Zero-shot Qwen3-VL-8B-Instruct
        prim, excl = self.qwen["primary"], self.qwen["excluding_128_development_rows"]
        rev_a = set(prim["full_vs_agreement_joint_nll_ordering_changes"])
        rev_c = set(prim["full_vs_conditioned_agreement_nll_ordering_changes"])
        assert set(excl["full_vs_agreement_joint_nll_ordering_changes"]) == rev_a
        assert set(excl["full_vs_conditioned_agreement_nll_ordering_changes"]) == rev_c

        q_ev_rows = []
        lines = [
            r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{5.0pt}",
            r"\begin{tabular}{lrrrrrrr}", r"\toprule",
            r"Event & \(\Delta_{\mathrm{full}}\) & \(\Delta_A\) & \(\Delta M_A\) & \(\Delta C_A\) & \(\Delta_D\) & Ind.\ F1 & Joint F1 \\",
            r"\midrule",
        ]
        for event in EVENTS:
            ev = prim["by_event"][event]
            dfull = ev["full"]["joint_minus_independent"]["joint_nll"]
            da = ev["agreement"]["joint_minus_independent"]["joint_nll"]
            dma = ev["agreement"]["joint_minus_independent"]["relation_mass_nll"]
            dca = ev["agreement"]["joint_minus_independent"]["conditional_nll"]
            dd = ev["disagreement"]["joint_minus_independent"]["joint_nll"]
            f1_i = ev["full"]["independent"]["native_pair_macro_f1"]
            f1_j = ev["full"]["joint"]["native_pair_macro_f1"]
            tag = (
                r"\textsuperscript{\(\dagger\ddagger\)}" if (event in rev_a and event in rev_c)
                else r"\textsuperscript{\(\dagger\)}" if event in rev_a
                else r"\textsuperscript{\(\ddagger\)}" if event in rev_c
                else ""
            )
            lines.append(
                f"{EVENT_NAME[event]}{tag} & {_signed(dfull)} & {_signed(da)} & {_signed(dma)} & "
                f"{_signed(dca)} & {_signed(dd)} & {f1_i:.4f} & {f1_j:.4f} " + r"\\"
            )
            q_ev_rows.append(
                {
                    "event": event, "delta_full": dfull, "delta_agreement": da,
                    "delta_agreement_mass": dma, "delta_agreement_cond": dca,
                    "delta_disagreement": dd, "ind_macro_f1": f1_i, "joint_macro_f1": f1_j,
                    "reversed_full_vs_A": int(event in rev_a), "reversed_full_vs_cond_A": int(event in rev_c),
                }
            )
        eq, ex_eq = prim["equal_event_means"], excl["equal_event_means"]
        lines += [
            r"\midrule",
            r"Equal-event mean & "
            f"{_signed(eq['full']['joint_minus_independent']['joint_nll'])} & "
            f"{_signed(eq['agreement']['joint_minus_independent']['joint_nll'])} & "
            f"{_signed(eq['agreement']['joint_minus_independent']['relation_mass_nll'])} & "
            f"{_signed(eq['agreement']['joint_minus_independent']['conditional_nll'])} & "
            f"{_signed(eq['disagreement']['joint_minus_independent']['joint_nll'])} & "
            f"{eq['full']['independent']['native_pair_macro_f1']:.4f} & "
            f"{eq['full']['joint']['native_pair_macro_f1']:.4f} " + r"\\",
            r"95\% bootstrap CI & "
            f"{_fmt_ci(eq['full']['joint_nll_difference_event_bootstrap_95ci'])} & "
            f"{_fmt_ci(eq['agreement']['joint_nll_difference_event_bootstrap_95ci'])} & "
            r"--- & --- & "
            f"{_fmt_ci(eq['disagreement']['joint_nll_difference_event_bootstrap_95ci'])} & --- & --- \\",
            r"Excl.\ 128 pilot posts & "
            f"{_signed(ex_eq['full']['joint_minus_independent']['joint_nll'])} & "
            f"{_signed(ex_eq['agreement']['joint_minus_independent']['joint_nll'])} & "
            f"{_signed(ex_eq['agreement']['joint_minus_independent']['relation_mass_nll'])} & "
            f"{_signed(ex_eq['agreement']['joint_minus_independent']['conditional_nll'])} & "
            f"{_signed(ex_eq['disagreement']['joint_minus_independent']['joint_nll'])} & "
            f"{ex_eq['full']['independent']['native_pair_macro_f1']:.4f} & "
            f"{ex_eq['full']['joint']['native_pair_macro_f1']:.4f} " + r"\\",
            r"\bottomrule", r"\end{tabular}",
            r"\caption{Zero-shot Qwen3-VL-8B-Instruct on Humanitarian-5 (joint minus independent).}",
            r"\label{tab:supp:qwen-events}", r"\end{table*}",
        ]
        self._write_text("table_qwen_events.tex", "\n".join(lines))
        self._write_csv("qwen_events.csv", q_ev_rows)

        q_map_rows = []
        mlines = [
            r"\begin{table*}[t]", r"\centering", r"\small", r"\begin{tabular}{lrrrrrrr}", r"\toprule",
            r"Mapping & \(\Delta_{\mathrm{full}}\) & \(\Delta_A\) & \(\Delta M_A\) & \(\Delta C_A\) & \(\Delta_D\) & Full vs.\ \(L_A^J\) & Full vs.\ \(C_A\) \\",
            r"\midrule",
        ]
        for idx in range(5):
            m = self.qwen["by_mapping"][str(idx)]
            meq = m["equal_event_means"]
            dfull = meq["full"]["joint_minus_independent"]["joint_nll"]
            da = meq["agreement"]["joint_minus_independent"]["joint_nll"]
            dma = meq["agreement"]["joint_minus_independent"]["relation_mass_nll"]
            dca = meq["agreement"]["joint_minus_independent"]["conditional_nll"]
            dd = meq["disagreement"]["joint_minus_independent"]["joint_nll"]
            ra = len(m["full_vs_agreement_joint_nll_ordering_changes"])
            rc = len(m["full_vs_conditioned_agreement_nll_ordering_changes"])
            mlines.append(
                f"Rotation {idx+1} & {_signed(dfull)} & {_signed(da)} & {_signed(dma)} & "
                f"{_signed(dca)} & {_signed(dd)} & {ra}/{len(EVENTS)} & {rc}/{len(EVENTS)} " + r"\\"
            )
            q_map_rows.append(
                {
                    "mapping": f"rotation_{idx+1}", "delta_full": dfull, "delta_agreement": da,
                    "delta_agreement_mass": dma, "delta_agreement_cond": dca,
                    "delta_disagreement": dd, "reversals_full_vs_A": ra, "reversals_full_vs_cond_A": rc,
                }
            )
        mlines += [
            r"\midrule",
            r"5-mapping ensemble & "
            f"{_signed(eq['full']['joint_minus_independent']['joint_nll'])} & "
            f"{_signed(eq['agreement']['joint_minus_independent']['joint_nll'])} & "
            f"{_signed(eq['agreement']['joint_minus_independent']['relation_mass_nll'])} & "
            f"{_signed(eq['agreement']['joint_minus_independent']['conditional_nll'])} & "
            f"{_signed(eq['disagreement']['joint_minus_independent']['joint_nll'])} & "
            f"{len(rev_a)}/{len(EVENTS)} & {len(rev_c)}/{len(EVENTS)} " + r"\\",
            r"\bottomrule", r"\end{tabular}",
            r"\caption{Single-mapping sensitivity for zero-shot Qwen3-VL-8B-Instruct across the five cyclic A--E label rotations.}",
            r"\label{tab:supp:qwen-mappings}", r"\end{table*}",
        ]
        self._write_text("table_qwen_mappings.tex", "\n".join(mlines))
        self._write_csv("qwen_mappings.csv", q_map_rows)

        # Table S16: MVSA-Single (directly from results/mvsa_single/scores.json)
        mvsa_cells = self.mvsa["cells"]
        mvsa_means = self.mvsa["mean_of_seed_metrics_not_ensemble"]
        mvsa_boot = self.mvsa["paired_group_bootstrap"]["populations"]
        mvsa_csv = []
        lines = [
            r"\begin{table*}[t]", r"\centering", r"\small", r"\begin{tabular}[t]{lrrr}", r"\toprule",
            r"\multicolumn{4}{l}{\emph{(a) Per-seed contrasts (Direct\({}-q_0\))}} \\", r"\midrule",
            r"Seed & \(\Delta_{\mathrm{full}}\) & \(\Delta_A\) & \(\Delta_D\) \\", r"\midrule",
        ]
        for seed in (13, 37, 71):
            q_pop = next(c["metrics"]["populations"] for c in mvsa_cells if c["seed"] == seed and c["method"] == "q0")
            d_pop = next(c["metrics"]["populations"] for c in mvsa_cells if c["seed"] == seed and c["method"] == "direct_joint_natural_erm")
            df = d_pop["full"]["joint_nll"] - q_pop["full"]["joint_nll"]
            da = d_pop["natural_agreement"]["joint_nll"] - q_pop["natural_agreement"]["joint_nll"]
            dd = d_pop["natural_disagreement"]["joint_nll"] - q_pop["natural_disagreement"]["joint_nll"]
            assert df >= 0.005 and da <= -0.005
            lines.append(f"Seed {seed} & {_signed(df)} & {_signed(da)} & {_signed(dd)} " + r"\\")
            mvsa_csv.append({"section": "per_seed", "label": f"seed_{seed}", "col1": df, "col2": da, "col3": dd})

        lines += [
            r"\midrule", r"\multicolumn{4}{l}{\emph{(b) 3-seed mean NLL and macro-F1}} \\", r"\midrule",
            r"Stratum & \(q_0\) NLL & Direct NLL & F1 (\(q_0\)/Dir.) \\", r"\midrule",
        ]
        for pop_label, pop_key in [
            (r"Full (\(N=974\))", "full"),
            (r"\(A\) (\(N=509\))", "natural_agreement"),
            (r"\(D\) (\(N=465\))", "natural_disagreement"),
        ]:
            qn = mvsa_means["q0"]["populations"][pop_key]["joint_nll"]
            dn = mvsa_means["direct_joint_natural_erm"]["populations"][pop_key]["joint_nll"]
            qf = mvsa_means["q0"]["populations"][pop_key]["pair_macro_f1_fixed_k_squared"]
            df1 = mvsa_means["direct_joint_natural_erm"]["populations"][pop_key]["pair_macro_f1_fixed_k_squared"]
            lines.append(f"{pop_label} & {qn:.4f} & {dn:.4f} & {qf:.4f}/{df1:.4f} " + r"\\")

        lines += [
            r"\bottomrule", r"\end{tabular}\hspace{1.5em}%",
            r"\begin{tabular}[t]{llrr}", r"\toprule",
            r"\multicolumn{4}{l}{\emph{(c) Paired group bootstrap (Direct\({}-q_0\))}} \\", r"\midrule",
            r"Stratum & Term & Difference & 95\% group CI \\", r"\midrule",
        ]
        for pop_short, pop_key in [("Full", "full"), (r"\(A\)", "natural_agreement"), (r"\(D\)", "natural_disagreement")]:
            for coord_label, coord_key in [
                (r"Joint (\(\Delta L^J\))", "joint_nll"),
                (r"Mass (\(\Delta M\))", "relation_mass_nll"),
                (r"Cond.\ (\(\Delta C\))", "conditional_pair_nll"),
            ]:
                entry = mvsa_boot[pop_key]["metrics"][coord_key]
                diff = float(entry["direct_minus_q0"])
                ci = entry["ci95_percentile"]
                lines.append(f"{pop_short} & {coord_label} & {_signed(diff)} & {_fmt_ci(ci)} " + r"\\")
                mvsa_csv.append({"section": "bootstrap", "label": f"{pop_key}_{coord_key}", "col1": diff, "col2": ci[0], "col3": ci[1]})
        lines += [
            r"\bottomrule", r"\end{tabular}",
            r"\caption{MVSA-Single native-pair sentiment results on the 974-pair (911-group) test split.}",
            r"\label{tab:supp:mvsa}", r"\end{table*}",
        ]
        self._write_text("table_mvsa.tex", "\n".join(lines))
        self._write_csv("mvsa.csv", mvsa_csv)

    def print_verification_summary(self) -> None:
        info_da = mean([mean(self._cell_effects("informative", e, POP["agreement"], "joint_nll")) for e in EVENTS])
        info_dd = mean([mean(self._cell_effects("informative", e, POP["disagreement"], "joint_nll")) for e in EVENTS])
        hum_da = mean([mean(self._cell_effects("humanitarian5", e, POP["agreement"], "joint_nll")) for e in EVENTS])
        hum_dd = mean([mean(self._cell_effects("humanitarian5", e, POP["disagreement"], "joint_nll")) for e in EVENTS])
        p_holm = self.primary_inf["tasks"]["informative"]["holm_adjusted_p_value"]

        qm_hum_a = mean(
            [
                self._smean(
                    self.event_summary[("humanitarian5", e)]["metrics"]["descriptive_projection_controls"]["direct_joint_natural_erm"]["q0_marginal_kl_projection"],
                    POP["agreement"], "joint_nll",
                )
                - self._smean(
                    self.event_summary[("humanitarian5", e)]["metrics"]["raw_native_methods"]["q0"],
                    POP["agreement"], "joint_nll",
                )
                for e in EVENTS
            ]
        )

        e2e_i = self.e2e_init["uncertainty"]["inference"]
        e2e_r = self.e2e_rep["uncertainty"]["inference"]
        q_eq = self.qwen["primary"]["equal_event_means"]
        q_rev = len(self.qwen["primary"]["full_vs_agreement_joint_nll_ordering_changes"])
        m_boot = self.mvsa["paired_group_bootstrap"]["populations"]

        assert round(info_da, 4) == -0.1733 and round(info_dd, 4) == 0.4183
        assert round(hum_da, 4) == -0.2039 and round(hum_dd, 4) == 0.1880
        assert abs(p_holm - 0.015625) < 1e-15
        assert round(qm_hum_a, 4) == -0.0860
        assert round(e2e_r["full"]["joint_nll"]["direct_minus_q0"], 5) == 0.00002
        assert q_rev == 2
        assert round(m_boot["natural_agreement"]["metrics"]["joint_nll"]["direct_minus_q0"], 4) == -0.2341

        print("\n=== Native-Pair Quantitative Verification Summary ===")
        print(f"1. Frozen-CLIP Informative   : Delta_A = {info_da:+.4f}, Delta_D = {info_dd:+.4f} (p_Holm = {p_holm:.6f})")
        print(f"2. Frozen-CLIP Humanitarian-5: Delta_A = {hum_da:+.4f}, Delta_D = {hum_dd:+.4f} (Match M Delta_A = {qm_hum_a:+.4f})")
        print(
            f"3. Full-CLIP Humanitarian-5  : Initial (Delta_full={e2e_i['full']['joint_nll']['direct_minus_q0']:+.4f}, "
            f"Delta_A={e2e_i['natural_agreement']['joint_nll']['direct_minus_q0']:+.4f}, "
            f"Delta_D={e2e_i['natural_disagreement']['joint_nll']['direct_minus_q0']:+.4f}); "
            f"Repeat (Delta_full={e2e_r['full']['joint_nll']['direct_minus_q0']:+.5f}, "
            f"Delta_A={e2e_r['natural_agreement']['joint_nll']['direct_minus_q0']:+.4f}, "
            f"Delta_D={e2e_r['natural_disagreement']['joint_nll']['direct_minus_q0']:+.4f})"
        )
        print(
            f"4. Zero-Shot Qwen3-VL-8B     : {q_rev}/7 Full-vs-A reversals; "
            f"Delta_full={q_eq['full']['joint_minus_independent']['joint_nll']:+.4f}, "
            f"Delta_A={q_eq['agreement']['joint_minus_independent']['joint_nll']:+.4f}, "
            f"Delta_D={q_eq['disagreement']['joint_minus_independent']['joint_nll']:+.4f}"
        )
        print(
            f"5. MVSA-Single Sentiment     : Delta_full={m_boot['full']['metrics']['joint_nll']['direct_minus_q0']:+.4f}, "
            f"Delta_A={m_boot['natural_agreement']['metrics']['joint_nll']['direct_minus_q0']:+.4f}, "
            f"Delta_D={m_boot['natural_disagreement']['metrics']['joint_nll']['direct_minus_q0']:+.4f} (3/3 seed reversals)"
        )
        print(f"All tables, CSV mirrors, and figures written to: {self.out}")


def main() -> None:
    args = parse_args()
    use_tex = _detect_usetex(args.usetex)
    _configure_matplotlib(use_tex)
    builder = ArtifactBuilder(args.results_dir, args.output_dir, use_tex=use_tex)
    builder.make_main_tables()
    builder.make_main_figure1()
    builder.make_main_figure2()
    builder.make_appendix_primary_artifacts()
    builder.make_appendix_figure_s1()
    builder.make_appendix_generalizability_tables()
    builder.print_verification_summary()


if __name__ == "__main__":
    main()
