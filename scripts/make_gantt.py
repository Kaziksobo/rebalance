"""Draw the project Gantt chart from a plan CSV, and track progress against a baseline.

Files (in config/gantt/):
    plan.csv      the working plan. Edit this one as the project moves.
    baseline.csv  the frozen copy taken at proposal submission. Never edit it.

Plan columns (one row per line on the chart):
    id          unique and stable; never rename (a rename reads as drop plus add)
    label       text shown on the chart
    phase       rows with the same phase are grouped under one header
    tier        Essential, Desirable, Optional, Report or Block (sets the colour)
    start, end  YYYY-MM-DD, both inclusive
    depends_on  ids this row waits for, separated by semicolons
    kind        task, milestone, ongoing, or block (a shaded no-work period)
    hours       planned hours, optional
    percent     0 to 100, optional; with --asof a blank means not started

Dependencies are finish-to-start: a row must start after everything it depends
on has finished, or the script prints the errors and exits with status 1.

Run from any directory: default paths are resolved from the project root.

    Proposal figure (solid bars):
        uv run python scripts/make_gantt.py

    Progress figure (run on Fridays, after editing plan.csv):
        uv run python scripts/make_gantt.py --progress

    --progress compares plan.csv with baseline.csv, marks today, and saves
    outputs/gantt/gantt_<today>.png. To draw it as of another day, add
    --asof YYYY-MM-DD.

    Options:
        --progress                  compare with the baseline and mark today
        --asof YYYY-MM-DD           the date to mark as today (implies --progress)
        --plan PATH                 default config/gantt/plan.csv
        --baseline PATH             default config/gantt/baseline.csv
        --out PATH                  default outputs/gantt/gantt_baseline.png,
                                    or outputs/gantt/gantt_<date>.png when
                                    tracking progress
        --page portrait|landscape   page shape (default portrait, for a full page)
        --arrows all|phase|none     which dependency arrows to draw (default all)

Output: one PNG. With --baseline it also prints every task that slipped, was
added or was dropped since the baseline.

Freezing the baseline (once, at submission), in PowerShell:
    Copy-Item config/gantt/plan.csv config/gantt/baseline.csv
    Set-ItemProperty config/gantt/baseline.csv -Name IsReadOnly -Value $true
    then commit it and tag the commit.

Reading the progress figure: solid is done, pale is remaining, the thin orange
line is the baseline, a red outline with +Nd is a slip, the green line is today.
"""

# matplotlib's stubs leave **kwargs untyped, so strict mode flags almost every
# plotting call as "partially unknown". Silence just that rule for this file.
# pyright: reportUnknownMemberType=false

import argparse
import csv
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from rebalance.paths import CONFIG, OUTPUTS

Tier = Literal["Essential", "Desirable", "Optional", "Report", "Block"]
Kind = Literal["task", "milestone", "ongoing", "block"]
Page = Literal["portrait", "landscape"]
Arrows = Literal["all", "phase", "none"]

TIER_COLOURS: dict[str, str] = {
    "Essential": "#2b5c8a",
    "Desirable": "#6aa6d9",
    "Optional": "#b4d3ec",
    "Report": "#868b94",
}
BASELINE_COLOUR = "#e08a2c"
SLIP_COLOUR = "#c0392b"
MILESTONE_COLOUR = "#b03030"
TODAY_COLOUR = "#2e8b57"
HEADER_BAND = "#e3eaf2"
HEADER_INK = "#1d3a57"
INK = "#2b2b2b"
MUTED = "#8a8f98"
FIGSIZE: dict[str, tuple[float, float]] = {
    "portrait": (6.7, 9.4),
    "landscape": (10.6, 6.9),
}


# --- Types first -----------------------------------------------------------


class Row(BaseModel):
    """One line of the plan."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    label: str
    phase: str
    tier: Tier
    start: date
    end: date
    depends_on: tuple[str, ...]
    kind: Kind
    hours: float | None
    percent: float | None = Field(default=None, ge=0, le=100)

    @field_validator("depends_on", mode="before")
    @classmethod
    def split_deps(cls, value: str) -> tuple[str, ...]:
        return tuple(part for part in value.split(";") if part)

    @field_validator("hours", "percent", mode="before")
    @classmethod
    def blank_number(cls, value: str | None) -> float | None:
        return float(value) if value else None

    @model_validator(mode="after")
    def end_not_before_start(self) -> "Row":
        if self.end < self.start:
            raise ValueError(f"{self.id}: ends before it starts")
        return self


Plan = tuple[Row, ...]


@dataclass(frozen=True)
class Slot:
    """One line on the chart: a phase header (with its hours) or a task."""

    header: str | None
    row: Row | None
    hours: float | None = None


# --- Load and check --------------------------------------------------------


def load_plan(path: Path) -> Plan:
    with path.open(newline="", encoding="utf-8") as handle:
        return tuple(Row.model_validate(row) for row in csv.DictReader(handle))


def dependency_errors(plan: Plan) -> list[str]:
    """Every broken dependency: an unknown id, or a start before it is ready."""
    by_id = {row.id: row for row in plan}
    errors: list[str] = []
    for row in plan:
        for dep_id in row.depends_on:
            dep = by_id.get(dep_id)
            if dep is None:
                errors.append(f"{row.id}: unknown dependency '{dep_id}'")
            elif row.start <= dep.end:
                errors.append(
                    f"{row.id} starts {row.start} but depends on {dep_id}, "
                    f"which ends {dep.end}"
                )
    return errors


def drift_report(plan: Plan, baseline: Plan) -> list[str]:
    """Slips, additions and removals against the frozen baseline."""
    current = {r.id: r for r in plan if r.kind in ("task", "ongoing")}
    base = {r.id: r for r in baseline if r.kind in ("task", "ongoing")}
    lines: list[str] = []
    for task_id, row in current.items():
        if task_id in base and row.end != base[task_id].end:
            delta = (row.end - base[task_id].end).days
            lines.append(f"{task_id}: ends {delta:+d} days against baseline")
    lines += [f"{i}: ADDED since baseline" for i in current if i not in base]
    lines += [f"{i}: DROPPED since baseline" for i in base if i not in current]
    return lines


def build_slots(plan: Plan) -> list[Slot]:
    """Group tasks under a header per phase, with ongoing activities last."""
    phases: dict[str, list[Row]] = {}
    for row in plan:
        if row.kind == "task":
            phases.setdefault(row.phase, []).append(row)
    slots: list[Slot] = []
    for phase, rows in phases.items():
        total = sum(r.hours or 0 for r in rows)
        slots.append(Slot(phase, None, total or None))
        slots += [Slot(None, row, row.hours) for row in rows]
    ongoing = [row for row in plan if row.kind == "ongoing"]
    if ongoing:
        slots.append(Slot("Ongoing", None))
        slots += [Slot(None, row) for row in ongoing]
    return slots


# --- Draw ------------------------------------------------------------------


def pale(colour: str, strength: float = 0.28) -> tuple[float, float, float]:
    """The colour blended towards white, as an opaque colour (no alpha overlap)."""
    r, g, b = to_rgb(colour)
    blend = 1 - strength
    return (blend + strength * r, blend + strength * g, blend + strength * b)


def month_starts(first: date, last: date) -> list[date]:
    months: list[date] = []
    current = date(first.year, first.month, 1)
    while current <= last:
        months.append(current)
        current = date(current.year + (current.month == 12), current.month % 12 + 1, 1)
    return months


EPOCH = date(1970, 1, 1)  # matplotlib's default date epoch


def num(day: date) -> float:
    """A date as matplotlib's float day number (days since 1970-01-01)."""
    return float((day - EPOCH).days)


@dataclass(frozen=True)
class Canvas:
    """Everything the drawing helpers share."""

    ax: Axes
    slots: list[Slot]
    y_of: dict[str, int]
    row_of: dict[str, Row]
    first: date
    last: date
    fs: float


BAR_HEIGHT = 0.42
STROKE = 2.2  # round-joined stroke gives the bars rounded corners


def bar(
    ax: Axes,
    y: float,
    left: date,
    width: float,
    colour: str | tuple[float, float, float],
    *,
    height: float = BAR_HEIGHT,
    stroke: float = STROKE,
    z: float = 3,
) -> None:
    """One rounded bar, starting at a date and `width` days long."""
    ax.barh(
        y,
        width,
        left=num(left),
        height=height,
        color=colour,
        edgecolor=colour,
        linewidth=stroke,
        joinstyle="round",
        zorder=z,
    )


def draw_background(cv: Canvas, plan: Plan) -> None:
    """Month shading, phase header bands, row guides and the no-work blocks."""
    ax = cv.ax
    months = month_starts(cv.first, cv.last)
    for i, start in enumerate(months):
        nxt = months[i + 1] if i + 1 < len(months) else cv.last
        if i % 2 == 1:
            ax.axvspan(num(start), num(nxt), color="#f4f6f9", zorder=0.2)

    for i, slot in enumerate(cv.slots):
        if slot.header:
            ax.axhspan(i - 0.5, i + 0.5, color=HEADER_BAND, zorder=0.4)
        else:
            ax.axhline(i + 0.5, color="#eceef2", linewidth=0.4, zorder=0.5)

    for block in (r for r in plan if r.kind == "block"):
        colour = "#f1e8cd" if block.label == "Holidays" else "#efc8c8"
        ax.axvspan(
            num(block.start),
            num(block.end + timedelta(days=1)),
            color=colour,
            alpha=0.8,
            zorder=0.6,
        )
        ax.text(
            num(block.start + (block.end - block.start) / 2),
            -1.15 if block.label == "Holidays" else -2.0,
            block.label,
            ha="center",
            va="center",
            fontsize=cv.fs,
            color=INK,
        )


def draw_progress_bar(
    cv: Canvas, row: Row, y: int, days: int, percent: float | None
) -> None:
    """A task bar: solid, or pale with a solid part for the share done."""
    colour = TIER_COLOURS[row.tier]
    if percent is None:
        bar(cv.ax, y, row.start, days, colour)
        return
    bar(cv.ax, y, row.start, days, pale(colour))
    if percent > 0:
        bar(cv.ax, y, row.start, days * percent / 100, colour, z=3.1)


def draw_baseline_marks(cv: Canvas, row: Row, y: int, base: Row) -> None:
    """The thin baseline line under a task, and a red outline if it slipped."""
    ax = cv.ax
    bar(
        ax,
        y + 0.34,
        base.start,
        (base.end - base.start).days + 1,
        BASELINE_COLOUR,
        height=0.05,
        stroke=1.2,
        z=2.5,
    )
    if row.end <= base.end:
        return
    ax.barh(
        y,
        (row.end - row.start).days + 1,
        left=num(row.start),
        height=BAR_HEIGHT,
        fill=False,
        edgecolor=SLIP_COLOUR,
        linewidth=1.1,
        zorder=3.2,
    )
    ax.text(
        num(row.end + timedelta(days=3)),
        y,
        f"+{(row.end - base.end).days}d",
        ha="left",
        va="center",
        fontsize=cv.fs - 0.7,
        color=SLIP_COLOUR,
        fontweight="bold",
        zorder=5,
    )


def draw_bars(cv: Canvas, asof: date | None, base_of: dict[str, Row]) -> None:
    """Every task bar, with baseline marks when a baseline is given."""
    for slot in cv.slots:
        row = slot.row
        if row is None:
            continue
        y = cv.y_of[row.id]
        days = (row.end - row.start).days + 1
        if row.kind == "ongoing":
            bar(cv.ax, y, row.start, days, "#c4c7cc", height=0.16, stroke=1.5)
            continue
        # With --asof, a blank percent means "not started"; without it, draw solid.
        percent = row.percent if row.percent is not None else (0.0 if asof else None)
        draw_progress_bar(cv, row, y, days, percent)
        if row.id in base_of:
            draw_baseline_marks(cv, row, y, base_of[row.id])


def draw_arrows(cv: Canvas, arrows: Arrows) -> None:
    """Finish-to-start dependency arrows, kept light so they do not dominate."""
    if arrows == "none":
        return
    for slot in cv.slots:
        row = slot.row
        if row is None:
            continue
        for dep_id in row.depends_on:
            dep = cv.row_of.get(dep_id)
            if dep is None or (arrows == "phase" and dep.phase != row.phase):
                continue
            x0, y0 = num(dep.end + timedelta(days=1)), cv.y_of[dep_id]
            x1, y1 = num(row.start), cv.y_of[row.id]
            cv.ax.plot(
                [x0, x0, x1 - 1],
                [y0, y1, y1],
                color="#9aa0a8",
                linewidth=0.5,
                zorder=2.8,
                solid_joinstyle="miter",
            )
            cv.ax.annotate(
                "",
                xy=(x1, y1),
                xytext=(x1 - 2, y1),
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": "#9aa0a8",
                    "lw": 0.5,
                    "mutation_scale": 6,
                },
                zorder=2.8,
            )


def draw_markers(cv: Canvas, plan: Plan, asof: date | None) -> None:
    """Milestone lines with label pills, and the today marker."""
    ax = cv.ax
    pill: dict[str, str | float] = {
        "boxstyle": "round,pad=0.18",
        "fc": "white",
        "ec": "none",
        "alpha": 0.9,
    }
    for m in (r for r in plan if r.kind == "milestone"):
        ax.axvline(
            num(m.start),
            color=MILESTONE_COLOUR,
            linestyle=(0, (4, 3)),
            linewidth=0.8,
            zorder=2.6,
        )
        ax.plot(
            num(m.start),
            -1.15,
            marker="D",
            color=MILESTONE_COLOUR,
            markersize=4.5,
            zorder=5,
            clip_on=False,
        )
        late = m.start >= cv.last - timedelta(days=20)
        # The last milestone sits one line higher so its label never touches the
        # previous one.
        ax.text(
            num(m.start + timedelta(days=-3 if late else 3)),
            -2.0 if late else -1.15,
            m.label,
            ha="right" if late else "left",
            va="center",
            fontsize=cv.fs,
            color=MILESTONE_COLOUR,
            bbox=pill,
            zorder=5,
        )
    if asof:
        ax.axvline(num(asof), color=TODAY_COLOUR, linewidth=1.2, zorder=4.5)
        ax.text(
            num(asof),
            -2.0,
            f"Today {asof:%d %b}",
            ha="center",
            va="center",
            fontsize=cv.fs,
            color="white",
            fontweight="bold",
            zorder=6,
            bbox={"boxstyle": "round,pad=0.25", "fc": TODAY_COLOUR, "ec": "none"},
        )


def style_axes(cv: Canvas, portrait: bool) -> None:
    """Row labels, the hours column, the date axis and the grid."""
    ax, fs, slots = cv.ax, cv.fs, cv.slots
    ax.set_yticks(range(len(slots)))
    ax.set_yticklabels(
        [s.header if s.header else (s.row.label if s.row else "") for s in slots],
        fontsize=fs,
        color=INK,
    )
    for tick, slot in zip(ax.get_yticklabels(), slots, strict=True):
        if slot.header:
            tick.set_fontweight("bold")
            tick.set_color(HEADER_INK)
    # The hours column sits between the labels and the plot.
    ax.tick_params(axis="y", length=0, pad=29 if portrait else 34)
    to_axes = ax.get_yaxis_transform()
    for i, slot in enumerate(slots):
        if slot.hours:
            ax.text(
                -0.012,
                i,
                f"{slot.hours:g}h",
                transform=to_axes,
                ha="right",
                va="center",
                fontsize=fs - 0.4,
                color=HEADER_INK if slot.header else MUTED,
                fontweight="bold" if slot.header else "normal",
                clip_on=False,
            )

    ax.set_ylim(len(slots) - 0.3, -2.7)
    ax.set_xlim(num(cv.first), num(cv.last))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_minor_locator(mdates.WeekdayLocator(byweekday=mdates.MO.weekday))
    ax.xaxis.tick_top()
    ax.tick_params(
        axis="x", which="major", labelsize=fs + 0.6, length=0, pad=4, labelcolor=INK
    )
    ax.tick_params(axis="x", which="minor", length=2, color="#b5b9bf")
    ax.grid(axis="x", which="minor", color="#e8eaee", linewidth=0.4, zorder=0.3)
    for side in ("right", "bottom", "left", "top"):
        ax.spines[side].set_visible(False)


def draw_legend(cv: Canvas, asof: date | None, has_baseline: bool) -> None:
    """The legend under the chart; progress items only appear when relevant."""
    handles = [
        Patch(
            color=TIER_COLOURS[t], label="Assessed deliverable" if t == "Report" else t
        )
        for t in TIER_COLOURS
    ]
    if asof:
        handles.append(
            Patch(facecolor=pale(TIER_COLOURS["Essential"]), label="Remaining")
        )
    if has_baseline:
        handles += [
            Patch(color=BASELINE_COLOUR, label="Baseline"),
            Patch(facecolor="white", edgecolor=SLIP_COLOUR, label="Slipped"),
        ]
    cv.ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.42, -0.006),
        frameon=False,
        ncol=len(handles),
        fontsize=cv.fs - 0.2,
        handlelength=1.1,
        columnspacing=0.9,
        handletextpad=0.4,
    )


def draw(
    plan: Plan,
    out: Path,
    baseline: Plan | None,
    asof: date | None,
    page: Page,
    arrows: Arrows,
) -> None:
    """Render the chart to `out`."""
    slots = build_slots(plan)
    portrait = page == "portrait"
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=FIGSIZE[page])
    ax.set_axisbelow(True)
    cv = Canvas(
        ax=ax,
        slots=slots,
        y_of={s.row.id: i for i, s in enumerate(slots) if s.row},
        row_of={s.row.id: s.row for s in slots if s.row},
        first=min(r.start for r in plan),
        last=max(r.end for r in plan) + timedelta(days=4),
        fs=6.2 if portrait else 7.2,
    )
    draw_background(cv, plan)
    draw_bars(cv, asof, {r.id: r for r in baseline or ()})
    draw_arrows(cv, arrows)
    draw_markers(cv, plan, asof)
    style_axes(cv, portrait)
    draw_legend(cv, asof, baseline is not None)
    fig.tight_layout(pad=0.7)
    fig.savefig(out, dpi=220)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--plan", type=Path, default=CONFIG / "gantt" / "plan.csv")
    parser.add_argument(
        "--baseline", type=Path, default=CONFIG / "gantt" / "baseline.csv"
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--asof", type=date.fromisoformat)
    parser.add_argument("--page", choices=["portrait", "landscape"], default="portrait")
    parser.add_argument("--arrows", choices=["all", "phase", "none"], default="all")
    args = parser.parse_args()

    plan = load_plan(args.plan)
    errors = dependency_errors(plan)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1

    tracking = args.progress or args.asof is not None
    asof = (args.asof or date.today()) if tracking else None  # noqa: DTZ011  (local date wanted)
    baseline = load_plan(args.baseline) if tracking else None
    out = (
        args.out
        or OUTPUTS / "gantt" / f"gantt_{asof.isoformat() if asof else 'baseline'}.png"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    draw(plan, out, baseline, asof, args.page, args.arrows)
    print(f"{len(plan)} rows, no dependency errors -> {out}")
    if baseline:
        drift = drift_report(plan, baseline)
        print("\n".join(drift) if drift else "No drift against baseline.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
