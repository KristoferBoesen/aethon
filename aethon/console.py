"""
Terminal output for the CLI.

Text here must stay ASCII: Windows consoles raise on, or mangle, characters
outside their code page.  Borders are the exception, and fall back to ASCII
when the stream cannot encode them.
"""

import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import pandas as pd
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

from aethon.config_loader import waste_source_label

_THEME = Theme({
    "heading": "bold cyan",
    "key": "dim",
    "value": "bold",
    "warn": "yellow",
    "bad": "red",
    "hint": "dim italic",
    "path": "cyan",
})

console = Console(theme=_THEME, highlight=False, soft_wrap=False)
err_console = Console(theme=_THEME, highlight=False, stderr=True)

_BOX_PROBE = "┌─│"


def _unicode_safe() -> bool:
    """
    Whether the output stream can encode box-drawing characters.

    Rich only falls back on legacy Windows consoles, which misses cp1252 pipes.
    """
    encoding = getattr(console.file, "encoding", None)
    if not encoding:
        return True
    try:
        _BOX_PROBE.encode(encoding)
    except (UnicodeEncodeError, LookupError):
        return False
    return True


def _box() -> box.Box:
    return box.SQUARE if _unicode_safe() else box.ASCII


def _rule_char() -> str:
    return "─" if _unicode_safe() else "-"


def rule(title: str) -> None:
    console.rule(f"[heading]{title}[/heading]", align="left",
                 characters=_rule_char())


def blank() -> None:
    console.print()


def hint(message: str) -> None:
    console.print(f"  {message}", style="hint")


def warn(message: str) -> None:
    console.print(f"Warning: {message}", style="warn")


def error(message: str) -> None:
    err_console.print(f"Error: {message}", style="bad")


def panel(body: Any, title: str) -> None:
    console.print(Panel(
        body, title=title, title_align="left", border_style="dim", box=_box(),
    ))


def key_values(pairs: Sequence[tuple], title: str) -> None:
    """A panel of labelled values, folded because Rich's ellipsis is not ASCII."""
    table = Table.grid(padding=(0, 2))
    table.add_column(style="key", justify="right", overflow="fold")
    table.add_column(style="value", overflow="fold")
    for label, value in pairs:
        table.add_row(label, str(value))
    panel(table, title)


def data_table(
    columns: Sequence[str],
    rows: Iterable[Sequence[Any]],
    title: str,
    align: Sequence[str] | None = None,
) -> None:
    """A bordered table.  By default all but the first column align right."""
    align = align or ["left"] + ["right"] * (len(columns) - 1)
    table = Table(
        title=title, title_style="heading", title_justify="left",
        border_style="dim", header_style="bold", box=_box(),
    )
    for name, justify in zip(columns, align):
        table.add_column(name, justify=justify, overflow="fold")
    for row in rows:
        table.add_row(*map(str, row))
    console.print(table)


def file_list(entries: Sequence[tuple]) -> None:
    """Paths on their own lines, so they stay whole and copyable."""
    for path, description in entries:
        console.print(Text(str(path), style="path"), overflow="fold")
        console.print(f"    {description}", style="hint")


@contextmanager
def progress_bar(description: str, total: int) -> Iterator[Callable[[], None]]:
    """Yields a function that advances the bar.  Silent when redirected."""
    if not console.is_terminal:
        yield lambda: None
        return

    with Progress(
        SpinnerColumn(style="heading"),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(complete_style="cyan", finished_style="green"),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task(description, total=total)
        yield lambda: progress.advance(task)


def print_provenance(cfg: dict[str, Any]) -> None:
    """What the run is modelling, so a wrong decay curve is easy to spot."""
    source = waste_source_label(cfg)
    Q0 = float(cfg["waste_form"]["decay"](0.0))

    key_values([
        ("Material", cfg["waste_form_name"]),
        ("Waste stream", source or "inline decay_terms in the config file"),
        ("Q(0)", f"{Q0:.6g} W/kg"),
        ("Campaign", f"{cfg['total_waste_mass_kg']:g} kg"),
        ("Encapsulation", f"{cfg['pre_encap_min_years']:g} to "
                          f"{cfg['pre_encap_max_years']:g} yr from shutdown"),
        ("Safety factor", f"{cfg['safety_factor']:g}"),
    ], title="Modelling")

    if not source:
        warn("No 'waste_source' set - check these are your numbers, "
             "not the shipped placeholders.")


def print_plan(radii, loadings, repos: dict, archetypes: dict) -> None:
    """The size of the run, while there is still time to interrupt it."""
    n_designs = len(radii) * len(loadings)
    key_values([
        ("Grid", f"{len(radii)} radii x {len(loadings)} loadings "
                 f"= {n_designs} designs"),
        ("Geologies", ", ".join(repos) or "none"),
        ("Technologies", ", ".join(archetypes) or "none"),
        ("Transient solves", n_designs * len(archetypes)),
    ], title="Plan")


def print_archetypes(archetypes: dict[str, dict[str, Any]]) -> None:
    """The available cooling technologies and their conditions."""
    data_table(
        ["Technology", "h [W/(m2.K)]", "Ambient [degC]", "Description"],
        [
            [name, f"{spec['h']:g}", f"{spec['ambient_C']:g}", spec["description"]]
            for name, spec in archetypes.items()
        ],
        title="Available cooling technologies",
        align=["left", "right", "right", "left"],
    )
    hint("Literature-typical convective ranges for orientation, not vendor data.")
    hint("Edit them in the 'cooling_archetypes' block of solver_config.yaml.")


def print_sweep_summary(stats: dict[str, Any]) -> None:
    """Render the output of :func:`aethon.design.report.sweep_stats`."""
    if not stats:
        console.print("No designs were evaluated.", style="bad")
        hint("Check the radius and loading grids in solver_config.yaml.")
        return

    key_values([
        ("Designs", stats["n_designs"]),
        ("Radius", f"{stats['radius_min']:.3f} to {stats['radius_max']:.3f} m"),
        ("Loading", f"{stats['loading_min']:g} to {stats['loading_max']:g} wt%"),
    ], title="Swept")

    data_table(
        ["Cooling technology", "Can encapsulate", "Earliest t_encap (yr)"],
        [
            [
                entry["name"],
                f"{entry['n_feasible']} of {entry['n_total']} "
                f"({entry['share_pct']:.0f}%)",
                "-" if entry["earliest_encap"] is None
                else f"{entry['earliest_encap']:.3f}",
            ]
            for entry in stats["archetypes"]
        ],
        title="What each technology can handle, within the window",
    )
    data_table(
        ["Geology", "Earliest t_geo (yr)", "Latest t_geo (yr)"],
        [
            [entry["name"], "not reachable in the search window", ""]
            if entry["t_geo_min"] is None else
            [entry["name"], f"{entry['t_geo_min']:.2f}", f"{entry['t_geo_max']:.2f}"]
            for entry in stats["geologies"]
        ],
        title="Time to repository emplacement",
    )

    if stats["n_unexpected_binding"]:
        warn(
            f"{stats['n_unexpected_binding']} design(s) are centreline-limited "
            "at emplacement, not surface-limited. This is unusual - check the "
            "geometry and material limits for those rows."
        )


def print_milestone_glossary() -> None:
    table = Table.grid(padding=(0, 2))
    table.add_column(style="value")
    table.add_column(style="hint")
    table.add_row("t_encap", "waste sealed into a canister, active cooling begins")
    table.add_row("t_coolers_off",
                  "centreline passively safe; coolers off, interim store")
    table.add_row("t_geo", "surface passively safe for the buffer; emplacement")
    table.add_row("t_active", "= t_coolers_off - t_encap, how long the plant runs")
    panel(table, "Milestones (years from reactor shutdown)")
    hint("t_coolers_off does not depend on the cooling technology: a stronger")
    hint("technology buys earlier encapsulation, not an earlier finish.")


_CANDIDATE_COLUMNS = {
    "Name": ("Name", str),
    "Radius_m": ("R (m)", "{:.3f}".format),
    "Loading_Pct": ("Load %", "{:.1f}".format),
    "N_canisters": ("N", "{:.0f}".format),
    "t_encap_yr": ("t_encap", "{:.3f}".format),
    "t_coolers_off_yr": ("t_cool_off", "{:.3f}".format),
    "t_active_yr": ("t_active", "{:.3f}".format),
    "t_geo_yr": ("t_geo", "{:.2f}".format),
    "Facility_Duty_W": ("Duty kW", lambda watts: f"{watts / 1000.0:.1f}"),
    "Min_H_Active": ("Min h", "{:.1f}".format),
}


def _candidate_cell(value: Any, fmt: Callable[[Any], str]) -> str:
    if isinstance(value, float) and math.isnan(value):
        return "-"
    return fmt(value)


def print_candidates(candidates: pd.DataFrame) -> None:
    """The named designs, one table per geology and technology."""
    if candidates.empty:
        return

    columns = {c: v for c, v in _CANDIDATE_COLUMNS.items() if c in candidates}
    headers = [header for header, _ in columns.values()]

    for key, group in candidates.groupby(["Geology", "Archetype"], sort=False):
        data_table(
            headers,
            [
                [_candidate_cell(row[c], fmt) for c, (_, fmt) in columns.items()]
                for _, row in group.iterrows()
            ],
            title="Candidate designs: " + " / ".join(key),
        )

    hint("Times in years from reactor shutdown. Min h is the HTC this design "
         "needs, at that technology's ambient.")
