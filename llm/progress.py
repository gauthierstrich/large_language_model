"""Shared live progress bar utilities for terminal and notebook runs."""

from __future__ import annotations

from typing import Any

from tqdm.auto import tqdm


def format_duration(seconds: float) -> str:
    """Formats a duration in seconds as `HHhMMmSSs`, `MMmSSs`, or `SSs`."""
    secs = max(0, int(seconds))
    mins, secs = divmod(secs, 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours}h{mins:02d}m{secs:02d}s"
    if mins > 0:
        return f"{mins:02d}m{secs:02d}s"
    return f"{secs}s"


def make_progress(
    *,
    total: int | None = None,
    initial: int = 0,
    desc: str = "",
    unit: str = "it",
    unit_scale: bool = False,
    unit_divisor: int = 1000,
    leave: bool = True,
    mininterval: float = 0.5,
    **kwargs: Any,
) -> tqdm:
    """Creates a consistently styled tqdm progress bar with live ETA.

    Works smoothly in both interactive terminals and Jupyter/Colab notebooks
    via `tqdm.auto`.

    Args:
        total: Expected total count (optional for unbounded streams).
        initial: Initial progress offset (e.g. when resuming a run).
        desc: Short label describing the active stage.
        unit: Display unit name (e.g. `'doc'`, `'tok'`, `'step'`, `'B'`).
        unit_scale: Auto-scale counts with SI/binary prefixes (k, M, G).
        unit_divisor: Scaling divisor (`1000` for SI, `1024` for binary bytes).
        leave: Keep the completed bar visible after closing.
        mininterval: Minimum refresh interval in seconds.
        **kwargs: Extra keyword arguments forwarded to `tqdm`.

    Returns:
        A configured `tqdm` progress bar instance.
    """
    return tqdm(
        total=total,
        initial=initial,
        desc=desc,
        unit=unit,
        unit_scale=unit_scale,
        unit_divisor=unit_divisor,
        dynamic_ncols=True,
        leave=leave,
        mininterval=mininterval,
        **kwargs,
    )


def progress_write(message: str) -> None:
    """Prints a message without corrupting any active tqdm progress bar."""
    tqdm.write(message)
