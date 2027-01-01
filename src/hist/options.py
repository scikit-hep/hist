# Copyright (c) 2020, Henry Schreiner
#
# Distributed under the 3-clause BSD license, see accompanying file LICENSE
# or https://github.com/scikit-hep/hist for details.

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any, Literal, TypedDict

if TYPE_CHECKING:
    from collections.abc import Iterator

ReprMode = Literal["full", "compact"]


class HistReprOptions(TypedDict):
    """Options controlling the representation of histograms."""

    mode: ReprMode


_options: HistReprOptions = {"mode": "full"}

_AXIS_ABBREVIATIONS = {
    "Regular": "r",
    "Variable": "v",
    "Integer": "i",
    "IntCategory": "ic",
    "StrCategory": "sc",
    "Boolean": "b",
}


def set_repr_options(*, mode: ReprMode) -> None:
    """
    Set how histograms are represented by :func:`repr`.

    Parameters
    ----------
    mode :
        ``"full"`` (the default) shows every axis in full, as well as the
        storage and, for non-empty histograms, the sum. ``"compact"`` shows a
        single line with abbreviated axis types and the axis name (or label),
        for example ``Hist(r:pt, sc:category)``.
    """
    if mode not in ("full", "compact"):
        msg = f"mode must be 'full' or 'compact', got {mode!r}"
        raise ValueError(msg)
    _options["mode"] = mode


def get_repr_options() -> HistReprOptions:
    """Get the current histogram representation options."""
    return {"mode": _options["mode"]}


@contextlib.contextmanager
def repr_options(mode: ReprMode) -> Iterator[None]:
    """
    Temporarily change how histograms are represented.

    .. code-block:: python

        with hist.repr_options("compact"):
            print(h)
    """
    previous = _options["mode"]
    set_repr_options(mode=mode)
    try:
        yield
    finally:
        set_repr_options(mode=previous)


def is_compact() -> bool:
    return _options["mode"] == "compact"


def compact_axis(ax: Any, index: int) -> str:
    abbreviation: str = ax.__class__.__name__
    for cls in reversed(ax.__class__.__mro__):
        if cls.__name__ in _AXIS_ABBREVIATIONS and cls.__module__.split(".")[0] in (
            "hist",
            "boost_histogram",
        ):
            abbreviation = _AXIS_ABBREVIATIONS[cls.__name__]
            break

    name = getattr(ax, "name", "") or getattr(ax, "label", "")
    if not name or (not getattr(ax, "name", "") and name == f"Axis {index}"):
        return abbreviation
    text = str(name)
    display = text if text.isidentifier() else repr(text)
    return f"{abbreviation}:{display}"
