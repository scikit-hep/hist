from __future__ import annotations

__lazy_modules__ = {
    "boost_histogram",
    "boost_histogram.serialization",
    "copy",
    "gzip",
    "json",
    "pathlib",
    f"{(__spec__.parent or '').rsplit('.', 1)[0]}",
}

import copy
import gzip
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

import boost_histogram.serialization as bhs
from boost_histogram import Histogram

from .. import Hist, __version__

if TYPE_CHECKING:
    from os import PathLike
    from typing import Literal, TextIO

__all__ = ["from_uhi", "remove_writer_info", "to_uhi"]


def from_uhi(data: dict[str, Any], /) -> Hist[Any]:
    return Hist(bhs.from_uhi(data))


def to_uhi(h: Histogram[Any], /) -> dict[str, Any]:
    d = bhs.to_uhi(h)
    d["writer_info"]["hist"] = {"version": __version__}
    return d


T = TypeVar("T", bound="dict[str, Any]")


def remove_writer_info(obj: T) -> T:
    """Removes all hist writer_info from a histogram dict, axes dict, or storage dict. Makes copies where required, and the outer dictionary is always copied."""

    obj = copy.copy(obj)
    if "hist" in obj.get("writer_info", {}):
        obj["writer_info"] = copy.copy(obj["writer_info"])
        del obj["writer_info"]["hist"]

    if "axes" in obj:
        obj["axes"] = [remove_writer_info(ax) for ax in obj["axes"]]
    if "storage" in obj:
        obj["storage"] = remove_writer_info(obj["storage"])

    return obj


def _open_json(path: str | PathLike[str], mode: Literal["rt", "wt"]) -> TextIO:
    file = Path(path)
    if file.name.endswith(".json.gz"):
        return gzip.open(file, mode, encoding="utf-8")
    if file.suffix == ".json":
        return file.open(mode, encoding="utf-8")
    msg = "Histogram file names must end in .json or .json.gz"
    raise ValueError(msg)


def _write_json(h: Histogram[Any], path: str | PathLike[str]) -> None:
    from uhi.io.json import default

    with _open_json(path, "wt") as stream:
        json.dump(h, stream, default=default)


def _read_json(path: str | PathLike[str]) -> Hist[Any]:
    from uhi.io.json import object_hook

    with _open_json(path, "rt") as stream:
        return from_uhi(json.load(stream, object_hook=object_hook))
