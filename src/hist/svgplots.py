from __future__ import annotations

__lazy_modules__ = {
    "base64",
    "numpy",
    "struct",
    "uuid",
    "zlib",
    f"{__spec__.parent}.svgutils",
}

import base64
import struct
import uuid
import zlib
from typing import TYPE_CHECKING, Any

import numpy as np

from .svgutils import (
    SupportsStr,
    circle,
    div,
    html,
    image,
    line,
    mask,
    polygon,
    polyline,
    rect,
    svg,
    text,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from boost_histogram.axis import Axis

    import hist


def _desc_hist(h: hist.BaseHist[Any]) -> str:
    main_sum = h.sum()
    flow_too_sum = h.sum(flow=True)

    output = "<br/>\n".join(str(h) for h in h.axes)
    output += '<br/>\n<hr style="margin-top:.2em; margin-bottom:.2em;"/>\n'
    output += f"{h.storage_type()} "
    output += f"Σ={main_sum}"
    if main_sum != flow_too_sum:
        output += f" <em>({flow_too_sum} with flow)</em>"
    output += "\n"
    return output


def html_hist(
    h: hist.BaseHist[Any], function: Callable[[hist.BaseHist[Any]], svg]
) -> html:
    left_column = div(function(h), style="width:290px;")
    right_column = div(_desc_hist(h), style="flex=grow:1;")

    container = div(
        left_column, right_column, style="display:flex; align-items:center;"
    )

    return html(container)


def make_text(txt: str | float, **kwargs: SupportsStr) -> text:
    style = "fill:currentColor;"
    kwargs["style"] = style + str(kwargs.get("style", ""))
    if isinstance(txt, float):
        txt = format(txt, ".3g")
    return text(txt, text_anchor="middle", **kwargs)


def make_ax_text(ax: Axis, **kwargs: SupportsStr) -> text:
    style = "" if ax.label else "font-family: monospace;"
    kwargs["style"] = style + str(kwargs.get("style", ""))
    return make_text(ax.label or ax.name, **kwargs)


def svg_hist_1d(h: hist.BaseHist[Any]) -> svg:
    width = 250
    height = 100

    assert h.ndim == 1, "Must be 1D"
    assert not h.axes[0].traits.circular, "Must not be circular"

    (edges,) = h.axes.edges
    norm_edges = (edges - edges[0]) / (edges[-1] - edges[0])
    density = h.density()
    max_dens: float = np.amax(density) or 1
    norm_vals: np.typing.NDArray[Any] = density / max_dens

    arr: np.typing.NDArray[np.float64] = np.empty(
        (2, len(norm_vals) * 2 + 2), dtype=float
    )
    arr[0, 0:-1:2] = arr[0, 1::2] = width * norm_edges
    arr[1, 1:-2:2] = arr[1, 2:-1:2] = -height * norm_vals
    arr[1, 0] = arr[1, -1] = 0

    points = " ".join(f"{x:.3g},{y:.3g}" for x, y in arr.T)
    bins = polyline(points=points, style="fill:none; stroke:currentColor;")

    ax_line = line(
        x1=-5,
        y1=0,
        x2=width + 5,
        y2=0,
        style="fill:none;stroke-width:2;stroke:currentColor",
    )

    lower = make_text(edges[0], x=0, y=15)
    upper = make_text(edges[-1], x=width, y=15)
    label = make_ax_text(
        h.axes[0],
        x=width / 2,
        y=15,
    )

    return svg(
        ax_line,
        lower,
        upper,
        label,
        bins,
        viewBox=f"-10 {-height - 5} {width + 20} {height + 20}",
    )


def svg_hist_1d_c(h: hist.BaseHist[Any]) -> svg:
    width = 250
    height = 250
    radius = 100
    inner_radius = 20

    assert h.ndim == 1, "Must be 1D"
    assert h.axes[0].traits.circular, "Must be circular"

    (edges,) = h.axes.edges
    norm_edges = (edges - edges[0]) / (edges[-1] - edges[0]) * np.pi * 2
    density = h.density()
    max_dens = np.amax(density) or 1
    norm_vals: np.typing.NDArray[Any] = density / max_dens

    arr: np.typing.NDArray[np.float64] = np.empty((2, len(norm_vals) * 2), dtype=float)
    arr[0, :-1:2] = arr[0, 1::2] = norm_edges[:-1]
    arr[1, :-1:2] = arr[1, 1::2] = inner_radius + norm_vals * (radius - inner_radius)
    arr[1] = np.roll(arr[1], shift=1)

    xs = arr[1] * np.cos(arr[0])
    ys = arr[1] * np.sin(arr[0])

    points = " ".join(f"{x:.3g},{y:.3g}" for x, y in zip(xs, ys, strict=True))
    bins = polygon(points=points, style="fill:none; stroke:currentColor;")

    center = circle(
        cx="0",
        cy="0",
        r=f"{inner_radius}",
        style="fill:none;stroke-width:2;stroke:currentColor",
    )

    return svg(bins, center, viewBox=f"{-width / 2} {-height / 2} {width} {height}")


def _rasterize_axis(
    values: np.typing.NDArray[np.float64],
    edges: np.typing.NDArray[np.float64],
    size: int,
) -> np.typing.NDArray[np.float64]:
    """Keep one pixel per uniform bin, or average nonuniform bins over each pixel."""
    bounds = (edges - edges[0]) / (edges[-1] - edges[0]) * size
    if np.allclose(bounds, np.linspace(0, size, len(edges))):
        return values

    left = np.arange(size)[:, None]
    overlap = np.minimum(left + 1, bounds[1:]) - np.maximum(left, bounds[:-1])
    resampled: np.typing.NDArray[np.float64] = np.fmax(overlap, 0) @ values
    return resampled


def _png_uri(grayscale: np.typing.NDArray[np.uint8]) -> str:
    def chunk(kind: bytes, data: bytes) -> bytes:
        payload = kind + data
        return (
            struct.pack(">I", len(data))
            + payload
            + struct.pack(">I", zlib.crc32(payload))
        )

    height, width = grayscale.shape
    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    # Each scanline starts with a zero byte for the PNG "None" filter.
    rows = np.pad(grayscale, ((0, 0), (1, 0)))
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows.tobytes()))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def svg_hist_2d(h: hist.BaseHist[Any]) -> svg:
    width = 250
    height = 250
    assert h.ndim == 2, "Must be 2D"

    e0, e1 = (h.axes[0].edges, h.axes[1].edges)
    density = h.density()
    max_dens = np.amax(density) or 1
    norm_vals: np.typing.NDArray[Any] = density / max_dens
    # SVG clamps opacity to [0, 1] and defaults to opaque for invalid values.
    opacity = np.where(np.isfinite(norm_vals), np.clip(norm_vals, 0, 1), 1)
    pixels = _rasterize_axis(opacity, e0, width)
    pixels = _rasterize_axis(pixels.T, e1, height)[::-1]
    bitmap = image(
        x=0,
        y=-height,
        width=width,
        height=height,
        preserveAspectRatio="none",
        style="image-rendering:pixelated",
        **{"xlink:href": _png_uri(np.rint(255 * pixels).astype(np.uint8))},
    )
    # A luminance mask keeps the notebook's foreground color, including in dark mode.
    mask_id = f"hist-{uuid.uuid4().hex}"
    bins = rect(
        x=0,
        y=-height,
        width=width,
        height=height,
        fill="currentColor",
        mask=f"url(#{mask_id})",
    )

    texts = [
        make_text(e0[0], x=0, y=13),
        make_text(e0[-1], x=width, y=13),
        make_text(e1[0], x=-10, y=0),
        make_text(e1[-1], x=-10, y=-height),
        make_ax_text(
            h.axes[0],
            x=width / 2,
            y=13,
        ),
        make_ax_text(
            h.axes[1],
            x=-10,
            y=-height / 2,
            transform=f"rotate(-90,{-10},{-height / 2})",
        ),
    ]

    return svg(
        *texts,
        mask(bitmap, id=mask_id),
        bins,
        viewBox=f"{-20} {-height - 20} {width + 40} {height + 40}",
        **{"xmlns:xlink": "http://www.w3.org/1999/xlink"},
    )
