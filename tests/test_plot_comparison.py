from __future__ import annotations

import pytest

from hist import Hist, NamedHist, axis

plt = pytest.importorskip("matplotlib.pyplot")
pytest.importorskip("scipy")


@pytest.mark.parametrize("plot", [Hist.plot_ratio, Hist.plot_pull])
@pytest.mark.parametrize(
    ("first", "second"),
    [
        (axis.Regular(2, 0, 2), axis.Regular(1, 0, 2)),
        (axis.Regular(2, 0, 2), axis.Variable([0, 0.5, 2])),
        (axis.StrCategory(["a", "b"]), axis.StrCategory(["b", "a"])),
        (axis.IntCategory([0, 1]), axis.Integer(0, 2)),
    ],
)
def test_comparison_requires_matching_bins(plot, first, second):
    numerator = Hist(first)
    denominator = Hist(second)
    numerator[...] = 3
    denominator[...] = 2
    with pytest.raises(ValueError, match="same bins"):
        plot(numerator, denominator)


def test_comparison_ignores_axis_metadata_and_flow():
    numerator = Hist(axis.Regular(2, 0, 2, name="x")).fill([0.5, 1.5])
    denominator = NamedHist(axis.Variable([0, 1, 2], name="y", flow=False)).fill(
        y=[0.5, 1.5]
    )
    try:
        assert numerator.plot_ratio(denominator)
    finally:
        plt.close("all")
