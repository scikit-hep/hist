from __future__ import annotations

import numpy as np
from pytest import approx

import hist


def test_example():
    xy = np.array(
        [
            [-2, 1.5],
            [-2, -3.5],
            [-2, 1.5],  # x = -2
            [0.0, -2.0],
            [0.0, -2.0],
            [0.0, 0.0],
            [0.0, 2.0],
            [0.0, 4.0],  # x = 0
            [2, 1.5],  # x = +2
        ]
    )
    h = hist.Hist(
        hist.axis.Regular(5, -5, 5, name="x"), hist.axis.Regular(5, -5, 5, name="y")
    ).fill(*xy.T)

    # Profile out the y-axis
    hp = h.profile("y")

    # Exclude edge bins since no values from above will fall into them
    # When there are values there, ROOT does something funky in those bins,
    # despite these bins not being in the axis that is profiled out, and
    # despite there being no overflow... to be understood.
    assert hp.values()[1:-1] == approx(np.array([0.0, 0.4, 2.0]))
    assert hp.variances()[1:-1] == approx(
        np.array([2.66666667, 1.088, float("nan")]), nan_ok=True
    )


def test_profile_weighted_variance():
    h = hist.Hist.new.Regular(1, 0, 1, name="x").Regular(2, 0.5, 2.5, name="y").Weight()
    h.fill(x=[0.5, 0.5], y=[1.0, 2.0], weight=[10.0, 1.0])
    hp = h.profile("y")

    assert hp.values() == approx(np.array([12.0 / 11.0]))
    assert hp.variances() == approx(np.array([200.0 / 14641.0]))
    assert np.all(hp.variances() >= 0.0)
