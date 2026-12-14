from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

import hist
from hist import axis


def test_structured(unnamed_hist):  # basic
    h = unnamed_hist(
        axis.Regular(10, 0, 1, name="x"), axis.Regular(10, 0, 1, name="y")
    ).fill_flattened(
        np.array([[0.1, 0.2], [0.5, 0.3], [0.8, 0.2], [0.5, 0.5]]).astype(
            [("x", np.float64), ("y", np.float64)]
        )
    )
    expected = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    assert np.allclose(h.values(), expected)


def test_positional(unnamed_hist):
    x = np.array([[0.1], [0.2], [0.3], [0.4], [0.6], [0.7]], dtype=np.float64)
    y = np.array(
        [[0.1, 0.2], [0.3, 0.4], [0.6, 0.7], [0.9, 0.8], [0.6, 0.7], [0.4, 0.5]],
        dtype=np.float64,
    )
    expected = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    h = unnamed_hist(
        axis.Regular(10, 0, 1, name="x"), axis.Regular(10, 0, 1, name="y")
    ).fill_flattened(x, y)
    assert np.allclose(h.values(), expected)


def test_positional_keyword(unnamed_hist):
    x = np.array([[0.1], [0.2], [0.3], [0.4], [0.6], [0.7]], dtype=np.float64)
    y = np.array(
        [[0.1, 0.2], [0.3, 0.4], [0.6, 0.7], [0.9, 0.8], [0.6, 0.7], [0.4, 0.5]],
        dtype=np.float64,
    )
    z = np.array([0.8])
    expected = np.array(
        [
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
            ],
            [
                [0.0, 0.0],
                [0.0, 1.0],
                [0.0, 1.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
            ],
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 1.0],
                [0.0, 1.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
            ],
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 1.0],
                [0.0, 1.0],
                [0.0, 0.0],
                [0.0, 0.0],
            ],
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 1.0],
                [0.0, 1.0],
            ],
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
            ],
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 1.0],
                [0.0, 1.0],
                [0.0, 0.0],
                [0.0, 0.0],
            ],
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 1.0],
                [0.0, 1.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
            ],
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
            ],
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
            ],
        ],
        dtype=np.float64,
    )
    h = unnamed_hist(
        axis.Regular(10, 0, 1, name="x"),
        axis.Regular(10, 0, 1, name="y"),
        axis.Regular(2, 0, 1, name="z"),
    ).fill_flattened(x, y, z=z)
    assert np.allclose(h.values(), expected)


def test_named_only_structured():  # basic
    h = hist.NamedHist(
        axis.Regular(10, 0, 1, name="x"), axis.Regular(10, 0, 1, name="y")
    ).fill_flattened(
        np.array([[0.1, 0.2], [0.5, 0.3], [0.8, 0.2], [0.5, 0.5]]).astype(
            [("x", np.float64), ("y", np.float64)]
        )
    )
    expected = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    assert np.allclose(h.values(), expected)


def test_named_only_positional():
    x = np.array([[0.1], [0.2], [0.3], [0.4], [0.6], [0.7]], dtype=np.float64)
    with pytest.raises(TypeError, match="could not be destructed"):
        hist.NamedHist(axis.Regular(10, 0, 1, name="x")).fill_flattened(x)


def test_named_only_structured_keyword():
    xy = np.array([[0.1, 0.2], [0.5, 0.3], [0.8, 0.2], [0.5, 0.5]]).astype(
        [("x", np.float64), ("y", np.float64)]
    )
    z = np.array([0.8])
    with pytest.raises(TypeError, match="but not both"):
        hist.NamedHist(
            axis.Regular(10, 0, 1, name="x"),
            axis.Regular(10, 0, 1, name="y"),
            axis.Regular(2, 0, 1, name="z"),
        ).fill_flattened(xy, z=z)


def test_named_keyword(unnamed_hist):
    x = np.array([[0.1], [0.2], [0.3], [0.4], [0.6], [0.7]], dtype=np.float64)
    y = np.array(
        [[0.1, 0.2], [0.3, 0.4], [0.6, 0.7], [0.9, 0.8], [0.6, 0.7], [0.4, 0.5]],
        dtype=np.float64,
    )
    z = np.array([0.8])
    expected = np.array(
        [
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
            ],
            [
                [0.0, 0.0],
                [0.0, 1.0],
                [0.0, 1.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
            ],
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 1.0],
                [0.0, 1.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
            ],
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 1.0],
                [0.0, 1.0],
                [0.0, 0.0],
                [0.0, 0.0],
            ],
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 1.0],
                [0.0, 1.0],
            ],
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
            ],
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 1.0],
                [0.0, 1.0],
                [0.0, 0.0],
                [0.0, 0.0],
            ],
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 1.0],
                [0.0, 1.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
            ],
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
            ],
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
            ],
        ],
        dtype=np.float64,
    )
    h = unnamed_hist(
        axis.Regular(10, 0, 1, name="x"),
        axis.Regular(10, 0, 1, name="y"),
        axis.Regular(2, 0, 1, name="z"),
    ).fill_flattened(x=x, y=y, z=z)
    assert np.allclose(h.values(), expected)


def test_string_fill_flattened():
    ark = np.array([1, 2, 3, 4, 5])
    h = hist.new.Reg(10, 0, 10, name="x").StrCat([], growth=True, name="cat").Weight()
    h.fill_flattened(x=ark, cat="A")


def test_plain_sequence_fill_flattened():
    h = hist.new.Reg(5, 0, 5).Double().fill_flattened([1, 2, 2])
    assert h.values().tolist() == [0.0, 1.0, 2.0, 0.0, 0.0]

    h = hist.new.Reg(2, 0, 2, name="x").Reg(2, 0, 2, name="y").Double()
    h.fill_flattened([0.5, 1.5], y=(1.5, 1.5))
    assert h.values().tolist() == [[0.0, 1.0], [0.0, 1.0]]

    h = hist.new.Reg(2, 0, 2, name="x").StrCat([], growth=True, name="cat").Double()
    h.fill_flattened(x=[0.5, 1.5], cat="A")
    assert h.values().tolist() == [[1.0], [1.0]]

    h = hist.NamedHist.new.Reg(2, 0, 2, name="x").Double()
    with pytest.raises(TypeError, match="could not be destructed"):
        h.fill_flattened([0.5, 1.5])


def test_ak_fill_flattened():
    ak = pytest.importorskip("awkward")

    ark = ak.Array([[1, 2, 3], [4, 5, 6], [9]])
    h = hist.new.Reg(10, 0, 10, name="x").StrCat([], growth=True, name="cat").Weight()
    h.fill_flattened(x=ark, cat="A")


@pytest.mark.parametrize(
    ("n_events", "labels", "flat_labels"),
    [
        (2, [0, 1], [0, 1, 0, 1]),
        (3, [0, 1], [0, 1, 0, 1, 0, 1]),
        (3, [1, 0, 1], [1, 1, 0, 0, 1, 1]),
    ],
    ids=["square", "per-channel", "per-event"],
)
@pytest.mark.parametrize("adc_first", [False, True])
def test_fill_flattened_keyword_order(
    named_hist, n_events, labels, flat_labels, adc_first
):
    ak = pytest.importorskip("awkward")
    channel = np.array(labels)
    readings = np.arange(n_events * 2).reshape(n_events, 2)
    adc = ak.Array(readings.tolist())
    axes = (axis.Integer(0, 2, name="channel"), axis.Integer(0, 6, name="adc"))
    if adc_first:
        axes = axes[::-1]

    expected = named_hist(*axes).fill(channel=flat_labels, adc=readings.ravel())
    for values in ({"channel": channel, "adc": adc}, {"adc": adc, "channel": channel}):
        result = named_hist(*axes).fill_flattened(**values)
        np.testing.assert_array_equal(
            result.values(flow=True), expected.values(flow=True)
        )


def test_fill_flattened_memmap_labels(tmp_path):
    ak = pytest.importorskip("awkward")
    labels = np.memmap(tmp_path / "channels", dtype=int, mode="w+", shape=(2,))
    labels[:] = [0, 1]
    h = hist.Hist.new.Int(0, 6, name="adc").Int(0, 2, name="channel").Double()
    expected = h.copy().fill(adc=np.arange(6), channel=[0, 1] * 3)
    h.fill_flattened(adc=ak.Array([[0, 1], [2, 3], [4, 5]]), channel=labels)
    np.testing.assert_array_equal(h.values(flow=True), expected.values(flow=True))


def test_fill_flattened_custom_backend_precedence():
    ak = pytest.importorskip("awkward")

    class OffsetModule:
        @staticmethod
        def broadcast_and_flatten(args):
            arrays = [np.asarray(x) for x in args]
            arrays[0] = arrays[0] + 1
            return tuple(x.ravel() for x in np.broadcast_arrays(*arrays))

    class Offset(np.ndarray):
        _histogram_module_ = OffsetModule

    h = hist.Hist(*(axis.Integer(0, 2, name=k) for k in ("ch", "adc", "offset")))
    h.fill_flattened(
        offset=np.zeros(2, dtype=int).view(Offset),
        ch=np.arange(2),
        adc=ak.Array([[0, 1], [1, 0]]),
    )
    assert h.project("offset").values().tolist() == [0, 4]


def test_pandas_fill_flattened(named_hist):
    pd = pytest.importorskip("pandas")

    df = pd.DataFrame({"x": [0.1, 0.5, 0.5], "y": [0.2, 0.2, 0.8]})
    h = named_hist(
        axis.Regular(2, 0, 1, name="x"), axis.Regular(2, 0, 1, name="y")
    ).fill_flattened(df, weight=pd.Series([1.0, 2.0, 3.0]))
    assert h.values().tolist() == [[1.0, 0.0], [2.0, 3.0]]

    h = hist.new.Reg(2, 0, 1).Double().fill_flattened(pd.Series([0.1, 0.6, 0.7]))
    assert h.values().tolist() == [1.0, 2.0]


def test_import_does_not_load_pandas():
    pytest.importorskip("pandas")
    code = "import hist, sys; assert 'pandas' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_pandas_imported_after_hist():
    pytest.importorskip("pandas")
    code = """
import sys
import numpy as np
import hist

h = hist.new.Reg(2, 0, 1, name="x").Double().fill_flattened(np.array([0.1]))
assert "pandas" not in sys.modules

import pandas as pd

h.fill_flattened(pd.DataFrame({"x": [0.6]}))
assert h.values().tolist() == [1.0, 1.0], h.values()
"""
    subprocess.run([sys.executable, "-c", code], check=True)
