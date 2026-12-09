from __future__ import annotations

import boost_histogram as bh
import pytest

from hist import Hist, axis


def test_axis_names():
    """
    Test axis names -- whether axis names work.
    """

    assert axis.Regular(50, -3, 3, name="x0")
    assert axis.Boolean(name="x_")
    assert axis.Variable(range(-3, 3), name="xx")
    assert axis.Integer(-3, 3, name="x_x")
    assert axis.IntCategory(range(-3, 3), name="X__X")
    assert axis.StrCategory("FT", name="X00")

    assert axis.Regular(50, -3, 3, name="")
    assert axis.Boolean(name="")
    assert axis.Variable(range(-3, 3))
    assert axis.Integer(-3, 3, name="")
    assert axis.IntCategory(range(-3, 3), name="")
    assert axis.StrCategory("FT")


def test_axis_flow():
    assert axis.Regular(9, 0, 8, flow=False) == axis.Regular(
        9, 0, 8, underflow=False, overflow=False
    )
    assert axis.Variable([1, 2, 3], flow=False) == axis.Variable(
        [1, 2, 3], underflow=False, overflow=False
    )
    assert axis.Integer(0, 8, flow=False) == axis.Integer(
        0, 8, underflow=False, overflow=False
    )

    assert axis.Regular(9, 0, 8, flow=False, underflow=True) == axis.Regular(
        9, 0, 8, overflow=False
    )
    assert axis.Variable([1, 2, 3], flow=False, underflow=True) == axis.Variable(
        [1, 2, 3], overflow=False
    )
    assert axis.Integer(0, 8, flow=False, underflow=True) == axis.Integer(
        0, 8, overflow=False
    )

    assert axis.Regular(9, 0, 8, flow=False, overflow=True) == axis.Regular(
        9, 0, 8, underflow=False
    )
    assert axis.Variable([1, 2, 3], flow=False, overflow=True) == axis.Variable(
        [1, 2, 3], underflow=False
    )
    assert axis.Integer(0, 8, flow=False, overflow=True) == axis.Integer(
        0, 8, underflow=False
    )


def test_axis_disallowed_names():
    with pytest.warns(UserWarning, match="weight is a protected keyword"):
        Hist(axis.Regular(10, 0, 10, name="weight"))
    with pytest.warns(UserWarning, match="sample is a protected keyword"):
        Hist(axis.Regular(10, 0, 10, name="sample"))
    with pytest.warns(UserWarning, match="threads is a protected keyword"):
        Hist(axis.Regular(10, 0, 10, name="threads"))


def test_str_category_subset_slicing():
    meta = {"tags": ["a", "b"]}
    ax = axis.StrCategory(
        ["DY", "QCD", "Higgs"],
        name="process",
        label="Physics process",
        metadata=meta,
        flow=False,
    )

    sub = ax[["DY", "QCD"]]
    assert isinstance(sub, axis.StrCategory)
    assert list(sub) == ["DY", "QCD"]
    assert sub.name == "process"
    assert sub.label == "Physics process"
    assert sub.metadata == {"tags": ["a", "b"]}
    assert not sub.traits.overflow
    assert not sub.traits.growth

    # Metadata copy stays isolated between original and sliced axis.
    sub.metadata["tags"].append("c")
    assert ax.metadata == {"tags": ["a", "b"]}

    assert list(ax[["Higgs", "DY"]]) == ["Higgs", "DY"]
    assert list(ax[["DY"]]) == ["DY"]
    assert list(ax[()]) == []
    assert list(ax[[]]) == []
    assert list(ax[("Higgs", "QCD")]) == ["Higgs", "QCD"]
    assert list(ax[[0, -1]]) == ["DY", "Higgs"]
    assert list(ax[[bh.loc("QCD"), 0]]) == ["QCD", "DY"]

    # Wildcard and slice selections.
    assert list(ax["*Y*"]) == ["DY"]
    assert list(ax[["*C*", "DY"]]) == ["QCD", "DY"]
    assert list(ax[[0, "*C*", "DY"]]) == ["DY", "QCD"]
    assert list(ax[0:2]) == ["DY", "QCD"]
    assert list(ax[::-1]) == ["Higgs", "QCD", "DY"]
    assert list(ax["DY":"Higgs"]) == ["DY", "QCD"]
    assert list(ax[bh.loc("DY") : bh.loc("Higgs")]) == ["DY", "QCD"]

    # Scalar indexing stays unchanged and exact string lookup returns the bin label.
    assert ax[0] == "DY"
    assert ax[-1] == "Higgs"
    assert ax["DY"] == "DY"
    assert ax[bh.loc("QCD")] == "QCD"

    # Default label stays empty in raw metadata when unset.
    plain = axis.StrCategory(["DY", "QCD", "Higgs"], name="process", growth=True)
    plain_sub = plain[["DY", "QCD"]]
    assert plain_sub.traits.growth
    assert plain_sub._raw_metadata["label"] == ""
    assert plain_sub.label == "process"

    # Sliced axis works directly when building a Hist.
    h = Hist(ax[["DY", "QCD"]], axis.Regular(2, 0, 1, name="x"))
    assert tuple(h.axes[0]) == ("DY", "QCD")
    assert h.axes[0].name == "process"

    with pytest.raises(KeyError):
        _ = ax[["DY", "MISSING"]]
    with pytest.raises(KeyError):
        _ = ax["MISSING"]
    with pytest.raises(KeyError):
        _ = ax["MISSING":"DY"]
    with pytest.raises(KeyError):
        _ = ax[["*C*", "MISSING"]]
    with pytest.raises(IndexError):
        _ = ax[[0, 10]]
    with pytest.raises(ValueError, match="No matches found"):
        _ = ax["*NO_SUCH*"]
    with pytest.raises(ValueError, match="No matches found"):
        _ = ax[["*NO_SUCH*"]]
    with pytest.raises(TypeError):
        _ = ax[True]  # type: ignore[call-overload]
    with pytest.raises(TypeError):
        _ = ax[[True]]  # type: ignore[list-item]
    with pytest.raises(TypeError):
        _ = ax[True:2]  # type: ignore[misc]
    with pytest.raises(TypeError):
        _ = ax[::True]  # type: ignore[misc]


def test_int_category_subset_slicing():
    ax = axis.IntCategory(
        [10, 20, 30],
        name="id",
        label="Identifier",
        metadata={"source": "mc"},
        flow=False,
    )

    sub = ax[[2, 0]]
    assert isinstance(sub, axis.IntCategory)
    assert list(sub) == [30, 10]
    assert sub.name == "id"
    assert sub.label == "Identifier"
    assert sub.metadata == {"source": "mc"}
    assert not sub.traits.overflow

    assert list(ax[[30j, 10j]]) == [30, 10]
    assert list(ax[[bh.loc(20), 0]]) == [20, 10]
    assert list(ax[[]]) == []
    assert list(ax[0:2]) == [10, 20]
    assert list(ax[::-1]) == [30, 20, 10]
    assert list(ax[10j:30j]) == [10, 20]

    assert ax[0] == 10
    assert ax[-1] == 30
    assert ax[20j] == 20
    assert ax[bh.loc(30)] == 30

    with pytest.raises(KeyError):
        _ = ax[[99j]]
    with pytest.raises(KeyError):
        _ = ax[99j:20j]
    with pytest.raises(ValueError, match="real part"):
        _ = ax[1.5 + 10j]
    with pytest.raises(IndexError):
        _ = ax[[5]]
    with pytest.raises(TypeError):
        _ = ax[True]  # type: ignore[call-overload]
    with pytest.raises(TypeError):
        _ = ax["10"]  # type: ignore[call-overload]
