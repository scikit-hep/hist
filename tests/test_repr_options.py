from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterator

import boost_histogram as bh
import pytest

import hist
from hist import Hist, NamedHist, Stack, axis


@pytest.fixture(autouse=True)
def reset_repr_options() -> Iterator[None]:
    previous = hist.get_repr_options()["mode"]
    hist.set_repr_options(mode="full")
    yield
    hist.set_repr_options(mode=previous)


def test_compact_repr_axes() -> None:
    h = Hist(
        axis.StrCategory(["a", "b"], name="cats"),
        axis.IntCategory([1, 2]),
        axis.Regular(10, 0, 1, name="pt"),
        axis.Variable([0, 1, 3], label="energy"),
        axis.Integer(0, 5, name="i"),
        axis.Boolean(name="flag with space"),
    )
    full = repr(h)
    hist.set_repr_options(mode="compact")
    assert hist.get_repr_options() == {"mode": "compact"}
    assert repr(h) == "Hist(sc:cats, ic, r:pt, v:energy, i:i, b:'flag with space')"
    hist.set_repr_options(mode="full")
    assert repr(h) == full


def test_compact_repr_named_and_stack() -> None:
    h = NamedHist(axis.Regular(3, 0, 1, name="x"), name="h", label="Histogram")
    with hist.repr_options("compact"):
        assert repr(h) == "NamedHist(r:x, name='h', label='Histogram')"
        assert repr(Stack(h)) == "Stack<('h') of NamedHist(r:x)>"
        assert repr(Hist()) == "Hist()"
        assert repr(Hist(bh.axis.Regular(3, 0, 1))) == "Hist(r)"


def test_nested_context_restores_options() -> None:
    with hist.repr_options("compact"):
        with hist.repr_options("full"):
            assert hist.get_repr_options()["mode"] == "full"
        assert hist.get_repr_options()["mode"] == "compact"

        with pytest.raises(RuntimeError), hist.repr_options("full"):
            raise RuntimeError
        assert hist.get_repr_options()["mode"] == "compact"
    assert hist.get_repr_options()["mode"] == "full"


def test_invalid_repr_mode() -> None:
    invalid: Any = "short"
    with pytest.raises(ValueError, match="mode must be"):
        hist.set_repr_options(mode=invalid)
    with pytest.raises(ValueError, match="mode must be"), hist.repr_options(invalid):
        pass
    assert hist.get_repr_options()["mode"] == "full"
