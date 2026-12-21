from __future__ import annotations

import base64
import io
import xml.etree.ElementTree as ET

from PIL import Image

from hist import Hist, Stack, axis, storage


def test_1D_empty_repr(named_hist):
    h = named_hist.new.Reg(10, -1, 1, name="x", label="y").Double()
    html = h._repr_html_()
    assert html
    assert "name='x'" in repr(h)
    assert "label='y'" in repr(h)


def test_1D_var_empty_repr(named_hist):
    h = named_hist.new.Var(range(10), name="x", label="y").Double()
    html = h._repr_html_()
    assert html
    assert "name='x'" in repr(h)
    assert "label='y'" in repr(h)


def test_1D_int_empty_repr(named_hist):
    h = named_hist.new.Int(-9, 9, name="x", label="y").Double()
    html = h._repr_html_()
    assert html
    assert "name='x'" in repr(h)
    assert "label='y'" in repr(h)


def test_1D_intcat_empty_repr(named_hist):
    h = named_hist.new.IntCat([1, 3, 5], name="x", label="y").Double()
    html = h._repr_html_()
    assert html
    assert "name='x'" in repr(h)
    assert "label='y'" in repr(h)


def test_1D_strcat_empty_repr(named_hist):
    h = named_hist.new.StrCat(["1", "3", "5"], name="x", label="y").Double()
    html = h._repr_html_()
    assert html
    assert "name='x'" in repr(h)
    assert "label='y'" in repr(h)


def test_2D_empty_repr(named_hist):
    h = (
        named_hist.new.Reg(10, -1, 1, name="x", label="y")
        .Int(0, 15, name="p", label="q")
        .Double()
    )
    html = h._repr_html_()
    assert html
    assert "name='x'" in repr(h)
    assert "name='p'" in repr(h)
    assert "label='y'" in repr(h)
    assert "label='q'" in repr(h)


def test_2D_bitmap_size():
    h = Hist.new.Reg(200, 0, 1).Reg(200, 0, 1).Double()
    h[40, 80] = 1
    plot = ET.fromstring(h._repr_html_())
    assert len(plot.findall(".//{*}image")) == 1
    assert len(plot.findall(".//{*}rect")) <= 1


def test_2D_bitmap_bin_densities():
    h = Hist.new.Var([0, 1, 4]).Var([0, 2, 3, 4]).Double()
    h[...] = [[0, 1, 0.5], [12, -3, 3]]
    plot = ET.fromstring(h._repr_html_())
    image = plot.find(".//{*}image")
    assert image is not None
    url = image.attrib["{http://www.w3.org/1999/xlink}href"]
    prefix, data = url.split(",", 1)
    assert prefix == "data:image/png;base64"
    with Image.open(io.BytesIO(base64.b64decode(data))) as bitmap:
        # Read from top to bottom at either side of the x=1 bin edge.
        for y, expected in [(0.1, (64, 128)), (0.4, (128, 0)), (0.6, (0, 255))]:
            row = int(y * bitmap.height)
            assert (
                tuple(bitmap.getpixel((int(x * bitmap.width), row)) for x in [0.2, 0.3])
                == expected
            )


def test_1D_circ_empty_repr(named_hist):
    h = named_hist.new.Reg(10, -1, 1, circular=True, name="R", label="r").Double()
    html = h._repr_html_()
    assert html
    assert "name='R'" in repr(h)
    assert "label='r'" in repr(h)


def test_ND_empty_repr(named_hist):
    h = (
        named_hist.new.Reg(10, -1, 1, name="x", label="y")
        .Reg(12, -3, 3, name="p", label="q")
        .Reg(15, -2, 4, name="a", label="b")
        .Double()
    )
    html = h._repr_html_()
    assert html is None


def test_empty_mega_repr(named_hist):
    h = named_hist.new.Reg(1001, -1, 1, name="x").Double()
    html = h._repr_html_()
    assert html is None

    h = named_hist.new.Reg(201, -1, 1, name="x").Reg(100, 0, 1, name="y").Double()
    html = h._repr_html_()
    assert html is None


def test_stack_repr(named_hist):
    a1 = axis.Regular(
        50, -5, 5, name="A", label="a [unit]", underflow=False, overflow=False
    )
    a2 = axis.Regular(
        50, -5, 5, name="A", label="a [unit]", underflow=False, overflow=False
    )
    assert "name='A'" in repr(Stack(named_hist(a1), named_hist(a2)))
    assert "label='a [unit]'" in repr(Stack(named_hist(a1), named_hist(a2)))


def test_repr_hist_name_and_label(named_hist):
    h = named_hist(axis.Regular(10, 0, 1, name="x"), name="h", label="y [unit]")
    assert repr(h) == (
        f"{named_hist.__name__}(Regular(10, 0, 1, name='x'), "
        "storage=Double(), name='h', label='y [unit]')"
    )


def test_repr_hist_name_and_label_multiline(named_hist):
    h = named_hist(
        axis.Regular(10, 0, 1, name="x"),
        axis.Integer(0, 3, name="i"),
        name="h",
    )
    h.fill(x=0.5, i=1)
    assert repr(h) == (
        f"{named_hist.__name__}(\n"
        "  Regular(10, 0, 1, name='x'),\n"
        "  Integer(0, 3, name='i'),\n"
        "  storage=Double(),\n"
        "  name='h') # Sum: 1.0"
    )


def test_repr_hist_without_name_or_label(named_hist):
    h = named_hist(axis.Regular(10, 0, 1, name="x"))
    assert repr(h) == (
        f"{named_hist.__name__}(Regular(10, 0, 1, name='x'), storage=Double())"
    )


def test_stack_repr_does_not_repeat_hist_name(named_hist):
    ax = axis.Regular(10, 0, 1, name="x")
    s = Stack(named_hist(ax, name="a"), named_hist(ax, name="b"))
    assert repr(s) == (
        f"Stack<('a', 'b') of {named_hist.__name__}"
        "(Regular(10, 0, 1, name='x'), storage=Double())>"
    )


def test_repr_identical_axes_label_on_first(unnamed_hist):
    # The label must stay on the axis it belongs to, even when another
    # axis has the same repr apart from the placeholder label.
    h = unnamed_hist(axis.Regular(10, 0, 1, label="Axis 1"), axis.Regular(10, 0, 1))
    assert repr(h) == (
        f"{unnamed_hist.__name__}(\n"
        "  Regular(10, 0, 1, label='Axis 1'),\n"
        "  Regular(10, 0, 1),\n"
        "  storage=Double())"
    )


def test_repr_identical_unlabeled_axes(unnamed_hist):
    h = unnamed_hist(axis.Regular(10, 0, 1), axis.Regular(10, 0, 1))
    assert repr(h) == (
        f"{unnamed_hist.__name__}(\n"
        "  Regular(10, 0, 1),\n"
        "  Regular(10, 0, 1),\n"
        "  storage=Double())"
    )


def test_repr_multicell_storage(named_hist):
    h = named_hist(axis.Regular(10, 0, 1, name="x"), storage=storage.MultiCell(3))
    assert repr(h) == (
        f"{named_hist.__name__}(Regular(10, 0, 1, name='x'), "
        "storage=MultiCell(3)) # Sum: [0.0, 0.0, 0.0]"
    )
    h.name = "h"
    assert repr(h) == (
        f"{named_hist.__name__}(Regular(10, 0, 1, name='x'), "
        "storage=MultiCell(3), name='h') # Sum: [0.0, 0.0, 0.0]"
    )


def test_repr_weight_storage_with_sum(named_hist):
    h = named_hist(
        axis.Regular(10, 0, 1, name="x"), storage=storage.Weight(), label="y"
    )
    h.fill(x=[0.5, 2.0])
    assert repr(h) == (
        f"{named_hist.__name__}(Regular(10, 0, 1, name='x'), storage=Weight(), "
        "label='y') # Sum: WeightedSum(value=1, variance=1) "
        "(WeightedSum(value=2, variance=2) with flow)"
    )


def test_repr_copy_keeps_name(named_hist):
    h = named_hist(axis.Regular(10, 0, 1, name="x"), name="h")
    assert repr(h.copy()) == repr(h)


def test_repr_label_with_hash(unnamed_hist):
    h = unnamed_hist(axis.Regular(10, 0, 1, label="a # b"))
    assert repr(h) == (
        f"{unnamed_hist.__name__}(Regular(10, 0, 1, label='a # b'), storage=Double())"
    )
