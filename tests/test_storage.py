from __future__ import annotations

import hist


def test_has_multi_cell():
    assert "MultiCell" in repr(hist.storage.MultiCell)


def test_has_multi_cell_quick_construct():
    h = hist.new.Regular(10, 0, 1).MultiCell(2)
    assert h.storage_type.__name__ == "MultiCell"
    assert h.values().shape == (2, 10)


def test_multi_cell_keeps_size():
    h = (
        hist.new.Regular(3, 0, 1, name="x")
        .StrCategory(["a", "b"], name="c")
        .MultiCell(2)
    )
    assert "storage=MultiCell(2)" in repr(h)
    assert "MultiCell(2)" in hist.svgplots._desc_hist(h)
    assert "storage=MultiCell(2)" in repr(h.stack("c").to_hist())


def test_multi_cell_chunked_keeps_size():
    from hist.chunked import ChunkedHist

    h = (
        hist.new.Regular(3, 0, 1, name="x")
        .StrCategory(["a", "b"], name="c")
        .MultiCell(2)
    )
    chunked = ChunkedHist.from_hist(h)
    assert "storage=MultiCell(2)" in repr(chunked)
    assert "storage=MultiCell(2)" in repr(chunked.to_hist())
    assert "storage=MultiCell(2)" in repr(chunked.empty_like())
