.. _usage-indexing:

Indexing
========

Hist implements the UHI and UHI+ indexing protocols. You can read more about them on the `Indexing <https://uhi.readthedocs.io/en/latest/indexing.html>`_ and `Indexing+ <https://uhi.readthedocs.io/en/latest/indexing%2B.html>`_ pages.


Hist specific details
--------------------------------

Hist implements ``hist.loc``, ``builtins.sum``, ``hist.rebin``, ``hist.underflow``, and ``hist.overflow`` from the UHI spec. A ``hist.tag.at`` locator is provided as well, which simulates the Boost.Histogram C++ ``.at()`` indexing using the UHI locator protocol.

Hist allows "picking" using lists, similar to NumPy. If you select
with multiple lists, hist instead selects per-axis, rather than
group-selecting and reducing to a single axis, like NumPy does. You can use ``hist.loc(...)`` inside these lists.

Example::

    h = Hist(
        hist.axis.Regular(10, 0, 1),
        hist.axis.StrCategory(["a", "b", "c"]),
        hist.axis.IntCategory([5, 6, 7]),
    )

    minihist = h[:, [hist.loc("a"), hist.loc("c")], [0, 2]]

    # Produces a 3D histgoram with Regular(10, 0, 1) x StrCategory(["a", "c"]) x IntCategory([5, 7])


This feature is considered experimental. Removed bins are not added to the overflow bin currently.


Looking up bin contents for points
----------------------------------

To look up one bin content for each point in an array, first convert coordinates
into bin indices with each axis's ``index`` method. The input has shape
``(number_of_points, h.ndim)``, with columns in histogram axis order. Then use
NumPy's paired indexing on ``h.values()``. Indexing the histogram itself with
lists selects bins independently on each axis instead.

This example returns a one-dimensional array with one value per input point.
Points outside the regular bins receive zero; underflow and overflow contents
are deliberately excluded.

.. code-block:: python3

    import hist
    import numpy as np

    h = hist.Hist(
        hist.axis.Regular(2, 0, 2),
        hist.axis.Variable([0, 1, 2, 3]),
    )
    h[...] = [[10, 20, 30], [40, 50, 60]]
    points = np.array([[0.25, 0.5], [1.5, 2.5], [0.75, 0.75], [-0.5, 1.5], [2.0, 0.5]])

    indices = tuple(axis.index(points[:, i]) for i, axis in enumerate(h.axes))
    inside = np.logical_and.reduce(
        [(index >= 0) & (index < axis.size) for axis, index in zip(h.axes, indices)]
    )
    contents = np.zeros(len(points), dtype=h.values().dtype)
    contents[inside] = h.values()[tuple(index[inside] for index in indices)]

    assert contents.tolist() == [10.0, 60.0, 10.0, 0.0, 0.0]

The mask matters: an underflow index is ``-1``, which NumPy would otherwise
interpret as the last regular bin. The upper edge of these numeric axes belongs
to overflow, so the point with first coordinate ``2.0`` also receives zero.
For weighted histograms, ``values()`` supplies the sum of weights in each bin.
