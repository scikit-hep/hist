.. _usage-quickstart:

Quickstart
==========

All of the examples will assume the following import:

.. code-block:: python3

   import hist
   from hist import Hist

In boost-histogram, a histogram is collection of Axis objects and a
storage.


.. image:: ../_images/histogram_design.png
   :alt: Regular axis illustration
   :align: center

Making a histogram
------------------

You can make a histogram like this:

.. code-block:: python3

   h = Hist(hist.axis.Regular(bins=10, start=0, stop=1, name="x"))

If you’d like to type less, you can leave out the keywords for the numbers.

.. code-block:: python3

   h = Hist(hist.axis.Regular(10, 0, 1, name="x"))

Hist also supports a "quick-construct" system, which does not require using anything beyond the ``Hist`` class:

.. code-block:: python3

   h = Hist.new.Regular(10, 0, 1, name="x").Double()

Note that you have to specify the storage at the end (but this does make it easier to use ``Weight`` or other useful storages).

The exact same syntax is used any number of dimensions:

.. code-block:: python3

   hist3D = (
       Hist.new.Regular(10, 0, 100, circular=True, name="x")
       .Regular(10, 0.0, 10.0, name="y")
       .Variable([1, 2, 3, 4, 5, 5.5, 6], name="z")
       .Weight()
   )

See :ref:`usage-axes` and :ref:`usage-transforms`.

You can also select a different storage with the ``storage=`` keyword argument;
see :ref:`usage-storage` for details about the other storages.

Filling a histogram
-------------------

Once you have a histogram, you can fill it using ``.fill``. Ideally, you
should give arrays, but single values work as well:

.. code-block:: python3

   h = Hist(hist.axis.Regular(10, 0.0, 1.0, name="x"))
   h.fill(0.9)
   h.fill([0.9, 0.3, 0.4])


Slicing and rebinning
---------------------

You can slice into a histogram using bin coordinates or data coordinates by
appending a ``j`` to an index. You can also rebin with a number ending in ``j``
in the third slice entry, or remove an entire axis using ``sum``:

.. code-block:: python3

    h = Hist(
        hist.axis.Regular(10, 0, 1, name="x"),
        hist.axis.Regular(10, 0, 1, name="y"),
        hist.axis.Regular(10, 0, 1, name="z"),
    )
    mini = h[1:5, 0.2j:0.9j, sum]
    # Will be 4 bins x 7 bins

See :ref:`usage-indexing`.

.. _accessing-the-contents:

Accessing the contents
----------------------

You can use ``h.values()`` to get a NumPy array of bin contents from any
histogram. You can get the per-bin variances with ``h.variances()`` (take
``np.sqrt(h.variances())`` for the standard bin uncertainties or errors),
though if you fill an unweighted storage with weights, ``.variances()`` returns
``None``, as the variances can no longer be computed correctly (use a
``Weight`` storage if you need weighted uncertainties). You can also get the
number of entries in a bin with ``.counts()``; this returns counts even if your
storage is a mean storage. See :ref:`usage-uncertainties` below for computing
symmetric errors, Poisson confidence intervals, and density uncertainties,
:ref:`usage-storage-weight` for weighted fills with automatic error bars, and
:ref:`usage-plotting` for more plotting examples.

If you want access to the full underlying storage, ``.view()`` will return a
NumPy array for simple storages or a RecArray-like wrapper for non-simple
storages.  Most methods offer an optional keyword argument that you can pass,
``flow=True``, to enable the under and overflow bins (disabled by default).

.. code-block:: python3

    np_array = h.view()


Setting the contents
--------------------

You can set the contents directly as you would a NumPy array;
you can set either values or arrays at a time:

.. code-block:: python3

    h[2] = 3.5
    h[hist.underflow] = 0  # set the underflow bin
    hist2d[3:5, 2:4] = np.eye(2)  # set with array

For non-simple storages, you can add an extra dimension that matches the
constructor arguments of that accumulator. For example, if you want to fill
a Weight histogram with three values, you can dimension:

.. code-block:: python3

    h[0:3] = [[1, 0.1], [2, 0.2], [3, 0.3]]

See :ref:`usage-indexing`.

Accessing Axes
--------------

The axes are directly available in the histogram, and you can access
a variety of properties, such as the ``edges`` or the ``centers``. All
properties and methods are also available directly on the ``axes`` tuple:

.. code-block:: python3

   ax0 = h.axes[0]
   X, Y = h.axes.centers

See :ref:`usage-axes`.


Saving Histograms
-----------------

You can save histograms using pickle:

.. code-block:: python3

    import pickle

    with open("file.pkl", "wb") as f:
        pickle.dump(h, f)

    with open("file.pkl", "rb") as f:
        h2 = pickle.load(f)

    assert h == h2

Special care was taken to ensure that this is fast and efficient.  Please use
the latest version of the Pickle protocol you feel comfortable using; you
cannot use version 0, the version that was default on Python 2. The most recent
versions provide performance benefits.

Computing with Histograms
-------------------------

As an complete example, let's say you wanted to compute and plot the density, without using ``.density()``:

.. code-block:: python3

    import functools
    import operator

    import matplotlib.pyplot as plt
    import numpy as np

    import hist

    # Make a 2D histogram
    hist2d = hist.Hist(hist.axis.Regular(50, -3, 3), hist.axis.Regular(50, -3, 3))

    # Fill with Gaussian random values
    hist2d.fill(np.random.normal(size=1_000_000), np.random.normal(size=1_000_000))

    # Compute the areas of each bin
    areas = functools.reduce(operator.mul, hist2d.axes.widths)

    # Compute the density
    density = hist2d.values() / hist2d.sum() / areas

    # Make the plot
    fig, ax = plt.subplots()
    mesh = ax.pcolormesh(*hist2d.axes.edges.T, density.T)
    fig.colorbar(mesh)
    plt.savefig("simple_density.png")


.. image:: ../_images/ex_hist_density.png
   :alt: Density histogram output
   :align: center

.. _usage-uncertainties:

Uncertainties and Errors
------------------------

Hist stores per-bin variances rather than pre-computing a single definition of
uncertainty, because different analyses need different error conventions
(symmetric Gaussian errors, asymmetric frequentist intervals, or scaled density
errors).

Symmetric uncertainties from ``.variances()``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For standard (symmetric) bin uncertainties, take the square root of
``.variances()``:

* **Unweighted count storages** (``Double``, ``Int64``, ``Unlimited``,
  ``AtomicInt64``): ``h.variances()`` equals ``h.values()``, giving the
  standard Poisson error :math:`\sqrt{N}`. If you pass ``weight=`` to an
  unweighted storage, ``h.variances()`` returns ``None`` because the sum of
  squared weights was not recorded.
* **Weighted histograms** (``Weight``): ``h.variances()`` returns the sum of
  squared weights :math:`\sum w_i^2`, so ``np.sqrt(h.variances())`` gives the
  weighted bin uncertainty :math:`\sqrt{\sum w_i^2}`.
* **Profile histograms** (``Mean``): ``h.variances()`` returns the variance of
  the bin mean (``np.nan`` when a bin has fewer than two entries), so
  ``np.sqrt(h.variances())`` is the standard error on the mean; use
  ``h.view().variance`` for the sample variance of the entries in each bin.

.. code-block:: python3

    import numpy as np
    from hist import Hist

    # Unweighted counts: variances equal values
    h = Hist.new.Reg(4, 0, 4, name="x").Double()
    h.fill([0.5, 1.5, 1.5, 2.5, 2.5, 2.5, 2.5])
    errors = np.sqrt(h.variances())  # [1.0, 1.41421356, 2.0, 0.0]

    # Weighted counts: use Weight() so variances track sum(w**2)
    hw = Hist.new.Reg(2, 0, 2, name="x").Weight()
    hw.fill([0.25, 0.75, 1.25], weight=[2.0, 3.0, 4.0])
    w_errors = np.sqrt(hw.variances())  # [3.60555128, 4.0]

    # Profile histogram: variances() is the variance of the bin mean
    hp = Hist.new.Reg(2, 0, 2, name="x").Mean()
    hp.fill([0.5, 0.5, 0.5, 1.5], sample=[2.0, 4.0, 6.0, 10.0])
    mean_errors = np.sqrt(hp.variances())  # [1.15470054, nan]

Frequentist confidence intervals
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For low-count or empty bins where symmetric :math:`\sqrt{N}` errors under-cover
(or collapse to zero when ``N == 0``), use :mod:`hist.intervals` (requires
``scipy``, installed with ``hist[fit]``).

:func:`hist.intervals.poisson_interval` returns the ``(lower, upper)``
frequentist Garwood interval bounds (1-sigma / ~68% central coverage by
default). Because it returns interval endpoints rather than error-bar lengths,
subtract ``h.values()`` to obtain asymmetric ``yerr`` values for plotting or
residuals:

.. code-block:: python3

    import numpy as np
    from hist import Hist, intervals

    h = Hist.new.Reg(4, 0, 4, name="x").Double()
    h.fill([0.5, 1.5, 1.5, 2.5, 2.5, 2.5, 2.5])

    # Unweighted Garwood interval: shape (2, nbins) -> [lower_bound, upper_bound]
    interval = intervals.poisson_interval(h.values())
    yerr = np.abs(interval - h.values())

    # Weighted histograms: pass both values and variances
    # (upper bound is NaN for bins with value == 0)
    hw = Hist.new.Reg(2, 0, 2, name="x").Weight()
    hw.fill([0.25, 0.75, 1.25], weight=[2.0, 3.0, 4.0])
    w_interval = intervals.poisson_interval(hw.values(), hw.variances())
    w_yerr = np.abs(w_interval - hw.values())

See also :func:`hist.intervals.clopper_pearson_interval` for binomial
efficiency intervals and :func:`hist.intervals.ratio_uncertainty` for ratio
uncertainties.

Uncertainties for densities
^^^^^^^^^^^^^^^^^^^^^^^^^^^

``h.density()`` divides bin values by ``total = np.sum(h.values()) * areas``,
where ``areas`` is the product of bin widths along each axis. Scaling the bin
uncertainties by the same factor gives the corresponding density uncertainties
(treating the total normalization as a fixed scale factor, matching
``h.plot(density=True, histtype="errorbar")``):

.. code-block:: python3

    import functools
    import operator
    import numpy as np
    from hist import Hist, intervals

    hw = Hist.new.Reg(4, 0, 8, name="x").Weight()
    hw.fill([1.0, 3.0, 3.0, 5.0, 7.0], weight=[1.0, 2.0, 3.0, 4.0, 2.0])

    areas = functools.reduce(operator.mul, hw.axes.widths)
    total = np.sum(hw.values()) * areas

    # Symmetric density uncertainties
    density = hw.density()
    density_err = np.sqrt(hw.variances()) / total

    # Scaled asymmetric Poisson error bars for density
    w_interval = intervals.poisson_interval(hw.values(), hw.variances())
    density_yerr = np.abs(w_interval - hw.values()) / total

For bin-width-normalized counts without unit-area normalization
(``hw.values() / areas``), divide only by ``areas``
(``np.sqrt(hw.variances()) / areas``). When plotting directly,
``h.plot(histtype="errorbar")`` computes error bars automatically (use
``w2method="sqrt"`` for symmetric :math:`\sqrt{\text{variance}}` errors or
``w2method="poisson"`` for Poisson intervals).
