.. _usage-analyses:

Analyses examples
=================

Bool and category axes
----------------------

Taken together, the flexibility in axes and the tools to easily sum over
axes can be applied to transform the way you approach analysis with
histograms. For example, let’s say you are presented with the following
data in a 3xN table:

============== ========================
Data           Details
============== ========================
``value``
``is_valid``   True or False
``run_number`` A collection of integers
============== ========================

In a traditional analysis, you might bin over ``value`` where
``is_valid`` is True, and then make a collection of histograms, one for
each run number. With hist, you can make a single histogram,
and use an axis for each:

.. code-block:: python3

   value_ax = hist.axis.Regular(100, -5, 5)
   bool_ax = hist.axis.Integer(0, 2, underflow=False, overflow=False)
   run_number_ax = hist.axis.IntCategory([], growth=True)

Now, you can use these axes to create a single histogram that you can
fill. If you want to get a histogram of all run numbers and just the
True ``is_valid`` selection, you can use a ``sum``:

.. code-block:: python3

   h1 = hist[:, True, sum]

You can expand this example to any number of dimensions, boolean flags,
and categories.

Weighted event yields by process
--------------------------------

If your events are already arranged in columns, ``Hist.from_columns`` can
create and fill a histogram in one step. Here each row has a process name,
an energy, and an event weight:

.. code-block:: python3

   import hist

   events = {
       "process": ["signal", "background", "signal"],
       "energy": [15.0, 30.0, 25.0],
       "event_weight": [2.0, 1.0, 1.0],
   }
   h = hist.Hist.from_columns(
       events,
       ["process", hist.axis.Regular(4, 0, 40, name="energy")],
       weight="event_weight",
       storage=hist.storage.Weight(),
   )

Passing ``"process"`` creates a category axis from the distinct values in
that column. For continuous values, supply an axis whose name matches the
column, as for ``energy`` above. ``weight`` names the column to sum in each
bin; ``Weight`` storage also keeps the sum of squared weights.

To see each process's share of the total yield, project out the energy axis
and plot the remaining category axis:

.. code-block:: python3

   by_process = h.project("process")
   by_process.plot_pie(autopct="%.0f%%")

The background wedge represents 25% of the total weight and the signal
wedge 75%, even though signal accounts for only two of the three events.
