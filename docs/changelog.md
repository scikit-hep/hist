# Changelog

## In progress

Features:

* Read and write the YODA text format with `hist.io.yoda`. Supports histograms,
  profiles, counters, and discrete axes; estimates can be read.
  [#541](https://github.com/scikit-hep/hist/pull/541)

Fixes:

* `Hist.from_columns` builds an `IntCategory` axis from NumPy integer arrays
  instead of raising `TypeError`.
* `Stack` supports `/` and `/=` with a scalar or array, like `*` and `*=`.
* `fill_flattened()` accepts plain lists, tuples, and scalars, like `fill()`,
  instead of raising `TypeError`.
* `ChunkedHist.to_hist()` keeps unset category axis labels empty, so the
  result can be added to the `Hist` it came from.
* `Stack.to_hist()`, `ChunkedHist`, and the HTML repr keep the number of
  elements of `MultiCell` storage, instead of using `MultiCell(0)`.
  `ChunkedHist` has a new `.storage` property.
* The repr of a histogram shows its `name` and `label`, and no longer shows
  the placeholder `Axis N` labels given to unnamed, unlabeled axes.

Internal:

* Require boost-histogram 1.7.2+ and remove workarounds for 1.7.0 and 1.7.1.
  `packaging` is no longer a runtime dependency.

## Version 2.12.1

Fixes:

* Raise `KeyError` for a missing exact category name in a list that also
  contains wildcards, instead of silently dropping it.
  [#738](https://github.com/scikit-hep/hist/pull/738)
* `fill_flattened()` accepts pandas DataFrames and Series.
  [#730](https://github.com/scikit-hep/hist/pull/730)
* Raise `ValueError` when `.expand_cats()` generates duplicate keys, including
  from custom `name` callbacks or empty groups, instead of silently overwriting a group.
  [#728](https://github.com/scikit-hep/hist/pull/728)
* `ChunkedHist.reset()` and selection keep the declared categories of
  non-growing chunk axes, so those categories can still be filled afterwards.
  [#742](https://github.com/scikit-hep/hist/pull/742)
* Correct weighted Poisson intervals for integer input arrays.
  [#732](https://github.com/scikit-hep/hist/pull/732)
* Avoid integer overflow in unweighted Poisson intervals.
  [#741](https://github.com/scikit-hep/hist/pull/741)
* Integrate all categories matched by wildcard patterns.
  [#733](https://github.com/scikit-hep/hist/pull/733)
* Resolve wildcard category selections correctly after an ellipsis.
  [#744](https://github.com/scikit-hep/hist/pull/744)
* Preserve rotated side-panel count ticks.
  [#725](https://github.com/scikit-hep/hist/pull/725)

Performance:

* `import hist` no longer imports pandas; pandas support is registered once
  pandas is loaded. [#730](https://github.com/scikit-hep/hist/pull/730)

Documentation:

* Add initial documentation for `hist.chunked`.
  [#736](https://github.com/scikit-hep/hist/pull/736)
* Explain weighted fills and uncertainty error bars.
  [#726](https://github.com/scikit-hep/hist/pull/726)
* Explain ratio and pull model strings and axes.
  [#727](https://github.com/scikit-hep/hist/pull/727)
* Document `plot()` dispatch and common mplhep keyword arguments.
  [#740](https://github.com/scikit-hep/hist/pull/740)
* Remove references to the archived Gitter channel.
  [#723](https://github.com/scikit-hep/hist/pull/723)

## Version 2.12.0

Features:

* Remove Python 3.10 support.
* Support arbitrary mutable mappings for `ChunkedHist` chunk storage via
  `chunks=`; existing entries are adopted, and the store is exposed as `.chunks`.
  [#715](https://github.com/scikit-hep/hist/pull/715)
* Add `.expand_cats()` to split all categorical axes into a dict of histograms.
  [#717](https://github.com/scikit-hep/hist/pull/717)
* Accept objects with `_to_uhi_` in the histogram constructor.
  [#719](https://github.com/scikit-hep/hist/pull/719)
* Add hooks for working with graphed.
  [#721](https://github.com/scikit-hep/hist/pull/721)

Fixes:

* Keep name and label when copying a histogram.
  [#716](https://github.com/scikit-hep/hist/pull/716)
* Require histoprint 2.3.0 or newer.
  [#712](https://github.com/scikit-hep/hist/pull/712)

Documentation:

* Add `llms.txt` and Markdown versions of documentation pages.
  [#720](https://github.com/scikit-hep/hist/pull/720)

## Version 2.11.0

Features:

* Add chunked histograms (`hist.chunked.ChunkedHist`).
  [#685](https://github.com/scikit-hep/hist/pull/685)
* Support boost-histogram 1.8, require 1.7+.
  [#707](https://github.com/scikit-hep/hist/pull/707)
* Support Python 3.15.
  [#708](https://github.com/scikit-hep/hist/pull/708)
* Expose `hist.at` and document `Stack` name-slice semantics.
  [#695](https://github.com/scikit-hep/hist/pull/695)

Fixes:

* Preserve histogram subclass type through quick construction.
  [#701](https://github.com/scikit-hep/hist/pull/701)
* Align the main axis x-range in ratio/pull plots with user-supplied axes.
  [#700](https://github.com/scikit-hep/hist/pull/700)
* Take the square root for the Gaussian fit sigma initial guess.
  [#698](https://github.com/scikit-hep/hist/pull/698)
* Simplify the pull gradient alpha and fix the SVG coordinate format.
  [#694](https://github.com/scikit-hep/hist/pull/694)
* Skip empty chunks and deduplicate fill bookkeeping in chunked histograms.
  [#691](https://github.com/scikit-hep/hist/pull/691)

Performance:

* Reuse the weight sum in profile and avoid a mutable default storage.
  [#693](https://github.com/scikit-hep/hist/pull/693)

Typing:

* Annotate ndarray with generic args in chunked histograms and add a Python 3.10 mypy gate.
  [#697](https://github.com/scikit-hep/hist/pull/697)

Tests/CI:

* Regenerate matplotlib baselines for matplotlib 3.11.
  [#702](https://github.com/scikit-hep/hist/pull/702)

## Version 2.10.1

Fixes:

* Patch repr of `MultiCell` for boost-histogram 1.7.0 and 1.7.1.
  [#673](https://github.com/scikit-hep/hist/pull/673)
* Relax optional dependency cap on dask.
  [#672](https://github.com/scikit-hep/hist/pull/672)


## Version 2.10.0

Features:

* Remove Python 3.9 support.
  [#646](https://github.com/scikit-hep/hist/pull/646)
* Support boost-histogram 1.7 (including `MultiCell`) and drop boost-histogram 1.5
  [#667](https://github.com/scikit-hep/hist/pull/667)

Typing:

* Adapt boost-histogram 1.7.1's new generic typing
  [#668](https://github.com/scikit-hep/hist/pull/668)
* Improve integrate type
  [#670](https://github.com/scikit-hep/hist/pull/670)

## Version 2.9.2

Fixes:

* Revert [#654](https://github.com/scikit-hep/hist/pull/654), caused issues with some fills.
  [#662](https://github.com/scikit-hep/hist/pull/662)

Tests/CI:

* Add testing for dask-awkward.
  [#663](https://github.com/scikit-hep/hist/pull/663)
* Enable dask tests in python 3.14
  [#666](https://github.com/scikit-hep/hist/pull/666)
* Bump the image used for docs.
  [#664](https://github.com/scikit-hep/hist/pull/664)

## Version 2.9.1

Fixes:

* Improve error message for invalid weighted fill
  [#654](https://github.com/scikit-hep/hist/pull/654)
* Improved error message for missing axes in `Hist.fill`
  [#651](https://github.com/scikit-hep/hist/pull/651)
* Misaligned ratio plots for `Int` axes
  [#655](https://github.com/scikit-hep/hist/pull/655)

Tests:

* Modernize config slightly
  [#642](https://github.com/scikit-hep/hist/pull/642)
* pytest `log_level` is better than `log_cli_level`
  [#645](https://github.com/scikit-hep/hist/pull/645)

CI:

* GHA release notes now require bot suffix
  [#658](https://github.com/scikit-hep/hist/pull/658)
* Avoid deprecation warning from pyparsing in some jobs
  [#657](https://github.com/scikit-hep/hist/pull/657)

Documentation:

* Add agoose77 as a contributor for code, and doc
  [#656](https://github.com/scikit-hep/hist/pull/656)
* Add missing links to changelog
  [#633](https://github.com/scikit-hep/hist/pull/633)
* Improved plotting kwargs documentation
  [#652](https://github.com/scikit-hep/hist/pull/652)
* One more missing author
  [#634](https://github.com/scikit-hep/hist/pull/634)

## Version 2.9.0

Features:

* Support for boost-histogram 1.6, drop support for Python 3.8, boost-histogram
  < 1.5, add support for Python 3.14/3.14t
  [#597](https://github.com/scikit-hep/hist/pull/597) [#618](https://github.com/scikit-hep/hist/pull/618), [#631](https://github.com/scikit-hep/hist/pull/631)
* Support serialization with boost-histogram 1.6
  [#627](https://github.com/scikit-hep/hist/pull/627)
* Add `legend=True` for plot1d stacked
  [#622](https://github.com/scikit-hep/hist/pull/622)
* Specify license with SPDX, add some authors
  [#625](https://github.com/scikit-hep/hist/pull/625), [#628](https://github.com/scikit-hep/hist/pull/628)

Fixes:

* Handle fill-flattened for non-user args
  [#612](https://github.com/scikit-hep/hist/pull/612)
* Handle string args for fill-flattened
  [#629](https://github.com/scikit-hep/hist/pull/629)
* Label/name propagation fixed for casting histograms
  [#630](https://github.com/scikit-hep/hist/pull/630)

Tests:

* Handle tests that need mplhep
  [#604](https://github.com/scikit-hep/hist/pull/604)
* Modernize noxfile
  [#623](https://github.com/scikit-hep/hist/pull/623)
* Use dependency-groups
  [#624](https://github.com/scikit-hep/hist/pull/624)

CI:

* Upload nightly wheels to Anaconda
  [#611](https://github.com/scikit-hep/hist/pull/611)
* Add pass job to tests
  [#619](https://github.com/scikit-hep/hist/pull/619)
* Modernize pylint and uv
  [#629](https://github.com/scikit-hep/hist/pull/629)
* Update and check the minimum versions in CI
  [#621](https://github.com/scikit-hep/hist/pull/621)
* Speed up read-the-docs
  [#576](https://github.com/scikit-hep/hist/pull/576)


## Version 2.8.1

Features:

* Allow wildcards in StrCat list indexing by @andrzejnovak
  [#601](https://github.com/scikit-hep/hist/pull/601)

Tests:

* Limit dask version
  [#596](https://github.com/scikit-hep/hist/pull/596)

## Version 2.8.0

Features:

* Support boost-histogram 1.5; drop support for Python 3.7, add support for
  Python 3.13 / 3.13t
  [#582](https://github.com/scikit-hep/hist/pull/582)

Fixes:

* Support IntCat for plot1d overlay
  [#419](https://github.com/scikit-hep/hist/pull/419)


## Version 2.7.3

This release fixes an issue with Python 3.12 pulling in NumPy 2 pre-releases.

Fixes:

* Sample required error message
  [#538](https://github.com/scikit-hep/hist/pull/538)
* `hist.dask.new` to match top-level package
  [#563](https://github.com/scikit-hep/hist/pull/563)

Docs:

* Clarify sample term required for Mean storage
  [#536](https://github.com/scikit-hep/hist/pull/536)

CI:

* Move to using Ruff Jupyter support
  [#543](https://github.com/scikit-hep/hist/pull/543)
* Move to using Ruff formatter
  [#544](https://github.com/scikit-hep/hist/pull/544)
* Group dependabot updates
  [#554](https://github.com/scikit-hep/hist/pull/554)
* Use uv
  [#564](https://github.com/scikit-hep/hist/pull/564)
* Add GitHub artifact attestations to package distribution
  [#568](https://github.com/scikit-hep/hist/pull/568)
* Reduce update frequency
  [#571](https://github.com/scikit-hep/hist/pull/571)

## Version 2.7.2

* Support boost-histogram 1.4.0 in addition to 1.3.x, including Python 3.12,
  flow disabling for categories, and integer arrays required for integer axes
  [#535](https://github.com/scikit-hep/hist/pull/535) and
  [#532](https://github.com/scikit-hep/hist/pull/532)
* Add a `.T` shortcut
  [#521](https://github.com/scikit-hep/hist/pull/521)
* Support ND quick constructs being mistakenly passed in
  [#528](https://github.com/scikit-hep/hist/pull/528)
* Add `boost` nox job to test upstream changes easily
  [#533](https://github.com/scikit-hep/hist/pull/533)

## Version 2.7.1

* `[plot]` extra split into `[fit]`
  [#515](https://github.com/scikit-hep/hist/pull/515)
* Use PyPI trusted publisher to deploy
  [#516](https://github.com/scikit-hep/hist/pull/516)

## Version 2.7.0

Features:

* Add a function to integrate axes
  [#505](https://github.com/scikit-hep/hist/pull/505)
* Add `fill_flattened` support
  [#474](https://github.com/scikit-hep/hist/pull/474)

Various other items:

* Move linting to using Ruff
  [#475](https://github.com/scikit-hep/hist/pull/475)
* `Self` & `_compat`
  [#479](https://github.com/scikit-hep/hist/pull/479)
* Rework and rerun docs API
  [#481](https://github.com/scikit-hep/hist/pull/481)


## Version 2.6.3

* Experimental dask support
  [#471](https://github.com/scikit-hep/hist/pull/471)
* Some minor cleanups from refurb
  [#453](https://github.com/scikit-hep/hist/pull/453)

## Version 2.6.2

* Nicer stacks repr
  [#449](https://github.com/scikit-hep/hist/pull/449)
* Backport `storage_type` if boost-histogram < 1.3.2
  [#447](https://github.com/scikit-hep/hist/pull/447)
* Allow overwriting labels for plot/overlay
  [#414](https://github.com/scikit-hep/hist/pull/414)
* Use Hatching to build the package
  [#418](https://github.com/scikit-hep/hist/pull/418)
* Support git archival version numbers
  [#441](https://github.com/scikit-hep/hist/pull/441)

## Version 2.6.1

* Fall back on normal repr when histogram is too large
  [#388](https://github.com/scikit-hep/hist/pull/388)
* Fix issue with no-axis histogram
  [#388](https://github.com/scikit-hep/hist/pull/388)
* Fix issue with empty axis causing segfault until fixed upstream
  [#387](https://github.com/scikit-hep/hist/pull/387)
* Only require SciPy if using SciPy
  [#386](https://github.com/scikit-hep/hist/pull/386)

## Version 2.6.0

* Using [boost-histogram 1.3](https://boost-histogram.readthedocs.io/en/latest/CHANGELOG.html#version-1-3)
* Fix runtime dependency on matplotlib when not plotting
  [#353](https://github.com/scikit-hep/hist/pull/353)
* Fix `.plot` shortcut failure
  [#368](https://github.com/scikit-hep/hist/pull/368)
* New nox sessions: `regenerate` and `pylint`
* Update tests for latest matplotlib

## Version 2.5.2

* Remove more-itertools requirement
  [#347](https://github.com/scikit-hep/hist/pull/347)
* Fix missing pass-through for stack plot
  [#339](https://github.com/scikit-hep/hist/pull/339)

## Version 2.5.1

* Support named stack indexing
  [#325](https://github.com/scikit-hep/hist/pull/325)
* Fix histoprint error with stacks
  [#325](https://github.com/scikit-hep/hist/pull/325)
* Better README

## Version 2.5.0

* Stacks support axes, math operations, projection, setting items, and
  iter/dict construction. They also support histogram titles in
  legends. Added histoprint support for Stacks.
  [#291](https://github.com/scikit-hep/hist/pull/291)
  [#315](https://github.com/scikit-hep/hist/pull/315)
  [#317](https://github.com/scikit-hep/hist/pull/317)
  [#318](https://github.com/scikit-hep/hist/pull/318)

* Added `name=` and `label=` to histograms, include Hist arguments in
  QuickConstruct. [#297](https://github.com/scikit-hep/hist/pull/297)

* AxesTuple now supports bulk name setting,
  `h.axes.name = ("a", "b", ...)`.
  [#288](https://github.com/scikit-hep/hist/pull/288)

* Added `hist.new` alias for `hist.Hist.new`.
  [#296](https://github.com/scikit-hep/hist/pull/296)

* Added `"efficiency"` `uncertainty_type` option for `ratio_plot` API.
  [#266](https://github.com/scikit-hep/hist/pull/266)
  [#278](https://github.com/scikit-hep/hist/pull/278)

Smaller features or fixes:

* Dropped Python 3.6 support.
  [#194](https://github.com/scikit-hep/hist/pull/194)
* Uses boost-histogram 1.2.x series, includes all features and fixes,
  and Python 3.10 support.
* No longer require scipy or iminuit unless actually needed.
  [#316](https://github.com/scikit-hep/hist/pull/316)
* Improve and clarify treatment of confidence intervals in `intervals`
  submodule.
  [#281](https://github.com/scikit-hep/hist/pull/281)
* Use NumPy 1.21 for static typing.
  [#285](https://github.com/scikit-hep/hist/pull/285)
* Support running tests without plotting requirements.
  [#321](https://github.com/scikit-hep/hist/pull/321)

## Version 2.4.0

* Support `.stack(axis)` and stacked histograms.
  [#244](https://github.com/scikit-hep/hist/pull/244)
  [#257](https://github.com/scikit-hep/hist/pull/257)
  [#258](https://github.com/scikit-hep/hist/pull/258)
* Support selection lists (experimental with boost-histogram 1.1.0).
  [#255](https://github.com/scikit-hep/hist/pull/255)
* Support full names for QuickConstruct, and support mistaken usage in
  constructor. [#256](https://github.com/scikit-hep/hist/pull/256)
* Add `.sort(axis)` for quickly sorting a categorical axis.
  [#243](https://github.com/scikit-hep/hist/pull/243)

Smaller features or fixes:

* Support nox for easier contributor setup.
  [#228](https://github.com/scikit-hep/hist/pull/228)
* Better name axis error.
  [#232](https://github.com/scikit-hep/hist/pull/232)
* Fix for issue plotting size 0 axes.
  [#238](https://github.com/scikit-hep/hist/pull/238)
* Fix issues with repr information missing.
  [#241](https://github.com/scikit-hep/hist/pull/241)
* Fix issues with wrong plot shortcut being triggered by Integer axes.
  [#247](https://github.com/scikit-hep/hist/pull/247)
* Warn and better error if overlapping keyword used as axis name.
  [#250](https://github.com/scikit-hep/hist/pull/250)

Along with lots of smaller docs updates.

## Version 2.3.0

* Add `plot_ratio` to the public API, which allows for making ratio
  plots between the histogram and either another histogram or a
  callable. [#161](https://github.com/scikit-hep/hist/pull/161)
* Add `.profile` to compute a (N-1)D profile histogram.
  [#160](https://github.com/scikit-hep/hist/pull/160)
* Support plot1d / plot on Histograms with a categorical axis.
  [#174](https://github.com/scikit-hep/hist/pull/174)
* Add frequentist coverage interval support in the `intervals` module.
  [#176](https://github.com/scikit-hep/hist/pull/176)
* Allow `plot_pull` to take a more generic callable or a string as a
  fitting function. Introduce an option to perform a likelihood fit.
  Write fit parameters' values and uncertainties in the legend.
  [#149](https://github.com/scikit-hep/hist/pull/149)
* Add `fit_fmt=` to `plot_pull` to control display of fit params.
  [#168](https://github.com/scikit-hep/hist/pull/168)
* Support `<prefix>_kw` arguments for setting each axis in plotting.
  [#193](https://github.com/scikit-hep/hist/pull/193)
* Cleaner IPython completion for Python 3.7+.
  [#179](https://github.com/scikit-hep/hist/pull/179)

## Version 2.2.1

* Fix bug with `plot_pull` missing a sqrt.
  [#150](https://github.com/scikit-hep/hist/pull/150)
* Fix static typing with ellipses.
  [#145](https://github.com/scikit-hep/hist/pull/145)
* Require boost-histogram 1.0.1+, fixing typing related issues,
  allowing subclassing Hist without a family and including a important
  Mean/WeighedMean summing fix.
  [#151](https://github.com/scikit-hep/hist/pull/151)

## Version 2.2.0

* Support boost-histogram 1.0. Better plain reprs. Full Static Typing.
  [#137](https://github.com/scikit-hep/hist/pull/137)
* Support `data=` when construction a histogram to copy in initial
  data. [#142](https://github.com/scikit-hep/hist/pull/142)
* Support `Hist.from_columns`, for simple conversion of DataFrames and
  similar structures
  [#140](https://github.com/scikit-hep/hist/pull/140)
* Support `.plot_pie` for quick pie plots
  [#140](https://github.com/scikit-hep/hist/pull/140)

## Version 2.1.1

* Fix density (and density based previews)
  [#134](https://github.com/scikit-hep/hist/pull/134)

## Version 2.1.0

* Support shortcuts for setting storages by string or position
  [#129](https://github.com/scikit-hep/hist/pull/129)

Updated dependencies:

* `boost-histogram` 0.11.0 to 0.13.0.
  * Major new features, including PlottableProtocol

* `histoprint` >=1.4 to >=1.6.

* `mplhep` >=0.2.16 when `[plot]` given

## Version 2.0.1

* Make sum of bins explicit in notebook representations.
  [#106](https://github.com/scikit-hep/hist/pull/106)
* Fixed `plot2d_full` incorrectly mirroring the y-axis.
  [#105](https://github.com/scikit-hep/hist/pull/105)
* `Hist.plot_pull`: more suitable bands in the pull bands 1sigma, 2
  sigma, etc. [#102](https://github.com/scikit-hep/hist/pull/102)
* Fixed classichist's usage of `get_terminal_size` to support not running in
  a terminal [#99](https://github.com/scikit-hep/hist/pull/99)

## Version 2.0.0

First release of Hist.
