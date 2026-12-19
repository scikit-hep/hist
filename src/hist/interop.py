from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any, Protocol, TypeVar, cast

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    import pandas as pd

    from ._compat.typing import ArrayLike

T_contra = TypeVar("T_contra", contravariant=True)
U = TypeVar("U")
V = TypeVar("V")


class HistogramModuleProtocol(Protocol[T_contra, U]):
    def unpack(self, obj: T_contra) -> dict[str, U] | None: ...

    def broadcast_and_flatten(
        self, objects: Sequence[U | ArrayLike]
    ) -> tuple[np.typing.NDArray[Any], ...]: ...


_histogram_modules: dict[type, HistogramModuleProtocol[Any, Any]] = {}


def histogram_module_for(
    cls: type,
) -> Callable[[HistogramModuleProtocol[U, V]], HistogramModuleProtocol[U, V]]:
    """
    Register a histogram-module object for the given class.
    """

    def wrapper(obj: HistogramModuleProtocol[U, V]) -> HistogramModuleProtocol[U, V]:
        _histogram_modules[cls] = obj
        return obj

    return wrapper


def find_histogram_modules(
    *objects: Any,
) -> Iterator[HistogramModuleProtocol[Any, Any]]:
    """
    Yield histogram-module objects that are known to support any of the given objects.
    """
    _register_pandas()
    for arg in objects:
        try:
            yield arg._histogram_module_
        except AttributeError:
            # Find class exactly, or check subclasses, stopping at the first
            # registered base in the MRO.
            for cls in type(arg).__mro__:
                if cls in _histogram_modules:
                    yield _histogram_modules[cls]
                    break


def destructure(obj: Any) -> dict[str, Any] | None:
    """
    Pull out named histogram-module arrays from the given structured object as a mapping.
    The returned arrays should be compatible with `broadcast_and_flatten`.
    If the argument is not understood as a structured object by any histogram modules,
    return `None`.
    """
    for module in find_histogram_modules(obj):
        return module.unpack(obj)
    # Plain sequences and scalars have no module; they are not structured
    return None


def broadcast_and_flatten(
    args: Sequence[Any],
    *,
    n_named_axes: int = 0,
) -> tuple[str | np.typing.NDArray[Any], ...]:
    """
    Convert the given histogram-module arrays into a set of consistent 1D NumPy arrays
    for histogram filling. For NumPy this entails broadcasting and flattening.

    For keyword-only fills, ``n_named_axes`` counts the coordinate inputs before weight and sample.
    This skips passing strings to the backend, they are left inplace.
    """

    non_strings = [x for x in args if not isinstance(x, str)]
    modules = list(find_histogram_modules(*non_strings))
    if n_named_axes and any(m is not modules[0] for m in modules[1:]):
        non_strings, modules = _prepare_named_axes(
            non_strings,
            [x for x in args[:n_named_axes] if not isinstance(x, str)],
            modules,
        )
    # NumPy is the fallback for inputs no module claims (lists, tuples, scalars)
    backends = [m.broadcast_and_flatten for m in modules]
    for backend in [*backends, _numpy_broadcast_and_flatten]:
        result = backend(non_strings)
        if result is not NotImplemented:
            it = iter(result)
            return tuple(next(it) if not isinstance(x, str) else x for x in args)

    msg = f"No histogram module found for {args!r}"
    raise TypeError(msg)


def _prepare_named_axes(
    args: list[Any],
    axes: Sequence[Any],
    modules: list[HistogramModuleProtocol[Any, Any]],
) -> tuple[list[Any], list[HistogramModuleProtocol[Any, Any]]]:
    awkward_array = getattr(sys.modules.get("awkward"), "Array", None)
    if not isinstance(awkward_array, type):
        return args, modules
    widths = {x.size for x in axes if isinstance(x, np.ndarray) and x.ndim == 1}
    rows = [
        i
        for i, x in enumerate(axes)
        if isinstance(x, awkward_array) and getattr(x, "ndim", None) == 2
    ]
    if not widths or not rows or any(isinstance(x, np.ma.MaskedArray) for x in args):
        return args, modules
    native = getattr(awkward_array, "_histogram_module_", None)
    if native is None or any(
        m is not NumpyHistogramModule and m is not native for m in modules
    ):
        return args, modules
    try:
        arrays = [np.asarray(x) for x in args]
        np.broadcast_shapes(*(x.shape for x in arrays))
    except (TypeError, ValueError):
        if any(len(axes[i]) in widths for i in rows):
            # A per-event vector can still broadcast from the left.
            return args, [native, NumpyHistogramModule]
    else:
        if any(arrays[i].shape[-1] in widths for i in rows):
            # A fixed-width row has one reading for each label on the trailing axis.
            return arrays, [NumpyHistogramModule]
    return args, modules


def _numpy_broadcast_and_flatten(
    args: Sequence[Any],
) -> tuple[np.typing.NDArray[Any], ...]:
    """Broadcast and ravel args via NumPy, or ``NotImplemented`` if any arg
    cannot be interpreted as a NumPy array."""
    arrays = []
    for arg in args:
        # If we can't interpret this argument, it's not NumPy-friendly!
        try:
            arrays.append(np.asarray(arg))
        except (TypeError, ValueError):
            return NotImplemented  # type: ignore[no-any-return]

    return tuple(np.ravel(x) for x in np.broadcast_arrays(*arrays))


@histogram_module_for(np.ndarray)
class NumpyHistogramModule:
    @staticmethod
    def unpack(obj: np.typing.NDArray[Any]) -> dict[str, np.typing.NDArray[Any]] | None:
        if obj.dtype.fields is None:
            return None

        return {k: obj[k] for k in obj.dtype.fields}

    @staticmethod
    def broadcast_and_flatten(
        args: Sequence[np.typing.NDArray[Any] | ArrayLike],
    ) -> tuple[np.typing.NDArray[Any], ...]:
        return _numpy_broadcast_and_flatten(args)


class PandasHistogramModule:
    @staticmethod
    def unpack(
        obj: pd.DataFrame | pd.Series[Any],
    ) -> dict[str, pd.Series[Any]] | None:
        import pandas as pd  # already loaded, since obj is a pandas object

        if isinstance(obj, pd.Series):
            return None

        return cast("dict[str, pd.Series[Any]]", obj.to_dict("series"))

    @staticmethod
    def broadcast_and_flatten(
        args: Sequence[pd.Series[Any] | ArrayLike],
    ) -> tuple[np.typing.NDArray[Any], ...]:
        return _numpy_broadcast_and_flatten(args)


def _register_pandas() -> None:
    """
    Register the pandas module on first use instead of importing pandas with
    hist; a pandas object can only exist once pandas is in ``sys.modules``.
    """
    pandas = sys.modules.get("pandas")
    if pandas is not None and pandas.DataFrame not in _histogram_modules:
        histogram_module_for(pandas.DataFrame)(PandasHistogramModule)
        histogram_module_for(pandas.Series)(PandasHistogramModule)
