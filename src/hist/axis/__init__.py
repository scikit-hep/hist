from __future__ import annotations

__lazy_modules__ = {
    "boost_histogram.tag",
    "collections.abc",
    "copy",
    "fnmatch",
    f"{(__spec__.parent or '').rsplit('.', 1)[0]}.axestuple",
    f"{__spec__.parent}",
}

import copy
import fnmatch
import typing
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Protocol, SupportsIndex

import boost_histogram.axis as bha
from boost_histogram.tag import loc

import hist

from ..axestuple import ArrayTuple, NamedAxesTuple
from . import transform

if typing.TYPE_CHECKING:
    from .._compat.typing import Self

__all__ = (
    "ArrayTuple",
    "AxesMixin",
    "AxisProtocol",
    "Boolean",
    "IntCategory",
    "Integer",
    "NamedAxesTuple",
    "Regular",
    "StrCategory",
    "Variable",
    "transform",
)


def __dir__() -> tuple[str, ...]:
    return __all__


class CoreAxisProtocol(Protocol):
    raw_metadata: dict[str, Any]


class AxisProtocol(Protocol):
    @property
    def name(self) -> str: ...

    label: str
    _ax: CoreAxisProtocol

    @property
    def _raw_metadata(self) -> dict[str, Any]: ...


class AxesMixin:
    __slots__ = ()

    # Support mixing before or after a bh class
    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)

    @property
    def _raw_metadata(self: AxisProtocol) -> dict[str, Any]:
        return self._ax.raw_metadata

    @property
    def name(self: AxisProtocol) -> str:
        """
        Get the name for the Regular axis
        """
        return typing.cast("str", self._raw_metadata.get("name", ""))

    @property
    def label(self: AxisProtocol) -> str:
        """
        Get or set the label for the Regular axis
        """
        return self._raw_metadata.get("label", "") or self.name

    @label.setter
    def label(self: AxisProtocol, value: str) -> None:
        self._raw_metadata["label"] = value

    def _repr_args_(self: AxisProtocol) -> list[str]:
        """
        Return options for use in repr.
        """
        ret: list[str] = super()._repr_args_()  # type: ignore[misc]

        if self.name:
            ret.append(f"name={self.name!r}")
        if self.label and self.label != self.name:
            ret.append(f"label={self.label!r}")

        return ret


class Regular(AxesMixin, bha.Regular, family=hist):
    __slots__ = ()

    def __init__(
        self,
        bins: int,
        start: float,
        stop: float,
        *,
        name: str = "",
        label: str = "",
        metadata: Any = None,
        flow: bool = True,
        underflow: bool | None = None,
        overflow: bool | None = None,
        growth: bool = False,
        circular: bool = False,
        # pylint: disable-next=redefined-outer-name
        transform: bha.transform.AxisTransform | None = None,
        __dict__: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            bins,
            start,
            stop,
            metadata=metadata,
            underflow=flow if underflow is None else underflow,
            overflow=flow if overflow is None else overflow,
            growth=growth,
            circular=circular,
            transform=transform,
            __dict__=__dict__,
        )
        self._raw_metadata["name"] = name
        self.label: str = label


class Boolean(AxesMixin, bha.Boolean, family=hist):
    __slots__ = ()

    def __init__(
        self,
        *,
        name: str = "",
        label: str = "",
        metadata: Any = None,
        __dict__: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            metadata=metadata,
            __dict__=__dict__,
        )
        self._raw_metadata["name"] = name
        self.label: str = label


class Variable(AxesMixin, bha.Variable, family=hist):
    __slots__ = ()

    def __init__(
        self,
        edges: Iterable[float],
        *,
        name: str = "",
        label: str = "",
        metadata: Any = None,
        flow: bool = True,
        underflow: bool | None = None,
        overflow: bool | None = None,
        growth: bool = False,
        circular: bool = False,
        __dict__: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            edges,
            metadata=metadata,
            underflow=flow if underflow is None else underflow,
            overflow=flow if overflow is None else overflow,
            growth=growth,
            circular=circular,
            __dict__=__dict__,
        )
        self._raw_metadata["name"] = name
        self.label: str = label


class Integer(AxesMixin, bha.Integer, family=hist):
    __slots__ = ()

    def __init__(
        self,
        start: int,
        stop: int,
        *,
        name: str = "",
        label: str = "",
        metadata: Any = None,
        flow: bool = True,
        underflow: bool | None = None,
        overflow: bool | None = None,
        growth: bool = False,
        circular: bool = False,
        __dict__: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            start,
            stop,
            metadata=metadata,
            underflow=flow if underflow is None else underflow,
            overflow=flow if overflow is None else overflow,
            growth=growth,
            circular=circular,
            __dict__=__dict__,
        )
        self._raw_metadata["name"] = name
        self.label: str = label


def _has_wildcard(pattern: str) -> bool:
    return "*" in pattern or "?" in pattern


def _expand_str_wildcards(
    items: Iterable[Any],
    available: Iterable[str],
    resolve_exact: Callable[[Any], str],
    target: Any,
) -> list[str]:
    avail = list(available)
    has_wildcard = False
    selected: list[str] = []
    for item in items:
        if isinstance(item, str) and _has_wildcard(item):
            has_wildcard = True
            selected.extend(k for k in avail if fnmatch.fnmatch(k, item))
        else:
            selected.append(resolve_exact(item))
    if has_wildcard:
        selected = list(dict.fromkeys(selected))
        if not selected:
            msg = f"No matches found for {target}"
            raise ValueError(msg)
    return selected


def _resolve_complex_loc(value: complex) -> loc:
    if value.real % 1 != 0:
        msg = "The real part should be an integer"
        raise ValueError(msg)
    return loc(value.imag, int(value.real))


def _is_sequence_index(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    )


class _CategoryProtocol(AxisProtocol, Protocol):
    @property
    def traits(self) -> bha.Traits: ...

    def index(self, value: Any) -> int: ...

    def bin(self, index: float) -> Any: ...

    def __iter__(self) -> typing.Iterator[Any]: ...

    def _slice_bound(self, bound: Any) -> int | None: ...

    def _with_categories(self, categories: Sequence[Any]) -> Any: ...


class _CategoricalMixin:
    __slots__ = ()

    def _with_categories(self: _CategoryProtocol, categories: Sequence[Any]) -> Any:
        return type(self)(  # type: ignore[call-arg]
            categories,
            growth=self.traits.growth,
            overflow=self.traits.overflow,
            name=self.name,
            label=self._raw_metadata.get("label", ""),
            __dict__=copy.deepcopy(self._raw_metadata),
        )

    def _slice_bound(self: _CategoryProtocol, bound: Any) -> int | None:
        if bound is None:
            return None
        if callable(bound):
            return int(bound(self))
        if isinstance(bound, SupportsIndex) and not isinstance(bound, bool):
            return bound.__index__()
        msg = f"Unsupported slice bound {bound!r} for {type(self).__name__}"
        raise TypeError(msg)

    def _slice_categories(self: _CategoryProtocol, item: slice) -> Any:
        start = self._slice_bound(item.start)
        stop = self._slice_bound(item.stop)
        if item.step is None:
            step = None
        elif isinstance(item.step, SupportsIndex) and not isinstance(item.step, bool):
            step = item.step.__index__()
        else:
            msg = f"Slice step must be an integer or None, got {item.step!r}"
            raise TypeError(msg)
        return self._with_categories(list(self)[slice(start, stop, step)])


class IntCategory(AxesMixin, _CategoricalMixin, bha.IntCategory, family=hist):
    __slots__ = ()

    def __init__(
        self,
        categories: Iterable[int],
        *,
        name: str = "",
        label: str = "",
        metadata: Any = None,
        growth: bool = False,
        flow: bool = True,
        overflow: bool | None = None,
        __dict__: dict[str, Any] | None = None,
    ) -> None:
        has_flow = flow if overflow is None else overflow
        super().__init__(
            categories,
            metadata=metadata,
            growth=growth,
            overflow=has_flow,
            __dict__=__dict__,
        )
        self._raw_metadata["name"] = name
        self.label: str = label

    def _slice_bound(self, bound: Any) -> int | None:
        if isinstance(bound, complex):
            return int(_resolve_complex_loc(bound)(self))
        return super()._slice_bound(bound)

    def _select_single(self, value: Any) -> int:
        if isinstance(value, complex):
            return typing.cast("int", super().__getitem__(_resolve_complex_loc(value)))
        if callable(value) or (
            isinstance(value, SupportsIndex) and not isinstance(value, bool)
        ):
            return typing.cast("int", super().__getitem__(value))
        msg = f"Unsupported index {value!r} for {type(self).__name__}"
        raise TypeError(msg)

    @typing.overload
    def __getitem__(self, i: SupportsIndex | complex | Callable[[Any], int]) -> int: ...

    @typing.overload
    def __getitem__(
        self, i: slice | Sequence[SupportsIndex | complex | Callable[[Any], int]]
    ) -> Self: ...

    def __getitem__(
        self,
        i: SupportsIndex
        | complex
        | Callable[[Any], int]
        | slice
        | Sequence[SupportsIndex | complex | Callable[[Any], int]],
    ) -> int | Self:
        if isinstance(i, slice):
            return typing.cast("Self", self._slice_categories(i))
        if _is_sequence_index(i):
            seq = typing.cast("Sequence[Any]", i)
            return typing.cast(
                "Self", self._with_categories([self._select_single(el) for el in seq])
            )
        return self._select_single(i)


class StrCategory(AxesMixin, _CategoricalMixin, bha.StrCategory, family=hist):
    __slots__ = ()

    def __init__(
        self,
        categories: Iterable[str],
        *,
        name: str = "",
        label: str = "",
        metadata: Any = None,
        growth: bool = False,
        flow: bool = True,
        overflow: bool | None = None,
        __dict__: dict[str, Any] | None = None,
    ) -> None:
        has_flow = flow if overflow is None else overflow
        super().__init__(
            categories,
            metadata=metadata,
            growth=growth,
            overflow=has_flow,
            __dict__=__dict__,
        )
        self._raw_metadata["name"] = name
        self.label: str = label

    def _slice_bound(self, bound: Any) -> int | None:
        if isinstance(bound, str):
            return int(self.index(bound))
        return super()._slice_bound(bound)

    def _select_single(self, value: Any) -> str:
        if isinstance(value, str):
            return typing.cast("str", self.bin(self.index(value)))
        if callable(value) or (
            isinstance(value, SupportsIndex) and not isinstance(value, bool)
        ):
            return typing.cast("str", super().__getitem__(value))
        msg = f"Unsupported index {value!r} for {type(self).__name__}"
        raise TypeError(msg)

    def _select_sequence(self, seq: Sequence[Any], target: Any) -> Self:
        selected = _expand_str_wildcards(
            seq, (str(c) for c in self), self._select_single, target
        )
        return typing.cast("Self", self._with_categories(selected))

    @typing.overload
    def __getitem__(self, i: SupportsIndex | Callable[[Any], int]) -> str: ...

    @typing.overload
    def __getitem__(self, i: str) -> str | Self: ...

    @typing.overload
    def __getitem__(
        self,
        i: slice
        | range
        | list[SupportsIndex | str | Callable[[Any], int]]
        | tuple[SupportsIndex | str | Callable[[Any], int], ...],
    ) -> Self: ...

    def __getitem__(
        self,
        i: SupportsIndex
        | str
        | Callable[[Any], int]
        | slice
        | Sequence[SupportsIndex | str | Callable[[Any], int]],
    ) -> str | Self:
        if isinstance(i, slice):
            return typing.cast("Self", self._slice_categories(i))
        if isinstance(i, str):
            if _has_wildcard(i):
                return self._select_sequence((i,), i)
            return self._select_single(i)
        if _is_sequence_index(i):
            return self._select_sequence(typing.cast("Sequence[Any]", i), i)
        return self._select_single(i)
