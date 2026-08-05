"""
Per-sample boolean and stop-reason views over a batched conversation, with
NumPy-style reduction ergonomics.

Afnio's batched cognitive ops operate on a per-sample
`messages: list[list[dict]]`. Driving a loop over this batch requires asking
per-sample questions: *"which samples still need to fire?"*, *"which samples
called a tool?"*, etc. Those questions naturally produce per-sample boolean
arrays, and reducing them to a single loop-control bool is where most numeric
frameworks have settled on the same answer:

    while (batch.stop_reason != "end_turn").any():
        ...

This module implements that pattern. [`BoolMask`][afnio._masks.BoolMask]
behaves like a 1-D boolean array with `.any()` / `.all()` reductions, and
`bool(mask)` deliberately raises so ambiguous reductions become an explicit
choice. [`StopReasonView`][afnio._masks.StopReasonView] is a thin per-sample
view over the last assistant turn's `_stop_reason` in each conversation;
comparisons (`==`, `!=`) return `BoolMask`.

The user-facing entry point is the free function
[`last_stop_reason`][afnio._masks.last_stop_reason], which reads
`messages[i][-1].get("_stop_reason")` per sample and returns a
`StopReasonView`. Inside an agent loop, either read state from `messages`
directly each turn (useful when the loop body is doing arbitrary edits)
or read off the most recent `OpResult.stop_reason` snapshot from the last
cognitive op call; the two are interchangeable for control flow.
"""

from typing import Any, Iterable, Iterator, List, Optional


class BoolMask:
    """1-D boolean view over a batch axis.

    Comparisons over a per-sample array (e.g. `StopReasonView == "tool_use"`)
    return a `BoolMask`; reductions (`.any()`, `.all()`) are explicit.
    `bool(mask)` raises by design - using a per-sample mask in a single-bool
    context is almost always a bug, and the error mirrors NumPy's so the
    failure mode matches what users coming from array libraries already
    expect.

    Examples:
        >>> from afnio._masks import BoolMask
        >>> m = BoolMask([True, False, True])
        >>> m.any()
        True
        >>> m.all()
        False
        >>> (~m).any()
        True
        >>> (m & BoolMask([True, True, False])).all()
        False
        >>> bool(m)                                # raises
        Traceback (most recent call last):
            ...
        ValueError: The truth value of a BoolMask is ambiguous. ...
    """

    __slots__ = ("_values",)

    def __init__(self, values: Iterable[bool]):
        self._values: List[bool] = [bool(v) for v in values]

    @property
    def values(self) -> List[bool]:
        """Underlying list of per-sample booleans (copy-on-read semantics are
        not enforced; do not mutate).
        """
        return self._values

    def __bool__(self) -> bool:
        raise ValueError(
            "The truth value of a BoolMask is ambiguous. "
            "Use .any() or .all() to reduce to a single bool."
        )

    def any(self) -> bool:
        """Return `True` iff at least one element is `True`."""
        return any(self._values)

    def all(self) -> bool:
        """Return `True` iff every element is `True` (vacuously `True` on
        an empty mask, matching NumPy / Python `all`)."""
        return all(self._values)

    def __invert__(self) -> "BoolMask":
        return BoolMask(not v for v in self._values)

    def _binop(self, other: "BoolMask", op) -> "BoolMask":
        if not isinstance(other, BoolMask):
            return NotImplemented
        if len(self._values) != len(other._values):
            raise ValueError(
                f"BoolMask length mismatch: {len(self._values)} vs "
                f"{len(other._values)}."
            )
        return BoolMask(op(a, b) for a, b in zip(self._values, other._values))

    def __and__(self, other: "BoolMask") -> "BoolMask":
        return self._binop(other, lambda a, b: a and b)

    def __or__(self, other: "BoolMask") -> "BoolMask":
        return self._binop(other, lambda a, b: a or b)

    def __xor__(self, other: "BoolMask") -> "BoolMask":
        return self._binop(other, lambda a, b: a != b)

    def __iter__(self) -> Iterator[bool]:
        return iter(self._values)

    def __getitem__(self, i: int) -> bool:
        return self._values[i]

    def __len__(self) -> int:
        return len(self._values)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, BoolMask):
            return self._values == other._values
        return NotImplemented

    # BoolMask is mutable in spirit (slot-backed list) and compares
    # equal-by-value, which makes hashing unsafe. Mirror NumPy: not hashable.
    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return f"BoolMask({self._values!r})"


class StopReasonView:
    """Per-sample view over a batch's stop reasons.

    Comparisons (`==`, `!=`) lift to a per-sample check and return a
    [`BoolMask`][afnio._masks.BoolMask]. Use
    [`last_stop_reason`][afnio._masks.last_stop_reason] to construct one from
    a `messages: list[list[dict]]`; ops also expose a `stop_reason` attribute
    on their `OpResult` returns.

    Examples:
        >>> from afnio._masks import StopReasonView
        >>> v = StopReasonView(["end_turn", "tool_use", "end_turn"])
        >>> (v == "end_turn").all()
        False
        >>> (v == "end_turn").any()
        True
        >>> (v != "end_turn").any()
        True
    """

    __slots__ = ("_reasons",)

    def __init__(self, reasons: Iterable[Optional[str]]):
        self._reasons: List[Optional[str]] = list(reasons)

    @property
    def reasons(self) -> List[Optional[str]]:
        """Per-sample stop reasons (with `None` where no assistant turn exists
        yet for that sample)."""
        return self._reasons

    def __eq__(self, other: object) -> BoolMask:  # type: ignore[override]
        return BoolMask(r == other for r in self._reasons)

    def __ne__(self, other: object) -> BoolMask:  # type: ignore[override]
        return BoolMask(r != other for r in self._reasons)

    def __iter__(self) -> Iterator[Optional[str]]:
        return iter(self._reasons)

    def __getitem__(self, i: int) -> Optional[str]:
        return self._reasons[i]

    def __len__(self) -> int:
        return len(self._reasons)

    # StopReasonView's equality is lifted (returns BoolMask), so it can't
    # serve as a dict key.
    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return f"StopReasonView({self._reasons!r})"


def last_stop_reason(messages: List[List[Any]]) -> StopReasonView:
    """Build a [`StopReasonView`][afnio._masks.StopReasonView] reading each
    sample's `_stop_reason` from `messages[i][-1]`.

    For each sample, looks at the very last turn in `messages[i]`. If that
    turn is an assistant turn, reads its `_stop_reason` field; otherwise
    returns `None`. Returns `None` in slots where the sample has no turns
    yet, where the last turn is not an assistant turn (e.g. a freshly
    appended `tool_result` from the user side), or where the last assistant
    turn has no `_stop_reason` set.

    The "last turn is not assistant ⇒ None" semantics is deliberate: it
    means the conversation has advanced past the most recent assistant
    control signal (typically because tool_result was just appended, or
    because a user injected a new question after an `end_turn`). In both
    cases the next step is "call the LM again," and reporting the stale
    assistant `_stop_reason` would lie about the current state. The agent
    loop pattern `(last_stop_reason(messages) != "end_turn").any()` keeps
    working: `None != "end_turn"` is `True`, so the loop continues.

    Args:
        messages: Per-sample conversation lists. Outer list is the batch axis;
            inner list is the per-sample ordered message dicts.

    Returns:
        A [`StopReasonView`][afnio._masks.StopReasonView] of the same length
        as `messages`.
    """
    out: List[Optional[str]] = []
    for thread in messages:
        reason: Optional[str] = None
        if thread:
            last = thread[-1]
            if isinstance(last, dict) and last.get("role") == "assistant":
                reason = last.get("_stop_reason")
        out.append(reason)
    return StopReasonView(out)


__all__ = sorted(
    [
        "BoolMask",
        "StopReasonView",
        "last_stop_reason",
    ]
)
assert __all__ == sorted(__all__)
