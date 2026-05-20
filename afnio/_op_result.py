"""
Canonical return type for afnio cognitive ops that produce conversation
turns.

[`OpResult`][afnio._op_result.OpResult] gives **conversation-shaped** ops
(`ChatCompletion`, tool dispatch, agent loops, ...) a single, predictable
return shape regardless of whether the op produced plain text, a tool call,
or a parsed pydantic structure. The autodiff-tracked handle lives on
`output` (a [`Variable`][afnio._variable.Variable] or tuple of Variables);
everything else on `OpResult` is auxiliary information that ops emit when it
applies but autodiff never traverses.

Ops that only transform `Variable`s and don't touch a conversation
(`Add`, `Split`, `Sum`, deterministic / exact-match evaluators, ...) do NOT
use `OpResult` - they return `Variable` or `tuple[Variable, ...]` directly,
and their callers consume that directly. Wrapping them would force callers
to unwrap `result.output` everywhere with no field on `OpResult` carrying
useful information.

Layout:

- `output`: the [`Function`][afnio.autodiff.function.Function]'s forward
  return, verbatim. Composability across op types lives here - downstream
  ops (`Add`, evaluators, reductions, ...) take `output`, not the surrounding
  container.

- `content`: per-sample delta of new conversation turns produced by this call,
  shaped as `list[dict | None]`. One entry per batch sample; `None` marks
  samples the op skipped (via a `where` mask). Merged into the working
  `messages` list by the framework's append helper. Not used for autodiff.

- `stop_reason`: a single [`StopReasonView`][afnio._masks.StopReasonView]
  whose elements are the per-sample provider stop reasons for this call's
  latest turn. Drives the agent loop's termination condition. Samples not
  touched by this call carry `None` in their slot.

- `parsed`: when the call used `output_format=...`, the per-sample parsed
  responses. For `output_format=PydanticModel`, each sample is an instance
  of that model. For `output_format` given as a raw JSON schema (dict form
  like `{"type": "json_schema", ...}`), each sample is the parsed Python
  dict (`json.loads(...)` of the model's text content). `None` per sample
  where parsing failed; the corresponding error is in `parse_error`.

- `fields`: when the call used `output_format=...`, a
  [`ParsedHandle`][afnio._parsed_handle.ParsedHandle] view exposing each schema
  field as a gradient-tracked `Variable`. Built from `parsed` via
  [`afnio._parsed_handle.batch`][afnio._parsed_handle.batch] - works for both pydantic
  models (walking `model_fields`) and raw JSON schema dicts (walking the
  schema's `properties`). `None` when `output_format` wasn't set.

- `parse_error`: per-sample exceptions raised by `model_validate_json` when
  `parsed` was attempted; `None` where parsing succeeded or wasn't attempted.

`OpResult` is generic over the type of each per-sample `parsed` value.
Type-annotate the call site according to which `output_format` you used:

    def my_step(self, batch) -> OpResult[FinalAnswer]:    # pydantic model
        ...
    def my_step(self, batch) -> OpResult[Dict[str, Any]]: # raw JSON schema
        ...

Leave `T` at its default when `output_format` isn't used.
"""

from dataclasses import dataclass, field
from typing import Generic, List, Optional, Tuple, TypeVar, Union

from afnio._content_blocks import Message
from afnio._masks import StopReasonView
from afnio._parsed_handle import ParsedHandle
from afnio._variable import Variable

T = TypeVar("T")


@dataclass
class OpResult(Generic[T]):
    """Canonical return type for afnio's conversation-shaped cognitive ops
    (anything that emits new message turns and may carry stop reasons,
    parsed pydantic outputs, etc.).

    NOT used by pure `Variable`-transforming ops like `Add` / `Split` /
    `Sum` / deterministic evaluators - those return their `Variable`(s)
    directly, since none of `OpResult`'s fields would carry meaningful
    information for them.

    See the [module docstring][afnio._op_result] for the role of each field.

    Type parameter:
        T: Type of each per-sample parsed value. For
            `output_format=PydanticModel`, this is the model class (so
            `parsed` is `list[ModelClass | None]`). For `output_format`
            given as a raw JSON schema dict, use `Dict[str, Any]` (or a
            more specific `TypedDict` if you have one). When `output_format`
            isn't used, leave `T` as the default.

    Attributes:
        output: The autodiff-tracked handle from the underlying
            [`Function`][afnio.autodiff.function.Function]. A single
            [`Variable`][afnio._variable.Variable] for ops with one gradient
            output (the common case), or a `tuple[Variable, ...]` for
            multi-output ops. `None` for ops outside the autodiff graph
            (e.g. tool-dispatch ops that don't make an LM call).
        content: Per-sample delta of new conversation turns. Length matches
            the call's batch size; `None` slots mark samples skipped by the
            op's `where` mask.
        stop_reason: A single [`StopReasonView`][afnio._masks.StopReasonView]
            whose elements are the per-sample stop reasons for this call.
        parsed: Per-sample parsed responses when `output_format` was set:
            pydantic model instances for `output_format=PydanticModel`,
            dicts (parsed JSON) for raw JSON schema. Empty list otherwise.
        fields: Schema-shaped autodiff handle exposing per-field Variables
            when `output_format` was set (pydantic model or raw JSON
            schema); `None` otherwise.
        parse_error: Per-sample parsing exceptions; `None` where parsing
            succeeded or wasn't attempted.
    """

    output: Optional[Union[Variable, Tuple[Variable, ...]]]
    content: List[Optional[Message]]
    stop_reason: StopReasonView
    parsed: List[Optional[T]] = field(default_factory=list)
    fields: Optional[ParsedHandle] = None
    parse_error: List[Optional[BaseException]] = field(default_factory=list)

    def __post_init__(self) -> None:
        # `content` is the canonical per-sample axis; everything per-sample
        # should line up with it. We don't enforce strict equality on every
        # field (parsed / parse_error may be empty when output_format wasn't
        # used) but we do require length match when those lists are non-empty.
        n = len(self.content)
        if len(self.stop_reason) != n:
            raise ValueError(
                f"OpResult: stop_reason length {len(self.stop_reason)} does "
                f"not match content length {n}."
            )
        if self.parsed and len(self.parsed) != n:
            raise ValueError(
                f"OpResult: parsed length {len(self.parsed)} does not match "
                f"content length {n}."
            )
        if self.parse_error and len(self.parse_error) != n:
            raise ValueError(
                f"OpResult: parse_error length {len(self.parse_error)} does "
                f"not match content length {n}."
            )


__all__ = ["OpResult"]
