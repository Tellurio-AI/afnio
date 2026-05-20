"""
Provider-agnostic content block type definitions used inside Afnio's internal
message representation.

A `Message` (the dict shape that flows through afnio's batched cognitive ops)
carries a `role` and a `content` field. `content` is a list of *content
blocks*: each block is a `TypedDict` with a discriminating `type` field plus
the payload required by that block kind.

These types are the **union** of what Anthropic Messages and OpenAI Responses
expose to clients today. Blocks that have a clean cross-provider semantics are
first-class TypedDicts:

- [`TextBlock`][afnio._content_blocks.TextBlock] - assistant or user text.
  Optionally carries `citations` (a per-text-block list of provider-shaped
  citation/annotation payloads).
- [`ToolUseBlock`][afnio._content_blocks.ToolUseBlock] - the model invoking a
  registered tool.
- [`ToolResultBlock`][afnio._content_blocks.ToolResultBlock] - the user-side
  result of a previous tool invocation.
- [`ThinkingBlock`][afnio._content_blocks.ThinkingBlock] - reasoning /
  extended-thinking content emitted by reasoning models.
- [`ImageBlock`][afnio._content_blocks.ImageBlock] - image input or output.
- [`DocumentBlock`][afnio._content_blocks.DocumentBlock] - file / document
  input.

Provider-specific blocks (Anthropic `server_tool_use`, OpenAI Responses
`web_search_call` / `file_search_call` / `computer_call` /
`code_interpreter_call` / `image_generation_call` / `mcp_*`, and anything new
a provider adds tomorrow) round-trip through
[`ProviderBlock`][afnio._content_blocks.ProviderBlock]: an opaque pass-through
that preserves the raw payload for adapters and curious users.

Conventions:

- The dict key `"type"` is the discriminator; comparing against the string
  constants exported from this module (e.g. `block["type"] == "text"`) is the
  intended dispatch idiom.
- Keys prefixed with `_` are framework-internal and MUST be stripped by the
  provider adapter on outbound serialization. The current example is the
  `_stop_reason` key on assistant `Message` dicts.
- `TextBlock.text` is typed as `str | Variable`. A `Variable` in this slot
  is rendered to its `.data` string by the adapter at serialize time and
  routed through gradient flow at backward time.
- Composition of optimizable and static text within a single prompt is
  expressed as multiple `TextBlock`s in one message's `content` list, NOT
  as one pre-concatenated string. Both Anthropic and OpenAI accept multi-
  block messages natively, so the adapter emits each block as its own
  text content item without client-side concatenation. Splitting the same
  text across multiple consecutive same-role messages instead is
  provider-dependent (Anthropic merges them; OpenAI keeps them as distinct
  turns with extra role-scaffold tokens) and should be avoided.
"""

import enum
from typing import Any, Dict, List, Literal, Union

from typing_extensions import NotRequired, TypedDict

from afnio._variable import Variable

# ---------------------------------------------------------------------------
# Block-type string constants. Keep alphabetical so they're easy to scan and
# match the TypedDict declaration order below.
# ---------------------------------------------------------------------------

DOCUMENT = "document"
IMAGE = "image"
PROVIDER = "provider"
TEXT = "text"
THINKING = "thinking"
TOOL_RESULT = "tool_result"
TOOL_USE = "tool_use"

KNOWN_BLOCK_TYPES = frozenset(
    {
        DOCUMENT,
        IMAGE,
        PROVIDER,
        TEXT,
        THINKING,
        TOOL_RESULT,
        TOOL_USE,
    }
)
"""Block `type` values that map to a first-class TypedDict in this module.

Adapters parse anything outside this set into
[`ProviderBlock`][afnio._content_blocks.ProviderBlock] for opaque pass-through.
"""


# ---------------------------------------------------------------------------
# Canonical _stop_reason values
# ---------------------------------------------------------------------------


class StopReason(str, enum.Enum):
    """Canonical values for `Message._stop_reason`.

    Inherits from both `str` and `enum.Enum` (a "string enum" pattern -
    `enum.StrEnum` proper landed in Python 3.11; this form is Python
    3.9-compatible). Members compare equal to their string values, so
    `StopReason.END_TURN == "end_turn"` is `True` and existing code that
    uses string literals continues to work.

    Providers each have their own native vocabulary
    (Anthropic: `"end_turn"`, `"tool_use"`, `"max_tokens"`, `"stop_sequence"`,
    `"refusal"`, `"pause_turn"`; OpenAI Responses: `"completed"`,
    `"function_call"`, `"max_output_tokens"`, ...). Adapters are responsible
    for mapping their native values into the canonical set below so that
    framework / user code can compare against stable values regardless of
    provider.

    If a provider returns a value with no canonical mapping, the adapter
    passes it through verbatim as a plain string - downstream code that
    checks against [`StopReason`][afnio._content_blocks.StopReason] members
    simply won't match, which is the right semantics for an unknown reason.

    Use cases:

    - Set / compare:  `if reason == StopReason.END_TURN: ...`
    - Iterate canonical values:  `for r in StopReason: ...`
    - Validate a string is canonical:  `try: StopReason(value)
      except ValueError: ...`
    - Type hint:  `Optional[StopReason]` (strict canonical), or
      `Optional[str]` (canonical-or-passthrough; adapters use this so they
      can return native strings for unmapped values).

    Members:
        END_TURN: The model finished its turn normally (no further action
            requested). Maps Anthropic `"end_turn"`, OpenAI Responses
            `"completed"`.
        TOOL_USE: The model emitted a tool call and is waiting for results.
            Maps Anthropic `"tool_use"`, OpenAI Responses `"function_call"`.
        MAX_TOKENS: The response was truncated because the token budget was
            exhausted.
        STOP_SEQUENCE: The response stopped because a user-provided stop
            sequence was matched. (Some providers report this as a flavor
            of end_turn; adapters disambiguate.)
        REFUSAL: The model declined to answer for safety / policy reasons.
        CONTENT_FILTER: The provider's safety system blocked content
            mid-response.
        PAUSE: The model paused for an out-of-band signal (Anthropic
            `"pause_turn"` in agentic flows).
    """

    END_TURN = "end_turn"
    TOOL_USE = "tool_use"
    MAX_TOKENS = "max_tokens"
    STOP_SEQUENCE = "stop_sequence"
    REFUSAL = "refusal"
    CONTENT_FILTER = "content_filter"
    PAUSE = "pause"


# ---------------------------------------------------------------------------
# Content blocks
# ---------------------------------------------------------------------------


class TextBlock(TypedDict):
    """Plain text content from a user, assistant, or system role.

    The `text` field accepts a `Variable` in place of a `str` so that
    optimizable prompt fragments can sit alongside static text inside the
    same message. Adapters render `Variable` slots by reading `.data` at
    serialize time.

    `citations` is an optional per-block list of provider-shaped
    citation / annotation payloads (Anthropic nests these inside text
    blocks; OpenAI Responses calls them annotations on output_text items).
    The list-of-dicts shape is intentionally opaque in v0 - adapters
    preserve provider-native citation structure verbatim.

    Fields:
        type: Discriminator. Always `"text"`.
        text: The text payload, or a [`Variable`][afnio.Variable] whose
            [`data`][afnio._variable.Variable.data] is the text payload.
        citations: Optional list of provider-shaped citation/annotation
            dicts referencing positions within `text`.
    """

    type: Literal["text"]
    text: Union[str, Variable]
    citations: NotRequired[List[Dict[str, Any]]]


class ToolUseBlock(TypedDict):
    """An assistant turn invoking a registered tool / function.

    Fields:
        type: Discriminator. Always `"tool_use"`.
        id: Provider-assigned identifier for this tool call. Used to match
            the corresponding `ToolResultBlock` in the next turn.
        name: The tool's registered name.
        input: The arguments the model produced for the tool call. Typically
            a JSON-serializable dict, but the exact shape depends on the
            tool's input schema.
    """

    type: Literal["tool_use"]
    id: str
    name: str
    input: Dict[str, Any]


class ToolResultBlock(TypedDict):
    """The user-side response to a previous `ToolUseBlock`.

    Fields:
        type: Discriminator. Always `"tool_result"`.
        tool_use_id: The `id` of the `ToolUseBlock` this result corresponds to.
        content: The tool's return value. A string for simple outputs, or a
            list of content sub-blocks for richer (e.g. text + image) returns.
        is_error: Whether the tool dispatch raised. Optional; defaults to
            `False` when absent.
    """

    type: Literal["tool_result"]
    tool_use_id: str
    content: Union[str, List["ContentBlock"]]
    is_error: NotRequired[bool]


class ThinkingBlock(TypedDict):
    """Reasoning / extended-thinking content from a reasoning model.

    Anthropic's extended thinking and OpenAI Responses' `reasoning` items
    both fit this shape. The `signature` field carries Anthropic's
    signed-thinking token; OpenAI doesn't use it.

    Fields:
        type: Discriminator. Always `"thinking"`.
        thinking: The reasoning text.
        signature: Provider-specific opaque token (Anthropic). Optional.
    """

    type: Literal["thinking"]
    thinking: str
    signature: NotRequired[str]


class ImageBlock(TypedDict):
    """Image input or output content.

    Source is captured as a dict to preserve provider-specific shapes
    (`{"type":"base64","media_type":...,"data":...}` for Anthropic;
    `{"type":"input_image","image_url":...}` for OpenAI Responses, etc.) -
    afnio doesn't normalize images further in v0.

    Fields:
        type: Discriminator. Always `"image"`.
        source: Provider-shaped image source descriptor.
    """

    type: Literal["image"]
    source: Dict[str, Any]


class DocumentBlock(TypedDict):
    """File or document input content (PDFs, plain-text files, etc.).

    Like [`ImageBlock`][afnio._content_blocks.ImageBlock], `source` retains
    the provider-shaped descriptor.

    Fields:
        type: Discriminator. Always `"document"`.
        source: Provider-shaped document source descriptor.
    """

    type: Literal["document"]
    source: Dict[str, Any]


class ProviderBlock(TypedDict):
    """Opaque pass-through for blocks afnio doesn't have a first-class type
    for - Anthropic `server_tool_use` / `web_search_tool_result` /
    `code_execution_tool_result`, OpenAI Responses `web_search_call` /
    `file_search_call` / `computer_call` / `code_interpreter_call` /
    `image_generation_call` / `mcp_*`, and so on.

    The `_provider` and `_native_type` fields record which provider emitted
    the block and what its native type string was, so adapters can reverse
    the mapping on outbound. The `payload` field carries the verbatim block.

    Fields:
        type: Discriminator. Always `"provider"`.
        _provider: The provider that emitted the block (e.g. `"anthropic"`,
            `"openai"`). Framework-internal; not sent on the wire.
        _native_type: The original `type` string the provider used (e.g.
            `"server_tool_use"`, `"web_search_call"`). Framework-internal.
        payload: Verbatim provider block contents (minus the original `type`
            key, which is captured in `_native_type`).
    """

    type: Literal["provider"]
    _provider: str
    _native_type: str
    payload: Dict[str, Any]


# Union of every first-class content block plus the opaque pass-through.
# Adapters emit and accept this union; user code is welcome to type against it.
ContentBlock = Union[
    TextBlock,
    ToolUseBlock,
    ToolResultBlock,
    ThinkingBlock,
    ImageBlock,
    DocumentBlock,
    ProviderBlock,
]


# ---------------------------------------------------------------------------
# Message shape
# ---------------------------------------------------------------------------


class Message(TypedDict):
    """One turn in a conversation.

    `messages` (the user-owned `list[list[dict]]` that flows through afnio's
    batched cognitive ops) is a per-batch outer list of per-turn inner lists
    of `Message` dicts.

    Framework-internal keys are prefixed with `_` and MUST be stripped by
    the provider adapter on outbound serialization. Currently only
    `_stop_reason` is defined; its values are drawn from
    [`StopReason`][afnio._content_blocks.StopReason].

    Fields:
        role: `"user"`, `"assistant"`, `"system"`, or `"tool"` (the latter
            is specific to OpenAI Chat Completions and not produced by
            afnio in v0; assistant tool results go into a `user` message
            with `ToolResultBlock` content).
        content: Ordered list of content blocks making up this turn.
        _stop_reason: For assistant turns produced by a cognitive op, the
            provider's stop reason mapped into the canonical
            [`StopReason`][afnio._content_blocks.StopReason] vocabulary.
            Framework-internal; stripped on outbound.
    """

    role: Literal["user", "assistant", "system", "tool"]
    content: List[ContentBlock]
    _stop_reason: NotRequired[str]


# ---------------------------------------------------------------------------
# Validators (framework-internal; called by adapters and the cognitive
# layer, not by user code)
# ---------------------------------------------------------------------------


class ContentBlockError(TypeError):
    """A content block dict is missing required fields or has an unexpected
    `type` value."""


class MessageError(TypeError):
    """A message dict is missing required fields or has an invalid role /
    content shape."""


_REQUIRED_KEYS: Dict[str, frozenset] = {
    TEXT: frozenset({"type", "text"}),
    TOOL_USE: frozenset({"type", "id", "name", "input"}),
    TOOL_RESULT: frozenset({"type", "tool_use_id", "content"}),
    THINKING: frozenset({"type", "thinking"}),
    IMAGE: frozenset({"type", "source"}),
    DOCUMENT: frozenset({"type", "source"}),
    PROVIDER: frozenset({"type", "_provider", "_native_type", "payload"}),
}


def _validate_content_block(block: Any) -> None:
    """Validate that `block` conforms to one of the first-class content-block
    shapes or to [`ProviderBlock`][afnio._content_blocks.ProviderBlock].

    Args:
        block: The candidate content block to validate.

    Raises:
        ContentBlockError: `block` is not a dict, lacks a `"type"` key, has a
            `"type"` outside the known set, or is missing required keys for
            its type.
    """
    if not isinstance(block, dict):
        raise ContentBlockError(
            f"Content block must be a dict, got {type(block).__name__}."
        )
    btype = block.get("type")
    if btype is None:
        raise ContentBlockError(
            "Content block is missing the required 'type' discriminator key."
        )
    if btype not in KNOWN_BLOCK_TYPES:
        raise ContentBlockError(
            f"Unknown content block type {btype!r}. Known types: "
            f"{sorted(KNOWN_BLOCK_TYPES)}. Provider-specific blocks should be "
            f"wrapped in ProviderBlock(type='provider', ...) instead."
        )
    required = _REQUIRED_KEYS[btype]
    missing = required - block.keys()
    if missing:
        raise ContentBlockError(
            f"Content block of type {btype!r} is missing required keys: "
            f"{sorted(missing)}."
        )


_VALID_ROLES = frozenset({"user", "assistant", "system", "tool"})


def _validate_message(message: Any) -> None:
    """Validate that `message` is a well-formed
    [`Message`][afnio._content_blocks.Message] dict.

    Checks `role`, `content` (must be a list of valid content blocks), and
    delegates per-block validation to `_validate_content_block`.

    Args:
        message: The candidate message dict to validate.

    Raises:
        MessageError: `message` is not a dict, is missing `role`/`content`,
            has an invalid role, or has a non-list `content`.
        ContentBlockError: One of the content blocks is malformed.
    """
    if not isinstance(message, dict):
        raise MessageError(f"Message must be a dict, got {type(message).__name__}.")
    if "role" not in message:
        raise MessageError("Message is missing the required 'role' key.")
    if message["role"] not in _VALID_ROLES:
        raise MessageError(
            f"Message role must be one of {sorted(_VALID_ROLES)}, got "
            f"{message['role']!r}."
        )
    if "content" not in message:
        raise MessageError("Message is missing the required 'content' key.")
    if not isinstance(message["content"], list):
        raise MessageError(
            f"Message 'content' must be a list of content blocks, got "
            f"{type(message['content']).__name__}."
        )
    for i, block in enumerate(message["content"]):
        try:
            _validate_content_block(block)
        except ContentBlockError as exc:
            raise ContentBlockError(f"In message content[{i}]: {exc}") from exc


def _strip_framework_keys(message: Dict[str, Any]) -> Dict[str, Any]:
    """Return a shallow copy of `message` with all `_`-prefixed top-level
    keys removed.

    Provider adapters call this on every message before serializing to a
    wire-format request. The function does **not** descend into nested
    content blocks - per-block framework fields (e.g. `ProviderBlock`'s
    `_provider` / `_native_type`) are stripped during the adapter's
    block-level serialization step, not here.

    Args:
        message: A message dict. Not mutated.

    Returns:
        A shallow copy with top-level `_`-prefixed keys removed.
    """
    return {k: v for k, v in message.items() if not k.startswith("_")}


__all__ = sorted(
    [
        "ContentBlock",
        "ContentBlockError",
        "DOCUMENT",
        "DocumentBlock",
        "IMAGE",
        "ImageBlock",
        "KNOWN_BLOCK_TYPES",
        "Message",
        "MessageError",
        "PROVIDER",
        "ProviderBlock",
        "StopReason",
        "TEXT",
        "TOOL_RESULT",
        "TOOL_USE",
        "TextBlock",
        "ThinkingBlock",
        "ToolResultBlock",
        "ToolUseBlock",
        "THINKING",
        "_strip_framework_keys",
        "_validate_content_block",
        "_validate_message",
    ]
)
assert __all__ == sorted(__all__)
