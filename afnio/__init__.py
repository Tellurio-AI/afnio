# afnio/__init__.py

from afnio import autodiff, cognitive, optim, utils
from afnio._model_client import (
    get_backward_model_client,
    set_backward_model_client,
)
from afnio._variable import Variable
from afnio.autodiff import is_grad_enabled, no_grad, set_grad_enabled
from afnio.autodiff.graph import (
    GradientEdge,
    Node,
)
from afnio.cognitive import functional
from afnio.serialization import load, save

from ._utils import (
    MultiTurnMessages,
    _validate_multi_turn_messages,
    _validate_typed_sequence,
)

try:
    from importlib.metadata import version as _version
except ImportError:
    from importlib_metadata import version as _version

try:
    __version__ = _version("afnio")
except Exception:
    __version__ = "unknown"

__all__ = [
    "GradientEdge",
    "MultiTurnMessages",
    "Node",
    "Variable",
    "_validate_multi_turn_messages",
    "_validate_typed_sequence",
    "autodiff",
    "cognitive",
    "functional",
    "get_backward_model_client",
    "is_grad_enabled",
    "load",
    "no_grad",
    "optim",
    "save",
    "set_backward_model_client",
    "set_grad_enabled",
    "utils",
]

# Please keep this list sorted
assert __all__ == sorted(__all__)
