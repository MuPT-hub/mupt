"""Typehints, aliases, and Protocols relating to how connections are specified"""

from typing import (
    Callable,
    Hashable,
    Union,
    TYPE_CHECKING,
)

from enum import Enum

if TYPE_CHECKING:
    from .connectors import Connector


type AttachmentLabel = Hashable


class WildcardTag(Enum):
    """
    Explicit marker for "matches any tag" in Connector bondability checks

    Placed in an AttachmentPoint's connection_tags, it makes that AttachmentPoint
    compatible with any opposing set of connection tags (including the empty set)
    """

    ANY = "ANY"


# TB: consider if this type needs to be more specific
type ConnectorAddress = Hashable
type ConnectorLabel = Hashable
type ConnectorLabeller = Callable[[Connector], ConnectorLabel]
type ConnectorLabelLike = Union[ConnectorLabel, ConnectorLabeller]
type ConnectorHandle = tuple[ConnectorLabel, int]
