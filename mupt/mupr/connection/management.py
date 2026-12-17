"""Managed collection of Connectors - used to outsource business logic from Primitive"""

from typing import (
    Collection,
    Hashable,
    Iterable,
    Mapping,
    Optional,
    Protocol,
)
from types import MappingProxyType

from .connectors import Connector
from .types import (
    ConnectorAddress,
    ConnectorLabelLike,
)


def connector_address_flexible(
    connector: ConnectorAddress | Connector,
) -> ConnectorAddress:
    """
    Cast method which allows methods expecting ConnectorAddresses
    to also accept the Connector instances themselves
    """
    if isinstance(connector, Connector):
        return connector.address
    elif isinstance(connector, Hashable):
        return connector
    else:
        raise TypeError(
            f"Cannot interpret object of type '{type(connector).__name__}' "
            "as address of a Connector"
        )


class ConnectorManager(Protocol):
    """Interface for generic connector managment object"""

    connectors: Collection[Connector]
    connectors_free: Collection[Connector]
    connectors_bound: Collection[Connector]
    connectors_by_addr: Mapping[ConnectorAddress, Connector]

    def connector(self, connector_address: ConnectorAddress) -> Connector:
        """Retrieve a particular Connector by its unique address"""
        # N.B.: not using dict.get() to make KeyErrors explicit
        return self.connectors_by_addr[connector_address]

    def add_connector(
        self,
        connector: Connector,
        label: Optional[ConnectorLabelLike] = None,
    ) -> None:
        """Designate a Connector to be managed here"""
        ...

    def remove_connector(
        self,
        connector_address: ConnectorAddress | Connector,
    ) -> Connector:
        """Declare a Connector to be no longer managed here"""
        ...

    # default implementations, for when explicitly inherited
    @property
    def num_connectors_free(self) -> int:
        """
        Maximum number of additional connections the
        collection of Connectors managed here could make
        """
        # DEV: this property was formerly called "functionality"
        # for context, in case residual naming errors crop up later
        return len(self.connectors_free)

    ## DEV: well-defined even for non-atomic Primitives since Connectors store bondtype
    @property
    def valence(self) -> int:
        """
        Electronic valence of the Primitive, i.e. the total bond order
        of all external-facing Connectors on this Primitive
        """
        total_bond_order: float = sum(
            # TB: should this sum over connector_free only? (as # available electrons)
            connector.bond_order
            for connector in self.connectors
        )
        return round(total_bond_order)

    chemical_valence = electronic_valence = valence  # aliases for convenience


class HoldsConnectors(Protocol):
    """
    Type indicator for another class which is in some sense a 'proprietor' of
    a collection of Connectors, but employs a ConnectorManager to manage them
    """

    connections: ConnectorManager


# Concrete ConnectorManager types
class ConnectorManagerFrozen(ConnectorManager):
    """ConnectorManager which does not permit mutation to connectivity after creation"""

    _connectors_all: frozenset[Connector]
    _connectors_free: frozenset[Connector]
    _connectors_bound: frozenset[Connector]
    _connectors_by_addr: MappingProxyType[ConnectorAddress, Connector]

    def __init__(
        self,
        *connectors: Connector,
        # TODO: provide optimization short-circuit to allow
        # making use of known free/bound designations
        connectors_free: Optional[Iterable[Connector]] = None,
        connectors_bound: Optional[Iterable[Connector]] = None,
    ) -> None:
        """Pre-compute connector properties prior to ConnectorManager creation"""
        self._connectors_by_addr = MappingProxyType({
            connector.address: connector for connector in connectors
        })
        self._connectors_all = frozenset(self._connectors_by_addr.values())

        connectors_free_accum: list[Connector] = []
        connectors_bound_accum: list[Connector] = []
        for connector in self._connectors_all:
            # TB DEV: lock here is not secure as yet,
            # since one could manually unlock after init
            connector.lock()  # ensure not mutations allowed subsequently
            if connector.has_neighbor:
                connectors_bound_accum.append(connector)
            else:
                connectors_free_accum.append(connector)
        self._connectors_free = frozenset(connectors_free_accum)
        self._connectors_bound = frozenset(connectors_bound_accum)

    @property
    def connectors_by_addr(self) -> Mapping[ConnectorAddress, Connector]:
        """
        Mapping from the addresses of Connectors managed
        here to the Connector instances themselves
        """
        return self._connectors_by_addr

    @property
    def connectors(self) -> frozenset[Connector]:
        """All Connectors (either free or bound) managed here"""
        return self._connectors_all

    @property
    def connectors_free(self) -> frozenset[Connector]:
        """Connectors whose have not yet been assigned a neighbor"""
        return self._connectors_free

    @property
    def connectors_bound(self) -> frozenset[Connector]:
        """
        Connectors (originating from children as they must) which are
        bound and whose neighbor is also a child of this Composite
        """
        return self._connectors_bound

    def add_connector(  # noqa: D102
        self,
        connector: Connector,
        label: Optional[ConnectorLabelLike] = None,
    ) -> None:
        # TB: docstring inherited from ConnectorManager base
        raise AttributeError(
            f"Cannot add Connector to immutable {type(self).__name__} object"
        )

    def remove_connector(  # noqa: D102
        self,
        connector_address: ConnectorAddress | Connector,
    ) -> Connector:
        # TB: docstring inherited from ConnectorManager base
        raise AttributeError(
            f"Cannot remove Connector from immutable {type(self).__name__} object"
        )


class ConnectorManagerMutable(ConnectorManager):
    """
    ConnectorManager with mutable connections
    Necessary for configuring initial connectivity
    """

    def __init__(
        self,
        *connectors: Connector,
        default_label: Optional[ConnectorLabelLike] = None,
    ) -> None:
        self.connectors_by_addr: dict[ConnectorAddress, Connector] = {}
        for connector in connectors:
            connector.unlock()
            self.add_connector(connector, label=default_label)

    def add_connector(  # noqa: D102
        self,
        connector: Connector,
        label: Optional[ConnectorLabelLike] = None,
    ) -> None:
        # TB: docstring inherited from ConnectorManager base
        if label is not None:
            connector.label = label(connector) if callable(label) else label
        self.connectors_by_addr[connector.addr] = connector

    def remove_connector(
        self,
        connector_address: ConnectorAddress | Connector,
    ) -> Connector:
        """Declare a Connector to be no longer managed here"""
        return self.connectors_by_addr.pop(
            connector_address_flexible(connector_address)
        )

    @property
    def connectors(self) -> frozenset[Connector]:
        """All Connectors (either free or bound) managed here"""
        return frozenset(self.connectors_by_addr.values())

    # DEV: opting for linear search each time (rather than dynamically-updating list)
    # since Connectors might change neighbors during bond linking
    @property
    def connectors_free(self) -> frozenset[Connector]:
        """Managed Connectors which DO NOT have an assigned neighbor"""
        return frozenset(
            connector for connector in self.connectors if not connector.has_neighbor
        )

    @property
    def connectors_bound(self) -> frozenset[Connector]:
        """Managed Connectors which DO have an assigned neighbor"""
        return frozenset(
            connector for connector in self.connectors if connector.has_neighbor
        )
