"""Unit tests for Connector objects"""

import pytest

import numpy as np
from numpy.testing import assert_allclose

from copy import deepcopy
from typing import Callable, Optional

from networkx.algorithms import equivalence_classes

from . import randomly_placed_connector
from mupt.chemistry.core import BondType
from mupt.builders.heading import TraversalDirection
from mupt.geometry.coordinates.directions import random_tangent
from mupt.mupr.connection.connectors import Connector, AttachmentPoint
from mupt.mupr.connection.exceptions import (
    ConnectorLockedError,
    IncompatibleConnectorError,
)
from mupt.mupr.connection.management import (
    ConnectorManager,
    ConnectorManagerFrozen,
)
from mupt.mupr.connection.types import WildcardTag

ANY = WildcardTag.ANY


# Counterpart tests
CA = Connector(
    anchor=AttachmentPoint({1}),
    linker=AttachmentPoint({2}),
    bondtype=BondType.DOUBLE,
)
# variant of CA with positional info; should compare as non-coincident
CB = Connector(
    anchor=AttachmentPoint({1}),
    linker=AttachmentPoint({2}, position=[1, 2, 3]),
    bondtype=BondType.DOUBLE,
)
CC = Connector(
    anchor=AttachmentPoint({2}),
    linker=AttachmentPoint({1, 3}),
    bondtype=BondType.AROMATIC,
)
CD = Connector(
    anchor=AttachmentPoint({"same"}),
    linker=AttachmentPoint({"same"}),
    bondtype=BondType.SINGLE,
)


class TestCounterpart:
    """
    Test relationship between the attributes of a Connector and its counterpart

    DEV: Vital this be tested first, as it lays the groundwork for using counterparts
    as bondable Connectors in later neighborship tests
    """

    def test_counterpart_non_identical(
        self,
    ) -> None:
        """
        Test that anchor and linker of counterpart are equivalent to
        the linker and anchor, respectively, of the original Connector
        WITHOUT being literally the same instances
        """
        conn_original = Connector(
            anchor=AttachmentPoint({1}, position=[1.0, 2.0, 3.0]),
            linker=AttachmentPoint({2}, position=[4.0, 5.0, 6.0]),
            bondtype=BondType.DOUBLE,
        )
        conn_counter = conn_original.counterpart()

        for att_point_original, att_point_counter in (
            (conn_original.anchor, conn_counter.linker),
            (conn_original.linker, conn_counter.anchor),
        ):
            assert att_point_original == att_point_counter
            assert att_point_original is not att_point_counter

    @pytest.mark.parametrize(
        "connector",
        [CA, CB, CC, CD],
    )
    def test_counterpart_non_geometric_attributes(self, connector: Connector):
        """
        Test that a Connector's counterpart has the expected
        anchor, linker, and bondtype attributes
        """
        counterpart = connector.counterpart()

        assert (
            counterpart.linker.connection_tags == connector.anchor.connection_tags
            and counterpart.anchor.connection_tags == connector.linker.connection_tags
            and counterpart.bondtype == connector.bondtype
        )
        # TODO: compare positional info?
        # and counterpart.tangent_vector == connector.tangent_vector

    @pytest.mark.parametrize(
        "conn",
        [
            # test with the empty connector the verify that counterpart
            # bondability fails when AttachmentPoint ends are empty
            Connector(),
            Connector(
                anchor=AttachmentPoint({"a", "b", TraversalDirection.RETRO}),
                linker=AttachmentPoint({"c", TraversalDirection.ANTERO}),
                bondtype=BondType.SINGLE,
            ),
            Connector(  # wildcard tags should survive the anchor/linker swap
                anchor=AttachmentPoint({ANY}),
                linker=AttachmentPoint({"x"}),
                bondtype=BondType.SINGLE,
            ),
            CA,
            CB,
            CC,
            CD,
        ],
    )
    def test_counterpart_bondable(self, conn: Connector) -> None:
        """
        Test that the co-Connector produced by Connector.counterpart()
        is bondable to the original when AttachmentPoint objects are nonempty
        """
        # False only when nonempty
        conn_empty = (not conn.anchor.connection_tags) or (
            not conn.linker.connection_tags
        )
        counterpart_bondable = Connector.bondable_with(conn, conn.counterpart())

        # XOR, since conditions are mutually-exclusive
        assert conn_empty ^ counterpart_bondable

    def test_counterpart_orthogonal_basis(self) -> None:
        """Ensure a Connector's counterpart is geometrically compatible with itself"""
        conn = randomly_placed_connector()
        conn.tangent_vector = random_tangent(conn.bond_vector)
        conn_counter = conn.counterpart()

        assert_allclose(conn.bond_vector / conn_counter.bond_vector, -1.0)
        assert_allclose(conn.tangent_vector / conn_counter.tangent_vector, -1.0)
        assert_allclose(conn.normal_vector / conn_counter.normal_vector, 1.0)


def test_individualize() -> None:
    """Test that Connector.individualize gives the expected set of derived Connectors"""
    conn_master = Connector(AttachmentPoint({0, 1, 2}), AttachmentPoint({3, 4}))
    conns_expected: dict[tuple[int, int], Connector] = {
        (0, 3): Connector(AttachmentPoint({0}), AttachmentPoint({3})),
        (1, 3): Connector(AttachmentPoint({1}), AttachmentPoint({3})),
        (2, 3): Connector(AttachmentPoint({2}), AttachmentPoint({3})),
        (0, 4): Connector(AttachmentPoint({0}), AttachmentPoint({4})),
        (1, 4): Connector(AttachmentPoint({1}), AttachmentPoint({4})),
        (2, 4): Connector(AttachmentPoint({2}), AttachmentPoint({4})),
    }

    indivs = conn_master.individualize()
    assert indivs.keys() == conns_expected.keys()
    for key, conn_expected in conns_expected.items():
        assert Connector.fungible_with(indivs[key], conn_expected)


# Comparison tests
## only use counterparts in subsequent tests if prior counterpart tests have passed
## DEV: creating here since expected result must contain same literal Connector instance
CA_COPY = CA.copy()
CA_COUNTERPART = CA.counterpart()

CB_COPY = CB.copy()
CB_COUNTERPART = CB.counterpart()

CC_COPY = CC.copy()
CC_COUNTERPART = CC.counterpart()

CD_COPY = CD.copy()
CD_COUNTERPART = CD.counterpart()


@pytest.mark.parametrize(
    "connectors,equiv_classes_expected",
    [
        (  # all 3 example prototype are non-fungible
            (CA, CB, CC, CD),
            {
                frozenset([CA]),
                frozenset([CB]),
                frozenset([CC]),
                frozenset([CD]),
            },
        ),
        (  # test that copies are practially indistinguishable from originals
            (
                CA,
                CA_COPY,
                CB,
                CB_COPY,
                CC,
                CC_COPY,
            ),
            {
                frozenset([CA, CA_COPY]),
                frozenset([CB, CB_COPY]),
                frozenset([CC, CC_COPY]),
            },
        ),
        (  # these Connectors are distinct from their counterparts
            (CA, CA_COUNTERPART, CB, CB_COUNTERPART),
            {
                frozenset([CA]),
                frozenset([CA_COUNTERPART]),
                frozenset([CB]),
                frozenset([CB_COUNTERPART]),
            },
        ),
        (  # this Connector is actually designed to be equivalent to its counterpart
            (CD, CD_COUNTERPART),
            {frozenset([CD, CD_COUNTERPART])},
        ),
    ],
)
def test_connector_fungibility(
    connectors: tuple[Connector, ...],
    equiv_classes_expected: set[frozenset[Connector]],
) -> None:
    """
    Test that total comparison of Connectors for fungibility
    (i.e. interchangeability) groups together Connectors as expected
    """
    equiv_classes_actual = equivalence_classes(
        connectors,
        relation=Connector.fungible_with,
    )

    assert equiv_classes_actual == equiv_classes_expected


C1 = Connector(
    anchor=AttachmentPoint({"a"}),
    linker=AttachmentPoint({"z"}),
    bondtype=BondType.DOUBLE,
)
C2 = Connector(
    anchor=AttachmentPoint({"b"}),
    linker=AttachmentPoint({"a"}),
    bondtype=BondType.SINGLE,
)
C3 = Connector(
    anchor=AttachmentPoint({"z"}),
    linker=AttachmentPoint({"a"}),
    bondtype=BondType.SINGLE,
)
C4 = Connector(
    anchor=AttachmentPoint({"z"}),
    linker=AttachmentPoint({"a"}),
    bondtype=BondType.DOUBLE,
)


BONDABILITY_CASES = [
    # strict checks (no wildcards)
    pytest.param(Connector(), Connector(), False, id="empty-tags-never-bond"),
    pytest.param(C1, C2, False, id="tags-mismatch"),
    pytest.param(C1, C3, False, id="bondtypes-differ"),
    pytest.param(C1, C4, True, id="compatible"),
    pytest.param(
        Connector(AttachmentPoint({"a"}), AttachmentPoint({"b"}), BondType.UNSPECIFIED),
        Connector(AttachmentPoint({"b"}), AttachmentPoint({"a"}), BondType.SINGLE),
        False,
        id="unspecified-bondtype-is-strict",
    ),
    pytest.param(
        Connector(AttachmentPoint({"a"}), AttachmentPoint({"b"}), BondType.UNSPECIFIED),
        Connector(AttachmentPoint({"b"}), AttachmentPoint({"a"}), BondType.UNSPECIFIED),
        True,
        id="unspecified-matches-unspecified",
    ),
    # tag wildcards
    pytest.param(
        Connector(AttachmentPoint({ANY}), AttachmentPoint({"b"})),
        Connector(AttachmentPoint({"b"}), AttachmentPoint({"q"})),
        True,
        id="any-anchor-tag",
    ),
    pytest.param(
        Connector(AttachmentPoint({ANY}), AttachmentPoint({"b"})),
        Connector(AttachmentPoint({"x"}), AttachmentPoint({"q"})),
        False,
        id="any-anchor-tag-still-checks-linker",
    ),
    pytest.param(
        Connector(AttachmentPoint({"a"}), AttachmentPoint({ANY})),
        Connector(AttachmentPoint({"q"}), AttachmentPoint({"a"})),
        True,
        id="any-linker-tag",
    ),
    pytest.param(
        Connector(AttachmentPoint({ANY, "p"}), AttachmentPoint({"b"})),
        Connector(AttachmentPoint({"b"}), AttachmentPoint({"q"})),
        True,
        id="any-among-other-tags",
    ),
    pytest.param(
        Connector(AttachmentPoint({ANY}), AttachmentPoint({"b"})),
        Connector(AttachmentPoint({"b"}), AttachmentPoint(set())),
        True,
        id="any-tag-matches-empty",
    ),
    pytest.param(
        Connector(AttachmentPoint({ANY}), AttachmentPoint({"b"})),
        Connector(AttachmentPoint({ANY}), AttachmentPoint({"q"})),
        True,
        id="wildcards-from-each-side",
    ),
    pytest.param(
        Connector(AttachmentPoint({ANY}), AttachmentPoint({ANY}), BondType.SINGLE),
        Connector(AttachmentPoint({"x"}), AttachmentPoint({"y"}), BondType.DOUBLE),
        False,
        id="any-tags-still-checks-bondtype",
    ),
    pytest.param(
        Connector(AttachmentPoint({ANY}), AttachmentPoint({ANY})),
        Connector(),
        True,
        id="all-tags-wildcard-vs-default",
    ),
]


@pytest.mark.parametrize("conn1, conn2, expected_bondable", BONDABILITY_CASES)
def test_connector_bondability(
    conn1: Connector, conn2: Connector, expected_bondable: bool
) -> None:
    """Test bondability checks between two Connectors"""
    assert Connector.bondable_with(conn1, conn2) == expected_bondable


@pytest.mark.parametrize("conn1, conn2, expected_bondable", BONDABILITY_CASES)
def test_connector_bondability_commutative(
    conn1: Connector, conn2: Connector, expected_bondable: bool
) -> None:
    """Test that bondability does not depend on the order of comparison"""
    assert conn1.bondable_with(conn2) == conn2.bondable_with(conn1)


@pytest.mark.parametrize("copier", [Connector.copy, deepcopy])
def test_wildcard_tag_survives_copy(copier: Callable[[Connector], Connector]) -> None:
    """Test that WildcardTag.ANY keeps its identity, and thus meaning, when copied"""
    clone = copier(Connector(AttachmentPoint({ANY}), AttachmentPoint({ANY})))
    assert clone.bondable_with(
        Connector(AttachmentPoint({"x"}), AttachmentPoint({"y"}))
    )


@pytest.mark.parametrize(
    "attr_vector,attr_vector_unit",
    [
        ("bond_vector", "unit_bond_vector"),
        ("tangent_vector", "unit_tangent_vector"),
        ("normal_vector", "unit_normal_vector"),
    ],
)
def test_unit_vectors(attr_vector: str, attr_vector_unit: str) -> None:
    """
    Test that all normalized vector attribute on Connector have unit length while
    still pointing in the same direction as their unnormalized counterparts
    """
    conn: Connector = randomly_placed_connector(0, 1, assign_tangent=True)
    vector_unnormalized = getattr(conn, attr_vector)
    vector_normalized = getattr(conn, attr_vector_unit)

    assert_allclose(np.linalg.norm(vector_normalized), 1.0)
    assert_allclose(  # if truly parallel, have that 1*|v|*cos(0) = |v|
        np.linalg.norm(vector_unnormalized),
        np.dot(vector_normalized, vector_unnormalized),
    )


# Neighbor tests
class TestConnectorLocks:
    """Bundled tests for mutability permissions on Connectors"""

    def test_connector_lock(self) -> None:
        """Test that locking a Connector actually locks it"""
        connector = Connector()
        connector.lock()

        assert connector.is_locked

    def test_connector_unlock(self) -> None:
        """Test that unlocking a Connector actually unlocks it"""
        connector = Connector()
        connector.lock()
        connector.unlock()

        assert not connector.is_locked

    @pytest.mark.parametrize("start_locked", (False, True))
    def test_connector_toggle_lock(self, start_locked: bool) -> None:
        """Test that toggling a Connectors lock actually inverts it lock status"""
        connector = Connector()
        if start_locked:
            connector.lock()

        lock_status_init = connector.is_locked
        connector.toggle_lock()

        assert connector.is_locked is not lock_status_init

    def test_connector_lock_blocks_write(self) -> None:
        """Test that a locked connector cannot be written to"""
        # DEV: deliberately not a fixture to quarantine attr modification
        conn0 = Connector(
            anchor=AttachmentPoint({1, 2}),
            linker=AttachmentPoint({3, 4}),
        )
        conn0.lock()

        conn1 = conn0.counterpart()

        with pytest.raises(ConnectorLockedError):
            conn0.neighbor = conn1


class TestConnectorNeighbor:
    """
    Bundled tests for checking the behavior of checking, setting, and deleting
    Connectors' neighbors in the process of linking to form bonds
    """

    def test_neighbor_assignment(self):
        """Test unlocked Connectors can be mutually assigned neighbors each other"""
        conn0 = Connector(
            anchor=AttachmentPoint({1, 2}),
            linker=AttachmentPoint({3, 4}),
        )
        conn0.unlock()  # double-check both are unlocked

        conn1 = conn0.counterpart()
        conn1.unlock()  # double-check both are unlocked

        conn0.neighbor = conn1

        assert (conn0.neighbor == conn1) and (conn1.neighbor == conn0)

    def test_neighbor_assignment_rejects_conflicting_bond_orders(self) -> None:
        """Antialigned connectors with different bond orders must remain unbound."""
        single = Connector(
            anchor=AttachmentPoint({"C"}, position=[0.0, 0.0, 0.0]),
            linker=AttachmentPoint({"N"}, position=[1.0, 0.0, 0.0]),
            bondtype=BondType.SINGLE,
        )
        double = single.counterpart()
        double.bondtype = BondType.DOUBLE
        assert single.is_antialigned(double)

        with pytest.raises(IncompatibleConnectorError):
            single.neighbor = double

        assert single.neighbor is None
        assert double.neighbor is None

    def test_connector_neighbor_persistence(self) -> None:
        """
        Test that the former neighbor of a Connector 'forgets'
        the aforementioned Connector when its neighbor is rebound
        """
        conn_a = Connector(AttachmentPoint({0}), AttachmentPoint({1}))
        conn_b = Connector(AttachmentPoint({1}), AttachmentPoint({0}))
        conn_c = Connector(AttachmentPoint({1}), AttachmentPoint({0}))

        conn_a.neighbor = conn_b
        conn_a.neighbor = conn_c

        assert conn_b.neighbor is not conn_a
        assert conn_b.neighbor is None

    def test_rebinding_to_occupied_neighbor_detaches_previous_partner(self) -> None:
        """Rebinding must clear the target's previous partner's reference."""
        previous = Connector(
            anchor=AttachmentPoint({"C"}, position=[0.0, 0.0, 0.0]),
            linker=AttachmentPoint({"N"}, position=[1.0, 0.0, 0.0]),
            bondtype=BondType.SINGLE,
        )
        target = previous.counterpart()
        previous.neighbor = target

        replacement = previous.copy()
        bystander = replacement.counterpart()
        replacement.neighbor = bystander
        replacement.neighbor = target

        assert replacement.neighbor is target
        assert target.neighbor is replacement
        assert previous.neighbor is None
        assert bystander.neighbor is None

    @pytest.mark.parametrize(
        "with_bystander",
        [False, True],
        ids=["replacement-unbound", "replacement-bound"],
    )
    @pytest.mark.parametrize(
        "disrupt",
        [
            pytest.param(
                lambda conn: setattr(conn, "bondtype", BondType.DOUBLE),
                id="bondtype-conflict",
            ),
            pytest.param(
                lambda conn: setattr(conn.anchor, "connection_tags", {"O"}),
                id="tags-mismatch",
            ),
            pytest.param(
                lambda conn: setattr(conn.linker, "position", [2.0, 0.0, 0.0]),
                id="not-antialigned",
            ),
        ],
    )
    def test_rejected_rebinding_preserves_state(
        self, disrupt: Callable[[Connector], None], with_bystander: bool
    ) -> None:
        """
        Rebinding to an occupied neighbor which fails validation must raise and
        leave every Connector involved bound exactly as it was beforehand
        """
        previous = Connector(
            anchor=AttachmentPoint({"C"}, position=[0.0, 0.0, 0.0]),
            linker=AttachmentPoint({"N"}, position=[1.0, 0.0, 0.0]),
            bondtype=BondType.SINGLE,
        )
        target = previous.counterpart()
        previous.neighbor = target

        replacement = previous.copy()
        disrupt(replacement)

        bystander: Optional[Connector] = None
        if with_bystander:
            bystander = replacement.counterpart()
            replacement.neighbor = bystander

        with pytest.raises(IncompatibleConnectorError):
            replacement.neighbor = target

        assert previous.neighbor is target
        assert target.neighbor is previous
        assert replacement.neighbor is bystander
        if bystander is not None:
            assert bystander.neighbor is replacement

    def test_connector_neighbor_delete_respects_lock(self) -> None:
        """Test that a locked connector cannot have an existing neighbor removed"""
        conn0 = Connector(
            anchor=AttachmentPoint({1, 2}),
            linker=AttachmentPoint({3, 4}),
        )
        conn0.unlock()

        conn1 = conn0.counterpart()
        conn0.neighbor = conn1
        conn1.lock()

        with pytest.raises(ConnectorLockedError):
            del conn0.neighbor


# Holders
## Helpers
class MockHolder:
    """Dummy holder for testing"""

    connections: ConnectorManager

    def __init__(self, label: str, connector_manager: ConnectorManager) -> None:
        self.label = label
        self.connector_manager = connector_manager


def mock_holder() -> MockHolder:
    """Holder example"""
    return MockHolder(label="fixture", connector_manager=ConnectorManagerFrozen())


def conn_without_holder() -> Connector:
    """Connector with NO holder assigned"""
    return Connector()


def conn_without_holder_locked() -> Connector:
    """Connector with NO holder assigned, and modification locked"""
    conn = conn_without_holder()
    conn.lock()

    return conn


def conn_with_holder() -> Connector:
    """Connector with holder assigned"""
    conn = conn_without_holder()
    conn.holder = mock_holder()

    return conn


def conn_with_holder_locked() -> Connector:
    """Connector with holder assigned, and modification locked"""
    conn = conn_with_holder()
    conn.lock()

    return conn


class TestConnectorHolder:
    """Bundled tests for backawrds-reference to the object holding a Connector"""

    @pytest.mark.parametrize("new_holder", [None, mock_holder()])
    def test_holder_set_unlocked(self, new_holder: Optional[MockHolder]) -> None:
        """Test holder assignment"""
        conn = conn_without_holder()
        conn.holder = new_holder
        assert conn._holder == new_holder

    @pytest.mark.parametrize(
        "conn", [conn_with_holder_locked(), conn_without_holder_locked()]
    )
    def test_holder_set_locked(self, conn: Connector) -> None:
        """Test that locked Connectors block one from editing their holder"""
        holder = MockHolder(label="local", connector_manager=ConnectorManagerFrozen())
        with pytest.raises(ConnectorLockedError, match="holder.*locked Connector"):
            conn.holder = holder

    @pytest.mark.parametrize(
        "conn,has_holder_expected",
        [
            (conn_without_holder(), False),
            (conn_without_holder_locked(), False),
            (conn_with_holder(), True),
            (conn_with_holder_locked(), True),
        ],
    )
    def test_has_holder(self, conn: Connector, has_holder_expected: bool) -> None:
        """Test holder check works"""
        assert conn.has_holder is has_holder_expected
