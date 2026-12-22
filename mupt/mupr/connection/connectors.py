"""
Core components of connections, namely AttachmentPoints, which define the
positions and selectivity of the ends of a bond, and Connectors, which
comprise 2 AttachmentPoints (an "anchor" and a "linker") and represent
'half' of a chemical bond, with configurable bonding selectivity
"""

import logging

LOGGER = logging.getLogger(__name__)

from typing import (
    Any,
    Callable,
    ClassVar,
    Hashable,
    Iterable,
    Optional,
    TypeAlias,
    TYPE_CHECKING,
)

if TYPE_CHECKING:
    from .management import HoldsConnectors

from dataclasses import dataclass, field
from copy import deepcopy
from itertools import product as cartesian

import numpy as np
from scipy.spatial.transform import Rotation, RigidTransform

from .types import AttachmentLabel, ConnectorLabel, WildcardTag
from .exceptions import ConnectorLockedError, IncompatibleConnectorError
from ..canonicalize import lex_order_multiset_str
from ...mutils.referencing import Addressed
from ...chemistry.core import BondType, BOND_ORDER
from ...geometry.arraytypes import Vector3, Array3x3, as_n_vector
from ...geometry.measure import compare_optional_positions, normalized
from ...geometry.coordinates.basis import is_orthonormal
from ...geometry.transforms.linear import rejector
from ...geometry.transforms.rigid.application import RigidlyTransformable


# DEV: would love to make frozen, but that would break the RigidlyTansformable mechanism
@dataclass(frozen=False)
class AttachmentPoint(RigidlyTransformable):
    """
    Point with an associated position and set of acceptable marker designations
    Forms half of a Connector and represents a spatial attachment point to another body
    """

    _COMPARISON_EPS: ClassVar[float] = 1e-8

    connection_tags: set[AttachmentLabel] = field(default_factory=set)
    # TB: worth allowing option to have position unassigned (e.g. None)?
    position: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))

    def tags_compatible_with(self, other: "AttachmentPoint") -> bool:
        """
        Whether the connection tags of this AttachmentPoint and another
        share at least one tag, OR either contains WildcardTag.ANY,
        in which case it matches any set, including the empty set
        """
        if (WildcardTag.ANY in self.connection_tags) or (
            WildcardTag.ANY in other.connection_tags
        ):
            return True
        return not self.connection_tags.isdisjoint(other.connection_tags)

    def __eq__(self, other: "AttachmentPoint") -> bool:
        """Compare two AttachmentPoint instances for equivalence"""
        if not isinstance(other, AttachmentPoint):
            raise TypeError(
                f"Cannot compare {type(self).__name__} to {type(other).__name__}"
            )

        return (
            self.connection_tags == other.connection_tags
        ) and compare_optional_positions(
            self.position,
            other.position,
            radius=self._COMPARISON_EPS,
        )

    def __setattr__(self, key, value):
        """
        Ensures self.position is always a proper 3-vector
        Assigns attribute with any other key without restriction
        """
        if key == "position":
            value = as_n_vector(value, dimension=3)
        return super().__setattr__(key, value)

    # Implementing RigidTransformable contracts
    def _copy_untransformed(self) -> "AttachmentPoint":
        return self.__class__(
            connection_tags=set(att for att in self.connection_tags),
            position=np.array(self.position, copy=True),
        )

    def _rigidly_transform(self, transformation: RigidTransform) -> None:
        self.position[:] = transformation.apply(self.position)


# Connector class proper
class Connector(Addressed, RigidlyTransformable):
    """
    Abstraction of the notion of a chemical bond between a known
    body (anchor) and an indeterminate neighbor body (linker)
    """

    DEFAULT_LABEL: ClassVar[ConnectorLabel] = "Conn"

    def __init__(
        self,
        anchor: Optional[AttachmentPoint] = None,
        linker: Optional[AttachmentPoint] = None,
        bondtype: BondType = BondType.UNSPECIFIED,
        query_smarts: str = "",
        label: Optional[ConnectorLabel] = None,
        metadata: Optional[dict[Hashable, Any]] = None,
    ):
        self.anchor: AttachmentPoint = (
            anchor if (anchor is not None) else AttachmentPoint()
        )
        self.linker: AttachmentPoint = (
            linker if (linker is not None) else AttachmentPoint()
        )

        self.bondtype: BondType = bondtype
        self.query_smarts: str = query_smarts  # TB: worth depcreating?
        self._label: ConnectorLabel = (
            self.__class__.DEFAULT_LABEL if (label is None) else label
        )
        self.metadata: dict[Hashable, Any] = metadata or dict()

        ## Protected attributes
        self._locked: bool = False
        self._neighbor: Optional[Connector] = None
        self._holder: Optional["HoldsConnectors"] = None
        # DEV: no call to setter; must assign via protected tangent_vector property
        self._tangent_position = None

    @property
    def bond_order(self) -> float:
        """
        A numerical bond order corresponding to the
        type of bond associated to this Connector
        E.g. UNASSIGNED = 0.0, AROMATIC = 1.5, DOUBLE = 2.0, etc.
        """
        return BOND_ORDER.get(self.bondtype, 0.0)

    # Geometric properties
    # DEV: implemented vector properties (e.g. bond/tangent/normal) by tracking
    # endpoint positions under the hood to get them to preserve relative
    # orientations for local orthogonal basis under general rigid transformations.
    # The key observation is that a DIFFERENCE between positions is invariant under
    # shifts of the origin, i.e. if v = (a - b), Tv = T(a - b) = T(a) - T(b),

    ## Bond vector
    @property
    def has_bond_vector(self) -> bool:
        """
        Determine whether this Connector has a bond vector
        (i.e. definite spanning direction away from anchor) defined
        """
        # TODO: determine appropriate practical tolerances for "nonzero" bond vector
        return not np.allclose(
            self.anchor.position, self.linker.position, rtol=1e-6, atol=1e-8
        )

    @property
    def bond_vector(self) -> Vector3:
        """
        A vector spanning from the anchor position
        to the position of the off-body linker
        """
        if not self.has_bond_vector:
            raise FloatingPointError(
                "Anchor and linker positions of Connector as nearer than "
                "preset tolerance and cannot be distinguished to determine bond vector"
            )
        return self.linker.position - self.anchor.position

    @bond_vector.setter
    def bond_vector(self, new_bond_vector: Vector3) -> None:
        # TODO: cast this as a rigid transformation of linker to track
        # cumulative transform? (would enable reset of bond length history)
        self.linker.position = (
            as_n_vector(new_bond_vector, dimension=3) + self.anchor.position
        )

    @property
    def bond_length(self) -> np.floating:
        """Distance spanned by the bond vector, from anchor to linker positions"""
        return np.linalg.norm(self.bond_vector)

    @property
    def unit_bond_vector(self) -> Vector3:
        """Unit vector in same direction as bond vector, oriented anchor to linker"""
        return normalized(self.bond_vector)

    def set_bond_length(self, new_bond_length: np.floating) -> None:
        """
        Adjust length of bond vector by moving linker position along
        the bond vector's span, keeping the anchor fixed in place
        """
        self.bond_vector = new_bond_length * self.unit_bond_vector

    # Tangent vector
    @property
    def has_tangent_position(self) -> bool:
        """
        Determine whether this Connector has a tangent position
        (i.e. point defining dihedral orientation) defined
        """
        return self._tangent_position is not None

    @property
    def tangent_vector(self) -> Vector3:
        """
        Vector tangent to the dihedral plane and orthogonal to the bond vector

        The tangent and bond vectors span the dihedral plane and
        fix a local right-handed coordinate system for the Connector
        """
        if not self.has_tangent_position:
            raise AttributeError("Tangent position of Connector unassigned")
        return self._tangent_position - self.anchor.position

    @tangent_vector.setter
    def tangent_vector(self, new_tangent_vector: Vector3) -> None:
        """Update tangent positions given a new tangent vector"""
        new_tangent_vector = as_n_vector(new_tangent_vector, dimension=3)
        if not np.isclose(
            # DEV: opting not to normalize here in case either vector
            # has small magnitude - revisit if that becomes an issue
            np.dot(self.bond_vector, new_tangent_vector),
            0.0,
        ):
            raise ValueError(
                "Badly-set tangent vector is not orthogonal "
                "to the bond vector of the Connector"
            )

        # DEV: move validation of tangent position orthogonality into here?
        self._tangent_position = new_tangent_vector + self.anchor.position

    @property
    def unit_tangent_vector(self) -> Vector3:
        """Unit vector in the same direction as the tangent vector"""
        return normalized(self.tangent_vector)

    def set_tangent_from_coplanar_point(self, coplanar_point: Vector3) -> None:
        """
        Set point tangent to the dihedral plane and orthogonal to
        the linker point from any third point in the dihedral plane
        """
        self.tangent_vector = rejector(self.bond_vector) @ (
            coplanar_point - self.anchor.position
        )

    def set_tangent_from_normal_point(self, normal_point: Vector3) -> None:
        """
        Set point tangent to the dihedral plane and orthogonal to the linker
        point from a point on the span of the normal to the dihedral plane
        """
        self.tangent_vector = np.cross(
            self.bond_vector,
            normal_point - self.anchor.position,
        )

    # Normal vector
    @property
    def normal_vector(self) -> Vector3:
        """
        A vector normal to the dihedral plane and
        orthogonal to both the bond and tangent vectors
        """
        return np.cross(self.bond_vector, self.tangent_vector)

    @property
    def unit_normal_vector(self) -> Vector3:
        """Unit vector in the same direction as the normal vector"""
        return normalized(self.normal_vector)

    # Local orthonormal basis (formed from unit bond, tangent, and normal vectors)
    @property
    def has_dihedral_orientation(self) -> bool:
        """
        Determine whether this Connector has a
        dihedral orientation (i.e. tangent position) defined
        """
        return self.has_bond_vector and self.has_tangent_position

    has_local_orthogonal_basis = has_dihedral_orientation  # alias

    def local_orthonormal_basis(self) -> Array3x3:
        """
        Return a 3x3 array representing an orthonormal basis
        for this Connector's local coordinate system

        Columns of the array are the basis vectors,
        which are all mutually orthogonal and of unit length
        Basis vectors are in fact the unit bond, tangent, and
        normal vectors associated to this Connector, respectively
        """
        local_orthonormal_basis = np.vstack([
            self.unit_bond_vector,
            self.unit_tangent_vector,
            self.unit_normal_vector,
        ]).T  # DEV: transpose to get basis vectors as columns
        if not is_orthonormal(local_orthonormal_basis):
            raise ValueError(
                "Bond, tangent, and normal vectors of "
                "Connector are not mutually orthonormal"
            )

        return local_orthonormal_basis

    # Applying rigid transformations (fulfilling RigidlyTransformable contracts)
    def _copy_untransformed(self) -> "Connector":
        new_connector = self.__class__(
            anchor=self.anchor.copy(),
            linker=self.linker.copy(),
            bondtype=self.bondtype,
            query_smarts=str(self.query_smarts),
            label=self._label,
            metadata=deepcopy(self.metadata),
        )
        if self.has_tangent_position:
            new_connector.tangent_vector = as_n_vector(self.tangent_vector, dimension=3)

        return new_connector

    def _rigidly_transform(self, transformation: RigidTransform) -> None:
        self.anchor.rigidly_transform(transformation)
        self.linker.rigidly_transform(transformation)
        if self.has_tangent_position:
            self._tangent_position = transformation.apply(self._tangent_position)

    def rotation_about_anchor(self, rotation: Rotation) -> RigidTransform:
        """
        Convert a rotation about the origin into a RigidTransform which performss
        an equivalent rotation about the anchor point of this Connector
        """
        # conjugate by origin-to-anchor shifting transform
        # note that application order must be right-to-left (i.e. back-to-front below)
        return (
            RigidTransform.from_translation(self.anchor.position)
            * RigidTransform.from_rotation(rotation)
            * RigidTransform.from_translation(-self.anchor.position)
        )

    # Holder: higher-level object which "holds" this Connector (e.g. for reverse-lookup)
    @property
    def has_holder(self) -> bool:
        """Check if holder has been assigned"""
        return self._holder is not None

    @property
    def holder(self) -> Optional["HoldsConnectors"]:
        """
        Some governing object which 'holds' this
        Connector as part of a larger structure

        Used for reverse-lookup
        """
        return self._holder

    @holder.setter
    def holder(self, new_holder: "HoldsConnectors") -> None:
        if self._locked:
            raise ConnectorLockedError(
                f"Cannot assign new holder to locked Connector {self}"
            )
        self._holder = new_holder

    @holder.deleter
    def holder(self) -> None:
        if self._locked and self.has_holder:
            raise ConnectorLockedError(
                f"Cannot remove holder of locked Connector {self}"
            )
        self._holder = None

    # Comparison methods
    ## Geometric comparison
    # DEV: you may have the impulse to move this into connection.alignment;
    # understand that this would introduce an otherwise-unnecessary circular dependency
    def is_antialigned(self, other: "Connector", within: float = 1e-6) -> bool:
        """
        Whether the Connector "other" is anti-aligned with Connector "self",
        i.e. whether the anchor of self is within some cutoff distance of the
        linker of other, and vice-versa (with the same tolerance for both)

        This check is commutative, i.e. Ca.is_antialigned(Cb) == Cb.is_antialigned(Cb)

        Parameters
        ----------
        self: Connector
            The Connector being checked for antialignment
        other: Connector
            The other Connector being checked for antialignment
        within: float, default 1E-6
            Absolute tolerance for distance between both Connectors' positions
            Can be thought of as the radius of bounding spheres around the
            positions on each attachment point, resembling a dumbell

        Returns
        -------
        are_antialigned: bool
            Whether the pair of Connectors are antialigned within the chosen tolerance
        """
        return compare_optional_positions(
            self.anchor.position,
            other.linker.position,
            radius=within,
        ) and compare_optional_positions(
            self.linker.position,
            other.anchor.position,
            radius=within,
        )

    def is_antiparallel(self, other: "Connector", within: float = 1e-6) -> bool:
        """Whether the bond vector of this Connector points at the anchor of other"""
        similarity: float = np.dot(
            self.unit_bond_vector,
            # order of subtraction guarantees same direction, precludes -1.0
            normalized(other.anchor.position - self.anchor.position),
        )

        return np.allclose(similarity, 1.0, atol=within)

    def coincides_with(self, other: "Connector") -> bool:
        """Whether this Connector overlaps spatially with another Connector"""
        return (  # TODO: set atol/rtol for float vector comparison
            compare_optional_positions(self.anchor.position, other.anchor.position)
            and compare_optional_positions(self.linker.position, other.linker.position)
            and compare_optional_positions(
                self._tangent_position, other._tangent_position
            )
        )

    ## Compatiblility comparison
    def bondable_with(self, other: "Connector") -> bool:
        """
        Whether this Connector is bondable with another Connector instance

        Bondability can be broken down into 4 coordinate-independent criteria:
        1. Object type: "other" must be a Connector instance
        2. Bond type: both Connectors must have exactly the same
            BondType (BondType.UNSPECIFIED matches only itself)
        3. Anchor-to-linker: connection tags on this Connector's anchor
            and on other's linker must have at least one tag in common,
            UNLESS either contains WildcardTag.ANY.
        4. Linker-to-anchor: connection tags on this Connector's linker
            and on other's anchor must have at least one tag in common,
            UNLESS either contains WildcardTag.ANY.
            Converse of criterion 3

        Absent wildcards, tag checks are strict: empty tag sets are never bondable.

        Criteria 3 and 4 together make bondability commutative,
        i.e. Ca.bondable_with(Cb) == Cb.bondable_with(Ca)

        Parameters
        ----------
        self: Connector
            The Connector being checked for bondability
        other: Connector
            The candidate Connector to bond with

        Returns
        -------
        bondable: bool
            Whether the pair of Connectors meets all 4 bondability criteria
        """
        if not isinstance(other, Connector):
            # DEV: raise TypeError instead (or at least log a warning)?
            return False

        if self.bondtype != other.bondtype:
            # TODO: support permissive bond types (see GitHub issue #<N>)
            return False

        if not self.anchor.tags_compatible_with(other.linker):
            return False

        if not self.linker.tags_compatible_with(other.anchor):
            return False

        return True  # only if passing all other guard

    def resembles(self, other: "Connector") -> bool:
        """
        Whether this Connector has interchangeable component
        labels (not necessarily positions) with to another Connector
        """
        return (
            self.anchor.connection_tags == other.anchor.connection_tags
            and self.linker.connection_tags == other.linker.connection_tags
            and self.bondtype == other.bondtype
        )

    def fungible_with(self, other: "Connector") -> bool:
        """
        Whether this connector can replace other
        without any change to programs which involve it
        """
        return self.coincides_with(other) and self.resembles(other)

    # Interactions with neighboring Connectors
    ## Permissions for editing neighbor
    @property
    def is_locked(self) -> bool:
        """Whether editing of neighbors is allowed"""
        return self._locked

    def _lock(self) -> None:
        self._locked = True

    def lock(self) -> None:
        """Block editing of neighbors"""
        self._lock()
        if self.has_neighbor:
            self.neighbor._lock()  # ensure paired connectors remain synchronized

    def _unlock(self) -> None:
        self._locked = False

    def unlock(self) -> None:
        """Allow editing of neighbors"""
        self._unlock()
        if self.has_neighbor:
            self.neighbor._unlock()  # ensure paired connectors remain synchronized

    def toggle_lock(self) -> None:
        """Invert current neighbor lock status"""
        if self.is_locked:
            self.unlock()
        else:
            self.lock()

    def _precondition_mutable_neighbor(self, msg_postfix: str = "") -> None:
        """
        Boilerplate for checking if permission is
        given to modify neighbor of this Connector
        """
        msg: str = f"{self!r} is locked and cannot be modified."
        if msg_postfix:
            msg += " " + msg_postfix

        if self.is_locked:
            raise ConnectorLockedError(msg)

    ## Neighbor config
    @property
    def has_neighbor(self) -> bool:
        """Whether this Connector has been paired with another Connector"""
        return self._neighbor is not None

    @property
    def neighbor(self) -> Optional["Connector"]:
        """
        The Connector assigned to be this Connector's neighbor, if assigned
        If unassigned, returns None
        """
        return self._neighbor

    @neighbor.setter
    def neighbor(self, other: "Connector") -> None:
        self._precondition_mutable_neighbor()
        other._precondition_mutable_neighbor()

        if not self.bondable_with(other):
            raise IncompatibleConnectorError(
                "Candidate for neighbor Connector has "
                "incompatible bond type or connection tags"
            )

        # N.B.: if ALL positions are unset, will evaluate as antialigned
        # TB: may relax this / allow passing alignment strategy
        if not self.is_antialigned(other):
            raise IncompatibleConnectorError(
                "Candidate for neighbor Connector is not anti-aligned within tolerance"
            )

        # Check the target's previous partner before detaching either pair.
        if (previous_neighbor := other.neighbor) is not None:
            previous_neighbor._precondition_mutable_neighbor()

        del self.neighbor
        del other.neighbor

        self._neighbor = other
        other._neighbor = self

    @neighbor.deleter
    def neighbor(self) -> None:
        if not self.has_neighbor:
            return

        self._precondition_mutable_neighbor()
        self.neighbor._precondition_mutable_neighbor()

        self.neighbor._neighbor = None
        self._neighbor = None  # done second since ref is needed to find other Connector

    # Labelling and representation methods
    @property
    def label(self) -> ConnectorLabel:
        """Identifying label for this Connector"""
        return self._label

    @label.setter
    def label(self, new_label: ConnectorLabel) -> None:
        """Set label for this Connector"""
        if not isinstance(new_label, Hashable):
            raise TypeError(
                f"Connector label must be a Hashable type, not {type(new_label)}"
            )
        self._label = new_label

    def canonical_form(self) -> BondType:
        """Return a canonical form used to distinguish equivalent Connectors"""
        return self.bondtype  # TODO: make this more descriptive; good enough for now

    def __repr__(self) -> str:
        """A concise, printable string representation of a Connector"""
        repr_attr_strs: dict[str, Any] = {
            "anchor": self.anchor,
            "linker": self.linker,
            "bondtype": self.bondtype,
            "bond_length": self.bond_length if self.has_bond_vector else None,
            # 'query_smarts' : self.query_smarts,
            "label": self.label,
            "dihedral_plane_set": self.has_dihedral_orientation,
        }
        attr_str = ", ".join(
            f"{attr}={value!r}" for (attr, value) in repr_attr_strs.items()
        )

        return f"{self.__class__.__name__}({attr_str})"

    # def __hash__(self) -> int:
    #     return hash((
    #         # id(self),
    #         self.anchor,
    #         # self.linker,
    #         # TODO: make linkables frozen in __init__ to avoid post-init mutation?
    #         frozenset(self.linkables),
    #         *self.is_position_assigned.keys(),
    #     ))

    # def __eq__(self, other : 'Connector') -> bool:
    #     # return hash(self) == hash(other)
    #     return self.fungible_with(other)

    # Copying and attr transfer methods
    def individualize(
        self,
    ) -> dict[tuple[AttachmentLabel, AttachmentLabel], "Connector"]:
        """
        Expand a Connector into a set of Connectors with identical properties but
        distinct, singletons linkables, one for each linkable in the original Connector
        """
        indiv_conn_map = dict()
        for anchor_label, linker_label in cartesian(
            self.anchor.connection_tags, self.linker.connection_tags
        ):
            conn_clone = self.copy()
            conn_clone.anchor.connection_tags = {anchor_label}
            conn_clone.linker.connection_tags = {linker_label}

            indiv_conn_map[(anchor_label, linker_label)] = conn_clone
        return indiv_conn_map

    def counterpart(self) -> "Connector":
        """
        Create a counterpart Connector which is identical to this
        Connector but has its linker and anchor sites swapped

        By construction, the counterpart will always be bondable with
        this Connector (and vice versa), assuming the connection_tags set
        of the anchor and linker point are both non-empty
        """
        counterpart = self.copy()
        counterpart.anchor, counterpart.linker = counterpart.linker, counterpart.anchor
        if self.has_tangent_position:
            # swap of anchor and linker positions, along with (b, t, n) -> (-b, -t, n)
            # local basis vector mapping ensures the counterpart satisfies:
            # * bond vector is antiparallel
            # * the dihedral angle (as measured between the normals) is 0.0 rad
            # * the handedness of the coordinate system is preserved
            counterpart.tangent_vector = -self.tangent_vector

        return counterpart


def canonical_form_connectors(
    connectors: Iterable[Connector],
    separator: str = ":",
    joiner: str = "-",
) -> str:
    """A hashable string representing a collection of Connectors in canonical form"""
    return lex_order_multiset_str(
        map(Connector.canonical_form, connectors),
        separator=separator,
        joiner=joiner,
    )


# Selection between pairs of Connectors
# (useful, for example, for resolution-shift operations)
ConnectorSelector: TypeAlias = Callable[[Connector, Connector], Connector]


def select_first(connector1: Connector, connector2: Connector) -> Connector:
    """Select the first of a pair of Connectors"""
    return connector1


def select_second(connector1: Connector, connector2: Connector) -> Connector:
    """Select the second of a pair of Connectors"""
    return connector2


def make_second_resemble_first(
    connector1: Connector, connector2: Connector
) -> Connector:
    """Select the first of a pair of Connectors, but merge their linkables"""
    new_connector = connector2.copy()
    new_connector.anchor.connection_tags.update(connector1.anchor.connection_tags)
    new_connector.linker.connection_tags.update(connector1.linker.connection_tags)

    return new_connector
