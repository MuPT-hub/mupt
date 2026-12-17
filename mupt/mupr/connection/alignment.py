"""
Strategies for checking and enacting spatial anti-alignment of pairs of
Connectors which comprise a connection. Models bonding in 3D space
"""

import logging

LOGGER = logging.getLogger(__name__)

from typing import Any, Literal, Optional, overload
from abc import ABC, abstractmethod

from numpy import floating
from numpy.linalg import norm
from scipy.spatial.transform import Rotation, RigidTransform

from .connectors import Connector
from .exceptions import ConnectorAntialignmentError
from ...geometry.transforms.rigid.rotations import alignment_rotation


class ConnectorDihedralRotator:
    """
    Class which encapsulates methods for adjusting the dihedral angle between
    two Connector instances, when such adjustment is well-defined, and the
    calculation of rigid transformations which underlie those dihedral adjustments
    """

    def __init__(self, alignment_tolerance: float = 1e-6) -> None:
        # TB: not storing pair of Connectors used throughout methods to avoid
        # invalidate the weakrefs used for their global address registry and to
        # make
        self.alignment_tolerance = alignment_tolerance

    # Preconditions
    def _precondition_dihedral_planes_defined(
        self,
        align_connector: Connector,
        to_connector: Connector,
    ) -> None:
        """Check that both connectors have dihedral planes explicitly defined"""
        if not (
            align_connector.has_dihedral_orientation
            and to_connector.has_dihedral_orientation
        ):
            raise ConnectorAntialignmentError(
                "Cannot modify dihedral angle between "
                "Connectors with undefined dihedral planes"
            )

    def _precondition_antiparallel(
        self,
        align_connector: Connector,
        to_connector: Connector,
    ) -> None:
        """
        Check that the bond_vector of align_connector points
        at the anchor of to_connector, and vice versa

        Ensures both bond vectors have a one-dimensional span in R3 and are
        oriented along that span to face one another, both to  respect the
        dihedral angle sign convention and to preserve antialignment
        """
        if not align_connector.is_antiparallel(
            to_connector, within=self.alignment_tolerance
        ):
            raise ConnectorAntialignmentError(
                "Cannot modify dihedral angle between non-antiparallel Connectors"
            )

    def _precondition_dihedral(
        self,
        align_connector: Connector,
        to_connector: Connector,
    ) -> None:
        """
        Precondition to ensure necessary conditions are met for
        Connector dihedral operations are well-defined, viz:
        * Both Connectors have a dihedral plane defined
        * The two Connectors are mutually antiparallel
        """
        self._precondition_dihedral_planes_defined(
            align_connector=align_connector,
            to_connector=to_connector,
        )
        self._precondition_antiparallel(
            align_connector=align_connector,
            to_connector=to_connector,
        )

    # Calculation of rigid transformations
    def dihedral_taring_transform(
        self,
        align_connector: Connector,
        to_connector: Connector,
        suppress_precondition: bool = False,
    ) -> RigidTransform:
        """
        Transformation which rotates align_connector about its bond vector so its
        normal vector is parallel to that of to_connector, assuming both Connectors
        are mutually antiantialigned a priori
        """
        if not suppress_precondition:
            self._precondition_dihedral(align_connector, to_connector)

        # don't need to normalize, already done by alignment rotation calculation
        normal_alignment_rotation: Rotation = alignment_rotation(
            align_connector.normal_vector,
            to_connector.normal_vector,
        )

        return align_connector.rotation_about_anchor(normal_alignment_rotation)

    def dihedral_increment_transform(
        self,
        align_connector: Connector,
        to_connector: Connector,
        dihedral_angle_increment_rad: float = 0.0,
        suppress_precondition: bool = False,
    ) -> RigidTransform:
        """
        Transformation which rotates align_connector about its bond vector so the
        angle between the Connectors' dihedral planes changes by the prescribed amount.
        Angle is measured in radians (by default, assigned 0.0) and is taken
        FROM the normal of to_connector TO the normal of align_connector
        """
        if not suppress_precondition:
            self._precondition_dihedral(align_connector, to_connector)

        # DEV: purposely NOT using align_connector-only check, since we REQUIRE
        # antialignment for dihedral assignment to be valid (stronger precondition)
        dihedral_increment_rotation: Rotation = Rotation.from_rotvec(
            dihedral_angle_increment_rad * -to_connector.unit_bond_vector
            # dihedral_angle_increment_rad * align_connector.unit_bond_vector
        )

        return align_connector.rotation_about_anchor(dihedral_increment_rotation)

    def dihedral_assignment_transform(
        self,
        align_connector: Connector,
        to_connector: Connector,
        dihedral_angle_rad: float = 0.0,
    ) -> RigidTransform:
        """
        Transformation which rotates align_connector about its bond vector so the
        angle between the dihedral planes of the Connectors subtends the chosen angle.
        Angle is measured in radians (by default, assigned 0.0) and is taken
        FROM the normal of to_connector TO the normal of align_connector
        """
        # DEV: ALWAYS validate dihedral preconditions, suppress on sub-operations
        self._precondition_dihedral(align_connector, to_connector)

        dihedral_tare_transform: RigidTransform = self.dihedral_taring_transform(
            align_connector,
            to_connector,
            suppress_precondition=True,  # checked just prior
        )
        dihedral_increment_transform: RigidTransform = (
            self.dihedral_increment_transform(
                align_connector,
                to_connector,
                dihedral_angle_rad,
                suppress_precondition=True,  # checked just prior
            )
        )

        return dihedral_increment_transform * dihedral_tare_transform

    # Application of dihedral rotations
    def assign_dihedral(
        self,
        align_connector: Connector,
        to_connector: Connector,
        dihedral_angle_rad: float = 0.0,
    ) -> None:
        """
        Set the dihedral angle between this Connector and
        another Connector by rigidly transforming this Connector
        """
        LOGGER.info(
            f"Setting dihedral angle between Connectors {align_connector.label} "
            f"and {to_connector.label} to {dihedral_angle_rad} radians"
        )
        align_connector.rigidly_transform(
            transformation=self.dihedral_assignment_transform(
                align_connector=align_connector,
                to_connector=to_connector,
                dihedral_angle_rad=dihedral_angle_rad,
            )
        )

    def increment_dihedral(
        self,
        align_connector: Connector,
        to_connector: Connector,
        dihedral_angle_increment_rad: float = 0.0,
    ) -> None:
        """
        Set the dihedral angle between this Connector and
        another Connector by rigidly transforming this Connector
        """
        LOGGER.info(
            f"incrementing dihedral angle between Connectors {align_connector.label} "
            f"and {to_connector.label} to {dihedral_angle_increment_rad} radians"
        )
        align_connector.rigidly_transform(
            transformation=self.dihedral_increment_transform(
                align_connector=align_connector,
                to_connector=to_connector,
                dihedral_angle_increment_rad=dihedral_angle_increment_rad,
            )
        )


class ConnectorAntialignmentStrategy(ABC):
    """
    Defines interface for antialigning one Connector with another
    I.e. Transforming one connector so that its linker is coincident to
    the other's anchor and vice versa WITHOUT modifying the to_connector
    """

    @abstractmethod
    def antialignment_transformation(
        self,
        align_connector: Connector,
        to_connector: Connector,
    ) -> RigidTransform:
        """
        A rigid transformation applied to align_connector to line it up
        with to_connector for the antialignment procedure implemented here
        """
        ...

    ## TB: very specifically NOT calling this method "match_bond_length", since that
    ## inplies a mutuality which does not occur here (only one length gets adjusted)
    ## match_bond_length is only to be used for mutual antialignments
    @abstractmethod
    def tailored_bond_length(
        self,
        align_connector: Connector,
        to_connector: Connector,
    ) -> floating[Any]:
        """
        Calculate the bond length that would need to be assigned to align_connector
        to make its linker site exactly coincident with the anchor of to_connector,
        assuming the two Connectors are antialigned
        """
        ...

    def tailor_bond_length(
        self,
        align_connector: Connector,
        to_connector: Connector,
    ) -> None:
        """
        Lengthen or shorten the anchor-to-linker distance of align_connector
        such that an antialignment transform using this ConnectorAntialignmentStrategy
        would place its linker exactly coincident with the anchor of to_connector

        In other words, ensures an antialignment transformation induces
        exact overlap, rather than just making the Connectors antiparallel
        """
        align_connector.set_bond_length(
            self.tailored_bond_length(align_connector, to_connector)
        )

    @overload
    def antialign_one_sided(
        self,
        align_connector: Connector,
        to_connector: Connector,
        *,
        defer_transform: Literal[False],
        tailor_bond_length: bool = False,
    ) -> None: ...

    @overload
    def antialign_one_sided(
        self,
        align_connector: Connector,
        to_connector: Connector,
        *,
        defer_transform: Literal[True],
        tailor_bond_length: bool = False,
    ) -> RigidTransform: ...

    def antialign_one_sided(
        self,
        align_connector: Connector,
        to_connector: Connector,
        *,
        defer_transform: bool = False,
        tailor_bond_length: bool = False,
    ) -> Optional[RigidTransform]:
        """
        Apply one-half of a complete, mutual Connector antialignment by manipulating
        align_connector to antialign at to_connector WITHOUT modifying to_connector.
        As such, to_connector is not guaranteed to be antialigned after this process.

        One-sided antialignment proceeds in a 2-step fashion:
        1. Apply a rigid transformation to bring align_connector into antialignment
        2. Match bond lengths between the two Connectors

        Any of these 2 steps are optional and can be disabled to accomodate various
        downstream coordinate alignment workflows; care is required when deciding
        when and how a caller should do so

        Parameters
        ----------
        align_connector: Connector
            The Connector being manipulated by this antialignment transform
        to_connector: Connector
            The Connector which align_connector is being antialigned to
            This Connector will NOT be adulterated in any way during this
            process,regardless of which (if any) of the 3 steps are performed
        defer_transform: bool, default False
            Flag which dictates whether to undo the rigid transformation
            applied to align_connector after bond lengths have been matched

            If True, this method will return the (non-inverted) transformation
            If False, will return None instead

            The use-case for this setting is aligning owning structures using
            Connector antialignments, i.e. to hand back the rigid transformation
            needed to move attached non-Connector parts into place while also
            making sure to not double-apply it to this Connector
        tailor_bond_length: bool, default False
            Flag which dictates whether to match the bond
            length of align_connector with that of to_connector

            Bond length is defined here as the anchor-to-linker vector norm

        Returns
        -------
        antialignment_transformation: Optional[RigidTransform]
            If defer_transform=True, returns that rigid transformation that
            WOULD HAVE BEEN applied in the first step; otherwise return None

            Useful for transforming attached bodies & avoiding a local double-transform
        """
        if tailor_bond_length:
            # TB: include logger message?
            self.tailor_bond_length(
                align_connector=align_connector,
                to_connector=to_connector,
            )

        transformation = self.antialignment_transformation(
            align_connector, to_connector=to_connector
        )

        if defer_transform:
            return transformation
        align_connector.rigidly_transform(transformation)  # implicit else + None return

    def antialigned_one_sided(
        self,
        align_connector: Connector,
        to_connector: Connector,
        tailor_bond_length: bool = False,
    ) -> Connector:
        """
        Return a copy of align_connector which is antialigned with to_connector
        WITHOUT modifying either align_connector or to_connector

        Non in-place version of self.antialign_one_sided()
        """
        align_connector_new = align_connector.copy()
        self.antialign_one_sided(
            align_connector_new,
            to_connector=to_connector,
            defer_transform=False,  # copy sidesteps worry about moving original
            tailor_bond_length=tailor_bond_length,
        )
        return align_connector_new

    @overload
    def antialign_mutually(
        self,
        align_connector: Connector,
        to_connector: Connector,
        *,
        defer_transform: Literal[False],
        match_bond_length: bool = True,
        dihedral_angle_rad: Optional[float] = None,
        alignment_tolerance: float = 1e-6,
    ) -> None: ...

    @overload
    def antialign_mutually(
        self,
        align_connector: Connector,
        to_connector: Connector,
        *,
        defer_transform: Literal[True],
        match_bond_length: bool = True,
        dihedral_angle_rad: Optional[float] = None,
        alignment_tolerance: float = 1e-6,
    ) -> tuple[RigidTransform, RigidTransform]: ...

    def antialign_mutually(
        self,
        align_connector: Connector,
        to_connector: Connector,
        *,
        defer_transform: bool = False,
        match_bond_length: bool = True,
        dihedral_angle_rad: Optional[float] = None,
        alignment_tolerance: float = 1e-6,
    ) -> Optional[tuple[RigidTransform, RigidTransform]]:
        """
        Antialign each connector in turn, accommodating asymmetric strategies.

        If a dihedral angle is provided, will also rotate
        align_connector along the mutual bond axis to that angle

        Parameters
        ----------
        align_connector: Connector
            Connector which is first one-sidedly antialigned to the second
        to_connector: Connector
            Connector which is initially alaigned to, and which is then antialigned
            one-sidedly to the first Connector after the first is antialigned
        defer_transform: bool=False
            Whether to undo both rigid transformations after the pair has been
            aligned and return them in connector order. Bond length adjustments
            are retained.

            If True, will suppress dihedral angle assignment, EVEN if an angle is given
        dihedral_angle_rad: Optional[float], default None
            An optional dihedral angle in radians which, if supplied, sets the
            dihedral angle between the pair of Connectors

            Dihedral angle is defined as the angle betwwen Connector normal
            vectors IFF the two bond vectors are antialigned

            If not supplied, performs no dihedral rotation
        alignment_tolerance : float, default 1e-6
            The maximum anchor-to-linker distance error to allow
            and still consider the two Connectors antialigned

            Only needed if dihedral transformation is applied

        Returns
        -------
        antialignment_transformations: Optional[tuple[RigidTransform, RigidTransform]]
            If defer_transform=True, returns that rigid transformations that
            WOULD HAVE BEEN applied to align_connector and to_connector, in that order

            Useful for transforming attached bodies & avoiding a local double-transform
        """
        # TB: may be more robust to do the "reverse" antalignment first (i.e. match
        # to_connector to align_connector). Skipping to avoid downstream breaks for now
        if defer_transform:
            ## make transformed copies of either Connector
            align_connector_moved: Connector = align_connector.copy()
            to_connector_moved: Connector = to_connector.copy()
            self.antialign_mutually(
                align_connector=align_connector_moved,
                to_connector=to_connector_moved,
                defer_transform=False,
                match_bond_length=match_bond_length,
                dihedral_angle_rad=None,  # to be applied later, if applicable
                alignment_tolerance=alignment_tolerance,
            )

            ## calculate transforms, with appropriate Connectors as targets
            align_connector_transform: RigidTransform = self.antialign_one_sided(
                align_connector,
                to_connector=to_connector,
                tailor_bond_length=match_bond_length,
                defer_transform=True,
            )

            to_connector_transform: RigidTransform = self.antialign_one_sided(
                to_connector,
                to_connector=align_connector_moved,  # N.B.: target is the MOVED copy
                tailor_bond_length=match_bond_length,
                defer_transform=True,
            )

            if dihedral_angle_rad is not None:
                dihedral_rotator = ConnectorDihedralRotator(alignment_tolerance)
                dihedral_transform: RigidTransform = (
                    dihedral_rotator.dihedral_assignment_transform(
                        # use both moved version to ensure antiparallel check if passed
                        align_connector=align_connector_moved,
                        to_connector=to_connector_moved,
                        dihedral_angle_rad=dihedral_angle_rad,
                    )
                )

                align_connector_transform = (
                    dihedral_transform * align_connector_transform
                )

            return align_connector_transform, to_connector_transform

        # implicit else + None return
        self.antialign_one_sided(
            align_connector,
            to_connector=to_connector,
            tailor_bond_length=match_bond_length,
            defer_transform=False,
        )
        self.antialign_one_sided(
            to_connector,
            to_connector=align_connector,
            tailor_bond_length=match_bond_length,
            defer_transform=False,
        )

        if dihedral_angle_rad is not None:
            dihedral_rotator = ConnectorDihedralRotator(alignment_tolerance)
            dihedral_rotator.assign_dihedral(
                align_connector=align_connector,
                to_connector=to_connector,
                dihedral_angle_rad=dihedral_angle_rad,
            )

    # TODO: also add antialigned_mutually? TB - unclear if/when this is necessary


class ConnectorAntialignmentRigid(ConnectorAntialignmentStrategy):
    """
    Antialignment strategy which works purely through rigid motions, i.e.
    only translates and rotates align_connector without distorting or modifying it
    """

    def antialignment_transformation(
        self,
        align_connector: Connector,
        to_connector: Connector,
    ) -> RigidTransform:
        """
        Compute a rigid transformation which:
        1) translates align_connector so its anchor coincides with to_connector's linker
        2) rotates align_connector about its anchor so its bond vector is antiparallel
        to the span of to_connector's bond vector

        If the two Connectors have the same bond length, the anchor of align_connector
        will be coincident with the linker of the other; otherwise, the anchor will
        merely lay on the span of the to_connectors bond vector
        """
        bond_antialignment: Rotation = alignment_rotation(
            align_connector.unit_bond_vector, -to_connector.unit_bond_vector
        )

        # order of application reads bottom-to-top (rightmost operator acts first)
        return (
            RigidTransform.from_translation(to_connector.linker.position)
            * RigidTransform.from_rotation(bond_antialignment)
            * RigidTransform.from_translation(-align_connector.anchor.position)
        )

    def tailored_bond_length(
        self,
        align_connector: Connector,
        to_connector: Connector,
    ) -> floating[Any]:
        """Set bond length of align_connector to that of to_connector"""
        return to_connector.bond_length


class ConnectorAntialignmentBallistic(ConnectorAntialignmentStrategy):
    """
    Antialignment strategy which points-and-aims at to-connector
    without requiring any rigid motion of adjoining bodies

    Called "ballistic" because the action (especially when matching bond length)
    resembles align_connector aiming and then "shooting" its linker at to_connector
    """

    def antialignment_transformation(
        self,
        align_connector: Connector,
        to_connector: Connector,
    ) -> RigidTransform:
        """
        Compute a rigid transformation which aligns a pair of Connectors by turning
        the bond vector of align_connector to face the linker point of to_connector
        The anchor positions of either Connector will be unaffected
        """
        antialign_rotation: Rotation = alignment_rotation(
            align_connector.bond_vector,
            to_connector.anchor.position - align_connector.anchor.position,
        )

        return align_connector.rotation_about_anchor(antialign_rotation)

    def tailored_bond_length(
        self,
        align_connector: Connector,
        to_connector: Connector,
    ) -> floating[Any]:
        """
        Set align_connector's bond length to be the distance
        from its anchor to the anchor of to_connector
        """
        return norm(to_connector.anchor.position - align_connector.anchor.position)
