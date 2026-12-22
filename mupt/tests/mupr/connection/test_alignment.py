"""Unit tests for Connector bond antialignment protocols"""

import pytest

import numpy as np
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation, RigidTransform

from . import randomly_placed_connector
from mupt.geometry.measure import compare_optional_positions
from mupt.geometry.coordinates.directions import random_unit_vector, random_tangent

from mupt.mupr.connection.connectors import AttachmentPoint, Connector
from mupt.mupr.connection.exceptions import ConnectorAntialignmentError
from mupt.mupr.connection.alignment import (
    ConnectorDihedralRotator,
    ConnectorAntialignmentStrategy,
    ConnectorAntialignmentRigid,
    ConnectorAntialignmentBallistic,
)


@pytest.fixture(scope="module")
def rng() -> np.random.Generator:
    """Seeded random number shared among tests here"""
    return np.random.default_rng(seed=5772)


def example_dihedral_angles() -> tuple[float, ...]:
    """Collection of deihdral angles for testing various parts of precision range"""
    return (
        0.0,
        1e-12,
        1e-6,
        2 * np.pi / 1_000,
        np.pi / 6,
        np.pi / 4,
        1.0,
        np.pi / 3,
        np.pi / 2,
        np.pi,
        np.pi + 1e-6,
        np.pi - 1e-6,
        2.0,
        2 / 3 * np.pi,
        3 / 2 * np.pi,
        2 * np.pi - 1e-6,
    )


def connector_pair_control() -> tuple[Connector, Connector]:
    """
    A pair of Connectors which are neither antiparallel nor antialigned
    Serves as a negative control for alignment check methods
    """
    conn_a: Connector = randomly_placed_connector()

    conn_b: Connector = (
        conn_a.copy()
    )  # common anchor precludes either type of alignment
    # arbitrary angle range, just have to be some epsilon away from 0.0 or pi (mod 2*pi)
    angle: float = np.random.uniform(1 / 4 * np.pi, 3 / 4 * np.pi)
    rotation_axis = random_unit_vector(3)
    conn_b.rotation_about_anchor(Rotation.from_rotvec(angle * rotation_axis))

    return conn_b, conn_b


def connector_pair_antiparallel_first_only() -> tuple[Connector, Connector]:
    """
    A pair of Connectors of which the first is
    antiparallel to the second, but NOT vice versa
    """
    conn_a = Connector(
        AttachmentPoint(position=np.array([0.0, 0.0, 0.0])),
        AttachmentPoint(position=np.array([1.0, 0.0, 0.0])),
    )

    conn_b = Connector(
        AttachmentPoint(position=np.array([2.0, 0.0, 0.0])),
        AttachmentPoint(position=np.array([2.0, 0.0, 1.0])),
    )

    return conn_a, conn_b


def connector_pair_antiparallel_mutual() -> tuple[Connector, Connector]:
    """
    A pair of Connectors which are antiparallel only, i.e. the bond
    vector of one points to the anchor of the other and vice versa

    Weaker requirement than being antialigned (which this pair is not)
    since the bond lengths of the Connectors may differ
    """
    conn_a = Connector(
        AttachmentPoint(position=np.array([0.0, 0.0, 0.0])),
        AttachmentPoint(position=np.array([2.0, 2.0, 2.0])),
    )
    # DEV: use RNG fixture here? (how exactly, since used for parametrize?)
    conn_a.set_bond_length(np.random.uniform(0.0, 1.0))

    conn_b = Connector(
        AttachmentPoint(position=np.array([2.0, 2.0, 2.0])),
        AttachmentPoint(position=np.array([0.0, 0.0, 0.0])),
    )
    conn_b.set_bond_length(conn_a.bond_length + 1.0)  # additive shift has no fixed pts

    return conn_a, conn_b


def connector_pair_antialigned() -> tuple[Connector, Connector]:
    """
    A pair of Connectors which are antialigned, i.e. the anchor
    of one overlaps the linker of the other and vice versa

    A fortiori, these Connectors are also antiparallel
    """
    conn_a = Connector(
        AttachmentPoint(position=np.array([0.0, 0.0, 0.0])),
        AttachmentPoint(position=np.array([1.0, 1.0, 1.0])),
    )
    conn_b = Connector(
        AttachmentPoint(position=np.array([1.0, 1.0, 1.0])),
        AttachmentPoint(position=np.array([0.0, 0.0, 0.0])),
    )

    return conn_a, conn_b


## Tests proper
@pytest.mark.parametrize(
    "align_connector,to_connector,antialigned_expected",
    [
        (*connector_pair_control(), False),
        (*connector_pair_antiparallel_first_only(), True),
        (*connector_pair_antiparallel_first_only()[::-1], False),
        (*connector_pair_antiparallel_mutual(), True),
        (*connector_pair_antialigned(), True),
    ],
)
def test_is_antiparallel(
    align_connector: Connector,
    to_connector: Connector,
    antialigned_expected: bool,
    # tolerance: float,
) -> None:
    """
    Test that antiparallel check correctly
    identifies Conectors which point at one another
    """
    assert align_connector.is_antiparallel(to_connector) is antialigned_expected


@pytest.mark.parametrize(
    "align_connector,to_connector,antialigned_expected",
    [
        (*connector_pair_control(), False),
        (*connector_pair_antiparallel_first_only(), False),
        (*connector_pair_antiparallel_first_only()[::-1], False),
        (*connector_pair_antiparallel_mutual(), False),
        (*connector_pair_antialigned(), True),
    ],
)
def test_is_antialigned(
    align_connector: Connector,
    to_connector: Connector,
    antialigned_expected: bool,
    # tolerance: float,
) -> None:
    """
    Test that antialignment check correctly
    identifies Conectors whose sites overlap
    """
    assert align_connector.is_antialigned(to_connector) is antialigned_expected


@pytest.mark.parametrize(
    "perturbation,tolerance,expected_antialigned",
    [
        (0.0, 1e-6, True),
        (0.0, 1e-12, True),
        (1e-6, 1e-12, False),
        (1e-6, 1e-5, True),
        (1e-12, 1e-6, True),
        (1e-1, 1e0, True),
        (1e-2, 1e2, True),
        (1e2, 1e-2, False),
        # DEV: comparison exactly ON the surface of an
        # epsilon ball is dicey; result is essentially random
        (1e-6 - 1e-8, 1e-6 + 1e-8, True),
        (1e-6 + 1e-8, 1e-6 - 1e-8, False),
    ],
)
def test_is_antialigned_tolerance(
    perturbation: float,
    tolerance: float,
    expected_antialigned: bool,
    rng: np.random.Generator,
) -> None:
    """
    Test that antialignment check correctly identifies
    or rejects antialigned Connectors to within tolerance
    """
    conn = randomly_placed_connector(0, 1)
    conn_counter = conn.counterpart()
    conn_counter.anchor.position += perturbation * random_unit_vector(rng=rng)

    assert conn.is_antialigned(conn_counter, within=tolerance) == expected_antialigned


@pytest.mark.parametrize(
    "dihedral_rotator", [ConnectorDihedralRotator(posing_tolerance=1e-6)]
)
class TestDihedralRotation:
    """
    Tests for the preconditions, calculation, and application of dihedral
    angle rotations about the ConnectorDihedralRotator is expected to implement
    """

    # TODO: test spearate parts of precondition
    def test_dihedral_guard_missing_dihedral_planes(
        self, dihedral_rotator: ConnectorDihedralRotator
    ) -> None:
        """
        Test that the dihedral precondition method catches pairs of
        Connectors in which one of both do not have a defined tangent
        vector (and by extension, dihedral plane orientation)
        """
        conn_a = Connector()
        conn_b = Connector()

        with pytest.raises(
            ConnectorAntialignmentError,
            match="undefined dihedral planes",
        ):
            dihedral_rotator._precondition_dihedral(conn_a, conn_b)

    def test_dihedral_guard_non_antialigned(
        self, dihedral_rotator: ConnectorDihedralRotator
    ) -> None:
        """
        Test that the dihedral precondition method catches pairs of Connectors
        which have not been antialigned (i.e. anchors and linkers don't overlap)
        """
        conn_a = Connector(
            anchor=AttachmentPoint({0}, position=np.array([0.0, 0.0, 0.0])),
            linker=AttachmentPoint({1}, position=np.array([0.0, 2.0, 0.0])),
        )  # need to have valid tangents defined, but bond vectors non-antialigned
        conn_a.tangent_vector = np.array([0.0, 0.0, 3.0])

        conn_b = Connector(
            anchor=AttachmentPoint({1}, position=np.array([1.0, 0.0, 0.0])),
            linker=AttachmentPoint({0}, position=np.array([1.0, 0.0, 1.0])),
        )  # need to have valid tangents defined, but bond vectors non-antialigned
        conn_b.tangent_vector = np.array([-3.0, 0.0, 0.0])

        with pytest.raises(
            ConnectorAntialignmentError,
            match="non-antiparallel Connectors",
        ):
            dihedral_rotator._precondition_dihedral(conn_a, conn_b)

    def test_dihedral_taring(
        self,
        dihedral_rotator: ConnectorDihedralRotator,
    ) -> None:
        """Test that taring dihedral angle does in fact result in 0.0 measured angle"""
        conn_a: Connector = randomly_placed_connector(assign_tangent=True)
        conn_b: Connector = conn_a.counterpart()

        transform = dihedral_rotator.dihedral_taring_transform(
            conn_b,
            to_connector=conn_a,
            _suppress_precondition=False,
        )

        conn_b.rigidly_transform(transform)
        assert_allclose(
            1.0,  # = cos(0.0)
            np.dot(conn_a.unit_normal_vector, conn_b.unit_normal_vector),
            atol=1e-12,  # DEV: this epsilon may need adjustment
        )

    def test_dihedral_taring_with_opposite_normals(
        self, dihedral_rotator: ConnectorDihedralRotator
    ) -> None:
        """A half-turn about the bond axis tares exactly opposite normals."""
        conn_a = Connector(
            anchor=AttachmentPoint(position=np.array([1.0, 2.0, 3.0])),
            linker=AttachmentPoint(position=np.array([1.0, 2.0, 4.0])),
        )
        conn_a.tangent_vector = np.array([1.0, 0.0, 0.0])
        conn_b = conn_a.counterpart()
        conn_b.tangent_vector = conn_a.tangent_vector
        assert conn_b.is_antialigned(conn_a)
        assert_allclose(conn_b.unit_normal_vector, -conn_a.unit_normal_vector)

        transform = dihedral_rotator.dihedral_taring_transform(conn_b, conn_a)
        conn_b.rigidly_transform(transform)

        assert conn_b.is_antialigned(conn_a)
        assert_allclose(
            conn_b.unit_normal_vector, conn_a.unit_normal_vector, atol=1e-12
        )

    @pytest.mark.parametrize("dihedral_angle_increment_rad", example_dihedral_angles())
    def test_dihedral_increment(
        self,
        dihedral_rotator: ConnectorDihedralRotator,
        dihedral_angle_increment_rad: float,
    ) -> None:
        """
        Test that antialigned Connectors can have their dihedral angles
        incremented by a desired amount while remaining antialigned
        """
        conn_a: Connector = randomly_placed_connector(assign_tangent=True)
        conn_b: Connector = conn_a.counterpart()
        conn_b.tangent_vector = random_tangent(conn_b.bond_vector)

        conn_b_normal_init = conn_b.unit_normal_vector[:]
        dihedral_rotator.increment_dihedral(
            align_connector=conn_b,
            to_connector=conn_a,
            dihedral_angle_increment_rad=dihedral_angle_increment_rad,
        )
        conn_b_normal_final = conn_b.unit_normal_vector[:]

        assert conn_a.is_antialigned(conn_b)
        assert_allclose(
            np.dot(conn_b_normal_final, conn_b_normal_init),
            np.cos(dihedral_angle_increment_rad),
            atol=1e-12,
        )


@pytest.mark.parametrize(
    "alignment",
    [
        ConnectorAntialignmentRigid(),
        ConnectorAntialignmentBallistic(),
    ],
)
class TestAntialignment:
    """
    Tests for the antialignment calculation and application methods
    each ConnectorAntialignmentStrategy is expected to implement
    """

    def test_posing_one_sided(self, alignment: ConnectorAntialignmentStrategy) -> None:
        """
        Test that one-sided posing (i.e. WITHOUT bond length matching)
        causes the bond_vector of align_connector to point from its anchor
        to the anchor of to_connector (but not necessarily the other way around)

        More precisely, check the align_connectors bond vector lies on
        the span of the vector difference between the two anchor sites
        """
        conn_a: Connector = randomly_placed_connector(0, 1)
        conn_b: Connector = randomly_placed_connector(1, 0)

        alignment.pose_one_sided(conn_b, to_connector=conn_a)
        assert conn_b.is_antiparallel(conn_a)

    def test_antialignment_one_sided(
        self, alignment: ConnectorAntialignmentStrategy
    ) -> None:
        """
        Test that one-sided antialignment (i.e. WITH bond matching) causes the bond
        vector of align_connector to point at the anchor of to_connector AND the
        linker of align_connector to be coincident with the anchor of to_connector
        """
        conn_a: Connector = randomly_placed_connector(0, 1)
        conn_b: Connector = randomly_placed_connector(1, 0)

        alignment.antialign_one_sided(conn_b, to_connector=conn_a)

        assert compare_optional_positions(
            conn_b.linker.position,
            conn_a.anchor.position,
        )

    def test_antialignment_one_sided_with_deferred_transform(
        self,
        alignment: ConnectorAntialignmentStrategy,
    ) -> None:
        """
        Test that rolling back transforms during antialignment
        leaves to_connector unaffected and instead returns a
        rigid transformation which would induce antialignment
        """
        # align (b, t, n) with unit vectors in canonical Cartesian basis
        conn_a = Connector(
            anchor=AttachmentPoint(position=np.array([0.0, 0.0, 0.0])),
            linker=AttachmentPoint(position=np.array([1.0, 0.0, 0.0])),
        )
        conn_a.set_tangent_from_coplanar_point(np.array([0.0, 1.0, 0.0]))

        # relative to conn_a:
        # * rotate pi/2 rad about z-axis
        # * translate -2 units along the y-axis
        conn_b = Connector(
            anchor=AttachmentPoint(position=np.array([-2.0, 0.0, 0.0])),
            linker=AttachmentPoint(position=np.array([-2.0, 1.0, 0.0])),
        )
        conn_b.set_tangent_from_coplanar_point(np.array([-3.0, 0.0, 0.0]))

        # DEV: decided here, rather than being passed in as arg,
        # to avoid mark.parametrize duplication relative to the classwide `alignment`
        if isinstance(alignment, ConnectorAntialignmentRigid):
            # steps listed in reverse of application order (recall that's right-to-left)
            # 1) slide along x-axis +2 units to get conn_b anchor to origin
            # 2) rotate one more quarter turn to get bond vectors antiparallel
            # 3) translate 1 more unit along x to antialign linker (1 unit from anchor)
            transform_expected = (
                RigidTransform.from_translation(np.array([1.0, 0.0, 0.0]))
                * RigidTransform.from_rotation(
                    Rotation.from_rotvec(np.pi / 2 * np.array([0.0, 0.0, 1.0])),
                )
                * RigidTransform.from_translation(np.array([2.0, 0.0, 0.0]))
            )
        elif isinstance(alignment, ConnectorAntialignmentBallistic):
            transform_expected = conn_b.rotation_about_anchor(
                Rotation.from_rotvec(-np.pi / 2 * np.array([0.0, 0.0, 1.0])),
            )
        else:
            raise TypeError

        conn_b_initial: Connector = conn_b.copy()
        transform_actual: RigidTransform = alignment.pose_one_sided(
            align_connector=conn_b,
            to_connector=conn_a,
            defer_transform=True,
        )

        assert transform_actual is not None
        assert_allclose(
            transform_expected.as_matrix(),
            transform_actual.as_matrix(),
            atol=1e-8,
        )
        print(conn_b_initial.bond_length)
        print(conn_b.bond_length)
        assert conn_b_initial.coincides_with(conn_b)  # test that original is unmodified

    def test_antialignment_one_sided_out_of_place(
        self, alignment: ConnectorAntialignmentStrategy
    ) -> None:
        """
        Test that out-of-place antialignment returns a transformed
        copy of a Connector without modifying the original
        """
        conn_a: Connector = randomly_placed_connector(0, 1)
        conn_b: Connector = randomly_placed_connector(1, 0)

        conn_b_initial: Connector = conn_b.copy()
        conn_b_aligned: Connector = alignment.antialigned_one_sided(
            align_connector=conn_b,
            to_connector=conn_a,
        )

        assert conn_b_initial.coincides_with(conn_b)  # test that original is unmodified
        assert_allclose(
            conn_b_aligned.linker.position,
            conn_a.anchor.position,
            atol=1e-8,
        )

    def test_antialignment_mutual(
        self, alignment: ConnectorAntialignmentStrategy
    ) -> None:
        """
        Test that mutual antialignment does indeed result in
        both Connectors being antialigned to one another
        """
        conn_a: Connector = randomly_placed_connector(0, 1)
        conn_b: Connector = randomly_placed_connector(1, 0)

        alignment.antialign_mutually(
            conn_b,
            to_connector=conn_a,
            defer_transform=False,
            match_bond_length=True,
        )

        assert conn_a.is_antialigned(conn_b)
        assert conn_b.is_antialigned(conn_a)

    def test_antialignment_mutual_with_deferred_transforms(
        self, alignment: ConnectorAntialignmentStrategy
    ) -> None:
        """
        Test that deferring and then applying a pair of
        returned transform reproduces direct mutual alignment
        """
        conn_a = Connector(
            anchor=AttachmentPoint(position=np.array([0.0, 0.0, 0.0])),
            linker=AttachmentPoint(position=np.array([0.0, 0.0, 1.0])),
        )
        conn_b = Connector(
            anchor=AttachmentPoint(position=np.array([3.0, 0.0, 0.0])),
            linker=AttachmentPoint(position=np.array([3.0, 2.0, 0.0])),
        )
        direct_a, direct_b = conn_a.copy(), conn_b.copy()
        alignment.antialign_mutually(
            direct_a,
            direct_b,
            match_bond_length=False,
            defer_transform=False,
        )
        assert direct_a.is_antiparallel(direct_b)  # bond length won't match

        transforms = alignment.antialign_mutually(
            conn_a, conn_b, match_bond_length=False, defer_transform=True
        )
        assert transforms is not None
        assert_allclose(conn_a.anchor.position, [0.0, 0.0, 0.0], atol=1e-8)
        assert_allclose(conn_b.anchor.position, [3.0, 0.0, 0.0], atol=1e-8)
        assert_allclose(conn_a.unit_bond_vector, [0.0, 0.0, 1.0], atol=1e-8)
        assert_allclose(conn_b.unit_bond_vector, [0.0, 1.0, 0.0], atol=1e-8)

        for conn, direct, transform in zip(
            (conn_a, conn_b), (direct_a, direct_b), transforms, strict=True
        ):
            assert_allclose(conn.bond_length, direct.bond_length)
            conn.rigidly_transform(transform)
            assert_allclose(conn.anchor.position, direct.anchor.position, atol=1e-8)
            assert_allclose(conn.linker.position, direct.linker.position, atol=1e-8)

    @pytest.mark.parametrize(
        "defer_transform", (False, True), ids=("in-place", "deferred")
    )
    @pytest.mark.parametrize(
        "fail_during_taring", (False, True), ids=("missing-plane", "taring-error")
    )
    def test_mutual_dihedral_failure_preserves_geometry(
        self,
        alignment: ConnectorAntialignmentStrategy,
        defer_transform: bool,
        fail_during_taring: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A dihedral error leaves both connectors at their original geometry."""
        conn_a = Connector(
            anchor=AttachmentPoint(position=np.array([0.0, 0.0, 0.0])),
            linker=AttachmentPoint(position=np.array([0.0, 0.0, 1.0])),
        )
        conn_a.tangent_vector = np.array([1.0, 0.0, 0.0])
        conn_b = Connector(
            anchor=AttachmentPoint(position=np.array([3.0, 0.0, 0.0])),
            linker=AttachmentPoint(position=np.array([3.0, 2.0, 0.0])),
        )
        expected_error = "undefined dihedral planes"
        if fail_during_taring:
            conn_b.tangent_vector = np.array([1.0, 0.0, 0.0])
            expected_error = "dihedral taring failed"

            def fail_taring(
                _rotator: ConnectorDihedralRotator,
                align_connector: Connector,
                to_connector: Connector,
                **_kwargs: bool,
            ) -> RigidTransform:
                assert align_connector.is_antiparallel(to_connector)
                raise ConnectorAntialignmentError("dihedral taring failed")

            monkeypatch.setattr(
                ConnectorDihedralRotator, "dihedral_taring_transform", fail_taring
            )

        original_a, original_b = conn_a.copy(), conn_b.copy()
        with pytest.raises(ConnectorAntialignmentError, match=expected_error):
            alignment.antialign_mutually(
                conn_a, conn_b, defer_transform=defer_transform, dihedral_angle_rad=0.0
            )

        assert conn_a.coincides_with(original_a)
        assert conn_b.coincides_with(original_b)

    @pytest.mark.parametrize("dihedral_angle_rad", example_dihedral_angles())
    def test_antialignment_with_dihedral_assignment(
        self,
        alignment: ConnectorAntialignmentStrategy,
        dihedral_angle_rad: float,
    ) -> None:
        """
        Test that antialigned Connectors can have their dihedral angles
        configured to any desired angle about the mutual bond vector span
        """
        conn_a: Connector = randomly_placed_connector(assign_tangent=True)
        conn_b: Connector = randomly_placed_connector(assign_tangent=True)

        alignment.antialign_mutually(
            conn_b,
            to_connector=conn_a,
            match_bond_length=True,
            dihedral_angle_rad=dihedral_angle_rad,
        )
        assert conn_b.is_antialigned(conn_a)

        assert_allclose(
            np.cos(dihedral_angle_rad),
            np.dot(conn_a.unit_normal_vector, conn_b.unit_normal_vector),
            atol=1e-8,  # DEV: this epsilon may need adjustment
        )

    @pytest.mark.parametrize("dihedral_angle_rad", example_dihedral_angles())
    @pytest.mark.parametrize("match_bond_length", (False, True))
    def test_antialignment_mutual_with_deferred_transforms_and_dihedral(
        self,
        alignment: ConnectorAntialignmentStrategy,
        dihedral_angle_rad: float,
        match_bond_length: bool,
    ) -> None:
        """
        Test that antialigned Connectors can have their dihedral angles
        configured in a deferred transformation
        """
        conn_a: Connector = randomly_placed_connector(assign_tangent=True)
        conn_b: Connector = randomly_placed_connector(assign_tangent=True)

        transforms: tuple[
            RigidTransform,
            RigidTransform,
        ] = alignment.antialign_mutually(
            conn_b,
            to_connector=conn_a,
            dihedral_angle_rad=dihedral_angle_rad,
            defer_transform=True,
            match_bond_length=match_bond_length,
        )
        assert transforms is not None

        transform_b, transform_a = transforms  # unpack only if certain that is non-null
        conn_a.rigidly_transform(transform_a)
        conn_b.rigidly_transform(transform_b)

        # checking only antiparallel since that holds even when match_bond_length=False
        assert conn_b.is_antiparallel(conn_a)
        assert conn_a.is_antiparallel(conn_b)

        assert_allclose(
            np.cos(dihedral_angle_rad),
            np.dot(conn_a.unit_normal_vector, conn_b.unit_normal_vector),
            atol=1e-12,  # DEV: this epsilon may need adjustment
        )
