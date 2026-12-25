"""Unit tests for rigid rotation calculations"""

import pytest
from typing import Optional

import numpy as np
from numpy.random import Generator as RNGenerator
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from mupt.geometry.arraytypes import Vector3
from mupt.geometry.measure import normalized
from mupt.geometry.transforms.rigid.rotations import alignment_rotation
from mupt.geometry.coordinates.directions import (
    random_unit_vector,
    random_orthogonal_vector,
)


# fixtures and helper functions
RNG: RNGenerator = np.random.default_rng(seed=5772156649)


def random_orthogonal_unit_vectors(
    rng: Optional[RNGenerator] = None,
) -> tuple[Vector3, Vector3]:
    """A uniformly-random pair of unit-length vectors which are mutually orthogonal"""
    vector = random_unit_vector(rng=rng)
    ortho = random_orthogonal_vector(vector, normalized=True, rng=rng)

    return vector, ortho


# tests proper
@pytest.mark.parametrize(
    "moved_vector,onto_vector",
    [
        (np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])),
        (random_unit_vector(rng=RNG), random_unit_vector(rng=RNG)),
        # test scaling-invariance
        (random_unit_vector(rng=RNG), 5.0 * random_unit_vector(rng=RNG)),
        random_orthogonal_unit_vectors(rng=RNG),
    ],
)
def test_alignment_rotation_aligns_vectors(
    moved_vector: Vector3,
    onto_vector: Vector3,
) -> None:
    """
    Test that applying an antialignment rotation actually
    aligns moved_vector onto the positive span of onto_vector
    """
    rotation: Rotation = alignment_rotation(moved_vector, onto_vector)
    moved_vector_rotated: Vector3 = rotation.apply(moved_vector)

    assert_allclose(
        normalized(onto_vector),
        normalized(moved_vector_rotated),
    )


@pytest.mark.parametrize(
    "moved_vector,onto_vector,rotation_expected",
    [
        (np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]), Rotation.identity()),
        (
            np.array([1.0, 2.0, 3.0]),
            3.0 * np.array([1.0, 2.0, 3.0]),
            Rotation.identity(),
        ),
        (
            np.array([1.0, 1.0, 0.0]),
            np.array([-1.0, -1.0, np.sqrt(2.0)]),
            Rotation.from_rotvec(
                3 / 4 * np.pi * 1 / np.sqrt(2.0) * np.array([1.0, -1.0, 0.0])
            ),
        ),
        (
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, -1.0]),
            Rotation.from_rotvec(1 / 2 * np.pi * np.array([-1.0, 0.0, 0.0])),
        ),
    ],
)
def test_alignment_rotation_produces_expected_transform(
    moved_vector: Vector3,
    onto_vector: Vector3,
    rotation_expected: Rotation,
) -> None:
    """Test that the expected minimal-rotation transform is calculated"""
    rotation_actual: Rotation = alignment_rotation(moved_vector, onto_vector)

    assert_allclose(
        rotation_actual.as_matrix(), rotation_expected.as_matrix(), atol=1e-12
    )


def test_antiparallel_degenerate_edge_case() -> None:
    """
    Check that antiparallel vector discontinuity in the
    manifold of alignment rotations is handled gracefully
    """
    onto_vector = np.array([1.0, 2.0, 3.0])
    moved_vector = -onto_vector

    _rotation = alignment_rotation(moved_vector, onto_vector)
