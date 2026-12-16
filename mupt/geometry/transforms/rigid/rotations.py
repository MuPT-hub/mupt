"""
Utilities for handling proper rotations, i.e.
elements of the special orthogonal group SO(3)
"""

import numpy as np
from scipy.spatial.transform import Rotation

from ..linear import reflector, orthogonalizer
from ...arraytypes import Vector3
from ...measure import normalized

from ...coordinates.basis import is_orthogonal


def rotator(
    rotation_axis: Vector3,
    angle_rad: float = 0.0,
) -> Rotation:
    """
    NOTE: ADVISE USING Rotation.from_rotvec(normalized(rotation_axis)*angle_rad) INSTEAD

    Computes a linear transformation which, when applied to an arbitrary vector,
    rotates that vector by "angle_rad" radians around the axis
    defined by "rotation_axis" (in a right-handed coordinate system),
    as calculated by Rodrigues' rotation formula.

    Returns an orthogonal matrix which represents the rotation transformation.
    """
    (dims,) = rotation_axis.shape  # implicitly enforce 1D shape for vector
    identity_matrix = np.eye(dims, dtype=rotation_axis.dtype)
    K = orthogonalizer(rotation_axis)

    return Rotation.from_matrix(
        identity_matrix + np.sin(angle_rad) * K + (1 - np.cos(angle_rad)) * (K @ K)
    )


rodrigues = rotator


def alignment_rotation(
    moved_vector: Vector3,
    onto_vector: Vector3,
) -> Rotation:
    """
    Compute a rotation which turns moved_vector
    parallel to the positive span of onto_vector

    Implemented as a composition of 2 Householder reflections to avoid any
    explicit angle calculations while preserving the handedness of the space (det = 1.0)
    The rotation is H(onto_vector) @ H(bisector), where bisector a vector that
    lies directly between moved_vector and onto_vector along the minimal-angle rotation.

    Parameters
    ----------
    moved_vector: Vector3
        The vector to be rotated
        The resulting rotation, when applied to this vector,
        will place it parallel to the positive span of onto_vector
    onto_vector: Vector3
        The vector being rotated onto
    """
    if np.allclose(moved_vector, onto_vector):  # special case to avoid numerical errors
        return Rotation.identity()

    # T.B. Have found that reflection about bisector (mean) axis is more numerically
    # stable than about the difference axis, especially for nearly-identical vectors
    # key property: reflecting about bisector puts moved_vector parallel to -onto_vector

    # only need bisector ∝ mean of equal-length projections, so sum works just as well
    bisector = normalized(onto_vector) + normalized(moved_vector)

    # reflector already normalizes, so don't need to re-normalize when passing here
    rotation_matrix = reflector(onto_vector) @ reflector(bisector)
    assert is_orthogonal(rotation_matrix), (
        "Calculated alignment is not a proper rotation"
    )

    return Rotation.from_matrix(rotation_matrix)
