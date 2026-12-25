"""
Utilities for handling proper rotations, i.e.
elements of the special orthogonal group SO(3)
"""

import numpy as np
from scipy.spatial.transform import Rotation

from ..linear import reflector, rejector, orthogonalizer
from ...arraytypes import Vector3
from ...measure import normalized

from ...coordinates.basis import is_orthogonal


class ImproperRotationError(ValueError):
    """
    Raised when a rotation transformation which is expected
    to be an element of SO(3) has non-unit determinant
    """

    ...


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
    antiparallel_tolerance: float = 1e-9,
) -> Rotation:
    """
    Compute a rotation which turns moved_vector
    parallel to the positive span of onto_vector

    Implemented as a composition of 2 Householder reflections to avoid any
    explicit angle calculations while preserving the handedness of the space (det = 1.0)
    The rotation is H(onto_vector) @ H(bisector), where bisector a vector that
    lies directly between moved_vector and onto_vector along the minimal-angle rotation.

    In the special case that both vectors are exactly antiparallel (i.e. related
    by a negative scalar), choice of bisector is ambiguous and the largest-norm
    component of the orthogonal project matrix is chosen for numerical stability

    Parameters
    ----------
    moved_vector: Vector3
        The vector to be rotated
        The resulting rotation, when applied to this vector,
        will place it parallel to the positive span of onto_vector
    onto_vector: Vector3
        The vector being rotated onto
    antiparallel_tolerance : float, default 1e-9
        The maximum threshold for bisector length below which it is considered 0
        This governs when the maximum-component bisector fallback is triggered
    """
    if np.allclose(moved_vector, onto_vector):  # special case to avoid numerical errors
        return Rotation.identity()

    # only need bisector ∝ mean of equal-length projections, so sum works just as well
    # key property: reflecting about bisector puts moved_vector parallel to -onto_vector
    bisector = normalized(onto_vector) + normalized(moved_vector)
    if np.dot(bisector, bisector) < antiparallel_tolerance**2:
        # when moved_vector and onto_vector are antiparallel, the above sum construction
        # gives the zero vector bisector, which isn't a valid reflection plane normal.
        # Must instead choose bisector arbitarily from mutual orthogonal subspace

        # this fallback takes the largest orthogonal vector (via Gram-Schmidt), making
        # the first reflection leave moved_vector in place while reversing handedness
        # since the rejector is symmetric and idempotent (R**2 = R), each matrix element
        # equals the dot product of columns at its indices, so norms**2 are on diagonal
        orthogonal_projection = rejector(moved_vector)
        max_norm_column_idx = np.argmax(np.diag(orthogonal_projection))
        bisector = normalized(orthogonal_projection[:, max_norm_column_idx])

    # reflector already normalized, so don't need to re-normalize when passing here
    rotation_matrix = reflector(onto_vector) @ reflector(bisector)
    if not is_orthogonal(rotation_matrix):
        raise ImproperRotationError("Calculated alignment is not a proper rotation")

    return Rotation.from_matrix(rotation_matrix)
