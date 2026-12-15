"""Role predicates and level-by-level validation of SAAMR-like Primitive hierarchies"""

from typing import Callable

from ...mupr.primitives.primitive import Primitive
from ...mupr.primitives.roles import PrimitiveRole
from ...mupr.primitives.predicates import is_atom

# GG: FLAG:DEV the strategy here is to have
# a single function validate a SAAMR-like MuPT heirarchy
# a produce flattened consumable mappings from it

#region Role predicates
# GG: kept here while SAAMR handling is interface-only
# can transfer to mupr.predicates later
def has_role_factory(role: PrimitiveRole) -> Callable[[Primitive], bool]:
    """Create predicates for whether a Primitive has a given role"""
    def has_role(prim: Primitive) -> bool:
        return prim.role == role.value
    return has_role

is_universe = has_role_factory(PrimitiveRole.UNIVERSE)
is_segment = has_role_factory(PrimitiveRole.SEGMENT)
is_residue = has_role_factory(PrimitiveRole.RESIDUE)
is_particle = has_role_factory(PrimitiveRole.PARTICLE)

#region Role definitions
SAAMR_ROLES: tuple[PrimitiveRole, ...] = (
    PrimitiveRole.UNIVERSE,
    PrimitiveRole.SEGMENT,
    PrimitiveRole.RESIDUE,
    PrimitiveRole.PARTICLE,
)
_SAAMR_ROLE_VALUES: frozenset[str] = frozenset(role.value for role in SAAMR_ROLES)

#region Helpers
def _has_saamr_role(prim: Primitive) -> bool:
    """Whether a Primitive has one of the SAAMR roles (Primitives with any other role are transparent)"""
    return prim.role in _SAAMR_ROLE_VALUES

def _first_below(prim: Primitive) -> list[Primitive]:
    """
    The first Primitive along each branch below `prim` which has a SAAMR role or is a leaf,
    in hierarchy (pre-)order; i.e. the Primitives whose nearest SAAMR-role ancestor is `prim`
    """
    # N.B.: depth-first with pruning (unlike primoprogenitors, which is breadth-first), so that
    # Primitives found at different depths (e.g. some residues inside blocks, some not) keep hierarchy order
    found: list[Primitive] = []
    stack = list(reversed(prim.children))
    while stack:
        node = stack.pop()
        if _has_saamr_role(node) or node.is_leaf:
            found.append(node)  # N.B.: pruned, i.e. not searched below
        else:
            stack.extend(reversed(node.children))
    return found

def _describe(prim: Primitive) -> str:
    """Name a Primitive found by `_first_below` in an error message"""
    # N.B.: _first_below only stops at SAAMR-role Primitives or leaves, so anything else is an unassigned leaf
    kind = prim.role.upper() if _has_saamr_role(prim) else "unassigned leaf"
    return f"{kind} '{prim.label}'"

def _check_level(parent: Primitive, below: list[Primitive], expected: PrimitiveRole) -> None:
    """Check the Primitives directly below `parent` (see `_first_below`) all have the expected role"""
    if not below:
        raise ValueError(f"{_describe(parent)} contains no {expected.name} Primitives")
    for prim in below:
        if prim.role != expected.value:
            raise ValueError(f"{_describe(parent)} contains {_describe(prim)} where a {expected.name} was expected")


#region Main

# GG: the main traversal function that validates
# a SAAMR-like root and returns its levels for iteration
def traverse_and_validate_saamr_levels(
    root: Primitive,
) -> tuple[list[Primitive], dict[Primitive, list[Primitive]], dict[Primitive, list[Primitive]]]:
    """
    Validate a SAAMR-like hierarchy and return its levels: the segments, the residues
    of each segment, and the atoms of each residue, in hierarchy (depth-first) order

    A hierarchy is SAAMR-like if:
    1) every SAAMR-role Primitive's nearest SAAMR-role ancestor has the role just before its own,
       in UNIVERSE -> SEGMENT -> RESIDUE -> PARTICLE (and the root, which has none, is the UNIVERSE)
    2) every leaf is an atom with the PARTICLE role
    Primitives with any other role are transparent, so grouping levels (e.g. blocks) may sit between
    any of the SAAMR roles

    N.B.: "SAAMR-like" since this is looser than strict SAAMR (exactly universe -> segment
    -> residue -> particle, with every atom at depth 3; see `has_strict_SAAMR_depth`)

    The hierarchy is checked one level at a time (the root, then segments, residues, and atoms),
    so the error raised is from the highest level broken

    Parameters
    ----------
    root : Primitive
        The root of the hierarchy, which must have the UNIVERSE role

    Returns
    -------
    segments : list[Primitive]
        The segments, in hierarchy order
    residues_of : dict[Primitive, list[Primitive]]
        The residues of each segment, in hierarchy order
    atoms_of : dict[Primitive, list[Primitive]]
        The atoms of each residue, in hierarchy order

    Raises
    ------
    ValueError
        If the hierarchy is not SAAMR-like
    """
    ## 0) the root
    if root.role != PrimitiveRole.UNIVERSE.value:
        raise ValueError(
            "Root Primitive must have role=PrimitiveRole.UNIVERSE. "
            "Assign roles via assign_SAAMR_roles() or set them manually."
        )

    # GG: peel the hierarchy one level at a time and check each level;
    # starts each where the last stopped so every Primitive is visited once

    ## 1) peel segments
    segments = _first_below(root)
    _check_level(root, segments, PrimitiveRole.SEGMENT)

    ## 2) peel residues
    residues_of: dict[Primitive, list[Primitive]] = {}
    for segment in segments:
        residues_of[segment] = _first_below(segment)
        _check_level(segment, residues_of[segment], PrimitiveRole.RESIDUE)

    ## 3) peel atoms
    atoms_of: dict[Primitive, list[Primitive]] = {}
    for residues in residues_of.values():
        for residue in residues:
            atoms_of[residue] = _first_below(residue)
            _check_level(residue, atoms_of[residue], PrimitiveRole.PARTICLE)

            # also validate every particle is an atom
            for atom in atoms_of[residue]:
                # N.B.: atoms are always leaves, so this also rules out PARTICLE-role Primitives with children
                if not is_atom(atom):
                    raise ValueError(f"{_describe(atom)} is not an atom; PARTICLE-role Primitives must be atoms")

    return segments, residues_of, atoms_of


def is_saamr_role_hierarchy(root: Primitive) -> bool:
    """Whether a Primitive hierarchy is SAAMR-like; see `traverse_and_validate_saamr_levels`"""
    try:
        traverse_and_validate_saamr_levels(root)
    except ValueError:
        return False
    return True

def has_saamr_roles(root: Primitive) -> bool:
    """
    Whether any Primitive in a hierarchy (the root included) has a SAAMR role, valid or not;
    i.e. whether the hierarchy carries any SAAMR information at all
    """
    return any(_has_saamr_role(prim) for prim in (root, *root.descendants))

