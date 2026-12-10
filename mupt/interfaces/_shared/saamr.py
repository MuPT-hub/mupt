"""
Role-based views of SAAMR (Standard All-Atom Molecular Representation) Primitive hierarchies,
i.e. universe -> segment -> residue -> particle, along with toolkit-neutral residue information
shared between interfaces

Supersedes, for Primitive, the PrimitiveLegacy-based helpers in `topology`
"""

from typing import Callable, Iterable, Iterator
from collections import Counter
from dataclasses import dataclass, field

from ...mupr.primitives.primitive import Primitive
from ...mupr.primitives.roles import PrimitiveRole
from ...mupr.primitives.predicates import is_atom
from ...mupr.primitives.simple.atomic import AtomicPrimitive
from ...trees.subselect import NodePredicate, primoprogenitors


#region Residue info
# GG: metadata keys under which residue info is stored 
# on (and read from) residue Primitives
RESIDUE_NAME_KEY: str = "residue_name"  # same key _pdb_resname reads in `topology`
RESIDUE_NUMBER_KEY: str = "residue_number"
CHAIN_ID_KEY: str = "chain_id"
MONOMER_CLASS_KEY: str = "monomer_class"

# stored on particle (atom) Primitives, not residues
# might not be needed, i.e. could just be "{element}{num}"
ATOM_NAME_KEY: str = "atom_name" 

@dataclass(frozen=True)
class ResidueInfo:
    """
    Toolkit-neutral identity of a residue; the residue-level
    fields of RDKit's AtomMonomerInfo (atom names are per-atom, so not included)

    Hashable, and equal by name, number, and chain only, so can serve directly
    as the key for grouping atoms into residues (e.g. on import)
    """
    # TODO: add an insertion_code field (compared, default ""), so residues like 52 and 52A stay
    # distinct on import; requires reading/writing it alongside the AtomMonomerInfo fields
    name: str
    number: int
    chain_id: str = ""
    monomer_class: str = field(default="", compare=False)  # describes, doesn't identify

    # GG: from_primitive and to_metadata are the only places the metadata keys are mapped to fields
    @classmethod
    def from_primitive(cls, residue: Primitive, residue_idx: int) -> "ResidueInfo":
        """
        Residue info for a residue Primitive; values stored in its metadata take priority,
        falling back to its label (name) and its index within its segment (number)

        Inverse of `to_metadata`

        Parameters
        ----------
        residue : Primitive
            The residue Primitive
        residue_idx : int
            The (1-based) index of the residue within its segment

        Returns
        -------
        info : ResidueInfo
            The residue's info
        """
        metadata = residue.metadata
        return cls(
            name=str(metadata.get(RESIDUE_NAME_KEY, residue.label)),
            number=int(metadata.get(RESIDUE_NUMBER_KEY, residue_idx)),
            chain_id=str(metadata.get(CHAIN_ID_KEY, "")),
            monomer_class=str(metadata.get(MONOMER_CLASS_KEY, "")),
        )

    def to_metadata(self) -> dict[str, str | int]:
        """
        Metadata storing this residue info on a residue Primitive; inverse of `from_primitive`

        All fields are written, including empty ones
        """
        return {
            RESIDUE_NAME_KEY: self.name,
            RESIDUE_NUMBER_KEY: self.number,
            CHAIN_ID_KEY: self.chain_id,
            MONOMER_CLASS_KEY: self.monomer_class,
        }

def atom_names_of(particles: Iterable[AtomicPrimitive]) -> dict[AtomicPrimitive, str]:
    """
    Atom names for the particles (atoms) of one residue; names stored in their metadata
    take priority, falling back to element symbol plus a count within the residue
    (e.g. "C1", "C2", "H1"), skipping any already taken by a stored name

    Parameters
    ----------
    particles : Iterable[AtomicPrimitive]
        The atomic particles of one residue, in order

    Returns
    -------
    atom_names : dict[AtomicPrimitive, str]
        The name of each particle, unique within the residue unless stored names repeat
    """
    particles = list(particles)
    taken: set[str] = {
        str(particle.metadata[ATOM_NAME_KEY])
            for particle in particles
                if ATOM_NAME_KEY in particle.metadata
    }
    counts: Counter[str] = Counter()

    atom_names: dict[AtomicPrimitive, str] = {}
    for particle in particles:
        if ATOM_NAME_KEY in particle.metadata:
            atom_names[particle] = str(particle.metadata[ATOM_NAME_KEY])
            continue

        # N.B.: count up past names already taken, so generated names never collide with stored ones
        symbol = particle.element.symbol
        while (name := f"{symbol}{counts[symbol] + 1}") in taken:
            counts[symbol] += 1
        counts[symbol] += 1
        taken.add(name)
        atom_names[particle] = name

    return atom_names


#region Index
@dataclass(frozen=True)
class SAAMRRoleTopologyIndex:
    """Role-indexed view of a SAAMR-like Primitive hierarchy"""
    segments: list[Primitive]
    residues_by_segment: dict[Primitive, list[Primitive]]
    particles_by_residue: dict[Primitive, list[AtomicPrimitive]]
    segment_of_node: dict[Primitive, Primitive]

@dataclass(frozen=True)
class SAAMRResidueRecord:
    """One residue-role Primitive, with its role-aware traversal context and residue info"""
    segment_idx: int  # from 0
    segment: Primitive
    residue_idx: int  # from 1, within the segment
    residue_global_idx: int  # from 0, across all segments
    residue: Primitive
    particles: tuple[AtomicPrimitive, ...]
    info: ResidueInfo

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

#region Role ownership
def _outermost_owners(root: Primitive, predicate: NodePredicate[Primitive]) -> dict[Primitive, Primitive]:
    """
    Map each Primitive at or below an outermost Primitive satisfying `predicate`
    (i.e. the first along its branch) to that Primitive

    For a Primitive which doesn't itself satisfy `predicate`, this is the outermost such Primitive
    enclosing it; for one which does, look up its parent instead to find any enclosing it
    """
    return {
        node: owner
        for owner in primoprogenitors(root, predicate)
            for node in (owner, *owner.descendants)
    }

def _check_saamr_roles(
    root: Primitive,
    segment_of: dict[Primitive, Primitive],
    residue_of: dict[Primitive, Primitive],
) -> None:
    """
    Check a hierarchy against the SAAMR-like rules, raising for the first rule broken,
    given the outermost segment and residue owning each Primitive (see `_outermost_owners`)

    Rules are checked in priority order, so that when several are broken
    the most specific error is raised; nesting errors name the outermost enclosing Primitive
    """
    segments = root.search_hierarchy_by(is_segment)
    residues = root.search_hierarchy_by(is_residue)

    ## 1) a single universe, at the root
    if not is_universe(root):
        raise ValueError(
            "Root Primitive must have role=PrimitiveRole.UNIVERSE. "
            "Assign roles via assign_SAAMR_roles() or set them manually."
        )
    for universe in root.search_hierarchy_by(is_universe):
        if universe is not root:
            raise ValueError(
                f"UNIVERSE-role Primitive '{universe.label}' found below the root; "
                "only the root may be the UNIVERSE."
            )

    ## 2) segments, none within another
    for segment in segments:
        if (outer := segment_of.get(segment.parent)) is not None:
            raise ValueError(f"SEGMENT '{outer.label}' contains nested SEGMENT(s) ['{segment.label}'].")

    ## 3) residues, each within a segment, none within another
    for residue in residues:
        if residue not in segment_of:
            raise ValueError("RESIDUE-role Primitives must be enclosed by a SEGMENT.")
        if (outer := residue_of.get(residue.parent)) is not None:
            raise ValueError(f"RESIDUE '{outer.label}' contains nested RESIDUE(s) ['{residue.label}'].")

    ## 4) at least one segment, each with a residue
    # N.B.: also covers "no residues at all", since there is at least one segment
    if not segments:
        raise ValueError("No SEGMENT-role Primitives found in hierarchy.")
    segments_with_residues = {segment_of[residue] for residue in residues}
    for segment in segments:
        if segment not in segments_with_residues:
            raise ValueError(f"SEGMENT-role Primitive '{segment.label}' contains no RESIDUE-role descendants.")

    ## 5) every leaf is an atomic particle within a residue
    if root.search_hierarchy_by(lambda prim: is_particle(prim) and not prim.is_leaf):
        raise ValueError("PARTICLE-role Primitives must be leaves.")
    for leaf in root.leaves:
        if is_residue(leaf):
            raise ValueError(f"RESIDUE-role Primitive '{leaf.label}' contains no PARTICLE leaves.")
        if not is_particle(leaf):
            raise ValueError("All leaves must have role=PrimitiveRole.PARTICLE.")
        if not is_atom(leaf):
            raise ValueError(
                f"Leaf Primitive '{leaf.label}' has role=PARTICLE but is not an atom. "
                "All-atom export requires atomic PARTICLE leaves."
            )
        if leaf not in residue_of:
            raise ValueError("PARTICLE leaves must be enclosed by RESIDUE and SEGMENT roles.")

#region Validation
def validate_saamr_role_hierarchy(root: Primitive) -> None:
    """
    Check that a Primitive hierarchy is a valid SAAMR-like hierarchy

    The accepted hierarchy is role based rather than depth based: unassigned grouping
    Primitives may appear between the SAAMR roles, but SEGMENT and RESIDUE roles cannot
    nest within the same role, only the root may be the UNIVERSE, and every leaf must
    be an atomic PARTICLE within both a SEGMENT and a RESIDUE

    N.B.: "SAAMR-like" since this is looser than strict SAAMR (exactly universe -> segment
    -> residue -> particle, with every atom at depth 3; see `has_strict_SAAMR_depth`);
    e.g. block Primitives between a segment and its residues are accepted here, but are not strict SAAMR

    Parameters
    ----------
    root : Primitive
        The root of the hierarchy, which must have the UNIVERSE role

    Raises
    ------
    ValueError
        If the hierarchy does not have a valid SAAMR-like role assignment
    """
    _check_saamr_roles(root, _outermost_owners(root, is_segment), _outermost_owners(root, is_residue))

def is_saamr_role_hierarchy(root: Primitive) -> bool:
    """Whether a Primitive hierarchy is a valid SAAMR-like hierarchy; see `validate_saamr_role_hierarchy`"""
    try:
        validate_saamr_role_hierarchy(root)
    except ValueError:
        return False
    return True

#region Index construction
def build_saamr_role_topology_index(root: Primitive) -> SAAMRRoleTopologyIndex:
    """
    Build a role index for a SAAMR-like Primitive hierarchy

    The hierarchy is validated first (see `validate_saamr_role_hierarchy`)

    N.B.: bonds are not indexed; take them from the hierarchy's cross_section

    Parameters
    ----------
    root : Primitive
        The root of the hierarchy, which must have the UNIVERSE role

    Returns
    -------
    index : SAAMRRoleTopologyIndex
        The segments, residues, and particles of the hierarchy, in hierarchy (depth-first) order

    Raises
    ------
    ValueError
        If the hierarchy does not have a valid SAAMR-like role assignment
    """
    segment_of = _outermost_owners(root, is_segment)
    residue_of = _outermost_owners(root, is_residue)
    _check_saamr_roles(root, segment_of, residue_of)

    # N.B.: the checks rule out nesting and stray residues or particles, so every
    # residue lies in exactly one segment, and every leaf in exactly one residue
    segments: list[Primitive] = list(root.search_hierarchy_by(is_segment))
    residues_by_segment: dict[Primitive, list[Primitive]] = {segment: [] for segment in segments}
    for residue in root.search_hierarchy_by(is_residue):
        residues_by_segment[segment_of[residue]].append(residue)

    return SAAMRRoleTopologyIndex(
        segments=segments,
        residues_by_segment=residues_by_segment,
        particles_by_residue={
            residue: list(residue.leaves)
                for residues in residues_by_segment.values()
                    for residue in residues
        },
        segment_of_node=segment_of,
    )

#region Residue records
def _iter_saamr_residue_records(index: SAAMRRoleTopologyIndex) -> Iterator[SAAMRResidueRecord]:
    """Yield a record for each residue, with its residue info, in hierarchy (depth-first) order"""
    residue_global_idx = 0
    for segment_idx, segment in enumerate(index.segments):
        for residue_idx, residue in enumerate(index.residues_by_segment[segment], start=1):
            yield SAAMRResidueRecord(
                segment_idx=segment_idx,
                segment=segment,
                residue_idx=residue_idx,
                residue_global_idx=residue_global_idx,
                residue=residue,
                particles=tuple(index.particles_by_residue[residue]),
                info=ResidueInfo.from_primitive(residue, residue_idx),
            )
            residue_global_idx += 1

def saamr_residue_records(root: Primitive) -> list[SAAMRResidueRecord]:
    """
    A record for each residue of a SAAMR-like Primitive hierarchy, with its residue info,
    in hierarchy (depth-first) order

    The hierarchy is validated first (see `validate_saamr_role_hierarchy`)

    Parameters
    ----------
    root : Primitive
        The root of the hierarchy, which must have the UNIVERSE role

    Returns
    -------
    records : list[SAAMRResidueRecord]
        One record per residue

    Raises
    ------
    ValueError
        If the hierarchy does not have a valid SAAMR-like role assignment
    """
    return list(_iter_saamr_residue_records(build_saamr_role_topology_index(root)))
