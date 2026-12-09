"""
Role-based views of SAAMR (Standard All-Atom Molecular Representation) Primitive hierarchies,
i.e. universe -> segment -> residue -> particle, along with toolkit-neutral residue information
shared between interfaces

Supersedes, for Primitive, the PrimitiveLegacy-based helpers in `topology`
"""

from typing import Iterator
from dataclasses import dataclass, field

from ...mupr.primitives.primitive import Primitive
from ...mupr.primitives.roles import PrimitiveRole
from ...mupr.primitives.predicates import is_atom


#region Residue info
# GG: metadata keys under which residue info is stored on (and read from) residue Primitives
RESIDUE_NAME_KEY: str = "residue_name"  # N.B.: same key _pdb_resname reads in `topology`
RESIDUE_NUMBER_KEY: str = "residue_number"
CHAIN_ID_KEY: str = "chain_id"
MONOMER_CLASS_KEY: str = "monomer_class"

@dataclass(frozen=True)
class ResidueInfo:
    """
    Toolkit-neutral identity of a residue; the residue-level
    fields of RDKit's AtomMonomerInfo (atom names are per-atom, so not included)

    Hashable, and equal by name, number, and chain only, so can serve directly
    as the key for grouping atoms into residues (e.g. on import)

    N.B.: no format limits are imposed here (e.g. PDB's 3-character residue names
    or 1-character chain IDs); those are left to format-specific writers
    """
    name: str
    number: int
    chain_id: str = ""
    monomer_class: str = field(default="", compare=False)  # describes, doesn't identify

def residue_info_of(residue: Primitive, residue_idx: int) -> ResidueInfo:
    """
    Residue info for a residue Primitive; values stored in its metadata take priority,
    falling back to its label (name) and its index within its segment (number)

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
    return ResidueInfo(
        name=str(metadata.get(RESIDUE_NAME_KEY, residue.label)),
        number=int(metadata.get(RESIDUE_NUMBER_KEY, residue_idx)),
        chain_id=str(metadata.get(CHAIN_ID_KEY, "")),
        monomer_class=str(metadata.get(MONOMER_CLASS_KEY, "")),
    )

#region Index
@dataclass
class SAAMRRoleTopologyIndex:
    """Role-indexed view of a SAAMR-like Primitive hierarchy"""
    segments: list[Primitive] = field(default_factory=list)
    residues_by_segment: dict[Primitive, list[Primitive]] = field(default_factory=dict)
    particles_by_residue: dict[Primitive, list[Primitive]] = field(default_factory=dict)
    segment_of_node: dict[Primitive, Primitive] = field(default_factory=dict)

@dataclass(frozen=True)
class SAAMRResidueRecord:
    """One residue-role Primitive, with its role-aware traversal context and residue info"""
    segment_idx: int  # from 0
    segment: Primitive
    residue_idx: int  # from 1, within the segment
    residue_global_idx: int  # from 0, across all segments
    residue: Primitive
    particles: tuple[Primitive, ...]
    info: ResidueInfo

def _has_role(prim: Primitive, role: PrimitiveRole) -> bool:
    """Whether a Primitive has a given role"""
    # N.B.: Primitive stores roles as their str values; unrecognized roles never match
    return prim.role == role.value

def _visit(
    index: SAAMRRoleTopologyIndex,
    node: Primitive,
    segment: Primitive | None,
    residue: Primitive | None,
) -> None:
    """Index a Primitive and (recursively) its descendants, within the enclosing segment and residue"""
    ## 1) open a segment or residue, rejecting nesting within the same role
    if _has_role(node, PrimitiveRole.SEGMENT):
        if segment is not None:
            raise ValueError(f"SEGMENT '{segment.label}' contains nested SEGMENT(s) ['{node.label}'].")
        segment = node
        index.segments.append(node)
        index.residues_by_segment[node] = []

    elif _has_role(node, PrimitiveRole.RESIDUE):
        if residue is not None:
            raise ValueError(f"RESIDUE '{residue.label}' contains nested RESIDUE(s) ['{node.label}'].")
        if segment is None:
            raise ValueError("RESIDUE-role Primitives must be enclosed by a SEGMENT.")
        residue = node
        index.residues_by_segment[segment].append(node)
        index.particles_by_residue[node] = []

    elif _has_role(node, PrimitiveRole.PARTICLE) and not node.is_leaf:
        raise ValueError("PARTICLE-role Primitives must be leaves.")

    if segment is not None:
        index.segment_of_node[node] = segment

    ## 2) recurse, or index a leaf as a particle
    if not node.is_leaf:
        for child in node.children:
            _visit(index, child, segment, residue)
        return

    if _has_role(node, PrimitiveRole.SEGMENT):
        raise ValueError(f"SEGMENT-role Primitive '{node.label}' contains no RESIDUE-role descendants.")
    if _has_role(node, PrimitiveRole.RESIDUE):
        raise ValueError(f"RESIDUE-role Primitive '{node.label}' contains no PARTICLE leaves.")
    if not _has_role(node, PrimitiveRole.PARTICLE):
        raise ValueError("All leaves must have role=PrimitiveRole.PARTICLE.")
    if not is_atom(node):
        raise ValueError(
            f"Leaf Primitive '{node.label}' has role=PARTICLE but is not an atom. "
            "All-atom export requires atomic PARTICLE leaves."
        )
    if (segment is None) or (residue is None):
        raise ValueError("PARTICLE leaves must be enclosed by RESIDUE and SEGMENT roles.")
    index.particles_by_residue[residue].append(node)

def build_saamr_role_topology_index(root: Primitive) -> SAAMRRoleTopologyIndex:
    """
    Build a single-pass role index for a SAAMR-like Primitive hierarchy

    The accepted hierarchy is role based rather than depth based: unassigned grouping
    Primitives may appear between the SAAMR roles, but SEGMENT and RESIDUE roles cannot
    nest within the same role, and every leaf must be an atomic PARTICLE within both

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
        If the hierarchy does not have a valid SAAMR role assignment
    """
    if not _has_role(root, PrimitiveRole.UNIVERSE):
        raise ValueError(
            "Root Primitive must have role=PrimitiveRole.UNIVERSE. "
            "Assign roles via assign_SAAMR_roles() or set them manually."
        )

    ## 1) index the hierarchy
    index = SAAMRRoleTopologyIndex()
    _visit(index, root, segment=None, residue=None)

    ## 2) check every segment holds residues, and every residue holds particles
    if not index.segments:
        raise ValueError("No SEGMENT-role Primitives found in hierarchy.")
    if not index.particles_by_residue:
        raise ValueError("No RESIDUE-role Primitives found in hierarchy.")
    for segment in index.segments:
        residues = index.residues_by_segment[segment]
        if not residues:
            raise ValueError(f"SEGMENT-role Primitive '{segment.label}' contains no RESIDUE-role descendants.")
        empty_residues = [residue.label for residue in residues if not index.particles_by_residue[residue]]
        if empty_residues:
            raise ValueError(
                f"SEGMENT-role Primitive '{segment.label}' contains RESIDUE-role "
                f"Primitive(s) with no PARTICLE leaves: {empty_residues}."
            )

    return index

def iter_saamr_residue_records(index: SAAMRRoleTopologyIndex) -> Iterator[SAAMRResidueRecord]:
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
                info=residue_info_of(residue, residue_idx),
            )
            residue_global_idx += 1
