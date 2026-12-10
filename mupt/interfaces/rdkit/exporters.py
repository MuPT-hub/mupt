"""Writers which convert the MuPT molecular representation out to RDKit Mols"""

from typing import Generator, Iterator, Optional, Sequence
import warnings

from anytree.util import commonancestors
from networkx import Graph, connected_components, number_connected_components

from rdkit.Chem.rdchem import Mol

from ...geometry.arraytypes import Vector3

from ...mupr.primitives.primitive import Primitive
from ...mupr.primitives.predicates import is_atom, is_atomizable
from ...mupr.primitives.simple.atomic import AtomicPrimitive

from .._shared.saamr import (
    ResidueInfo,
    atom_names_of,
    saamr_residue_records,
)
from .components_out import (
    AtomAnnotator,
    chemical_graph_to_rdkit,
    residue_info_to_rdkit,
)

#region Conversion
def _atomic_cross_section(primitive: Primitive) -> Graph:
    """Validate a Primitive for export and take its atomic cross-section"""
    # validate
    if not is_atomizable(primitive):
        raise ValueError("Cannot export Primitive with non-atomic parts to RDKit Mol")

    # get atomistic cross section
    xsec = primitive.cross_section(predicate=is_atom)

    # ensure not a multigraph
    # GG: any atomic multigraph is chemically invalid
    # under our representation
    if xsec.is_multigraph():
        raise ValueError("Atoms joined by more than one connection can't be exported as RDKit bonds")

    return xsec

def _molecules(xsec: Graph, primitive: Primitive) -> list[list[Primitive]]:
    """
    Molecules (connected components) of a cross-section of a Primitive (e.g. its atomic cross-section),
    with the nodes of each in hierarchy (pre-order) order, and the molecules ordered by their first node
    """
    # N.B.: pre-order visits each subtree in one unbroken run, so the nodes
    # under any one Primitive (e.g. a residue) stay contiguous within their molecule
    rank = {node: idx for idx, node in enumerate(primitive.search_hierarchy_by(lambda prim: prim in xsec))}
    molecules = [sorted(atom_set, key=rank.__getitem__) for atom_set in connected_components(xsec)]

    return sorted(molecules, key=lambda atoms: rank[atoms[0]])

def _molecule_owner(atoms: Sequence[Primitive], primitive: Primitive) -> Primitive:
    """
    Deepest Primitive at or below `primitive` which contains all the given atoms
    Falls back to `primitive` itself if no shared ancestor lies within it
    """
    owners = [
        ancestor
            for ancestor in commonancestors(*atoms)
                if (ancestor is primitive) or (primitive in ancestor.ancestors)
    ]
    return owners[-1] if owners else primitive

#region Plain export
# GG: the appraoch here is to take the atomic cross section
# then loop over the connected components of the graph
# this can yeild a Mol for each molecule in the cross section
# since edges in the cross section represent chemical bonds

# GG: here I provide both a simple function that does not split
# for convience of a known molecule (e.g. something in the lexicon)
# and a generator that does split to convert from root

# GG: the plain exporter writes no residue info; 
# the SAAMR exporter below handles that
def primitive_to_rdkit(
    primitive: Primitive,
    include_linkers: bool = True,
    default_atom_position: Optional[Vector3] = None,
) -> Mol:
    """
    Convert an atomizable Primitive hierarchy to a single RDKit Mol

    Atoms and bonds are read from the atomic cross-section of the hierarchy.
    If `include_linkers` is True, every Connector which does not lead to another
    exported atom (i.e. free Connectors, or bonds out of the exported Primitive)
    becomes a "*" linker atom directly after the atom holding it, carrying the
    Connector's linker marker as its atom map number if it has exactly one
    marker there, and that marker is a positive int

    Atoms are indexed in hierarchy (depth-first) order, which keeps the atoms
    under any one Primitive contiguous. No residue info is written; use
    `saamr_primitive_to_rdkit` for SAAMR hierarchies whose residues should be kept

    N.B.: molecules are NOT separated; if the hierarchy contains several
    disconnected molecules, they are all returned as fragments of ONE Mol,
    carrying the label and metadata of `primitive` (and a warning is raised)
    Use `primitive_to_rdkit_mols` to get one Mol per molecule

    Parameters
    ----------
    primitive : Primitive
        The Primitive to export; must have only atomic leaves
    include_linkers : bool, default True
        Whether free and outward Connectors are exported as "*" linker atoms
    default_atom_position : Vector3, optional
        Position given to atoms (and linkers) without geometry; the origin if None
        Only used if some atom has geometry; if none do, Mols are given no conformer

    Returns
    -------
    mol : Mol
        The (unsanitized) RDKit Mol
    """
    ## 1) atomic cross section
    xsec = _atomic_cross_section(primitive)

    # warn if more than one molecule
    # N.B.: `raise Warning` would abort the export; warnings.warn only reports it
    if number_connected_components(xsec) > 1:
        warnings.warn(
            'The primitive contains > 1 molecule, use `primitive_to_rdkit_mols` instead to generate a Mol per-molecule'
        )

    ## 2) convert cross section -> rdkit, with atoms in hierarchy order
    return chemical_graph_to_rdkit(
        xsec,
        atoms=primitive.search_hierarchy_by(is_atom),
        include_linkers=include_linkers,
        default_atom_position=default_atom_position,
        label=primitive.label,
        metadata=primitive.metadata,
    )

def primitive_to_rdkit_mols(
    primitive: Primitive,
    include_linkers: bool = True,
    default_atom_position: Optional[Vector3] = None,
) -> Generator[Mol, None, None]:
    """
    Convert an atomizable Primitive hierarchy to one RDKit Mol per molecule

    Molecules are the connected components of the atomic cross-section, i.e.
    they are defined by bonds rather than by the hierarchy. Each Mol carries the
    label and metadata of the deepest Primitive which contains all of its atoms

    Atoms are indexed in hierarchy (depth-first) order, and Mols are yielded in
    the order of their first atom. If `include_linkers` is True, every Connector
    which does not lead to another exported atom becomes a "*" linker atom directly
    after the atom holding it, carrying its linker marker as an atom map number
    (as in `primitive_to_rdkit`). No residue info is written; use
    `saamr_primitive_to_rdkit_mols` for SAAMR hierarchies whose residues should be kept

    Parameters
    ----------
    primitive : Primitive
        The Primitive to export; must have only atomic leaves
    include_linkers : bool, default True
        Whether free and outward Connectors are exported as "*" linker atoms
    default_atom_position : Vector3, optional
        Position given to atoms (and linkers) without geometry; the origin if None
        Only used if some atom has geometry; if none do, Mols are given no conformer

    Yields
    ------
    mol : Mol
        The (unsanitized) RDKit Mol of one molecule
    """
    ## 1) atomic cross section
    xsec = _atomic_cross_section(primitive)

    ## 2) convert each molecule (connected component), labelled by the Primitive owning it
    for atoms in _molecules(xsec, primitive):
        owner = _molecule_owner(atoms, primitive)
        yield chemical_graph_to_rdkit(
            xsec,
            atoms=atoms,
            include_linkers=include_linkers,
            default_atom_position=default_atom_position,
            label=owner.label,
            metadata=owner.metadata,
        )

#region SAAMR export
def _saamr_segment_atoms(
    universe: Primitive,
) -> tuple[Graph, list[tuple[Primitive, list[AtomicPrimitive]]], AtomAnnotator]:
    """
    Validate a SAAMR-like hierarchy for export, and lay out its atoms by segment

    Returns
    -------
    xsec : Graph
        The atomic cross-section of the hierarchy
    segment_atoms : list[tuple[Primitive, list[AtomicPrimitive]]]
        Each segment, with its atoms in residue order (so each residue's atoms are contiguous)
    atom_annotator : AtomAnnotator
        Writes the residue info of each atom (and linker, as its anchor's residue) as RDKit PDB residue info
    """
    ## 1) validate, and gather residue records
    # N.B.: done here (not lazily during export) so invalid hierarchies raise before any Mol is made
    records = saamr_residue_records(universe)
    xsec = _atomic_cross_section(universe)

    ## 2) residue info and atom name of each atom, with atoms grouped by segment in residue order
    # N.B.: records come in segment order, and every segment has a residue, so no segment is missed
    residue_entry_of: dict[AtomicPrimitive, tuple[ResidueInfo, str]] = {}
    segment_atoms: dict[Primitive, list[AtomicPrimitive]] = {}
    for record in records:
        atom_names = atom_names_of(record.particles)
        for atom in record.particles:
            residue_entry_of[atom] = (record.info, atom_names[atom])
        segment_atoms.setdefault(record.segment, []).extend(record.particles)

    ## 3) annotator writing the residue info
    def atom_annotator(rdatom, atom, conn) -> None:
        info, atom_name = residue_entry_of[atom]
        if conn is not None:
            atom_name = "*"  # linkers take their anchor's residue, but not its name
        rdatom.SetMonomerInfo(residue_info_to_rdkit(info, atom_name, element_symbol=rdatom.GetSymbol()))

    return xsec, list(segment_atoms.items()), atom_annotator

def saamr_primitive_to_rdkit_mols(
    universe: Primitive,
    include_linkers: bool = True,
    default_atom_position: Optional[Vector3] = None,
) -> Iterator[Mol]:
    """
    Convert a SAAMR-like Primitive hierarchy (universe -> segment -> residue -> particle,
    possibly with grouping Primitives between) to one RDKit Mol per segment, with
    each atom's residue recorded as RDKit PDB residue info (AtomPDBResidueInfo)

    Export counterpart to `saamr_primitive_from_rdkit`. Atoms are indexed residue by residue,
    so the atoms of each residue are contiguous; each Mol carries the label and metadata
    of its segment. Residue info is taken from each residue's metadata, falling back to
    its label (name) and position in its segment (number, from 1); see `ResidueInfo.from_primitive`
    Atom names are taken from each atom's metadata, falling back to element symbol plus
    a count within the residue (e.g. "C1"), and are padded per PDB convention

    Values are written in full; format limits (e.g. PDB's 3-character residue names)
    are left to format-specific writers

    N.B.: a segment holding several disconnected molecules becomes ONE Mol with
    several fragments, and bonds between segments can't be represented as bonds
    in per-segment Mols; they become linkers (if `include_linkers`) or are dropped,
    and a warning is raised. Use `saamr_primitive_to_rdkit` to keep them

    N.B.: insertion codes are not written; see the TODO on ResidueInfo

    Parameters
    ----------
    universe : Primitive
        The universe Primitive of a SAAMR-like hierarchy
    include_linkers : bool, default True
        Whether free and outward Connectors are exported as "*" linker atoms,
        which take the residue of the atom they hang off
    default_atom_position : Vector3, optional
        Position given to atoms (and linkers) without geometry; the origin if None
        Only used if some atom has geometry; if none do, Mols are given no conformer

    Returns
    -------
    mols : Iterator[Mol]
        The (unsanitized) RDKit Mol of each segment, in segment order

    Raises
    ------
    ValueError
        If the hierarchy is not a valid SAAMR-like hierarchy (raised on calling, before any Mol is made)
    """
    xsec, segment_atoms, atom_annotator = _saamr_segment_atoms(universe)

    # warn about bonds which per-segment Mols can't hold
    segment_of = {atom: segment for segment, atoms in segment_atoms for atom in atoms}
    if (n_cross := sum(segment_of[atom1] is not segment_of[atom2] for atom1, atom2 in xsec.edges)):
        warnings.warn(
            f"{n_cross} bond(s) between segments can't be represented in per-segment Mols, "
            f"so are exported as linkers (or dropped if include_linkers=False); "
            "use `saamr_primitive_to_rdkit` to keep them as bonds"
        )

    # N.B.: a generator expression (rather than yielding here) so validation happens on calling
    return (
        chemical_graph_to_rdkit(
            xsec.subgraph(atoms),  # N.B.: so bonds out of the segment become linkers
            atoms=atoms,
            include_linkers=include_linkers,
            atom_annotator=atom_annotator,
            default_atom_position=default_atom_position,
            label=segment.label,
            metadata=segment.metadata,
        )
            for segment, atoms in segment_atoms
    )

def saamr_primitive_to_rdkit(
    universe: Primitive,
    include_linkers: bool = True,
    default_atom_position: Optional[Vector3] = None,
) -> Mol:
    """
    Convert a SAAMR-like Primitive hierarchy to a single RDKit Mol holding every segment,
    with each atom's residue recorded as RDKit PDB residue info (AtomPDBResidueInfo)

    The inverse of `saamr_primitive_from_rdkit`; unlike `saamr_primitive_to_rdkit_mols`, bonds
    between segments are kept as bonds. The Mol carries the label and metadata of the universe;
    see `saamr_primitive_to_rdkit_mols` for how atoms are ordered and residue info is written

    Parameters
    ----------
    universe : Primitive
        The universe Primitive of a SAAMR-like hierarchy
    include_linkers : bool, default True
        Whether free Connectors are exported as "*" linker atoms,
        which take the residue of the atom they hang off
    default_atom_position : Vector3, optional
        Position given to atoms (and linkers) without geometry; the origin if None
        Only used if some atom has geometry; if none do, Mols are given no conformer

    Returns
    -------
    mol : Mol
        The (unsanitized) RDKit Mol

    Raises
    ------
    ValueError
        If the hierarchy is not a valid SAAMR-like hierarchy
    """
    xsec, segment_atoms, atom_annotator = _saamr_segment_atoms(universe)

    return chemical_graph_to_rdkit(
        xsec,
        atoms=[atom for _, atoms in segment_atoms for atom in atoms],
        include_linkers=include_linkers,
        atom_annotator=atom_annotator,
        default_atom_position=default_atom_position,
        label=universe.label,
        metadata=universe.metadata,
    )
