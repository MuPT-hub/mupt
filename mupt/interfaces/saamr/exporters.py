"""Flat, per-atom rows generated from a SAAMR-like hierarchy, alone or on its atomic cross-section (export)"""

from typing import Iterator
from dataclasses import dataclass

from networkx import Graph

from ...mupr.primitives.primitive import Primitive
from ...mupr.primitives.predicates import is_atom
from ...mupr.primitives.simple.atomic import AtomicPrimitive

from .traverse import traverse_and_validate_saamr_levels

# GG: FLAG:DEV the strategy here is to
# yield flat, per-atom data from a MuPT heirarchy
# by iterating atom contexts

# GG: FLAG:REVIEW is there an elegant way to validate
# then yeild atoms with context in without walking the 
# tree multiple times?

#region Rows

@dataclass(frozen=True)
class SAAMRAtomContext:
    """
    One atom of a SAAMR-like hierarchy, with the residue and segment owning it and generated positions

    Parameters
    ----------
    segment : Primitive
        The segment owning the atom
    segment_position : int
        Position of the segment in the hierarchy, from 0
    residue : Primitive
        The residue owning the atom
    residue_position : int
        Position of the residue within its segment, from 0
    residue_global_position : int
        Position of the residue across the hierarchy, from 0
    atom : AtomicPrimitive
        The atom
    atom_position : int
        Position of the atom within its residue, from 0
    atom_global_position : int
        Position of the atom across the hierarchy, from 0
    """
    segment: Primitive
    segment_position: int
    residue: Primitive
    residue_position: int
    residue_global_position: int
    atom: AtomicPrimitive
    atom_position: int
    atom_global_position: int

#region Traversal
def _walk_saamr_atoms(
    segments: list[Primitive],
    residues_of: dict[Primitive, list[Primitive]],
    atoms_of: dict[Primitive, list[Primitive]],
) -> Iterator[SAAMRAtomContext]:
    """Yield a row per atom of (already validated) levels, generating positions in hierarchy order"""
    # init counters
    residue_global_position = atom_global_position = 0

    # iter segments, then their residues, then their atoms
    for segment_position, segment in enumerate(segments):

        for residue_position, residue in enumerate(residues_of[segment]):

            for atom_position, atom in enumerate(atoms_of[residue]):

                # yield flattened atom rows
                yield SAAMRAtomContext(
                    segment=segment,
                    segment_position=segment_position,
                    residue=residue,
                    residue_position=residue_position,
                    residue_global_position=residue_global_position,
                    atom=atom,
                    atom_position=atom_position,
                    atom_global_position=atom_global_position,
                )

                # update counts after iteration
                atom_global_position += 1
            residue_global_position += 1

def iter_saamr_atoms(root: Primitive) -> Iterator[SAAMRAtomContext]:
    """
    Iterate over a row for each atom of a SAAMR-like Primitive hierarchy, holding the residue and
    segment owning it, in hierarchy (depth-first) order with generated positions

    The hierarchy is validated in full (see `traverse_and_validate_saamr_levels`) when this is called, not lazily
    as rows are iterated over; rows are then built as they are iterated over. Residues are positioned
    across their whole segment, through any grouping levels. Positions count from 0; numbering conventions
    (e.g. 1-based residue numbers) are left to toolkit modules

    N.B.: each residue's (and segment's) rows are contiguous, so per-residue or per-segment views can be
    taken with `itertools.groupby(rows, key=attrgetter("residue"))` (Primitives compare by identity)

    Parameters
    ----------
    root : Primitive
        The root of the hierarchy, which must have the UNIVERSE role

    Returns
    -------
    rows : Iterator[SAAMRAtomContext]
        One row per atom, in hierarchy order

    Raises
    ------
    ValueError
        If the hierarchy is not SAAMR-like
    """
    # N.B.: returned (rather than yielded from here) so that validation happens on calling
    segments, residues_of, atoms_of = traverse_and_validate_saamr_levels(root=root)
    return _walk_saamr_atoms(
        segments=segments,
        residues_of=residues_of,
        atoms_of=atoms_of,
    )

#region Cross-section
# GG: SAAMR data is held as node attributes, so the nodes themselves stay Primitives
# (as e.g. `_shared.linkers` and the toolkit exporters expect) and nothing is stored on Primitives
SAAMR_ROW_ATTR: str = "saamr_row"

def saamr_cross_section(root: Primitive) -> Graph:
    """
    The atomic cross-section of a SAAMR-like Primitive hierarchy, with each atom's `SAAMRAtomContext`
    as the node attribute `SAAMR_ROW_ATTR`, and nodes inserted in hierarchy (depth-first) order

    The hierarchy is validated in full (see `traverse_and_validate_saamr_levels`) first. Edges (and
    their attributes, e.g. bond types) are those of `root.cross_section(predicate=is_atom)`

    N.B.: unlike this graph, a plain cross-section's nodes are in breadth-first order, so differ from
    hierarchy order when atoms sit at different depths. Views of this graph (e.g. subgraphs) are not
    guaranteed to keep its node order either, so sort explicitly where order matters, e.g.
    `sorted(graph.nodes, key=lambda atom: graph.nodes[atom][SAAMR_ROW_ATTR].atom_global_position)`

    Parameters
    ----------
    root : Primitive
        The root of the hierarchy, which must have the UNIVERSE role

    Returns
    -------
    saamr_xsec : Graph
        The atomic cross-section, with a row per atom (a MultiGraph if the cross-section is one)

    Raises
    ------
    ValueError
        If the hierarchy is not SAAMR-like
    """
    ## 1) validate, then take the cross-section for its edges
    rows = iter_saamr_atoms(root)
    xsec = root.cross_section(predicate=is_atom)

    ## 2) rebuild with nodes in hierarchy order, each with its row
    saamr_xsec = type(xsec)()  # N.B.: keeps a MultiGraph a MultiGraph
    saamr_xsec.add_nodes_from((row.atom, {SAAMR_ROW_ATTR: row}) for row in rows)
    saamr_xsec.add_edges_from(xsec.edges(data=True))

    return saamr_xsec
