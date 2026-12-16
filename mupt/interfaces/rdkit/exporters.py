"""Writers which convert the MuPT molecular representation out to RDKit Mols"""

from typing import Iterator, Optional, Sequence
from itertools import groupby
from operator import attrgetter
import warnings

from anytree.util import commonancestors
from networkx import Graph, connected_components, number_connected_components

from rdkit.Chem.rdchem import Mol

from ...geometry.arraytypes import Vector3

from ...mupr.primitives.primitive import Primitive
from ...mupr.primitives.predicates import is_atom, is_atomizable
from ...mupr.primitives.simple.atomic import AtomicPrimitive

from ..saamr import (
    SAAMR_ROW_ATTR,
    SAAMRAtomContext,
    SAAMRMode,
    has_saamr_roles,
    saamr_cross_section,
)
from .components_out import (
    AtomAnnotator,
    atom_names_for_rdkit,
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

    _check_not_multigraph(xsec)
    return xsec

def _check_not_multigraph(xsec: Graph) -> None:
    """Check no two atoms of an atomic cross-section are joined by more than one connection"""
    # GG: any atomic multigraph is chemically invalid
    # under our representation
    if xsec.is_multigraph():
        raise ValueError("Atoms joined by more than one connection can't be exported as RDKit bonds")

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

#region SAAMR information
# GG: SAAMR information is a layer on the export, not a separate pipeline: the mode only decides
# whether the cross-section carries each atom's SAAMR context; everything downstream reads that data
def _export_cross_section(primitive: Primitive, saamr: SAAMRMode | str) -> Graph:
    """
    The atomic cross-section of a Primitive to export: with each atom's SAAMR context as node data
    (see `saamr_cross_section`) if SAAMR information is used, per the mode, or plain otherwise

    Raises
    ------
    ValueError
        If the Primitive can't be exported, or if SAAMR information is required but absent or invalid
    """
    mode = SAAMRMode(saamr)
    if mode is SAAMRMode.OFF:
        return _atomic_cross_section(primitive)

    try:
        xsec = saamr_cross_section(primitive)  # N.B.: validates the hierarchy, once
    except ValueError as error:
        if mode is SAAMRMode.REQUIRE:
            raise
        # N.B.: no roles at all is the plain case; roles which don't form a valid hierarchy are likely a mistake
        if has_saamr_roles(primitive):
            warnings.warn(f"Exporting without SAAMR information, since its SAAMR roles are invalid: {error}")
        return _atomic_cross_section(primitive)

    _check_not_multigraph(xsec)
    return xsec

def _has_saamr_contexts(xsec: Graph) -> bool:
    """Whether the nodes of a cross-section carry SAAMR contexts (i.e. it was taken by `saamr_cross_section`)"""
    return any(SAAMR_ROW_ATTR in data for _, data in xsec.nodes(data=True))

def _residue_annotator(xsec: Graph) -> Optional[AtomAnnotator]:
    """
    Annotator writing each atom's residue info (and each linker's, as its anchor's residue)
    as RDKit PDB residue info, from the SAAMR contexts on a cross-section; None if it has none
    """
    if not _has_saamr_contexts(xsec):
        return None

    # N.B.: sorted explicitly, rather than relying on the graph's node order
    contexts: list[SAAMRAtomContext] = sorted(
        (context for _, context in xsec.nodes(data=SAAMR_ROW_ATTR)),
        key=attrgetter("atom_global_position"),
    )

    # atom names, generated per residue (so names already taken within a residue are skipped)
    atom_names: dict[AtomicPrimitive, str] = {}
    for _, residue_contexts in groupby(contexts, key=attrgetter("residue")):
        atom_names.update(atom_names_for_rdkit([context.atom for context in residue_contexts]))

    def atom_annotator(rdatom, atom, conn) -> None:
        atom_name = "*" if (conn is not None) else atom_names[atom]  # linkers take their anchor's residue, but not its name
        rdatom.SetMonomerInfo(
            residue_info_to_rdkit(atom_name, rdatom.GetSymbol(), xsec.nodes[atom][SAAMR_ROW_ATTR])
        )

    return atom_annotator

def _mol_owner(atoms: Sequence[Primitive], primitive: Primitive, xsec: Graph) -> Primitive:
    """
    The Primitive whose label and metadata a molecule's Mol carries: its segment, if it has SAAMR
    contexts and all its atoms are in one segment; otherwise its owner (see `_molecule_owner`)
    """
    # N.B.: without this, e.g. a lone water would be named after its residue rather than its segment
    if _has_saamr_contexts(xsec):
        segments = {xsec.nodes[atom][SAAMR_ROW_ATTR].segment for atom in atoms}
        if len(segments) == 1:
            return segments.pop()
    return _molecule_owner(atoms, primitive)

#region Export
# GG: here I provide both a simple function that does not split
# for convience of a known molecule (e.g. something in the lexicon)
# and one that does split, into a Mol per molecule, to convert from root
def primitive_to_rdkit(
    primitive: Primitive,
    saamr: SAAMRMode | str = SAAMRMode.AUTO,
    include_linkers: bool = True,
    default_atom_position: Optional[Vector3] = None,
) -> Mol:
    """
    Convert an atomizable Primitive hierarchy to a single RDKit Mol

    Atoms and bonds are read from the atomic cross-section of the hierarchy. Atoms are indexed
    in hierarchy (depth-first) order, which keeps the atoms under any one Primitive (e.g. a residue)
    contiguous. If `include_linkers` is True, every Connector which does not lead to another exported
    atom (i.e. free Connectors, or bonds out of the exported Primitive) becomes a "*" linker atom directly
    after the atom holding it, carrying the Connector's linker marker as its atom map number if it has
    exactly one marker there, and that marker is a positive int. The Mol carries the label and metadata
    of `primitive`

    If SAAMR information is used (per `saamr`), each atom's residue is written as RDKit PDB residue info
    (AtomPDBResidueInfo): residue names, chain IDs, and atom names are read via `rdkit.metadata`'s label
    aliases (by default, the labels of residues, segments, and atoms), unnamed atoms get generated names
    (e.g. "C1"), residue numbers are generated from each residue's position in its segment (from 1), and
    linkers take the residue of the atom they hang off. Values are written in full; format limits (e.g.
    PDB's 3-character residue names) are left to format-specific writers

    N.B.: molecules are NOT separated; if the hierarchy contains several disconnected molecules,
    they are all returned as fragments of ONE Mol (and, without SAAMR information, a warning is raised).
    Use `primitive_to_rdkit_mols` to get one Mol per molecule

    Parameters
    ----------
    primitive : Primitive
        The Primitive to export; must have only atomic leaves
    saamr : SAAMRMode or str, default SAAMRMode.AUTO
        Whether to write SAAMR information: "auto" if `primitive` is the universe of a valid SAAMR-like
        hierarchy (warning if it has SAAMR roles which are invalid), "off" never, "require" always
    include_linkers : bool, default True
        Whether free and outward Connectors are exported as "*" linker atoms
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
        If the Primitive can't be exported, or if SAAMR information is required but absent or invalid
    """
    ## 1) atomic cross-section, with SAAMR contexts if used
    xsec = _export_cross_section(primitive, saamr)

    # warn if more than one molecule, unless SAAMR (where a universe of several segments is expected)
    # N.B.: `raise Warning` would abort the export; warnings.warn only reports it
    if (not _has_saamr_contexts(xsec)) and (number_connected_components(xsec) > 1):
        warnings.warn(
            'The primitive contains > 1 molecule, use `primitive_to_rdkit_mols` instead to generate a Mol per-molecule'
        )

    ## 2) convert cross section -> rdkit, with atoms in hierarchy order
    return chemical_graph_to_rdkit(
        xsec,
        atoms=primitive.search_hierarchy_by(is_atom),
        include_linkers=include_linkers,
        atom_annotator=_residue_annotator(xsec),
        default_atom_position=default_atom_position,
        label=primitive.label,
        metadata=primitive.metadata,
    )

def primitive_to_rdkit_mols(
    primitive: Primitive,
    saamr: SAAMRMode | str = SAAMRMode.AUTO,
    include_linkers: bool = True,
    default_atom_position: Optional[Vector3] = None,
) -> Iterator[Mol]:
    """
    Convert an atomizable Primitive hierarchy to one RDKit Mol per molecule

    Molecules are the connected components of the atomic cross-section, i.e. they are defined by bonds
    rather than by the hierarchy, with or without SAAMR information: so a molecule spanning two segments
    (e.g. chains joined by a disulfide) is one Mol, whose atoms carry both chain IDs, and a segment
    holding several molecules becomes several Mols. Each Mol carries the label and metadata of its
    molecule's segment, if SAAMR information is used and it lies in one, and otherwise of the deepest
    Primitive which contains all of its atoms

    Atoms are indexed in hierarchy (depth-first) order, and Mols are given in the order of their
    first atom; linkers and SAAMR information are written as in `primitive_to_rdkit`

    Parameters
    ----------
    primitive : Primitive
        The Primitive to export; must have only atomic leaves
    saamr : SAAMRMode or str, default SAAMRMode.AUTO
        Whether to write SAAMR information: "auto" if `primitive` is the universe of a valid SAAMR-like
        hierarchy (warning if it has SAAMR roles which are invalid), "off" never, "require" always
    include_linkers : bool, default True
        Whether free and outward Connectors are exported as "*" linker atoms
    default_atom_position : Vector3, optional
        Position given to atoms (and linkers) without geometry; the origin if None
        Only used if some atom has geometry; if none do, Mols are given no conformer

    Returns
    -------
    mols : Iterator[Mol]
        The (unsanitized) RDKit Mol of each molecule

    Raises
    ------
    ValueError
        If the Primitive can't be exported, or if SAAMR information is required but absent or invalid
        (raised on calling, before any Mol is made)
    """
    ## 1) atomic cross-section, with SAAMR contexts if used
    # N.B.: done here (not lazily, as Mols are made) so errors are raised on calling
    xsec = _export_cross_section(primitive, saamr)
    atom_annotator = _residue_annotator(xsec)

    ## 2) convert each molecule (connected component), labelled by the Primitive owning it
    def molecule_to_rdkit(atoms: list[Primitive]) -> Mol:
        owner = _mol_owner(atoms, primitive, xsec)
        return chemical_graph_to_rdkit(
            xsec,
            atoms=atoms,
            include_linkers=include_linkers,
            atom_annotator=atom_annotator,
            default_atom_position=default_atom_position,
            label=owner.label,
            metadata=owner.metadata,
        )

    # N.B.: a generator expression (rather than yielding here) so the above happens on calling
    return (molecule_to_rdkit(atoms) for atoms in _molecules(xsec, primitive))
