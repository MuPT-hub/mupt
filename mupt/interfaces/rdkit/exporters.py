"""Writers which convert the MuPT molecular representation out to RDKit Mols"""

from typing import Generator, Optional
import warnings

from networkx import Graph, number_connected_components

from rdkit.Chem.rdchem import Mol

from ...geometry.arraytypes import Vector3

from ...mupr.primitives.primitive import Primitive
from ...mupr.primitives.predicates import is_atom, is_atomizable

from ...trees.subselect import NodePredicate

from .._shared.residues import (
    residue_map,
    contiguous_order,
    ordered_components,
    molecule_owner,
    split_residues,
)
from .components_export import chemical_graph_to_rdkit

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

#region Main
# GG: the appraoch here is to take the atomic cross section
# then loop over the connected components of the graph
# this can yeild a Mol for each molecule in the cross section
# since edges in the cross section represent chemical bonds

# GG: here I provide both a simple function that does not split
# for convience of a known molecule (e.g. something in the lexicon)
# and a generator that does split to convert from root
def primitive_to_rdkit(
    primitive: Primitive,
    include_linkers: bool = True,
    residue_predicate: Optional[NodePredicate[Primitive]] = None,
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

    Atoms are indexed in hierarchy (depth-first) order, which keeps the atoms of
    each residue contiguous. Each atom records its residue as the atom props
    "mupt_residue_index" (from 1) and "mupt_residue_label" (and "mupt_residue_name",
    if the residue's metadata has a "residue_name"); linkers record the residue
    of the atom they hang off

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
    residue_predicate : NodePredicate, optional
        Selects residues as the first Primitive along each branch to satisfy it;
        atoms not under any selected Primitive become their own residue
        If None, residue-tagged Primitives are used where present, and elsewhere
        the highest Primitives (other than a RootPrimitive) with a direct atomic child
    default_atom_position : Vector3, optional
        Position given to atoms (and linkers) without geometry; the origin if None

    Returns
    -------
    mol : Mol
        The (unsanitized) RDKit Mol
    """
    ## 1) atomic cross section and residues
    xsec = _atomic_cross_section(primitive)
    residue_of = residue_map(primitive, xsec, residue_predicate)

    # warn if more than one molecule
    # N.B.: `raise Warning` would abort the export; warnings.warn only reports it
    if number_connected_components(xsec) > 1:
        warnings.warn(
            'The primitive contains > 1 molecule, use `primitive_to_rdkit_mols` instead to generate a Mol per-molecule'
        )

    ## 2) order atoms so each residue is contiguous
    rank = contiguous_order(xsec, primitive)
    atoms = sorted(xsec.nodes, key=rank.__getitem__)

    ## 3) convert cross section -> rdkit
    return chemical_graph_to_rdkit(
        xsec,
        atoms=atoms,
        residue_of=residue_of,
        include_linkers=include_linkers,
        default_atom_position=default_atom_position,
        label=primitive.label,
        metadata=primitive.metadata,
    )

def primitive_to_rdkit_mols(
    primitive: Primitive,
    include_linkers: bool = True,
    residue_predicate: Optional[NodePredicate[Primitive]] = None,
    default_atom_position: Optional[Vector3] = None,
) -> Generator[Mol, None, None]:
    """
    Convert an atomizable Primitive hierarchy to one RDKit Mol per molecule

    Molecules are the connected components of the atomic cross-section, i.e.
    they are defined by bonds rather than by the hierarchy. Each Mol carries the
    label and metadata of the deepest Primitive which contains all of its atoms

    Atoms are indexed in hierarchy (depth-first) order, which keeps the atoms of
    each residue contiguous, and Mols are yielded in the order of their first atom.
    If `include_linkers` is True, every Connector which does not lead to another
    exported atom becomes a "*" linker atom directly after the atom holding it,
    carrying its linker marker as an atom map number (as in `primitive_to_rdkit`)

    Each atom records its residue as the atom props "mupt_residue_index" (from 1
    within each Mol) and "mupt_residue_label" (and "mupt_residue_name", if the
    residue's metadata has a "residue_name"); linkers record the residue of the
    atom they hang off

    Parameters
    ----------
    primitive : Primitive
        The Primitive to export; must have only atomic leaves
    include_linkers : bool, default True
        Whether free and outward Connectors are exported as "*" linker atoms
    residue_predicate : NodePredicate, optional
        Selects residues as the first Primitive along each branch to satisfy it;
        atoms not under any selected Primitive become their own residue
        If None, residue-tagged Primitives are used where present, and elsewhere
        the highest Primitives (other than a RootPrimitive) with a direct atomic child;
        any molecule which such a default residue would span falls back to being one residue
    default_atom_position : Vector3, optional
        Position given to atoms (and linkers) without geometry; the origin if None

    Yields
    ------
    mol : Mol
        The (unsanitized) RDKit Mol of one molecule

    Raises
    ------
    ValueError
        If a residue selected by an explicit `residue_predicate` spans more than one molecule
    """
    ## 1) atomic cross section
    xsec = _atomic_cross_section(primitive)

    ## 2) find molecules (connected components), ordered so each residue is contiguous,
    # and the Primitive owning each
    rank = contiguous_order(xsec, primitive)
    mols_atoms = ordered_components(xsec, rank)
    mol_owners = [molecule_owner(atoms, primitive) for atoms in mols_atoms]

    ## 3) assign residues, handling any which span more than one molecule
    # N.B.: checked before the first yield, so no Mols are produced from an invalid selection
    residue_of = residue_map(primitive, xsec, residue_predicate)
    split = split_residues(mols_atoms, residue_of)
    if split and (residue_predicate is not None):
        raise ValueError(
            f"Residues {[residue.label for residue in split]} each span more than one molecule; "
            "choose a residue_predicate which selects Primitives within single molecules"
        )
    # GG: the default instead falls back to one residue per molecule, only for the molecules affected
    for mol_idx in set().union(*split.values()):
        residue_of.update(dict.fromkeys(mols_atoms[mol_idx], mol_owners[mol_idx]))

    ## 4) convert each molecule
    for atoms, owner in zip(mols_atoms, mol_owners):
        yield chemical_graph_to_rdkit(
            xsec,
            atoms=atoms,
            residue_of=residue_of,
            include_linkers=include_linkers,
            default_atom_position=default_atom_position,
            label=owner.label,
            metadata=owner.metadata,
        )
