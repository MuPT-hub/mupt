"""Writers which convert the MuPT molecular representation out to RDKit Mols"""

from typing import Any, Generator, Hashable, Mapping, Optional, Sequence
import warnings

import numpy as np
from networkx import Graph, number_connected_components

from rdkit.Chem.rdchem import Atom, BondType, Mol, RWMol, Conformer
from rdkit.Geometry import Point3D

from ... import TOOLKIT_NAME
from ...chemistry.core import BOND_TYPE_ATTR
from ...chemistry.rdkit.rdprops import assign_property_to_rdobj
from ...chemistry.rdkit.labelling import RDMOL_NAME_WRITE_PROP
from ...chemistry.conversion import element_to_rdkit_atom
from ...geometry.arraytypes import Vector3

from ...mupr.primitives.primitive import Primitive
from ...mupr.primitives.simple.atomic import AtomicPrimitive
from ...mupr.primitives.predicates import is_atom, is_atomizable
from ...mupr.connection.connectors import Connector

from ...trees.subselect import NodePredicate

from .._shared.linkers import linkers_by_anchor
from .._shared.residues import (
    residue_map,
    contiguous_order,
    ordered_components,
    molecule_owner,
    split_residues,
)

## DEV: Questions in TODO.md

# GG: atom props recording residue membership, for hierarchy reconstruction and downstream PDB export
# should centralize
RESIDUE_INDEX_PROP: str = "mupt_residue_index"  # 1-based, restarts in each Mol
RESIDUE_LABEL_PROP: str = "mupt_residue_label"
RESIDUE_NAME_PROP: str = "mupt_residue_name"  # only set if the residue's metadata has a "residue_name"

# MuPT atom props written by the exporter, e.g. for writers which must carry them explicitly (SDF)
MUPT_RDKIT_ATOM_PROPS: tuple[str, ...] = (
    RESIDUE_INDEX_PROP,
    RESIDUE_LABEL_PROP,
    RESIDUE_NAME_PROP,
)

## Converters
def atomic_primitive_to_rdkit_atom(atomic_primitive: AtomicPrimitive) -> Atom:
    """Convert an atomic Primitive to an RDKit Atom"""
    if not isinstance(atomic_primitive, AtomicPrimitive):
        raise ValueError("Cannot export non-atomic Primitive to RDKit Atom")

    # TODO: decide how (if at all) to handle aromaticity and stereo
    # GG: aromaticity and stereo are not jobs for the atomic converter
    # they are properties of atoms when in a molecule, should be handled
    # during RDKit mol construction
    atom = element_to_rdkit_atom(atomic_primitive.element)
    for key, value in atomic_primitive.metadata.items():
        assign_property_to_rdobj(atom, key, value, preserve_type=True)

    return atom

#region Helpers
def _add_atom(
    atom: AtomicPrimitive,
    mol: RWMol,
    conf: Conformer,
    default_atom_position: Vector3,
) -> int:
    """Add an atomic Primitive to a writable Mol and Conformer, returning its index"""
    # add atom
    idx = mol.AddAtom(atomic_primitive_to_rdkit_atom(atom))

    # update conformer position
    position = atom.shape.centroid if (atom.shape is not None) else default_atom_position
    conf.SetAtomPosition(idx, Point3D(*map(float, position)))

    return idx

def _add_linker(
    conn: Connector,
    mol: RWMol,
    conf: Conformer,
    default_atom_position: Vector3,
) -> int:
    """Add a "*" linker atom for a Connector to a writable Mol and Conformer, returning its index"""
    # add linker, carrying integer labels as atom map numbers
    linker = Atom(0)
    if isinstance(conn.label, int) and not isinstance(conn.label, bool):
        linker.SetAtomMapNum(conn.label)
    idx = mol.AddAtom(linker)

    # update conformer position
    # GG: FLAG:REVIEW should it default to holder position?
    position = conn.linker.position if conn.has_bond_vector else default_atom_position
    conf.SetAtomPosition(idx, Point3D(*map(float, position)))

    return idx

def _add_bond(
    mol: RWMol,
    idx1: int,
    idx2: int,
    bondtype: BondType,
    metadata: dict,
) -> None:
    """Add a bond (with metadata as props) to a writable Mol, flagging aromaticity"""
    # add bond
    mol.AddBond(idx1, idx2, order=bondtype)
    bond = mol.GetBondBetweenAtoms(idx1, idx2)

    # update atom info if aromatic
    if bondtype == BondType.AROMATIC:
        bond.SetIsAromatic(True)
        mol.GetAtomWithIdx(idx1).SetIsAromatic(True)
        mol.GetAtomWithIdx(idx2).SetIsAromatic(True)

    for key, value in metadata.items():
        assign_property_to_rdobj(bond, key, value, preserve_type=True)

def _add_residue_info(
    mol: RWMol,
    idx: int,
    residue: Primitive,
    residue_idx: int,
) -> None:
    """Record which residue the atom (or linker) at a given index of a writable Mol belongs to"""
    atom = mol.GetAtomWithIdx(idx)
    assign_property_to_rdobj(atom, RESIDUE_INDEX_PROP, residue_idx, preserve_type=True)
    assign_property_to_rdobj(atom, RESIDUE_LABEL_PROP, str(residue.label), preserve_type=True)

    # GG: forwarded so the PDB step can follow the _pdb_resname priority without the Primitive
    if "residue_name" in residue.metadata:
        assign_property_to_rdobj(atom, RESIDUE_NAME_PROP, str(residue.metadata["residue_name"]), preserve_type=True)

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

def _atomic_graph_to_rdkit(
    xsec: Graph,
    atoms: Sequence[AtomicPrimitive],
    residue_of: Mapping[AtomicPrimitive, Primitive],
    include_linkers: bool = True,
    default_atom_position: Optional[Vector3] = None,
    label: Optional[Hashable] = None,
    metadata: Optional[dict[Hashable, Any]] = None,
) -> Mol:
    """
    Build an RDKit Mol from the given atoms of an atomic cross-section

    Atoms are added in the order given, each followed directly by its linkers
    (if `include_linkers` is True), which sets the atom indices of the Mol.
    `atoms` must be closed under bonding (e.g. the whole graph, or one connected
    component), since every edge touching them is exported as a bond

    Residues are indexed from 1 in the order they first appear among `atoms`;
    linkers belong to the residue of their anchor atom

    Atoms (and linkers) without geometry are placed at `default_atom_position`,
    or the origin if None
    """
    # handle default position
    if default_atom_position is None:
        default_atom_position = np.zeros(3, dtype=float)

    # find linkers among the given atoms
    # N.B.: since `atoms` is closed under bonding, the subgraph has the same
    # external Connectors on its atoms as the full cross section
    linkers_of = linkers_by_anchor(xsec.subgraph(atoms)) if include_linkers else {}

    ## instantiate
    mol = RWMol()
    conf = Conformer(len(atoms) + sum(len(linkers_of.get(atom, ())) for atom in atoms))
    idxs: dict[AtomicPrimitive, int] = {}
    residue_idxs: dict[Primitive, int] = {}

    ## 1) add atoms, each followed by its linkers, with residue info
    # N.B.: linkers directly after their anchor stay within the anchor's residue,
    # so the contiguous atom order keeps every residue contiguous
    for atom in atoms:
        residue = residue_of[atom]
        residue_idx = residue_idxs.setdefault(residue, len(residue_idxs) + 1)

        # add atoms
        idxs[atom] = _add_atom(
            atom=atom,
            mol=mol,
            conf=conf,
            default_atom_position=default_atom_position,
        )
        # add residue info
        _add_residue_info(
            mol=mol,
            idx=idxs[atom],
            residue=residue,
            residue_idx=residue_idx,
        )

        for conn in linkers_of.get(atom, ()):
            # add linkers
            linker_idx = _add_linker(
                conn=conn,
                mol=mol,
                conf=conf,
                default_atom_position=default_atom_position,
            )
            _add_residue_info(
                mol=mol,
                idx=linker_idx,
                residue=residue,
                residue_idx=residue_idx,
            )
            # linkers are not in the cross section
            # so they must be added here 
            _add_bond(
                mol=mol,
                idx1=idxs[atom],
                idx2=linker_idx,
                bondtype=conn.bondtype,
                metadata=conn.metadata,
            )

    ## 2) add atom-atom bonds
    # GG: Graph object edges do not repeat (confirmed no MultiGraph upstream)
    # N.B.: passing atoms restricts edges to those touching them; 
    # each edge is reported once in the cross section
    for atom1, atom2, bondtype in xsec.edges(atoms, data=BOND_TYPE_ATTR):
        _add_bond(
            mol=mol,
            idx1=idxs[atom1],
            idx2=idxs[atom2],
            bondtype=bondtype,
            metadata={},  # N.B.: the cross-section only records the bond type
        )

    ## 3) add geometry
    mol.AddConformer(conf, assignId=True)

    ## 4) add Mol-level data
    assign_property_to_rdobj(mol, "origin", TOOLKIT_NAME, preserve_type=True)
    for key, value in (metadata or {}).items():
        assign_property_to_rdobj(mol, key, value, preserve_type=True)
    if label is not None:
        mol.SetProp(RDMOL_NAME_WRITE_PROP, str(label))

    mol = mol.GetMol()
    mol.UpdatePropertyCache(strict=False)  # exporter doesn't sanitize; left to the caller

    return mol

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
    Connector's label as its atom map number if that label is an int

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
    return _atomic_graph_to_rdkit(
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
    exported atom becomes a "*" linker atom directly after the atom holding it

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
        yield _atomic_graph_to_rdkit(
            xsec,
            atoms=atoms,
            residue_of=residue_of,
            include_linkers=include_linkers,
            default_atom_position=default_atom_position,
            label=owner.label,
            metadata=owner.metadata,
        )
