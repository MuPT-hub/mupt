"""Writers which convert the MuPT molecular representation out to RDKit Mols"""

from typing import Any, Generator, Hashable, Mapping, Optional, Sequence
from collections import defaultdict
import warnings

import numpy as np
from anytree import PreOrderIter
from anytree.util import commonancestors
from networkx import Graph, MultiGraph, connected_components

from rdkit.Chem.rdchem import Atom, BondType, Mol, RWMol, Conformer
from rdkit.Geometry import Point3D

from ... import TOOLKIT_NAME
from ...chemistry.core import BOND_ORDER_ATTR
from ...chemistry.rdkit.rdprops import assign_property_to_rdobj
from ...chemistry.rdkit.labelling import RDMOL_NAME_WRITE_PROP
from ...chemistry.conversion import element_to_rdkit_atom
from ...geometry.arraytypes import Vector3

from ...mupr.primitives.primitive import Primitive, LINKER_ATTR
from ...mupr.primitives.root import RootPrimitive
from ...mupr.primitives.simple.atomic import AtomicPrimitive
from ...mupr.primitives.predicates import (
    is_atom,
    is_atomizable,
    is_residue,
    has_leaf_within_factory,
)
from ...mupr.connection.connectors import Connector

from ...trees.subselect import primoprogenitors, NodePredicate

## DEV: Questions in TODO.md

# GG: bond orders are assumed to map to covalent bonds only (e.g. 1.0 <- SINGLE, 1.5 <- AROMATIC)
# FLAG:REVIEW definitely can handle this cleaner
BONDTYPE_FROM_ORDER: dict[float, BondType] = {
    0.0 : BondType.UNSPECIFIED,
    1.0 : BondType.SINGLE,
    1.5 : BondType.AROMATIC,
    2.0 : BondType.DOUBLE,
    3.0 : BondType.TRIPLE,
}

# GG: atom props recording residue membership, for hierarchy reconstruction and downstream PDB export
# should centralize
RESIDUE_INDEX_PROP: str = "mupt_residue_index"  # 1-based, restarts in each Mol
RESIDUE_LABEL_PROP: str = "mupt_residue_label"
RESIDUE_NAME_PROP: str = "mupt_residue_name"  # only set if the residue's metadata has a "residue_name"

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
def _atomic_cross_section(
    primitive: Primitive,
    depth_first_order: bool,
    include_linkers: bool,
) -> Graph:
    """Validate a Primitive for export and take its atomic cross-section"""
    # validate
    if not is_atomizable(primitive):
        raise ValueError("Cannot export Primitive with non-atomic parts to RDKit Mol")

    # get atomistic cross section
    xsec = primitive.cross_section(
        predicate=is_atom,
        depth_first=depth_first_order,
        include_linkers=include_linkers,
    )

    # ensure not a multigraph
    # GG: FLAG:REVIEW I believe any atomic MultiGraph 
    # represents an invalid molecule, correct?
    if xsec.is_multigraph():
        raise ValueError("Atoms joined by more than one connection can't be exported as RDKit bonds")

    return xsec

def _atomic_graph_to_rdkit(
    xsec: Graph,
    nodes: Sequence[AtomicPrimitive | Connector],
    residue_of: Mapping[AtomicPrimitive | Connector, Primitive],
    default_atom_position: Vector3,
    label: Optional[Hashable] = None,
    metadata: Optional[dict[Hashable, Any]] = None,
) -> Mol:
    """
    Build an RDKit Mol from the given nodes of an atomic cross-section

    Nodes are added in the order given, which sets the atom indices of the Mol
    `nodes` must be closed under bonding (e.g. the whole graph, or one connected
    component), since every edge touching them is exported as a bond

    Residues are indexed from 1 in the order they first appear among `nodes`
    """
    ## instantiate (linkers are nodes too, so the node count is the final atom count)
    mol = RWMol()
    conf = Conformer(len(nodes))
    idxs: dict[AtomicPrimitive | Connector, int] = {}
    residue_idxs: dict[Primitive, int] = {}

    ## 1) add atoms, linkers, and residue info
    for node in nodes:
        if xsec.nodes[node].get(LINKER_ATTR, False):
            idxs[node] = _add_linker(
                conn=node,
                mol=mol,
                conf=conf,
                default_atom_position=default_atom_position,
            )
        else:
            idxs[node] = _add_atom(
                atom=node,
                mol=mol,
                conf=conf,
                default_atom_position=default_atom_position,
            )

        residue = residue_of[node]
        _add_residue_info(
            mol=mol,
            idx=idxs[node],
            residue=residue,
            residue_idx=residue_idxs.setdefault(residue, len(residue_idxs) + 1),
        )

    ## 2) add bonds
    # GG: Graph object edges do not repeat (confirmed no MultiGraph upstream)
    # N.B.: passing nodes restricts edges to those touching them; each edge is reported once
    for node1, node2, bond_order in xsec.edges(nodes, data=BOND_ORDER_ATTR):
        linker = next(
            (node for node in (node1, node2) if xsec.nodes[node].get(LINKER_ATTR, False)),
            None,
        )
        if linker is None:  # atom-atom: only the (lossy) bond order is known
            bondtype, bond_metadata = BONDTYPE_FROM_ORDER[bond_order], {}
        else:  # atom-linker: the Connector knows its exact bond type
            bondtype, bond_metadata = linker.bondtype, linker.metadata

        _add_bond(
            mol=mol,
            idx1=idxs[node1],
            idx2=idxs[node2],
            bondtype=bondtype,
            metadata=bond_metadata,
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

#region Parentage
def _deepest_owner(
    atoms: Sequence[AtomicPrimitive],
    primitive: Primitive,
) -> Primitive:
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

## Residues
def _default_residue_predicate_factory(primitive: Primitive) -> NodePredicate[Primitive]:
    """
    Create the default residue predicate for a Primitive hierarchy:
    residue-tagged Primitives where present, elsewhere the highest Primitives with a direct leaf

    Ancestors of residue-tagged Primitives are never selected, so they can't swallow them
    A RootPrimitive groups whole molecules, so is never selected either
    """
    # GG: built once per export, so the ancestor check is one pass (not per-candidate)
    blocked: set[Primitive] = {
        ancestor
        for prim in PreOrderIter(primitive)
        if is_residue(prim)
        for ancestor in prim.ancestors
    }
    has_direct_leaf = has_leaf_within_factory(1)

    def default_residue_predicate(prim: Primitive) -> bool:
        if isinstance(prim, RootPrimitive):
            return False
        return is_residue(prim) or ((prim not in blocked) and has_direct_leaf(prim))

    return default_residue_predicate

def _residue_map(
    primitive: Primitive,
    xsec: Graph,
    residue_predicate: Optional[NodePredicate[Primitive]] = None,
) -> dict[AtomicPrimitive | Connector, Primitive]:
    """
    Map every node of an atomic cross-section to the residue which owns it

    Residues are the first Primitives along each branch below `primitive` to satisfy
    `residue_predicate` (the default residue predicate if None); any atom not under
    such a Primitive becomes its own residue
    """
    ## 1) resolve default
    if residue_predicate is None:
        residue_predicate = _default_residue_predicate_factory(primitive)

    ## 2) select residues; an atom not under any residue becomes its own residue
    # N.B.: primoprogenitors never selects nested nodes, so each atom gets exactly one residue
    residues = primoprogenitors(
        primitive,
        predicate=lambda prim: residue_predicate(prim) or is_atom(prim),
        depth_first=True,
    )
    owner_of: dict[Primitive, Primitive] = {
        prim: residue
        for residue in residues
        for prim in (residue, *residue.descendants)
    }

    ## 3) linkers belong to the residue of the atom which holds their Connector
    return {
        node: owner_of[node.holder if xsec.nodes[node].get(LINKER_ATTR, False) else node]
        for node in xsec.nodes
    }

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
    depth_first_order: bool = True,
    include_linkers: bool = True,
    residue_predicate: Optional[NodePredicate[Primitive]] = None,
    default_atom_position: Optional[Vector3] = None,
) -> Mol:
    """
    Convert an atomizable Primitive hierarchy to a single RDKit Mol

    Atoms and bonds are read from the atomic cross-section of the hierarchy.
    If `include_linkers` is True, every Connector which does not lead to another
    exported atom (i.e. free Connectors, or bonds out of the exported Primitive)
    becomes a "*" linker atom, carrying the Connector's label as its atom map
    number if that label is an int

    Each atom records its residue as the atom props "mupt_residue_index" (from 1)
    and "mupt_residue_label" (and "mupt_residue_name", if the residue's metadata
    has a "residue_name"); linkers record the residue of the atom they hang off

    N.B.: molecules are NOT separated; if the hierarchy contains several
    disconnected molecules, they are all returned as fragments of ONE Mol,
    carrying the label and metadata of `primitive`
    Use `primitive_to_rdkit_mols` to get one Mol per molecule

    Parameters
    ----------
    primitive : Primitive
        The Primitive to export; must have only atomic leaves
    depth_first_order : bool, default True
        Whether atoms are indexed in depth-first (hierarchy) order (if `True`)
        rather than breadth-first order (if `False`)
        Depth-first order keeps the atoms of each residue contiguous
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
    # handle default position
    if default_atom_position is None:
        default_atom_position = np.zeros(3, dtype=float)

    # get cross section of atoms
    xsec = _atomic_cross_section(
        primitive,
        depth_first_order=depth_first_order,
        include_linkers=include_linkers,
    )

    # get residue map
    residue_of = _residue_map(
        primitive,
        xsec=xsec,
        residue_predicate=residue_predicate,
    )

    # warn if more than one molecule
    # N.B.: `raise Warning` would abort the export; warnings.warn only reports it
    if len([mol for mol in connected_components(xsec)]) > 1:
        warnings.warn(
            'The primitive contains > 1 molecule, use `primitive_to_rdkit_mols` instead to generate a Mol per-molecule'
        )

    # convert cross section -> rdkit
    return _atomic_graph_to_rdkit(
        xsec,
        nodes=list(xsec.nodes),
        residue_of=residue_of,
        default_atom_position=default_atom_position,
        label=primitive.label,
        metadata=primitive.metadata,
    )

def primitive_to_rdkit_mols(
    primitive: Primitive,
    depth_first_order: bool = True,
    include_linkers: bool = True,
    residue_predicate: Optional[NodePredicate[Primitive]] = None,
    default_atom_position: Optional[Vector3] = None,
) -> Generator[Mol, None, None]:
    """
    Convert an atomizable Primitive hierarchy to one RDKit Mol per molecule

    Molecules are the connected components of the atomic cross-section, i.e.
    they are defined by bonds rather than by the hierarchy. Each Mol carries the
    label and metadata of the deepest Primitive which contains all of its atoms

    Mols are yielded in the order their first atom appears in the cross-section,
    and atoms within each Mol keep their cross-section order

    Each atom records its residue as the atom props "mupt_residue_index" (from 1
    within each Mol) and "mupt_residue_label" (and "mupt_residue_name", if the
    residue's metadata has a "residue_name"); linkers record the residue of the
    atom they hang off

    Parameters
    ----------
    primitive : Primitive
        The Primitive to export; must have only atomic leaves
    depth_first_order : bool, default True
        Whether atoms are indexed in depth-first (hierarchy) order (if `True`)
        rather than breadth-first order (if `False`)
        Depth-first order keeps the atoms of each residue contiguous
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
    # handle default position
    if default_atom_position is None:
        default_atom_position = np.zeros(3, dtype=float)

    # get cross section
    xsec = _atomic_cross_section(
        primitive,
        depth_first_order=depth_first_order,
        include_linkers=include_linkers,
    )

    ## 1) find molecules (connected components) and the Primitive owning each
    # N.B.: components are unordered sets
    # sort needed to restore cross-section order
    # GG: I am assuming the atom order is important
    # down the line for PDB etc.
    node_pos: dict[AtomicPrimitive | Connector, int] = {
        node: i for i, node in enumerate(xsec.nodes)
    }
    mols_nodes: list[list[AtomicPrimitive | Connector]] = [
        sorted(component, key=node_pos.__getitem__)
        for component in connected_components(xsec)
    ]
    mol_owners: list[Primitive] = [
        _deepest_owner(
            [node for node in nodes if not xsec.nodes[node].get(LINKER_ATTR, False)],
            primitive,
        )
        for nodes in mols_nodes
    ]

    ## 2) assign residues, finding any which span more than one molecule
    residue_of = _residue_map(primitive, xsec, residue_predicate)
    mol_idxs_of_residue: dict[Primitive, set[int]] = defaultdict(set)
    for mol_idx, nodes in enumerate(mols_nodes):
        for node in nodes:
            mol_idxs_of_residue[residue_of[node]].add(mol_idx)
    split_residues: list[Primitive] = [
        residue
        for residue, mol_idxs in mol_idxs_of_residue.items()
        if len(mol_idxs) > 1
    ]

    ## 3) handle residues which span molecules
    # N.B.: checked before the first yield, so no Mols are produced from an invalid selection
    if split_residues and (residue_predicate is not None):
        raise ValueError(
            f"Residues {[residue.label for residue in split_residues]} each span more than one molecule; "
            "choose a residue_predicate which selects Primitives within single molecules"
        )
    # GG: the default instead falls back to one residue per molecule, only for the molecules affected
    for mol_idx in set().union(*(mol_idxs_of_residue[residue] for residue in split_residues)):
        residue_of.update(dict.fromkeys(mols_nodes[mol_idx], mol_owners[mol_idx]))

    ## 4) convert each molecule
    for nodes, owner in zip(mols_nodes, mol_owners):
        yield _atomic_graph_to_rdkit(
            xsec,
            nodes=nodes,
            residue_of=residue_of,
            default_atom_position=default_atom_position,
            label=owner.label,
            metadata=owner.metadata,
        )
