"""
Utilities for recasting MuPT core objects (e.g. atomic Primitives, Connectors,
and chemical graphs) as RDKit objects

Export counterpart to `components`, which recasts RDKit objects as MuPT core objects
"""

from typing import (
    AbstractSet, 
    Any, 
    Callable, 
    Hashable, 
    Optional, 
    Sequence,
)

import numpy as np
from networkx import Graph

from rdkit.Geometry import Point3D
from rdkit.Chem.rdchem import (
    Atom, 
    AtomPDBResidueInfo, 
    BondType, 
    Mol, 
    RWMol, 
    Conformer
)

from ... import TOOLKIT_NAME
from ...chemistry.core import BOND_TYPE_ATTR
from ...chemistry.rdkit.rdprops import assign_property_to_rdobj
from ...chemistry.rdkit.labelling import RDMOL_NAME_WRITE_PROP
from ...chemistry.conversion import element_to_rdkit_atom
from ...geometry.arraytypes import Vector3

from ...mupr.primitives.simple.atomic import AtomicPrimitive
from ...mupr.connection.connectors import Connector

from .._shared.linkers import linkers_by_anchor
from ..saamr import SAAMRAtomContext
from .metadata import ATOM_NAME, CHAIN_ID, MONOMER_CLASS, RESIDUE_NAME

type MapNumberFactory = Callable[[AbstractSet[Hashable]], Optional[int]]
# GG: called with (RDKit Atom, atomic Primitive, None) for each atom, and with
# (RDKit linker Atom, anchor atomic Primitive, Connector) for each linker
type AtomAnnotator = Callable[[Atom, AtomicPrimitive, Optional[Connector]], None]

#region Residue info
def pdb_padded_atom_name(atom_name: str, element_symbol: str) -> str:
    """
    Pad an atom name to PDB's 4-character atom name field, per PDB convention:
    names of atoms with 1-character element symbols start in the field's 2nd column
    (e.g. " CA "), and those with 2-character element symbols in its 1st (e.g. "FE  ")

    N.B.: RDKit's PDB writer right-justifies names given unpadded (e.g. "  CA"), hence this;
    names of 4 or more characters are returned unchanged (not truncated)
    """
    if len(atom_name) >= 4:
        return atom_name

    if len(element_symbol) == 1:
        atom_name = f" {atom_name}"
    return atom_name.ljust(4)

def atom_names_for_rdkit(atoms: Sequence[AtomicPrimitive]) -> dict[AtomicPrimitive, str]:
    """
    Names of the atoms of one residue (given in order), read via ATOM_NAME (by default, their labels)

    Atoms left unnamed (i.e. with the default label) are given a generated name, of element
    symbol plus a count within the residue (e.g. "C1", "C2", "H1"), skipping any names already taken;
    other names are kept as-is, even if they repeat

    N.B.: a name equal to the element symbol is kept, since it may be a real name (e.g. backbone "C", "N", "O")
    """
    def is_named(atom: AtomicPrimitive) -> bool:
        return ATOM_NAME.read(atom) not in (None, AtomicPrimitive.DEFAULT_LABEL)

    taken: set[str] = {str(ATOM_NAME.read(atom)) for atom in atoms if is_named(atom)}
    counts: dict[str, int] = {}

    atom_names: dict[AtomicPrimitive, str] = {}
    for atom in atoms:
        if is_named(atom):
            atom_names[atom] = str(ATOM_NAME.read(atom))
            continue

        # N.B.: count up past names already taken, so generated names never collide with given ones
        symbol = atom.element.symbol
        count = counts.get(symbol, 0) + 1
        while f"{symbol}{count}" in taken:
            count += 1
        counts[symbol] = count
        taken.add(name := f"{symbol}{count}")
        atom_names[atom] = name

    return atom_names

def residue_number_for_rdkit(row: SAAMRAtomContext) -> int:
    """RDKit (PDB-style) residue number of an atom's residue: its position in its segment, from 1"""
    return row.residue_position + 1

def residue_info_to_rdkit(
    atom_name: str,
    element_symbol: str,
    row: SAAMRAtomContext,
) -> AtomPDBResidueInfo:
    """
    RDKit PDB residue info for an atom of a SAAMR-like hierarchy;
    inverse of `components_in.residue_data_from_rdkit` (with `atom_name_from_rdkit`)

    The residue name and chain ID are read via RESIDUE_NAME and CHAIN_ID (by default, the residue's
    and segment's labels), and the monomer class via MONOMER_CLASS; the residue number
    is generated (see `residue_number_for_rdkit`). The PDB-specific subclass of AtomMonomerInfo is used,
    since it is what RDKit's PDB writer (and downstream tools, e.g. MDAnalysis) read; values are written
    in full, with format limits (e.g. PDB's 3-character residue names) left to format-specific writers

    Parameters
    ----------
    atom_name : str
        The name of the atom within its residue (see `atom_names_for_rdkit`); padded per PDB convention
    element_symbol : str
        The atom's element symbol, which sets how its name is padded
    row : SAAMRAtomContext
        The atom's SAAMR row, holding the residue and segment owning it

    Returns
    -------
    pdb_info : AtomPDBResidueInfo
        The residue info, to be set with Atom.SetMonomerInfo
    """
    residue, segment = row.residue, row.segment

    pdb_info = AtomPDBResidueInfo()
    pdb_info.SetName(pdb_padded_atom_name(atom_name, element_symbol))
    residue_name, chain_id = RESIDUE_NAME.read(residue), CHAIN_ID.read(segment)

    pdb_info.SetResidueName("" if residue_name is None else str(residue_name))
    pdb_info.SetResidueNumber(residue_number_for_rdkit(row))
    pdb_info.SetChainId("" if chain_id is None else str(chain_id))
    pdb_info.SetMonomerClass(MONOMER_CLASS.read(residue))

    return pdb_info

#region Defaults
def DEFAULT_MAP_NUMBER_FACTORY(markers: AbstractSet[Hashable]) -> Optional[int]:
    """
    Default implementation for recovering an atom map number from a set of markers;
    inverse of `components.DEFAULT_ATTACHABLES_FACTORY` (e.g. {1} <-> [*:1])

    A map number can only hold one marker, so returns None if there are several
    (or the one marker is not a positive int; 0 means "unmapped" in RDKit)
    """
    if len(markers) != 1:
        return None

    (marker,) = markers
    if isinstance(marker, int) and not isinstance(marker, bool) and (marker > 0):
        return marker

    return None

#region Converters
def atomic_primitive_to_rdkit_atom(atomic_primitive: AtomicPrimitive) -> Atom:
    """Convert an atomic Primitive to an RDKit Atom"""
    if not isinstance(atomic_primitive, AtomicPrimitive):
        raise ValueError("Cannot export non-atomic Primitive to RDKit Atom")

    # TODO: decide how (if at all) to handle aromaticity and stereo
    # GG: FLAG:REVIEW aromaticity and stereo are not jobs for the atomic converter
    # they are properties of atoms when in a molecule, should be handled
    # during RDKit mol construction
    atom = element_to_rdkit_atom(atomic_primitive.element)
    for key, value in atomic_primitive.metadata.items():
        assign_property_to_rdobj(atom, key, value, preserve_type=True)

    return atom

def connector_to_rdkit_linker(
    conn: Connector,
    map_number_factory: MapNumberFactory = DEFAULT_MAP_NUMBER_FACTORY,
) -> Atom:
    """
    Convert a Connector to a "*" linker RDKit Atom, standing in
    for whatever the Connector bonds (or would bond) to

    The linker carries an atom map number from the Connector's linker markers
    """
    # GG: markers (not labels) set what a Connector can bond to, and are where the
    # importer stores linker map numbers (e.g. [*:1] -> conn.linker.markers == {1})
    linker = Atom(0)
    if (map_num := map_number_factory(conn.linker.markers)) is not None:
        linker.SetAtomMapNum(map_num)

    return linker

def atom_position_for_rdkit(atom: AtomicPrimitive, default_position: Vector3) -> Point3D:
    """Position of an atomic Primitive for an RDKit Conformer; its centroid, if it has a shape"""
    position = atom.shape.centroid if (atom.shape is not None) else default_position

    return Point3D(*map(float, position))

def linker_position_for_rdkit(conn: Connector, default_position: Vector3) -> Point3D:
    """Position of a Connector's "*" linker for an RDKit Conformer; its linker point, if it has a bond vector"""
    # GG: FLAG:REVIEW should it default to holder position?
    position = conn.linker.position if conn.has_bond_vector else default_position

    return Point3D(*map(float, position))

#region Assembly helpers
def _add_rdkit_atom(
    mol: RWMol,
    conf: Conformer,
    rdatom: Atom,
    position: Point3D,
) -> int:
    """Add an RDKit Atom to a writable Mol, and its position to a Conformer, returning its index"""
    idx = mol.AddAtom(rdatom)
    conf.SetAtomPosition(idx, position)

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
    # N.B.: needs both end atoms, hence done here rather than in a per-object converter
    if bondtype == BondType.AROMATIC:
        bond.SetIsAromatic(True)
        mol.GetAtomWithIdx(idx1).SetIsAromatic(True)
        mol.GetAtomWithIdx(idx2).SetIsAromatic(True)

    for key, value in metadata.items():
        assign_property_to_rdobj(bond, key, value, preserve_type=True)

#region Graph conversion
def chemical_graph_to_rdkit(
    graph: Graph,
    atoms: Sequence[AtomicPrimitive],
    include_linkers: bool = True,
    atom_annotator: Optional[AtomAnnotator] = None,
    default_atom_position: Optional[Vector3] = None,
    label: Optional[Hashable] = None,
    metadata: Optional[dict[Hashable, Any]] = None,
) -> Mol:
    """
    Build an RDKit Mol from the given atoms of an atomic cross-section graph;
    export counterpart to `components.chemical_graph_from_rdkit`

    Atoms are added in the order given, each followed directly by its linkers
    (if `include_linkers` is True), which sets the atom indices of the Mol.
    `atoms` must be closed under bonding (e.g. the whole graph, or one connected
    component), since every edge touching them is exported as a bond

    Parameters
    ----------
    graph : Graph
        An atomic cross-section graph, whose edges carry RDKit BondTypes under BOND_TYPE_ATTR
    atoms : Sequence[AtomicPrimitive]
        The nodes of `graph` to export, in the order they should be indexed
    include_linkers : bool, default True
        Whether Connectors which don't lead to another atom of `graph`
        are exported as "*" linker atoms
    atom_annotator : AtomAnnotator, optional
        Called on each RDKit Atom once added to the Mol, e.g. to attach residue info;
        with (atom, atomic Primitive, None) for atoms, and (linker, anchor atomic
        Primitive, Connector) for linkers
    default_atom_position : Vector3, optional
        Position given to atoms (and linkers) without geometry; the origin if None
        Only used if some atom has geometry; if none do, the Mol is given no conformer at all
    label : Hashable, optional
        Name given to the Mol, if any
    metadata : dict, optional
        Mol-level props to assign

    Returns
    -------
    mol : Mol
        The (unsanitized) RDKit Mol
    """
    # handle default position
    if default_atom_position is None:
        default_atom_position = np.zeros(3, dtype=float)

    # find linkers among the given atoms
    # N.B.: since `atoms` is closed under bonding, the subgraph has the same
    # external Connectors on its atoms as the full graph
    linkers_of = linkers_by_anchor(graph.subgraph(atoms)) if include_linkers else {}

    ## instantiate
    mol = RWMol()
    conf = Conformer(len(atoms) + sum(len(linkers_of.get(atom, ())) for atom in atoms))
    idxs: dict[AtomicPrimitive, int] = {}

    ## 1) add atoms, each followed by its linkers
    # N.B.: linkers directly after their anchor stay within any contiguous run (e.g. a residue) of their anchor
    for atom in atoms:
        # add atom
        idxs[atom] = _add_rdkit_atom(
            mol=mol,
            conf=conf,
            rdatom=atomic_primitive_to_rdkit_atom(atom),
            position=atom_position_for_rdkit(atom, default_atom_position),
        )
        if atom_annotator is not None:
            atom_annotator(mol.GetAtomWithIdx(idxs[atom]), atom, None)

        if include_linkers:
            for conn in linkers_of.get(atom, ()):
                # add linker
                linker_idx = _add_rdkit_atom(
                    mol=mol,
                    conf=conf,
                    rdatom=connector_to_rdkit_linker(conn),
                    position=linker_position_for_rdkit(conn, default_atom_position),
                )
                if atom_annotator is not None:
                    atom_annotator(mol.GetAtomWithIdx(linker_idx), atom, conn)

                # linkers are not in the graph,
                # so their bonds must be added here
                _add_bond(
                    mol=mol,
                    idx1=idxs[atom],
                    idx2=linker_idx,
                    bondtype=conn.bondtype,
                    metadata=conn.metadata,
                )

    ## 2) add atom-atom bonds
    # GG: Graph object edges do not repeat (confirmed no MultiGraph upstream)
    # so nothing is silently overridden
    for atom1, atom2, bondtype in graph.edges(atoms, data=BOND_TYPE_ATTR):
        _add_bond(
            mol=mol,
            idx1=idxs[atom1],
            idx2=idxs[atom2],
            bondtype=bondtype,
            metadata={},  # N.B.: the cross-section only records the bond type
        )

    ## 3) add geometry, if there is any
    # GG: without any atom positions the conformer would hold only default positions
    # leaving it out instead lets RDKit compute coordinates as needed
    if any(atom.shape is not None for atom in atoms):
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
