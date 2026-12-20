"""
Utilities for extracting information from and recasting RDKit objects
(e.g. Atom, Bond, Conformer, etc.) and recasting them as MuPT core objects

GG: renamed to components_in.py to better mirror components_out.py
"""

from typing import (
    AbstractSet,
    Callable,
    Final,
    Hashable,
    Iterable,
    Literal,
    Optional,
    Type,
    cast
)

import numpy as np
from networkx import Graph

from rdkit.Chem.rdchem import Atom, Bond, Conformer, GetPeriodicTable, Mol, RWMol
from rdkit.Chem.rdDistGeom import EmbedMolecule
from rdkit.Chem.rdmolfiles import MolFragmentToSmarts, MolToSmiles

from ...chemistry.conversion import rdkit_atom_to_element
from ...chemistry.rdkit.linkers import is_linker
from ...chemistry.rdkit.selection import (
    AtomCondition,
    BondCondition,
    logical_or,
    all_atoms,
    atom_neighbors_by_condition,
    bonds_by_condition,
    bond_condition_by_atom_condition_factory,
)
from ...geometry.arraytypes import Vector3, Array2x3, ArrayNx3
from ...mupr.connection.types import ConnectorLabel, ConnectorLabeller
from ...mupr.connection.connectors import Connector, AttachmentPoint
from ..saamr import LevelData  # GG: for residue info import
from .metadata import MONOMER_CLASS, RESIDUE_NAME

type AtomLabeller = Callable[[Atom], Hashable]
type MarkersFactory = Callable[[Atom], AbstractSet[Hashable]]


def DEFAULT_ATOM_LABELLER(atom: Atom) -> str:
    """
    Default implementation of creating a commonly-understood
    hashable label from an RDKit Atom instance
    """
    # return str(atom.GetIdx())
    return f"{rdkit_atom_to_element(atom)!s}-{atom.GetIdx()}"


def DEFAULT_CONNECTOR_LABELLER(connector: Connector) -> ConnectorLabel:
    """Default implementation for auto-assgining labels to Connector instances"""
    return connector.DEFAULT_LABEL


def DEFAULT_ATTACHABLES_FACTORY(atom: Atom) -> set[int]:
    """
    Default implementation for generating attachable
    type label sets from Atom instances
    """
    # return {atom.GetIdx()}
    return {map_num} if (map_num := atom.GetAtomMapNum()) else set()


# Representation component initializers
def chemical_graph_from_rdkit(
    rdmol: Mol,
    atom_condition: Optional[AtomCondition] = None,
    atom_labeller: AtomLabeller = DEFAULT_ATOM_LABELLER,
    binary_operator: Callable[[bool, bool], bool] = logical_or,
    graph_type: Type[Graph] = Graph,
) -> Graph:
    """
    Create a graph from an RDKit Mol whose:
    * Vertices correspond to all atoms satisfying the given atom condition, and
    * Edges are all bonds between the selected atoms

    Parameters
    ----------
    rdmol : Chem.Mol
        The RDKit Mol object to convert.
    atom_condition : Optional[Callable[[Chem.Atom], bool]], default None
        Condition on atoms which returns bool;
        Always returns True if unset
    atom_labeller : Callable[[Chem.Atom], Hashable], default DEFAULT_ATOM_LABELLER
        Method to uniquely label each atom as a vertex in the graph
        Default assignment yields '<element>-<atom index>' strings
    binary_operator : Callable[[bool, bool], bool], default logical_or
        Binary logical operator used to
    """
    _atom_condition = atom_condition if atom_condition else all_atoms
    bond_condition: BondCondition = bond_condition_by_atom_condition_factory(
        _atom_condition, binary_operator
    )

    # GG: fixes type check warning
    bonds = cast(
        Iterable[tuple[Atom, Atom]],
        bonds_by_condition(
            rdmol,
            condition=bond_condition,
            as_pairs=True,  # return bond as pair of atoms,
            as_indices=False,  # ...each as Atom objects
            negate=False,
        ),
    )

    return graph_type(
        (atom_labeller(atom_begin), atom_labeller(atom_end))
        for (atom_begin, atom_end) in bonds
    )


def atom_radius_from_rdkit(atom: Atom) -> Optional[float]:
    """Recover a float-valued atomic radius from an RDKit atom's properties"""
    # TB: append to this as needed
    ATOMIC_RADIUS_KEYS: tuple[str, ...] = ("radius", "rad", "r_LJ")
    for radius_key in ATOMIC_RADIUS_KEYS:
        try:
            return atom.GetDoubleProp(radius_key)
        except KeyError:
            continue
    else:
        return None  # TB: strictly redundant, but added for readability


def atom_positions_from_rdkit(
    rdmol: Mol,
    conformer_idx: Optional[int] = None,
    atom_idxs: Optional[Iterable[int]] = None,
) -> Optional[ArrayNx3]:
    """
    Boilerplate for fetching a subset of atom positions
    (if conformer it set) from an RDKit Mol

    Parameters
    ----------
    rdmol : Chem.Mol
        The RDKit Mol object to extract positions from
    conformer_idx : Optional[int], default None
        The ID of the conformer from which to extract 3D positions
        If provided as None, will return None
    atom_idxs : Optional[Iterable[int]], default None
        The indices of a subset of atoms from which to extract positions
        Atom positions will be returned in the same order as the indices provided.

    Returns
    -------
    Optional[np.ndarray[Shape[N, 3], float]]
        The extracted atom positions, returned as an (N, 3) array
        If no conformer index is provided OR if a conformer index is
        provided but no atom indices are provided, returns None instead
    """
    if conformer_idx is None:
        return None

    if atom_idxs is None:
        atom_idxs = (atom.GetIdx() for atom in rdmol.GetAtoms())

    # DEVNOTE: will raise Exception if bad ID is provided; no need to check locally
    # return conformer.GetPositions()[[idx for idx in atom_idxs], :]
    conformer = rdmol.GetConformer(conformer_idx)
    atom_positions = tuple(
        np.array(conformer.GetAtomPosition(atom_idx), dtype=float)
        for atom_idx in atom_idxs
    )
    if atom_positions:
        return np.vstack(atom_positions)
    # making None return explicit just to clarify it can still happen at this stage
    return None


def attachment_with_idx_and_symbol(atom: Atom) -> AttachmentPoint:
    """Create an AttachmentPoint labelling both by atom index and element symbol"""
    atom_idx = atom.GetIdx()
    atom_symbol = atom.GetSymbol()

    return AttachmentPoint(markers={atom_idx, atom_symbol})


def connector_from_rdkit_atoms(
    parent_mol: Mol,
    from_atom_idx: int,
    to_atom_idx: int,
    conformer_idx: Optional[int] = None,
    markers_factory: MarkersFactory = DEFAULT_ATTACHABLES_FACTORY,
    connector_labeller: ConnectorLabeller = DEFAULT_CONNECTOR_LABELLER,
    locked: bool = False,
) -> Connector:
    """
    Creates a Connectors representing half of an RDKit Bond,
    spanning from "from_atom" to "to_atom" and inheriting its
    positional, type labelling, bondtype, and other metadata

    Parameters
    ----------
    conformer_idx : Optional[int], optional, default None
        The ID of the conformer from which to extract 3D positions
        If None is supplied, will leave all spatial fields of the Connector unset
    markers_factory : markers_factory : Callable[[Atom], set[Hashable]], \
            default lambda atom : {atom.GetIdx()},
        A function which takes an RDKit Atom and returns a set of type labels
        to use when initializing an AttachmentPoint for the end of a Connector
    connector_labeller : Callable[[Connector], ConnectorLabel], \
            default: Connector.DEFAULT_LABEL
        A function which takes a Connector object and returns an appropriate label
        This is called after all other fields of the Connector have been set
        (i.e. can make use of those fields in determination of the label)
    locked : bool, default False
        Whether to make the produced Connectors read-only, locking it

    Returns
    -------
    connector : Connector
        The resulting Connector instance
    """
    ## Fetch RDKit Objects
    bond = parent_mol.GetBondBetweenAtoms(from_atom_idx, to_atom_idx)

    anchor_atom = parent_mol.GetAtomWithIdx(from_atom_idx)
    anchor = AttachmentPoint(markers=markers_factory(anchor_atom))

    linker_atom = parent_mol.GetAtomWithIdx(to_atom_idx)
    linker = AttachmentPoint(markers=markers_factory(linker_atom))

    ## Geometry
    coplanar_point: Optional[Vector3] = None  # defines bond tangent plane, if present
    connector_positions: Optional[Array2x3] = atom_positions_from_rdkit(
        parent_mol,
        conformer_idx=conformer_idx,
        atom_idxs=[from_atom_idx, to_atom_idx],
    )
    if connector_positions is not None:
        anchor.position = connector_positions[0, :]
        linker.position = connector_positions[1, :]

        # define dihedral plane by neighbor atom, if a suitable one is present
        non_neighbor_atom_idxs: Iterable[int] = atom_neighbors_by_condition(
            anchor_atom,
            condition=lambda neighbor: neighbor.GetIdx() == to_atom_idx,
            negate=True,  # ensure the tangent point is not the linker itself
            as_indices=True,
        )
        non_linker_nb_atom_positions = atom_positions_from_rdkit(
            parent_mol,
            conformer_idx=conformer_idx,
            atom_idxs=non_neighbor_atom_idxs,
        )
        if non_linker_nb_atom_positions is not None:
            coplanar_point = non_linker_nb_atom_positions[0, :]

    ## Other data
    metadata = bond.GetPropsAsDict(
        includePrivate=True,
        # NOTE: computed props suppressed to avoid
        # "unpicklable RDKit vector" errors
        includeComputed=False,
    )
    metadata["bond_stereo"] = bond.GetStereo()
    metadata["bond_stereo_atoms"] = tuple(bond.GetStereoAtoms())

    query_smarts = MolFragmentToSmarts(
        parent_mol,
        atomsToUse=[from_atom_idx, to_atom_idx],
        bondsToUse=[bond.GetIdx()],
    )

    ## Final assembly
    connector = Connector(
        anchor=anchor,
        linker=linker,
        bondtype=bond.GetBondType(),
        query_smarts=query_smarts,
        metadata=metadata,
    )
    connector.label = connector_labeller(connector)
    if coplanar_point is not None:
        connector.set_tangent_from_coplanar_point(coplanar_point)

    if locked:
        connector.lock()

    return connector


def connector_pair_from_rdkit_bond(
    parent_mol: Mol,
    bond_idx: int,
    conformer_idx: Optional[int] = None,
    markers_factory: MarkersFactory = DEFAULT_ATTACHABLES_FACTORY,
    connector_labeller: ConnectorLabeller = DEFAULT_CONNECTOR_LABELLER,
    locked: bool = False,
) -> dict[int, Connector]:
    """
    Creates a pair of Connectors representing the two havles of an RDKit Bond
    Created Connectors are pre-assigned as neighbors, and inherit the bonds data:
    * Anchors/linkers are set based on the two bond end atoms
    * Both Connectors' BondType matches that of the bond
    * Positions of each AttachmentPoint will set if conformer information is provided
    Returns a dict, mapping from the atom index of either of the bonds end atoms
    to the created Connector whose anchor is associated with that atom

    Parameters
    ----------
    parent_mol : Mol
        The RDKit Mol containing the atoms of interest
    bond_idx : int
        parent_mol's index for the Bond to be broken apart
    conformer_idx : Optional[int], optional, default None
        The ID of the conformer from which to extract 3D positions
        If None is supplied, will leave all spatial fields of the Connector unset
    *args
        See connector_from_rdkit() docs for remaining args

    Returns
    -------
    idxs_to_connectors : dict[int, Connector]
        A map from anchor atom indices to the correspondingly-anchored Connector
    """
    bond: Bond = parent_mol.GetBondWithIdx(bond_idx)
    begin_atom_idx: int = bond.GetBeginAtomIdx()
    end_atom_idx: int = bond.GetEndAtomIdx()

    ## Assembly
    idxs_to_connectors: dict[int, Connector] = dict()
    for from_atom_idx, to_atom_idx in (
        (begin_atom_idx, end_atom_idx),
        (end_atom_idx, begin_atom_idx),
    ):
        idxs_to_connectors[from_atom_idx] = connector_from_rdkit_atoms(
            parent_mol,
            from_atom_idx=from_atom_idx,
            to_atom_idx=to_atom_idx,
            conformer_idx=conformer_idx,
            markers_factory=markers_factory,
            connector_labeller=connector_labeller,
            locked=False,  # don't lock until AFTER connectors are bound as neighbors
        )

    ## Cleanup
    begin_connector = idxs_to_connectors[begin_atom_idx]
    end_connector = idxs_to_connectors[end_atom_idx]

    begin_connector.neighbor = end_connector
    if locked:
        begin_connector.lock()  # mutually locks end_connector also

    return idxs_to_connectors


#region Coordinate embedding
type LinkerPlaceholder = int | str | None  # element linkers stand in as while embedding (atomic number or symbol)
DEFAULT_LINKER_PLACEHOLDER: LinkerPlaceholder = "C"

# pass as an importer's conformer_idx to embed a new conformer, rather than read an existing one
EMBED_CONFORMER: Final = "embed"
type ConformerSelection = Optional[int] | Literal["embed"]

def embed_positions_for_rdkit(
    rdmol: Mol,
    linker_placeholder: LinkerPlaceholder = DEFAULT_LINKER_PLACEHOLDER,
    random_seed: int = -1,
) -> int:
    """
    Embed a 3D conformer into an RDKit Mol in-place, respecting its chiral tags

    RDKit's distance geometry gives "*" linker atoms no covalent radius, so embedding them as they are places
    linkers ~0.75 Å from their anchors (rather than at a bond length) and fails outright on some Mols (e.g.
    [*:1]CCC[*:2]). Each linker is therefore embedded as a placeholder atom (carbon by default), without hydrogens,
    and the conformer copied back onto the Mol, whose atoms are left unchanged

    Parameters
    ----------
    rdmol : Mol
        The Mol to embed a conformer into; should be H-explicit
    linker_placeholder : int, str, or None, default "C"
        The element (atomic number or symbol) linkers are embedded as;
        if None, linkers are embedded as "*" atoms (not recommended; see above)
    random_seed : int, default -1
        Seed for RDKit's embedding; -1 for a random seed

    Returns
    -------
    conformer_idx : int
        The ID of the new conformer

    Raises
    ------
    ValueError
        If the placeholder isn't a valid element, or RDKit fails to embed the Mol
    """
    placeholder_atomic_num = _placeholder_atomic_num(linker_placeholder)

    ## 1) swap linkers for placeholder atoms, on a copy
    placeholder_mol = RWMol(rdmol)
    if placeholder_atomic_num is not None:
        for atom in placeholder_mol.GetAtoms():
            if is_linker(atom):
                atom.SetAtomicNum(placeholder_atomic_num)
                atom.SetNoImplicit(True)
                atom.SetNumExplicitHs(0)
        placeholder_mol.UpdatePropertyCache(strict=False)

    ## 2) embed the copy
    try:
        placeholder_conformer_idx = EmbedMolecule(placeholder_mol, randomSeed=random_seed)
    except RuntimeError as error:  # e.g. RDKit's "Invariant Violation" on "*" atoms
        hint = "; try a placeholder element, e.g. linker_placeholder='C'" if (linker_placeholder is None) else ""
        raise ValueError(
            f"RDKit failed to embed {MolToSmiles(rdmol)!r} with linker placeholder {linker_placeholder!r}{hint}"
        ) from error
    _check_embedded(placeholder_conformer_idx, rdmol)

    ## 3) copy the conformer back; atom indices are unchanged, so it transfers directly
    return rdmol.AddConformer(
        Conformer(placeholder_mol.GetConformer(placeholder_conformer_idx)),
        assignId=True,
    )

def _placeholder_atomic_num(linker_placeholder: LinkerPlaceholder) -> Optional[int]:
    """The atomic number of a linker placeholder (None for no placeholder)"""
    _check_linker_placeholder(linker_placeholder)
    if (linker_placeholder is None) or isinstance(linker_placeholder, int):
        return linker_placeholder

    return GetPeriodicTable().GetAtomicNumber(linker_placeholder)

def _check_linker_placeholder(linker_placeholder: object) -> None:
    """Check a linker placeholder is None, or a real element given by atomic number or symbol"""
    if linker_placeholder is None:
        return

    periodic_table = GetPeriodicTable()
    max_atomic_num = periodic_table.GetMaxAtomicNumber()
    if isinstance(linker_placeholder, bool) or not isinstance(linker_placeholder, (int, str)):
        raise TypeError(
            f"linker_placeholder must be an atomic number, element symbol, or None, not "
            f"{type(linker_placeholder).__name__}"
        )
    if isinstance(linker_placeholder, int) and not (1 <= linker_placeholder <= max_atomic_num):
        raise ValueError(
            f"linker_placeholder must be an atomic number from 1 to {max_atomic_num}, not {linker_placeholder}; "
            "use None to embed linkers as '*' atoms"
        )
    # N.B.: checked against the table's symbols, since RDKit's own lookup prints an error on unknown symbols
    symbols = {periodic_table.GetElementSymbol(atomic_num) for atomic_num in range(1, max_atomic_num + 1)}
    if isinstance(linker_placeholder, str) and (linker_placeholder not in symbols):
        raise ValueError(
            f"linker_placeholder {linker_placeholder!r} isn't an element symbol (symbols are case-sensitive, e.g. 'C'); "
            "use None to embed linkers as '*' atoms"
        )

def _check_embedded(conformer_idx: int, rdmol: Mol) -> None:
    """Check RDKit embedded a conformer"""
    if conformer_idx < 0:
        raise ValueError(f"RDKit failed to embed {MolToSmiles(rdmol)!r}")


#region Residue info
# (chain ID, residue number, insertion code, residue name); identifies a residue on import only, never stored
type ResidueKey = tuple[str, int, str, str]

def atom_name_from_rdkit(atom: Atom) -> Optional[str]:
    """
    The name of an RDKit Atom within its residue, from its AtomMonomerInfo (padding, e.g. " CA ", stripped);
    None if it carries no AtomMonomerInfo, or a blank name
    """
    monomer_info = atom.GetMonomerInfo()
    if monomer_info is None:
        return None
    return monomer_info.GetName().strip() or None

def SAAMR_ATOM_LABELLER(atom: Atom) -> str:
    """
    Label an RDKit Atom by its element symbol (never an index); its name within its residue,
    if any, is written separately via ATOM_NAME (which, as a label alias, may replace this label)
    """
    return atom.GetSymbol()

def residue_data_from_rdkit(atom: Atom) -> Optional[tuple[ResidueKey, LevelData]]:
    """
    The residue an RDKit Atom belongs to, per its AtomMonomerInfo (as set by e.g. MolFromPDBBlock,
    MolFromSequence, or AddHs(addResidueInfo=True)), split into what identifies it and what it owns

    Whitespace padding is stripped from all text fields

    Parameters
    ----------
    atom : Atom
        The RDKit Atom to read

    Returns
    -------
    residue : tuple[ResidueKey, LevelData] or None
        None if the atom carries no AtomMonomerInfo; otherwise
        key : ResidueKey
            (chain ID, residue number, insertion code, residue name), to tell residues apart on import;
            the number and insertion code are never stored, since residues are numbered on export
        data : LevelData
            The residue's name (as RESIDUE_NAME), and its MONOMER_CLASS
    """
    monomer_info = atom.GetMonomerInfo()
    if monomer_info is None:
        return None

    # N.B.: the insertion code is only on the PDB-specific subclass, AtomPDBResidueInfo
    insertion_code = getattr(monomer_info, "GetInsertionCode", lambda: "")().strip()
    name = monomer_info.GetResidueName().strip()
    key = (monomer_info.GetChainId().strip(), monomer_info.GetResidueNumber(), insertion_code, name)
    data = LevelData(fields={RESIDUE_NAME: name, MONOMER_CLASS: monomer_info.GetMonomerClass().strip()})

    return key, data
