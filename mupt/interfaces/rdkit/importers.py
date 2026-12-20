"""
Readers which convert RDKit Atoms and Mols
into the MuPT molecular representation
"""

from typing import Any, Hashable, Optional

from rdkit.Chem.rdchem import Atom, Mol
from rdkit.Chem.rdmolops import GetMolFrags

from .components_in import (
    AtomLabeller,
    ConnectorLabeller,
    MarkersFactory,
    DEFAULT_ATOM_LABELLER,
    DEFAULT_CONNECTOR_LABELLER,
    DEFAULT_ATTACHABLES_FACTORY,
    DEFAULT_LINKER_PLACEHOLDER,
    EMBED_CONFORMER,
    ConformerSelection,
    LinkerPlaceholder,
    embed_positions_for_rdkit,
    atom_positions_from_rdkit,
    atom_radius_from_rdkit,
    connector_from_rdkit_atoms,
    connector_pair_from_rdkit_bond,
    ResidueKey,
    SAAMR_ATOM_LABELLER,
    atom_name_from_rdkit,
    residue_data_from_rdkit,
)
from .metadata import ATOM_NAME, CHAIN_ID
from ..saamr import (
    LevelData,
    SAAMRAtomEntry,
    assemble_saamr_hierarchy,
)

from ...builders.heading import TraversalDirection
from ...geometry.shapes import PointCloud, BoundedTransformableShape, Sphere

from ...chemistry.smiles import DEFAULT_SMILES_WRITE_PARAMS, SmilesWriteParams
from ...chemistry.rdkit.labelling import name_for_rdkit_mol
from ...chemistry.rdkit.linkers import is_linker
from ...chemistry.conversion import rdkit_atom_to_element

from ...mupr.primitives.primitive import SupportsChildren
from ...mupr.primitives.root import RootPrimitive
from ...mupr.primitives.composite import CompositePrimitive
from ...mupr.primitives.simple.atomic import AtomicPrimitive
from ...mupr.connection.connectors import Connector


#region Shared internals
def _positioned_mol(
    rdmol: Mol,
    conformer_idx: ConformerSelection,
    linker_placeholder: LinkerPlaceholder,
    embed_random_seed: int,
) -> tuple[Mol, Optional[int]]:
    """
    The Mol to import and the conformer to take positions from

    Returns the Mol and conformer_idx unchanged, unless conformer_idx is EMBED_CONFORMER ("embed"),
    in which case a conformer is embedded into a copy of the Mol (see embed_positions_for_rdkit),
    and the copy is returned with the new conformer's ID
    """
    if conformer_idx != EMBED_CONFORMER:
        return rdmol, conformer_idx

    rdmol = Mol(rdmol)  # N.B.: embedding adds a conformer; don't modify the caller's Mol
    conformer_idx = embed_positions_for_rdkit(
        rdmol,
        linker_placeholder=linker_placeholder,
        random_seed=embed_random_seed,
    )

    return rdmol, conformer_idx

# GG: extracted from primitive_from_rdkit_component (unchanged), so the SAAMR importer can share it
def _atomic_primitives_from_rdkit_component(
    rdmol_comp: Mol,
    conformer_idx: Optional[int] = None,
    atom_labeller: AtomLabeller = DEFAULT_ATOM_LABELLER,
    markers_factory: MarkersFactory = DEFAULT_ATTACHABLES_FACTORY,
    connector_labeller: ConnectorLabeller = DEFAULT_CONNECTOR_LABELLER,
) -> dict[int, AtomicPrimitive]:
    """
    Build an atomic Primitive for each non-linker atom of an RDKit Mol representing
    a single molecule, with Connectors along each bond already paired between them

    Bonds to linker atoms leave an unbound Connector on the "real" atom

    Returns
    -------
    atomic_primitives : dict[int, AtomicPrimitive]
        Atomic Primitives keyed by RDKit atom index, in atom index order
    """
    ## 1) Compile Atomic sub-Primitives
    linker_idxs: set[int] = set()  # need to keep track for linker removal pre-hierarchy
    atomic_primitives: dict[int, AtomicPrimitive] = dict()

    for atom in rdmol_comp.GetAtoms():
        atom_idx = atom.GetIdx()
        if is_linker(atom):
            linker_idxs.add(atom_idx)
            continue  # don't map placeholder atoms (slight memory savings)

        atomic_primitives[atom_idx] = primitive_from_rdkit_atom(
            parent_mol=rdmol_comp,
            atom_idx=atom_idx,
            atom_labeller=atom_labeller,
            conformer_idx=conformer_idx,
            attach_connectors=False,  # will be done in subsequent step
        )

    ## 2) Compile Connections
    for bond in rdmol_comp.GetBonds():
        # pre-links Connector pairs along each bond; no extra work necessary
        idxs_to_connectors: dict[int, Connector] = connector_pair_from_rdkit_bond(
            rdmol_comp,
            bond_idx=bond.GetIdx(),
            conformer_idx=conformer_idx,
            markers_factory=markers_factory,
            locked=False,
        )
        for atom_idx, connector in idxs_to_connectors.items():
            if atom_idx in linker_idxs:
                # leave counterpart one "real" atom unbound, as expected
                del connector.neighbor
                continue

            atom = rdmol_comp.GetAtomWithIdx(atom_idx)
            if (mapnum := atom.GetAtomMapNum()) in {1, 2}:
                # TB: change to looks from isotope eventually, opening up more values?
                chain_direction = TraversalDirection(mapnum)
                connector.anchor.markers.add(chain_direction)
                connector.linker.markers.add(
                    TraversalDirection.complement(chain_direction)
                )

            atomic_primitives[atom_idx].add_connector(
                connector,
                label=connector_labeller,
            )

    return atomic_primitives


#region Plain import
def primitive_from_rdkit_atom(
    parent_mol: Mol,
    atom_idx: int,
    atom_labeller: AtomLabeller = DEFAULT_ATOM_LABELLER,
    conformer_idx: Optional[int] = None,
    attach_connectors: bool = False,
    **kwargs,
) -> AtomicPrimitive:
    """Initialize an atomic Primitive from an RDKit Atom"""
    atom: Atom = parent_mol.GetAtomWithIdx(atom_idx)
    element = rdkit_atom_to_element(atom)

    ## Shape
    shape: Optional[BoundedTransformableShape] = None

    atom_pos = atom_positions_from_rdkit(
        parent_mol,
        conformer_idx=conformer_idx,
        atom_idxs=[atom_idx],
    )
    if atom_pos is not None:
        center = atom_pos[0, :]
        if (radius := atom_radius_from_rdkit(atom)) is None:
            shape = PointCloud(positions=center)
        else:
            shape = Sphere(radius=radius, center=center)

    ## Other data
    metadata: dict[Hashable, Any] = atom.GetPropsAsDict(
        includePrivate=True,
        # NOTE: computed props suppressed to avoid
        # "unpicklable RDKit vector" errors
        includeComputed=False,
    )
    if (map_num := atom.GetAtomMapNum()) != 0:
        metadata["molAtomMapNumber"] = map_num

    ## Assembly
    atom_primitive = AtomicPrimitive(
        element=element,
        shape=shape,
        metadata=metadata,
        label=atom_labeller(atom),
    )

    ## Connectors (if requested)
    if attach_connectors:
        for nb_atom in atom.GetNeighbors():
            connector = connector_from_rdkit_atoms(
                parent_mol=parent_mol,
                from_atom_idx=atom_idx,
                to_atom_idx=nb_atom.GetIdx(),
                conformer_idx=conformer_idx,
                **kwargs,
            )
            atom_primitive.add_connector(connector)

    return atom_primitive


def primitive_from_rdkit_component(
    rdmol_comp: Mol,
    conformer_idx: Optional[int] = None,
    label: Optional[Hashable] = None,
    atom_labeller: AtomLabeller = DEFAULT_ATOM_LABELLER,
    markers_factory: MarkersFactory = DEFAULT_ATTACHABLES_FACTORY,
    connector_labeller: ConnectorLabeller = DEFAULT_CONNECTOR_LABELLER,
    smiles_writer_params: SmilesWriteParams = DEFAULT_SMILES_WRITE_PARAMS,
) -> CompositePrimitive:
    """
    Initialize a Primitive hierarchy from an RDKit Mol representing a single molecule
        @@ -93,138 +118,105 @@ def primitive_from_rdkit_component(
    label : Hashable, optional
        A distinguishing label for the Primitive
        If none is provided, the canonicalized SMILES of the RDKit Mol will be used
    atom_labeller : Callable[[Chem.Atom], Hashable], default DEFAULT_ATOM_LABELLER
        Method to uniquely label each atom as a vertex in the graph
        Default assignment yields '<element>-<atom index>' strings
    smiles_writer_params: SmilesWriteParams, default DEFAULT_SMILES_WRITE_PARAMS
        Optional configuration how the returned Mol
        is interpreted as a SMILES string by RDKit

    Returns
    -------
    mol_primitive : CompositePrimitive
        The created Primitive object
    """
    ## Compile Atomic sub-Primitives and Connections
    # GG: extracted into _atomic_primitives_from_rdkit_component, shared with saamr_primitive_from_rdkit
    atomic_primitives = _atomic_primitives_from_rdkit_component(
        rdmol_comp,
        conformer_idx=conformer_idx,
        atom_labeller=atom_labeller,
        markers_factory=markers_factory,
        connector_labeller=connector_labeller,
    )
    non_linker_idxs: list[int] = list(atomic_primitives)  # N.B.: dicts are insertion-ordered

    ## Geometry
    shape: Optional[BoundedTransformableShape] = None

    non_linker_positions = atom_positions_from_rdkit(
        rdmol_comp,
        conformer_idx=conformer_idx,
        atom_idxs=non_linker_idxs,
    )
    if non_linker_positions is not None:
        shape = PointCloud(positions=non_linker_positions)
        # TODO: add capability to do Ellipsoid/Rod sizing here

    ## Other data
    if label is None:
        label = name_for_rdkit_mol(rdmol_comp, smiles_writer_params)
    metadata = rdmol_comp.GetPropsAsDict(
        includePrivate=True,
        includeComputed=False,
    )
    ## TB: opting to not inject stereochemical metadata for now,
    ## since that may change as Primitive repr is transformed geometrically
    # stereo_info_map : dict[int, StereoInfo] = {
    #     stereo_info.centeredOn : stereo_info
    #        for stereo_info in FindPotentialStereo(
    #            rdmol_comp,
    #            cleanIt=True,
    #            flagPossible=True,
    #        )
    # }

    ## Assembly
    rdmol_primitive = CompositePrimitive(
        children=atomic_primitives.values(),
        shape=shape,
        metadata=metadata,
        label=label,
    )

    return rdmol_primitive


def primitive_from_rdkit(
    rdmol: Mol,
    conformer_idx: ConformerSelection = None,
    label: Optional[Hashable] = None,
    smiles_writer_params: SmilesWriteParams = DEFAULT_SMILES_WRITE_PARAMS,
    sanitize_frags: bool = True,
    denest: bool = True,
    linker_placeholder: LinkerPlaceholder = DEFAULT_LINKER_PLACEHOLDER,
    embed_random_seed: int = -1,
    **kwargs,
) -> SupportsChildren:
    """
    Initialize a Primitive hierarchy from an
    RDKit Mol representing one or more molecules

    Parameters
    ----------
    rdmol : Mol
        The RDKit Mol to import; may contain multiple molecules. Not modified
    conformer_idx : int, "embed", or None, default None
        Where atom positions come from: the conformer with this ID, a new conformer embedded
        for the import if "embed" (EMBED_CONFORMER; see embed_positions_for_rdkit), or nowhere
        if None, in which case no shapes (positions) are assigned
    label : Hashable, optional
        A label for the top-level Primitive
    smiles_writer_params : SmilesWriteParams, default DEFAULT_SMILES_WRITE_PARAMS
        Configuration for the SMILES used to label molecules
    sanitize_frags : bool, default True
        Whether to sanitize each molecule after splitting the Mol into molecules
    denest : bool, default True
        Whether to return a single molecule directly, rather than under a RootPrimitive
    linker_placeholder : int, str, or None, default "C"
        The element "*" linkers are embedded as; only used if conformer_idx is "embed"
    embed_random_seed : int, default -1
        Seed for the embedding (-1 for a random seed); only used if conformer_idx is "embed"
    **kwargs
        Passed to primitive_from_rdkit_component

    Returns
    -------
    primitive : SupportsChildren
        The molecule's Primitive, or a RootPrimitive holding one Primitive per molecule
    """
    rdmol, conformer_idx = _positioned_mol(rdmol, conformer_idx, linker_placeholder, embed_random_seed)

    chains = GetMolFrags(
        rdmol,
        asMols=True,
        sanitizeFrags=sanitize_frags,
        # DEV: leaving these None for now, but highlighting
        # that we can spigot more info out of this eventually
        frags=None,
        fragsMolAtomMapping=None,
    )

    if (len(chains) == 1) and denest:
        return primitive_from_rdkit_component(
            chains[0],
            conformer_idx=conformer_idx,
            label=label,
            smiles_writer_params=smiles_writer_params,
            **kwargs,
        )

    # DEV: deliberately excluding metadata here to not crowd out per-mol metadata
    universe_primitive = RootPrimitive(label=label)
    for chain in chains:
        universe_primitive.attach_child(
            primitive_from_rdkit_component(
                chain,
                conformer_idx=conformer_idx,
                label=None,  # impose default label for each individual chain
                smiles_writer_params=smiles_writer_params,
                **kwargs,
            )
        )
    return universe_primitive


#region SAAMR import
def _residue_data_for_rdkit_component(
    rdmol_comp: Mol,
    atom_idxs: list[int],
) -> dict[int, tuple[ResidueKey, LevelData]]:
    """
    The residue (key and data) of each of the given non-linker atoms of an RDKit Mol

    Atoms without AtomMonomerInfo of their own (e.g. hydrogens added
    by a plain AddHs) inherit the residue of their bonded non-linker neighbors,
    provided those neighbors carry their own info and all agree on it

    Raises
    ------
    ValueError
        If an atom without AtomMonomerInfo cannot be unambiguously assigned to a residue
    """
    ## 1) Read the residues atoms report themselves
    residues: dict[int, tuple[ResidueKey, LevelData]] = dict()
    for atom_idx in atom_idxs:
        if (residue := residue_data_from_rdkit(rdmol_comp.GetAtomWithIdx(atom_idx))) is not None:
            residues[atom_idx] = residue

    ## 2) Fall back on bonded neighbors' (own) residues for atoms with none
    # N.B.: only neighbors' OWN residues are used, so assignment is independent of atom order
    inherited: dict[int, tuple[ResidueKey, LevelData]] = dict()
    for atom_idx in atom_idxs:
        if atom_idx in residues:
            continue

        atom = rdmol_comp.GetAtomWithIdx(atom_idx)
        # N.B.: keyed by residue key, which identifies a residue (and, unlike its data, is hashable)
        nb_residues = {
            residues[nb_atom.GetIdx()][0]: residues[nb_atom.GetIdx()]
                for nb_atom in atom.GetNeighbors()
                    if nb_atom.GetIdx() in residues
        }
        if len(nb_residues) != 1:
            raise ValueError(
                f"Cannot assign atom {atom_idx} ({atom.GetSymbol()}) to a residue: it has no AtomMonomerInfo "
                f"and its bonded neighbors belong to {len(nb_residues)} distinct residues (need exactly 1)"
            )
        (inherited[atom_idx],) = nb_residues.values()
    residues.update(inherited)

    return residues

def saamr_primitive_from_rdkit(
    rdmol: Mol,
    conformer_idx: ConformerSelection = None,
    label: Optional[Hashable] = None,
    sanitize_frags: bool = True,
    markers_factory: MarkersFactory = DEFAULT_ATTACHABLES_FACTORY,
    connector_labeller: ConnectorLabeller = DEFAULT_CONNECTOR_LABELLER,
    smiles_writer_params: SmilesWriteParams = DEFAULT_SMILES_WRITE_PARAMS,
    linker_placeholder: LinkerPlaceholder = DEFAULT_LINKER_PLACEHOLDER,
    embed_random_seed: int = -1,
) -> RootPrimitive:
    """
    Initialize a SAAMR Primitive hierarchy (universe -> segment -> residue -> particle)
    from an RDKit Mol whose atoms carry residue info (AtomMonomerInfo), e.g. as read from
    a PDB file, built by MolFromSequence, or protonated by AddHs(addResidueInfo=True)

    Each connected molecule becomes a segment, within which atoms are grouped into residues
    (in order of first appearance) by chain ID, residue number, insertion code, and residue name.
    Each level owns only its own name, written via the label aliases in `rdkit.metadata` (by default,
    as its label): atoms their atom name (ATOM_NAME, over an element symbol label), residues their
    residue name (RESIDUE_NAME), and segments their chain ID (CHAIN_ID; segments whose residues aren't
    all of one named chain are instead labelled by the molecule's SMILES). Residue numbers and insertion
    codes only tell residues apart here; they are not stored, as residues are numbered on export.
    Residues also keep their MONOMER_CLASS, and segments the molecule's props, as metadata

    For Mols without residue info, use primitive_from_rdkit instead

    Parameters
    ----------
    rdmol : Mol
        The RDKit Mol to import; may contain multiple molecules
    conformer_idx : int, "embed", or None, default None
        Where atom positions come from: the conformer with this ID, a new conformer embedded
        for the import if "embed" (EMBED_CONFORMER; see embed_positions_for_rdkit), or nowhere
        if None, in which case no shapes (positions) are assigned
    label : Hashable, optional
        A label for the universe Primitive
    sanitize_frags : bool, default True
        Whether to sanitize each molecule after splitting the Mol into molecules
    markers_factory : MarkersFactory, default DEFAULT_ATTACHABLES_FACTORY
        Method to assign markers to the Connectors along each bond
    connector_labeller : ConnectorLabeller, default DEFAULT_CONNECTOR_LABELLER
        Method to label each Connector
    smiles_writer_params: SmilesWriteParams, default DEFAULT_SMILES_WRITE_PARAMS
        Configuration for the SMILES used to label segments without a chain ID
    linker_placeholder : int, str, or None, default "C"
        The element "*" linkers are embedded as; only used if conformer_idx is "embed"
    embed_random_seed : int, default -1
        Seed for the embedding (-1 for a random seed); only used if conformer_idx is "embed"

    Returns
    -------
    universe : RootPrimitive
        The universe Primitive of the SAAMR hierarchy

    Raises
    ------
    ValueError
        If no atom carries residue info, if an atom without residue info cannot be
        unambiguously assigned to a residue via its bonded neighbors, or if embedding fails
    """
    ## 1) Check there is residue info to go on at all
    if not any(atom.GetMonomerInfo() is not None for atom in rdmol.GetAtoms()):
        raise ValueError(
            "No atom carries residue info (AtomMonomerInfo); "
            "use primitive_from_rdkit to import Mols without residues"
        )

    rdmol, conformer_idx = _positioned_mol(rdmol, conformer_idx, linker_placeholder, embed_random_seed)

    ## 2) Split into molecules (each of which becomes a segment), and report
    # each atom's residue and segment, to be assembled into the hierarchy once
    entries: list[SAAMRAtomEntry] = []
    for fragment_idx, fragment in enumerate(GetMolFrags(rdmol, asMols=True, sanitizeFrags=sanitize_frags)):
        # N.B.: GetMolFrags carries AtomMonomerInfo over to each fragment's atoms
        atomic_primitives = _atomic_primitives_from_rdkit_component(
            fragment,
            conformer_idx=conformer_idx,
            atom_labeller=SAAMR_ATOM_LABELLER,
            markers_factory=markers_factory,
            connector_labeller=connector_labeller,
        )
        residues = _residue_data_for_rdkit_component(fragment, list(atomic_primitives))

        # name atoms (via ATOM_NAME, over their element symbol labels) by their names within their residues
        for atom_idx, atom_prim in atomic_primitives.items():
            if (atom_name := atom_name_from_rdkit(fragment.GetAtomWithIdx(atom_idx))) is not None:
                ATOM_NAME.write(atom_prim, atom_name)

        # name segment by its chain (via CHAIN_ID), if it unambiguously belongs to one, else label it by its SMILES
        segment_data = LevelData.from_metadata(
            name=None,
            metadata=fragment.GetPropsAsDict(includePrivate=True, includeComputed=False),
        )
        chain_ids: set[str] = {residue_key[0] for residue_key, _ in residues.values()}
        if (len(chain_ids) == 1) and (chain_id := next(iter(chain_ids))):
            segment_data = LevelData(fields={**segment_data.fields, CHAIN_ID: chain_id})
        else:
            segment_data = LevelData(name=name_for_rdkit_mol(fragment, smiles_writer_params), fields=segment_data.fields)

        for atom_idx, atom_prim in atomic_primitives.items():
            residue_key, residue_data = residues[atom_idx]
            entries.append(
                SAAMRAtomEntry(
                    atom=atom_prim,
                    segment_key=fragment_idx,
                    residue_key=residue_key,
                    segment=segment_data,
                    residue=residue_data,
                )
            )

    ## 3) Assemble (and validate) the hierarchy, building each residue and segment once
    # DEV: deliberately excluding metadata on the universe, to not crowd out per-segment metadata (as in primitive_from_rdkit)
    return assemble_saamr_hierarchy(entries, label=label)
