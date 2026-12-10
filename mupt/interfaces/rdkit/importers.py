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
    atom_positions_from_rdkit,
    atom_radius_from_rdkit,
    connector_from_rdkit_atoms,
    connector_pair_from_rdkit_bond,
    residue_info_from_rdkit,
)
from .._shared.saamr import (
    ResidueInfo,
    ATOM_NAME_KEY,
    validate_saamr_role_hierarchy,
)

from ...builders.heading import TraversalDirection
from ...geometry.shapes import PointCloud, BoundedTransformableShape, Sphere

from ...chemistry.smiles import DEFAULT_SMILES_WRITE_PARAMS, SmilesWriteParams
from ...chemistry.rdkit.labelling import name_for_rdkit_mol
from ...chemistry.rdkit.linkers import is_linker
from ...chemistry.conversion import rdkit_atom_to_element

from ...mupr.primitives.primitive import SupportsChildren
from ...mupr.primitives.roles import PrimitiveRole
from ...mupr.primitives.root import RootPrimitive
from ...mupr.primitives.composite import CompositePrimitive
from ...mupr.primitives.simple.atomic import AtomicPrimitive
from ...mupr.connection.connectors import Connector


#region Shared internals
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
    conformer_idx: Optional[int] = None,
    label: Optional[Hashable] = None,
    smiles_writer_params: SmilesWriteParams = DEFAULT_SMILES_WRITE_PARAMS,
    sanitize_frags: bool = True,
    denest: bool = True,
    **kwargs,
) -> SupportsChildren:
    """
    Initialize a Primitive hierarchy from an
    RDKit Mol representing one or more molecules
    """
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
def _residue_infos_for_rdkit_component(
    rdmol_comp: Mol,
    atom_idxs: list[int],
) -> tuple[dict[int, ResidueInfo], dict[int, str]]:
    """
    Residue info (and atom names) for each of the given non-linker atoms of an RDKit Mol

    Atoms without AtomMonomerInfo of their own (e.g. hydrogens added
    by a plain AddHs) inherit the info of their bonded non-linker neighbors,
    provided those neighbors carry their own info and all agree on it

    Raises
    ------
    ValueError
        If an atom without AtomMonomerInfo cannot be unambiguously assigned to a residue
    """
    ## 1) Read info atoms carry themselves
    infos: dict[int, ResidueInfo] = dict()
    atom_names: dict[int, str] = dict()
    for atom_idx in atom_idxs:
        info, atom_name = residue_info_from_rdkit(rdmol_comp.GetAtomWithIdx(atom_idx))
        if info is not None:
            infos[atom_idx] = info
        if atom_name:
            atom_names[atom_idx] = atom_name

    ## 2) Fall back on bonded neighbors' (own) info for atoms with none
    # N.B.: only neighbors' OWN info is used, so assignment is independent of atom order
    inherited: dict[int, ResidueInfo] = dict()
    for atom_idx in atom_idxs:
        if atom_idx in infos:
            continue

        atom = rdmol_comp.GetAtomWithIdx(atom_idx)
        nb_infos: set[ResidueInfo] = {
            infos[nb_atom.GetIdx()]
                for nb_atom in atom.GetNeighbors()
                    if nb_atom.GetIdx() in infos
        }
        if len(nb_infos) != 1:
            raise ValueError(
                f"Cannot assign atom {atom_idx} ({atom.GetSymbol()}) to a residue: it has no AtomMonomerInfo "
                f"and its bonded neighbors carry {len(nb_infos)} distinct residue infos (need exactly 1)"
            )
        inherited[atom_idx] = nb_infos.pop()
    infos.update(inherited)

    return infos, atom_names

def _residue_label(info: ResidueInfo, prefix_chain: bool) -> str:
    """Label for a residue Primitive, e.g. "ALA1", or "A:ALA1" if chain-prefixed"""
    label = f"{info.name}{info.number}"
    if prefix_chain:
        label = f"{info.chain_id}:{label}"
    return label

def saamr_primitive_from_rdkit(
    rdmol: Mol,
    conformer_idx: Optional[int] = None,
    label: Optional[Hashable] = None,
    sanitize_frags: bool = True,
    atom_labeller: AtomLabeller = DEFAULT_ATOM_LABELLER,
    markers_factory: MarkersFactory = DEFAULT_ATTACHABLES_FACTORY,
    connector_labeller: ConnectorLabeller = DEFAULT_CONNECTOR_LABELLER,
    smiles_writer_params: SmilesWriteParams = DEFAULT_SMILES_WRITE_PARAMS,
) -> RootPrimitive:
    """
    Initialize a SAAMR Primitive hierarchy (universe -> segment -> residue -> particle)
    from an RDKit Mol whose atoms carry residue info (AtomMonomerInfo), e.g. as read from
    a PDB file, built by MolFromSequence, or protonated by AddHs(addResidueInfo=True)

    Each connected molecule becomes a segment, within which atoms are grouped into
    residues by their residue info (in order of first appearance); residue info
    is stored in each residue's metadata, and atom names in each particle's metadata

    For Mols without residue info, use primitive_from_rdkit instead

    N.B.: insertion codes (only on RDKit's PDB-specific AtomPDBResidueInfo) are dropped,
    so residues differing ONLY by insertion code (e.g. PDB residues 52 and 52A) are merged
    into one residue; see the TODO on ResidueInfo

    Parameters
    ----------
    rdmol : Mol
        The RDKit Mol to import; may contain multiple molecules
    conformer_idx : int, optional
        Index of the conformer to take positions from
        If None, no shapes (positions) are assigned
    label : Hashable, optional
        A label for the universe Primitive
    sanitize_frags : bool, default True
        Whether to sanitize each molecule after splitting the Mol into molecules
    atom_labeller : Callable[[Chem.Atom], Hashable], default DEFAULT_ATOM_LABELLER
        Method to label each atom
    markers_factory : MarkersFactory, default DEFAULT_ATTACHABLES_FACTORY
        Method to assign markers to the Connectors along each bond
    connector_labeller : ConnectorLabeller, default DEFAULT_CONNECTOR_LABELLER
        Method to label each Connector
    smiles_writer_params: SmilesWriteParams, default DEFAULT_SMILES_WRITE_PARAMS
        Configuration for the SMILES used to label segments without a chain ID

    Returns
    -------
    universe : RootPrimitive
        The universe Primitive of the SAAMR hierarchy

    Raises
    ------
    ValueError
        If no atom carries residue info, or if an atom without residue info
        cannot be unambiguously assigned to a residue via its bonded neighbors
    """
    ## 1) Check there is residue info to go on at all
    if not any(atom.GetMonomerInfo() is not None for atom in rdmol.GetAtoms()):
        raise ValueError(
            "No atom carries residue info (AtomMonomerInfo); "
            "use primitive_from_rdkit to import Mols without residues"
        )

    ## 2) Split into molecules (each of which becomes a segment), building
    # atoms (with paired Connectors) and assigning residue info for each
    fragment_data: list[tuple[Mol, dict[int, AtomicPrimitive], dict[int, ResidueInfo], dict[int, str]]] = []
    for fragment in GetMolFrags(rdmol, asMols=True, sanitizeFrags=sanitize_frags):
        # N.B.: GetMolFrags carries AtomMonomerInfo over to each fragment's atoms
        atomic_primitives = _atomic_primitives_from_rdkit_component(
            fragment,
            conformer_idx=conformer_idx,
            atom_labeller=atom_labeller,
            markers_factory=markers_factory,
            connector_labeller=connector_labeller,
        )
        infos, atom_names = _residue_infos_for_rdkit_component(fragment, list(atomic_primitives))
        fragment_data.append((fragment, atomic_primitives, infos, atom_names))

    ## 3) Determine whether residue labels need disambiguating by chain
    chain_ids: set[str] = {
        info.chain_id
            for _, _, infos, _ in fragment_data
                for info in infos.values()
    }
    prefix_chain: bool = len(chain_ids) > 1

    ## 4) Assemble residues and segments
    segments: list[CompositePrimitive] = []
    for fragment, atomic_primitives, infos, atom_names in fragment_data:
        # group atoms by residue, in order of first appearance
        atom_idxs_by_residue: dict[ResidueInfo, list[int]] = dict()
        for atom_idx in atomic_primitives:
            atom_idxs_by_residue.setdefault(infos[atom_idx], []).append(atom_idx)

        residues: list[CompositePrimitive] = []
        for info, atom_idxs in atom_idxs_by_residue.items():
            for atom_idx in atom_idxs:
                atom_prim = atomic_primitives[atom_idx]
                atom_prim.role = PrimitiveRole.PARTICLE
                if (atom_name := atom_names.get(atom_idx)):
                    atom_prim.metadata[ATOM_NAME_KEY] = atom_name

            residue_positions = atom_positions_from_rdkit(
                fragment,
                conformer_idx=conformer_idx,
                atom_idxs=atom_idxs,
            )
            residues.append(
                CompositePrimitive(
                    children=[atomic_primitives[atom_idx] for atom_idx in atom_idxs],
                    shape=None if (residue_positions is None) else PointCloud(positions=residue_positions),
                    label=_residue_label(info, prefix_chain=prefix_chain),
                    role=PrimitiveRole.RESIDUE,
                    metadata=info.to_metadata(),
                )
            )

        # label segment by its chain, if it unambiguously belongs to one
        segment_chain_ids: set[str] = {info.chain_id for info in atom_idxs_by_residue}
        if (len(segment_chain_ids) == 1) and (chain_id := next(iter(segment_chain_ids))):
            segment_label = chain_id
        else:
            segment_label = name_for_rdkit_mol(fragment, smiles_writer_params)

        segment_positions = atom_positions_from_rdkit(
            fragment,
            conformer_idx=conformer_idx,
            atom_idxs=list(atomic_primitives),
        )
        segments.append(
            CompositePrimitive(
                children=residues,
                shape=None if (segment_positions is None) else PointCloud(positions=segment_positions),
                label=segment_label,
                role=PrimitiveRole.SEGMENT,
                metadata=fragment.GetPropsAsDict(
                    includePrivate=True,
                    includeComputed=False,
                ),
            )
        )

    ## 5) Assemble universe, checking the result is valid SAAMR
    # DEV: deliberately excluding metadata here to not crowd out per-segment metadata (as in primitive_from_rdkit)
    universe = RootPrimitive(
        children=segments,
        label=label,
        role=PrimitiveRole.UNIVERSE,
    )
    validate_saamr_role_hierarchy(universe)

    return universe
