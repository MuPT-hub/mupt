"""
Interfaces between the hierarchical MuPT
molecular representation and RDKit Mol objects
"""

from .components_in import (
    DEFAULT_ATOM_LABELLER as DEFAULT_ATOM_LABELLER,
    DEFAULT_CONNECTOR_LABELLER as DEFAULT_CONNECTOR_LABELLER,
    DEFAULT_ATTACHABLES_FACTORY as DEFAULT_ATTACHABLES_FACTORY,
    DEFAULT_LINKER_PLACEHOLDER as DEFAULT_LINKER_PLACEHOLDER,
    EMBED_CONFORMER as EMBED_CONFORMER,
    ConformerSelection as ConformerSelection,
    LinkerPlaceholder as LinkerPlaceholder,
    embed_positions_for_rdkit as embed_positions_for_rdkit,
    chemical_graph_from_rdkit as chemical_graph_from_rdkit,
    atom_positions_from_rdkit as atom_positions_from_rdkit,
    atom_radius_from_rdkit as atom_radius_from_rdkit,
    connector_from_rdkit_atoms as connector_from_rdkit_atoms,
    connector_pair_from_rdkit_bond as connector_pair_from_rdkit_bond,
    SAAMR_ATOM_LABELLER as SAAMR_ATOM_LABELLER,
    atom_name_from_rdkit as atom_name_from_rdkit,
    residue_data_from_rdkit as residue_data_from_rdkit,
)
from .metadata import (
    ATOM_NAME as ATOM_NAME,
    RESIDUE_NAME as RESIDUE_NAME,
    CHAIN_ID as CHAIN_ID,
    MONOMER_CLASS as MONOMER_CLASS,
)
from .components_out import (
    DEFAULT_MAP_NUMBER_FACTORY as DEFAULT_MAP_NUMBER_FACTORY,
    atomic_primitive_to_rdkit_atom as atomic_primitive_to_rdkit_atom,
    connector_to_rdkit_linker as connector_to_rdkit_linker,
    atom_position_for_rdkit as atom_position_for_rdkit,
    linker_position_for_rdkit as linker_position_for_rdkit,
    pdb_padded_atom_name as pdb_padded_atom_name,
    atom_names_for_rdkit as atom_names_for_rdkit,
    residue_number_for_rdkit as residue_number_for_rdkit,
    residue_info_to_rdkit as residue_info_to_rdkit,
    chemical_graph_to_rdkit as chemical_graph_to_rdkit,
)
from .importers import (
    primitive_from_rdkit as primitive_from_rdkit,
    saamr_primitive_from_rdkit as saamr_primitive_from_rdkit,
)
from .exporters import (
    primitive_to_rdkit as primitive_to_rdkit,
    primitive_to_rdkit_mols as primitive_to_rdkit_mols,
)
from .strategies import (
    RDKitExportStrategy as RDKitExportStrategy,
    AllAtomRDKitExportStrategy as AllAtomRDKitExportStrategy,
)

# DEFAULT DRAWING CONFIG
from ...chemistry.rdkit.depiction import (
    set_rdkdraw_size,
    show_substruct_highlights,
    show_atom_indices,
    disable_kekulized_drawing,
)

set_rdkdraw_size(400, aspect=3 / 2)
show_atom_indices()
show_substruct_highlights()
disable_kekulized_drawing()
