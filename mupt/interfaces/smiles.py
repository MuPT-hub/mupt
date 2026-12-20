"""Interfaces for SMILES, SMARTS, BIGSMILES, and other line notations"""

from typing import Hashable, Optional

from rdkit.Chem.rdmolops import (
    SanitizeFlags,
    SANITIZE_ALL,
    AromaticityModel,
    AROMATICITY_MDL,
)
from rdkit.Chem.rdmolfiles import (
    MolFromSmiles,
    MolToSmiles,
    SmilesWriteParams,
)

from .rdkit import (
    DEFAULT_LINKER_PLACEHOLDER,
    EMBED_CONFORMER,
    LinkerPlaceholder,
    primitive_from_rdkit,
    primitive_to_rdkit_mols,
)
from ..mupr.primitives import Primitive, SupportsChildren
from ..chemistry.smiles import DEFAULT_SMILES_READ_PARAMS, DEFAULT_SMILES_WRITE_PARAMS
from ..chemistry.rdkit.sanitization import sanitized_mol

# GG: FLAG:REVIEW
# 1) with ensure_explicit_Hs=False drops hydrogen counts on bracket atoms
# 2) radicals are dropped in the MuPT representation 
def primitive_from_smiles(
    smiles: str,
    label: Optional[Hashable] = None,
    embed_positions: bool = False,
    ensure_explicit_Hs: bool = True,
    aromaticity_model: AromaticityModel = AROMATICITY_MDL,
    sanitize_ops: SanitizeFlags = SANITIZE_ALL,
    smiles_reader_params=DEFAULT_SMILES_READ_PARAMS,
    smiles_writer_params=DEFAULT_SMILES_WRITE_PARAMS,
    linker_placeholder: LinkerPlaceholder = DEFAULT_LINKER_PLACEHOLDER,
    embed_random_seed: int = -1,
    **kwargs,
) -> SupportsChildren:
    """
    Create a Primitive from a SMILES string.

    Optionally embed positions, if specified; "*" linkers are embedded as `linker_placeholder`
    atoms, so they sit at a realistic bond length from their anchors (see embed_positions_for_rdkit)
    """
    rdmol = sanitized_mol(
        MolFromSmiles(smiles, params=smiles_reader_params),
        add_Hs=ensure_explicit_Hs,
        sanitize_ops=sanitize_ops,
        aromaticity_model=aromaticity_model,
    )
    return primitive_from_rdkit(
        rdmol,
        conformer_idx=EMBED_CONFORMER if embed_positions else None,
        label=label,
        linker_placeholder=linker_placeholder,
        embed_random_seed=embed_random_seed,
        # DEV: needed to generate SMILES from mol in case no explicit label is provided
        smiles_writer_params=smiles_writer_params,
        **kwargs,
    )


def primitive_to_smiles(
    primitive: Primitive,
    smiles_write_params: SmilesWriteParams = DEFAULT_SMILES_WRITE_PARAMS
) -> str:
    """Convert a Primitive to a SMILES string; several molecules are joined by "." """
    return ".".join(
        MolToSmiles(mol, params=smiles_write_params)
            for mol in primitive_to_rdkit_mols(primitive, saamr="off")
    )
