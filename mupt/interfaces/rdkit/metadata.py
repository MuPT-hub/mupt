"""
Definitions of RDKit metadata for SAAMR import and export
"""

from ..saamr import MetadataField, MetadataLabelAlias

# GG: the RDKit monomer info declared once for import and export
ATOM_NAME: MetadataLabelAlias[str] = (
    MetadataLabelAlias("atom_name", as_label=True)
)
RESIDUE_NAME: MetadataLabelAlias[str] = (
    MetadataLabelAlias("residue_name", as_label=True)
)
CHAIN_ID: MetadataLabelAlias[str] = (
    MetadataLabelAlias('chain_name', as_label=True)
)

MONOMER_CLASS: MetadataField[str] = (
    MetadataField("monomer_class", default="")
)