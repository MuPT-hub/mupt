"""
Conversion between flat, per-atom SAAMR (Standard All-Atom Molecular Representation) descriptions
(atoms tagged with residue and segment) and MuPT hierarchies (universe -> segment -> residue -> particle)

Conventions (toolkit-neutral; toolkit-specific needs belong in each toolkit's own module):
- each level owns only its own data: its name, as its label, plus optional metadata fields
- no indices are stored on Primitives; positions are generated on traversal (see `iter_saamr_atoms`),
  and numbering conventions (e.g. 1-based residue numbers) are left to toolkit modules
- metadata is used sparingly: fields are only written when they differ from their defaults
"""

from .mode import SAAMRMode as SAAMRMode
from .metadata import (
    LevelField as LevelField,
    MetadataField as MetadataField,
    MetadataLabelAlias as MetadataLabelAlias,
    LevelData as LevelData,
)
from .traverse import (
    SAAMR_ROLES as SAAMR_ROLES,
    has_role_factory as has_role_factory,
    is_universe as is_universe,
    is_segment as is_segment,
    is_residue as is_residue,
    is_particle as is_particle,
    traverse_and_validate_saamr_levels as traverse_and_validate_saamr_levels,
    is_saamr_role_hierarchy as is_saamr_role_hierarchy,
    has_saamr_roles as has_saamr_roles,
)
from .importers import (
    SAAMRAtomEntry as SAAMRAtomEntry,
    assemble_saamr_hierarchy as assemble_saamr_hierarchy,
)
from .exporters import (
    SAAMRAtomContext as SAAMRAtomContext,
    iter_saamr_atoms as iter_saamr_atoms,
    SAAMR_ROW_ATTR as SAAMR_ROW_ATTR,
    saamr_cross_section as saamr_cross_section,
)
