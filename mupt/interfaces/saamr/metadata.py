"""Defaulted metadata fields, the extension point for data a toolkit carries on SAAMR-level Primitives"""

from typing import (
    Hashable, 
    Any, 
    Optional, 
    Mapping,
    Iterable,
    Protocol,
)

from dataclasses import dataclass, field

from ...mupr.primitives.primitive import Primitive

# GG: toolkit modules declare the fields they carry 
# (e.g. rdkit's MONOMER_CLASS); saamr declares none

#region Fields
class LevelField[T](Protocol):
    """
    Anything which reads and writes one value held on a Primitive under a key,
    e.g. a MetadataField or MetadataLabelAlias; what LevelData writes its fields with
    """
    key: Hashable

    def read(self, prim: Primitive) -> T:
        """The value held on a Primitive"""
        ...

    def write(self, prim: Primitive, value: T) -> None:
        """Set the value held on a Primitive"""
        ...

@dataclass(frozen=True)
class MetadataField[T]:
    """
    A named, defaulted value held in a Primitive's metadata,
    which is only stored there when it differs from its default

    Parameters
    ----------
    key : Hashable
        The metadata key the value is stored under
    default : T
        The value of the field when nothing is stored; must be hashable
    """
    key: Hashable
    default: T

    def read(self, prim: Primitive) -> T:
        """The value of this field on a Primitive (its default, if not stored)"""
        return prim.metadata.get(self.key, self.default)

    def write(self, prim: Primitive, value: T) -> None:
        """Set the value of this field on a Primitive, storing it only if it differs from the default"""
        if value == self.default:
            prim.metadata.pop(self.key, None)  # N.B.: keeps metadata minimal
        else:
            prim.metadata[self.key] = value

# GG: FLAG:REVIEW this functionality may be nice if
# we want to use metadata rather than `label` to store
# name-like data, e.g. RDKit's residue_name  
@dataclass(frozen=True)
class MetadataLabelAlias[T]:
    """
    A name-like value of a Primitive, held either as its label or in its metadata (never both);
    i.e. a metadata field whose default is the Primitive's label

    Reads prefer metadata, falling back to the label; writes go to exactly one place (per `as_label`),
    clearing any copy left in the other, so a stale copy can never shadow the value written

    Parameters
    ----------
    key : Hashable
        The metadata key the value is stored under, when not held as the label
    as_label : bool, default True
        Whether values are written as the label of Primitives (rather than into their metadata)
    """
    key: Hashable
    as_label: bool = True

    def read(self, prim: Primitive) -> T:
        """The value on a Primitive: from its metadata if stored there, else its label"""
        # N.B.: checks for the key (rather than a non-None value), so any value stored is returned
        if self.key in prim.metadata:
            return prim.metadata[self.key]
        return prim.label

    def write(self, prim: Primitive, value: T) -> None:
        """Set the value on a Primitive: as its label, or in its metadata, never both"""
        if self.as_label:
            prim.label = value
            prim.metadata.pop(self.key, None)  # N.B.: so a stale copy can't shadow the new label
        elif value == prim.label:
            prim.metadata.pop(self.key, None)  # N.B.: the label already holds it; keeps metadata minimal
        else:
            prim.metadata[self.key] = value

#region Level data
@dataclass(frozen=True)
class LevelData:
    """
    The data one Primitive owns at its SAAMR level: a name (its label) and metadata field values;
    never indices (which are generated on traversal instead)

    Used on import to carry what a residue or segment should own before the Primitive exists,
    so that it can be checked for consistency across all the atoms reporting it and applied once

    Parameters
    ----------
    name : Hashable, optional
        The name of the Primitive, assigned as its label; if None, the label is left as is
    fields : Mapping[LevelField, Any]
        Values of fields (e.g. MetadataFields or MetadataLabelAliases), each written with its own `write`,
        after the name;
        N.B.: not to be mutated once constructed
    """
    name: Optional[Hashable] = None
    fields: Mapping[LevelField, Any] = field(default_factory=dict)

    @classmethod
    def from_metadata(cls, name: Optional[Hashable], metadata: Mapping[Hashable, Any]) -> "LevelData":
        """Level data with arbitrary metadata (e.g. props read from a file), as fields defaulting to None"""
        return cls(name=name, fields={MetadataField(key, default=None): value for key, value in metadata.items()})

    @classmethod
    def from_primitive(cls, prim: Primitive, fields: Iterable[LevelField] = ()) -> "LevelData":
        """The level data a Primitive holds, for the given fields; inverse of `apply_to`"""
        return cls(name=prim.label, fields={metadata_field: metadata_field.read(prim) for metadata_field in fields})

    def apply_to(self, prim: Primitive) -> None:
        """Assign this data to a Primitive: its name as label, and its fields as metadata"""
        if self.name is not None:
            prim.label = self.name
        for metadata_field, value in self.fields.items():
            metadata_field.write(prim, value)