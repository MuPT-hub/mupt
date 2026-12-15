"""Tests for defaulted metadata fields and label aliases on SAAMR-level Primitives"""
# ruff: noqa: D103 ("undocumented public function")

import pytest

from mupt.interfaces.saamr import LevelData, LevelField, MetadataField, MetadataLabelAlias
from mupt.tests.interfaces.conftest import saamr_atom, saamr_residue


#region Metadata fields
def test_metadata_field_stores_only_non_defaults():
    residue = saamr_residue(saamr_atom())
    field = MetadataField("monomer_class", default="")

    assert field.read(residue) == ""
    field.write(residue, "AA")
    assert (field.read(residue), residue.metadata) == ("AA", {"monomer_class": "AA"})
    field.write(residue, "")  # writing the default removes the stored value
    assert residue.metadata == {}

#region Label aliases
def test_label_alias_reads_metadata_over_label():
    residue = saamr_residue(saamr_atom(), label="R")
    alias = MetadataLabelAlias("residue_name")

    assert alias.read(residue) == "R"  # falls back to the label
    residue.metadata["residue_name"] = "ALA"
    assert alias.read(residue) == "ALA"

def test_label_alias_reads_any_stored_value():
    # N.B.: checks for the key, so a value stored deliberately (even a falsy one) is returned, not the label
    residue = saamr_residue(saamr_atom(), label="R")
    residue.metadata["residue_name"] = None

    assert MetadataLabelAlias("residue_name").read(residue) is None

def test_label_alias_as_label_writes_label():
    residue = saamr_residue(saamr_atom(), label="R")
    MetadataLabelAlias("residue_name", as_label=True).write(residue, "ALA")

    assert (residue.label, residue.metadata) == ("ALA", {})

def test_label_alias_as_label_clears_stale_metadata():
    # N.B.: otherwise the stale metadata would be read in preference to the new label
    residue = saamr_residue(saamr_atom(), label="R")
    residue.metadata["residue_name"] = "OLD"
    alias = MetadataLabelAlias("residue_name", as_label=True)
    alias.write(residue, "NEW")

    assert (alias.read(residue), residue.label, residue.metadata) == ("NEW", "NEW", {})

def test_label_alias_as_metadata_leaves_label():
    residue = saamr_residue(saamr_atom(), label="R")
    alias = MetadataLabelAlias("residue_name", as_label=False)
    alias.write(residue, "ALA")

    assert (alias.read(residue), residue.label, residue.metadata) == ("ALA", "R", {"residue_name": "ALA"})

def test_label_alias_as_metadata_stores_only_values_differing_from_label():
    # N.B.: the label acts as the default, as for a MetadataField
    residue = saamr_residue(saamr_atom(), label="R")
    alias = MetadataLabelAlias("residue_name", as_label=False)
    alias.write(residue, "ALA")
    alias.write(residue, "R")  # equal to the label, so the stored copy is cleared

    assert (alias.read(residue), residue.metadata) == ("R", {})

#region Level fields
@pytest.mark.parametrize(
    "level_field",
    [MetadataField("monomer_class", default=""), MetadataLabelAlias("residue_name")],
)
def test_fields_satisfy_level_field(level_field: LevelField):
    # N.B.: structural typing; LevelField only requires a key, read, and write
    residue = saamr_residue(saamr_atom())
    level_field.write(residue, "AA")

    assert level_field.read(residue) == "AA"

def test_level_data_writes_label_aliases_after_name():
    residue = saamr_residue(saamr_atom(), label="R")
    alias, monomer_class = MetadataLabelAlias("residue_name", as_label=False), MetadataField("monomer_class", default="")
    LevelData(name="X", fields={alias: "ALA", monomer_class: "AA"}).apply_to(residue)

    assert (residue.label, residue.metadata) == ("X", {"residue_name": "ALA", "monomer_class": "AA"})
    assert LevelData.from_primitive(residue, [alias, monomer_class]) == LevelData(
        name="X", fields={alias: "ALA", monomer_class: "AA"},
    )

