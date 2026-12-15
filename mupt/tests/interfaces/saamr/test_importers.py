"""Tests for assembling SAAMR hierarchies from flat, per-atom descriptions"""
# ruff: noqa: D103 ("undocumented public function")

import pytest

from mupt.geometry.shapes import PointCloud
from mupt.interfaces.saamr import (
    LevelData,
    MetadataField,
    SAAMRAtomEntry,
    assemble_saamr_hierarchy,
    is_saamr_role_hierarchy,
)
from mupt.tests.interfaces.conftest import saamr_atom, saamr_residue, saamr_segment


#region Level data
def test_level_data_round_trip():
    field = MetadataField("monomer_class", default="")
    residue = saamr_residue(saamr_atom())
    LevelData(name="ALA", fields={field: "AA"}).apply_to(residue)

    assert (residue.label, residue.metadata) == ("ALA", {"monomer_class": "AA"})
    assert LevelData.from_primitive(residue, [field]) == LevelData(name="ALA", fields={field: "AA"})

def test_level_data_without_name_keeps_label():
    residue = saamr_residue(saamr_atom(), label="kept")
    LevelData().apply_to(residue)

    assert residue.label == "kept"

def test_level_data_from_metadata():
    segment = saamr_segment(saamr_residue(saamr_atom()))
    LevelData.from_metadata("A", {"_Name": "mol", "source": None}).apply_to(segment)

    # N.B.: fields from arbitrary metadata default to None, so None values aren't stored
    assert (segment.label, segment.metadata) == ("A", {"_Name": "mol"})

#region Assembly
def _entry(atom, segment_key, residue_key, residue_name, segment_name="A", fields=None) -> SAAMRAtomEntry:
    return SAAMRAtomEntry(
        atom=atom,
        segment_key=segment_key,
        residue_key=residue_key,
        segment=LevelData(name=segment_name),
        residue=LevelData(name=residue_name, fields=fields or {}),
    )

def test_assemble_groups_atoms_once_per_residue_and_segment():
    c1, c2, o1, h1 = saamr_atom("C", "C1"), saamr_atom("C", "C2"), saamr_atom("O", "O1"), saamr_atom("H", "H1")
    universe = assemble_saamr_hierarchy(
        [
            _entry(c1, 0, ("A", 1), "ALA"),
            _entry(o1, 0, ("A", 2), "GLY"),
            _entry(c2, 0, ("A", 1), "ALA"),  # scattered from its residue's other atom
            _entry(h1, 1, ("B", 1), "HOH", segment_name="B"),
        ],
        label="system",
    )

    assert is_saamr_role_hierarchy(universe)
    assert universe.label == "system"
    assert [(seg.label, [(res.label, [atom.label for atom in res.children]) for res in seg.children])
            for seg in universe.children] == [
        ("A", [("ALA", ["C1", "C2"]), ("GLY", ["O1"])]),
        ("B", [("HOH", ["H1"])]),
    ]
    # N.B.: keys (which here hold residue numbers) are discarded, so nothing index-like is stored
    assert all(not prim.metadata for prim in (universe, *universe.descendants))

def test_assemble_keeps_repeated_residue_names_apart_by_key():
    atoms = [saamr_atom("C", f"C{i}") for i in range(3)]
    universe = assemble_saamr_hierarchy([_entry(atom, 0, i, "PEO") for i, atom in enumerate(atoms)])

    assert [res.label for res in universe.children[0].children] == ["PEO", "PEO", "PEO"]

def test_assemble_shapes_from_atom_shapes():
    atoms = [saamr_atom("C", "C1"), saamr_atom("C", "C2")]
    for x, atom in enumerate(atoms):
        atom.shape = PointCloud(positions=[[float(x), 0.0, 0.0]])
    universe = assemble_saamr_hierarchy([_entry(atom, 0, 0, "RES") for atom in atoms])
    residue = universe.children[0].children[0]

    assert residue.shape.positions.shape == (2, 3)

    no_shapes = assemble_saamr_hierarchy([_entry(saamr_atom("C", "C1"), 0, 0, "RES")])
    assert no_shapes.children[0].children[0].shape is None

def test_assemble_rejects_disagreeing_residue_data():
    field = MetadataField("monomer_class", default="")
    entries = [
        _entry(saamr_atom("C", "C1"), 0, 1, "ALA", fields={field: "AA"}),
        _entry(saamr_atom("C", "C2"), 0, 1, "ALA", fields={field: "OTHER"}),
    ]
    with pytest.raises(ValueError, match="residue 1 disagree"):
        assemble_saamr_hierarchy(entries)

def test_assemble_rejects_no_atoms():
    with pytest.raises(ValueError, match="no atoms"):
        assemble_saamr_hierarchy([])
