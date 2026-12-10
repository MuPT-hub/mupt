"""Tests for SAAMR role indexing and residue info of (non-legacy) Primitive hierarchies"""
# ruff: noqa: D103 ("undocumented public function")

from dataclasses import FrozenInstanceError

import pytest

from mupt.interfaces._shared.saamr import (
    ResidueInfo,
    atom_names_of,
    ATOM_NAME_KEY,
    RESIDUE_NAME_KEY,
    RESIDUE_NUMBER_KEY,
    CHAIN_ID_KEY,
    MONOMER_CLASS_KEY,
    validate_saamr_role_hierarchy,
    is_saamr_role_hierarchy,
    build_saamr_role_topology_index,
    saamr_residue_records,
)
from mupt.mupr.primitives import CompositePrimitive, RootPrimitive, SimplePrimitive
from mupt.mupr.primitives.roles import PrimitiveRole, assign_SAAMR_roles
from mupt.mupr.primitives.predicates import has_strict_SAAMR_depth
from mupt.tests.interfaces.conftest import saamr_atom, saamr_residue, saamr_segment, saamr_universe


#region Validation
def test_is_saamr_role_hierarchy():
    valid = saamr_universe(saamr_segment(saamr_residue(saamr_atom())))
    invalid = saamr_universe(saamr_segment(saamr_segment(saamr_residue(saamr_atom()))))

    assert is_saamr_role_hierarchy(valid)
    assert not is_saamr_role_hierarchy(invalid)

@pytest.mark.parametrize(
    "make_universe, match",
    [
        # root without the universe role
        (
            lambda: RootPrimitive(children=[saamr_segment(saamr_residue(saamr_atom()))], label="universe"),
            "assign_SAAMR_roles",
        ),
        # universe role on a Primitive other than the root
        (
            lambda: saamr_universe(
                saamr_segment(saamr_residue(saamr_atom())),
                CompositePrimitive(
                    children=[saamr_segment(saamr_residue(saamr_atom()))],
                    label="inner",
                    role=PrimitiveRole.UNIVERSE,
                ),
            ),
            "'inner' found below the root",
        ),
        (lambda: saamr_universe(saamr_segment()), "contains no RESIDUE"),
        (lambda: saamr_universe(saamr_segment(saamr_residue())), "contains no PARTICLE"),
        (lambda: saamr_universe(saamr_segment(saamr_segment(saamr_residue(saamr_atom())))), "nested SEGMENT"),
        (lambda: saamr_universe(saamr_segment(saamr_residue(saamr_residue(saamr_atom())))), "nested RESIDUE"),
        (lambda: saamr_universe(saamr_residue(saamr_atom())), "must be enclosed by a SEGMENT"),
        # no segment anywhere
        (
            lambda: saamr_universe(CompositePrimitive(children=[saamr_atom()], label="group")),
            "No SEGMENT-role Primitives",
        ),
        # particle role on a Primitive with children
        (
            lambda: saamr_universe(saamr_segment(saamr_residue(
                CompositePrimitive(children=[saamr_atom()], label="p", role=PrimitiveRole.PARTICLE)
            ))),
            "PARTICLE-role Primitives must be leaves",
        ),
        # leaf without the particle role
        (
            lambda: saamr_universe(saamr_segment(saamr_residue(SimplePrimitive(label="H")))),
            "All leaves must have role",
        ),
        # particle which isn't an atom
        (
            lambda: saamr_universe(saamr_segment(saamr_residue(SimplePrimitive(label="bead", role=PrimitiveRole.PARTICLE)))),
            "is not an atom",
        ),
        # atom directly under a segment, outside any residue
        (
            lambda: saamr_universe(saamr_segment(saamr_residue(saamr_atom()), saamr_atom())),
            "must be enclosed by RESIDUE and SEGMENT",
        ),
    ],
    ids=[
        "unassigned-root",
        "universe-below-root",
        "empty-segment",
        "empty-residue",
        "nested-segment",
        "nested-residue",
        "residue-outside-segment",
        "no-segment",
        "particle-not-leaf",
        "leaf-not-particle",
        "particle-not-atom",
        "particle-outside-residue",
    ],
)
@pytest.mark.parametrize(
    "check",
    [validate_saamr_role_hierarchy, build_saamr_role_topology_index, saamr_residue_records],
)
def test_rejects_invalid_hierarchies(check, make_universe, match):
    # N.B.: building the index (and so the records) validates first, so all raise the same errors
    with pytest.raises(ValueError, match=match):
        check(make_universe())

def test_validation_reports_errors_by_priority():
    # the empty residue comes first in the hierarchy, but nesting is checked before emptiness
    universe = saamr_universe(
        saamr_segment(saamr_residue(), label="first"),
        saamr_segment(saamr_segment(saamr_residue(saamr_atom()), label="inner"), label="outer"),
    )

    with pytest.raises(ValueError, match=r"SEGMENT 'outer' contains nested SEGMENT\(s\) \['inner'\]"):
        validate_saamr_role_hierarchy(universe)

def test_validation_names_outermost_enclosing_segment():
    universe = saamr_universe(
        saamr_segment(saamr_segment(saamr_segment(saamr_residue(saamr_atom())), label="mid"), label="top")
    )

    with pytest.raises(ValueError, match=r"SEGMENT 'top' contains nested SEGMENT\(s\) \['mid'\]"):
        validate_saamr_role_hierarchy(universe)

#region Index
def test_build_index_allows_unassigned_grouping_nodes():
    atom = saamr_atom()
    residue = saamr_residue(atom)
    segment = saamr_segment(residue)
    group = CompositePrimitive(children=[segment], label="group")  # left unassigned
    index = build_saamr_role_topology_index(saamr_universe(group))

    assert index.segments == [segment]
    assert index.residues_by_segment[segment] == [residue]
    assert index.particles_by_residue[residue] == [atom]
    assert index.segment_of_node[atom] is segment
    assert index.segment_of_node[segment] is segment
    assert group not in index.segment_of_node

def test_build_index_treats_unrecognized_roles_as_unassigned():
    # N.B.: unlike PrimitiveRole.from_str, an unrecognized role on a grouping node doesn't raise
    segment = saamr_segment(saamr_residue(saamr_atom()))
    group = CompositePrimitive(children=[segment], label="group", role="not_a_role")

    assert build_saamr_role_topology_index(saamr_universe(group)).segments == [segment]

def test_index_is_frozen():
    index = build_saamr_role_topology_index(saamr_universe(saamr_segment(saamr_residue(saamr_atom()))))

    with pytest.raises(FrozenInstanceError):
        index.segments = []

#region Records
def test_saamr_residue_records():
    # strict-depth SAAMR system, with roles assigned by depth: two residues in one segment, one in another
    res1 = CompositePrimitive(children=[saamr_atom("C", "C1"), saamr_atom("C", "C2")], label="res1")
    res2 = CompositePrimitive(children=[saamr_atom("O", "O3")], label="res2")
    water = CompositePrimitive(children=[saamr_atom("O", "O1")], label="water")
    universe = RootPrimitive(
        children=[
            CompositePrimitive(children=[res1, res2], label="chain"),
            CompositePrimitive(children=[water], label="solvent"),
        ],
        label="universe",
    )
    assign_SAAMR_roles(universe)

    records = saamr_residue_records(universe)

    assert [
        (rec.segment.label, rec.segment_idx, rec.residue_idx, rec.residue_global_idx, rec.residue.label)
        for rec in records
    ] == [
        ("chain", 0, 1, 0, "res1"),
        ("chain", 0, 2, 1, "res2"),
        ("solvent", 1, 1, 2, "water"),
    ]
    assert [[atom.label for atom in rec.particles] for rec in records] == [["C1", "C2"], ["O3"], ["O1"]]
    # residue info falls back on the label and the per-segment index
    assert [rec.info for rec in records] == [
        ResidueInfo(name="res1", number=1),
        ResidueInfo(name="res2", number=2),
        ResidueInfo(name="water", number=1),
    ]

def test_records_number_residues_through_block_nodes():
    # GG: e.g. a block copolymer chain; SAAMR-like, but not strict SAAMR
    block_a = CompositePrimitive(children=[saamr_residue(saamr_atom(), label="A") for _ in range(2)], label="blockA")
    block_b = CompositePrimitive(children=[saamr_residue(saamr_atom(), label="B") for _ in range(3)], label="blockB")
    universe = saamr_universe(saamr_segment(block_a, block_b))

    assert not has_strict_SAAMR_depth(universe)
    # residues are numbered through the blocks within their segment, not per block
    assert [(record.residue.label, record.residue_idx) for record in saamr_residue_records(universe)] == [
        ("A", 1), ("A", 2), ("B", 3), ("B", 4), ("B", 5),
    ]

#region Residue info
def test_residue_info_from_primitive_falls_back_on_label_and_index():
    residue = saamr_residue(saamr_atom(), label="head_styrene_000")

    assert ResidueInfo.from_primitive(residue, residue_idx=3) == ResidueInfo(
        name="head_styrene_000", number=3, chain_id="", monomer_class=""
    )

def test_residue_info_from_primitive_prefers_stored_metadata():
    residue = saamr_residue(
        saamr_atom(),
        label="ALA_000",
        metadata={"residue_name": "ALA", "residue_number": 101, "chain_id": "B", "monomer_class": "AA"},
    )
    info = ResidueInfo.from_primitive(residue, residue_idx=1)

    assert (info.name, info.number, info.chain_id, info.monomer_class) == ("ALA", 101, "B", "AA")

def test_residue_info_from_primitive_converts_stored_residue_number():
    residue = saamr_residue(saamr_atom(), metadata={RESIDUE_NUMBER_KEY: "101"})
    assert ResidueInfo.from_primitive(residue, residue_idx=1).number == 101

    residue = saamr_residue(saamr_atom(), metadata={RESIDUE_NUMBER_KEY: "one"})
    with pytest.raises(ValueError):
        ResidueInfo.from_primitive(residue, residue_idx=1)

def test_residue_info_to_metadata_writes_every_field():
    assert ResidueInfo("GLY", 2).to_metadata() == {
        RESIDUE_NAME_KEY: "GLY",
        RESIDUE_NUMBER_KEY: 2,
        CHAIN_ID_KEY: "",
        MONOMER_CLASS_KEY: "",
    }

def test_residue_info_metadata_round_trip():
    info = ResidueInfo("ALA", 101, "B", monomer_class="AA")
    restored = ResidueInfo.from_primitive(saamr_residue(saamr_atom(), metadata=info.to_metadata()), residue_idx=1)

    assert restored == info
    assert restored.monomer_class == "AA"  # N.B.: not part of equality, so checked separately

def test_residue_info_identity_ignores_monomer_class():
    # N.B.: name, number, and chain identify a residue, so ResidueInfo can key residue groupings
    info, reclassed = ResidueInfo("ALA", 1, "A", monomer_class="AA"), ResidueInfo("ALA", 1, "A")

    assert info == reclassed
    assert len({info, reclassed, ResidueInfo("ALA", 2, "A"), ResidueInfo("ALA", 1, "B")}) == 3

#region Atom names
def test_atom_names_of():
    # stored names take priority; generated names count per element, skipping names already stored
    named = saamr_atom("C", "named")
    named.metadata[ATOM_NAME_KEY] = "C1"
    carbon, hydrogen1, hydrogen2 = saamr_atom("C", "c"), saamr_atom("H", "h1"), saamr_atom("H", "h2")
    names = atom_names_of([named, carbon, hydrogen1, hydrogen2])

    assert [names[prim] for prim in (named, carbon, hydrogen1, hydrogen2)] == ["C1", "C2", "H1", "H2"]

def test_atom_names_of_keeps_repeated_stored_names():
    # N.B.: stored names are kept as-is, even if they repeat; only generated names are made unique
    alpha1, alpha2, carbon = saamr_atom("C", "a1"), saamr_atom("C", "a2"), saamr_atom("C", "c")
    alpha1.metadata[ATOM_NAME_KEY] = alpha2.metadata[ATOM_NAME_KEY] = "CA"
    names = atom_names_of([alpha1, alpha2, carbon])

    assert [names[prim] for prim in (alpha1, alpha2, carbon)] == ["CA", "CA", "C1"]
