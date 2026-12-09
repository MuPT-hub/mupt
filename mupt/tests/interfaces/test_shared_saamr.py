"""Tests for SAAMR role indexing and residue info of (non-legacy) Primitive hierarchies"""
# ruff: noqa: D103 ("undocumented public function")

import pytest

from mupt.chemistry import ELEMENTS
from mupt.interfaces._shared.saamr import (
    ResidueInfo,
    residue_info_of,
    build_saamr_role_topology_index,
    iter_saamr_residue_records,
)
from mupt.mupr.primitives import CompositePrimitive, RootPrimitive, SimplePrimitive
from mupt.mupr.primitives.simple.atomic import AtomicPrimitive
from mupt.mupr.primitives.roles import PrimitiveRole, assign_SAAMR_roles


#region Helpers
def _atom(label: str, atomic_num: int = 1) -> AtomicPrimitive:
    return AtomicPrimitive(element=ELEMENTS[atomic_num], label=label, role=PrimitiveRole.PARTICLE)

def _residue(*children, label: str = "residue", **kwargs) -> CompositePrimitive:
    return CompositePrimitive(children=list(children), label=label, role=PrimitiveRole.RESIDUE, **kwargs)

def _segment(*children, label: str = "segment") -> CompositePrimitive:
    return CompositePrimitive(children=list(children), label=label, role=PrimitiveRole.SEGMENT)

def _universe(*children) -> RootPrimitive:
    return RootPrimitive(children=list(children), label="universe", role=PrimitiveRole.UNIVERSE)

#region Index
def test_build_index_allows_unassigned_grouping_nodes():
    atom = _atom("H")
    residue = _residue(atom)
    segment = _segment(residue)
    group = CompositePrimitive(children=[segment], label="group")  # left unassigned
    index = build_saamr_role_topology_index(_universe(group))

    assert index.segments == [segment]
    assert index.residues_by_segment[segment] == [residue]
    assert index.particles_by_residue[residue] == [atom]
    assert index.segment_of_node[atom] is segment

def test_build_index_treats_unrecognized_roles_as_unassigned():
    # N.B.: unlike PrimitiveRole.from_str, an unrecognized role on a grouping node doesn't raise
    segment = _segment(_residue(_atom("H")))
    group = CompositePrimitive(children=[segment], label="group", role="not_a_role")

    assert build_saamr_role_topology_index(_universe(group)).segments == [segment]

@pytest.mark.parametrize(
    "make_universe, match",
    [
        # root without the universe role
        (
            lambda: RootPrimitive(children=[_segment(_residue(_atom("H")))], label="universe"),
            "assign_SAAMR_roles",
        ),
        (lambda: _universe(_segment()), "contains no RESIDUE"),
        (lambda: _universe(_segment(_residue())), "contains no PARTICLE"),
        (lambda: _universe(_segment(_segment(_residue(_atom("H"))))), "nested SEGMENT"),
        (lambda: _universe(_segment(_residue(_residue(_atom("H"))))), "nested RESIDUE"),
        (lambda: _universe(_residue(_atom("H"))), "must be enclosed by a SEGMENT"),
        # leaf without the particle role
        (
            lambda: _universe(_segment(_residue(AtomicPrimitive(element=ELEMENTS[1], label="H")))),
            "All leaves must have role",
        ),
        # particle which isn't an atom
        (
            lambda: _universe(_segment(_residue(SimplePrimitive(label="bead", role=PrimitiveRole.PARTICLE)))),
            "is not an atom",
        ),
    ],
    ids=[
        "unassigned-root",
        "empty-segment",
        "empty-residue",
        "nested-segment",
        "nested-residue",
        "residue-outside-segment",
        "leaf-not-particle",
        "particle-not-atom",
    ],
)
def test_build_index_rejects_invalid_hierarchies(make_universe, match):
    with pytest.raises(ValueError, match=match):
        build_saamr_role_topology_index(make_universe())

#region Records
def test_iter_saamr_residue_records():
    # strict-depth SAAMR system, with roles assigned by depth: two residues in one segment, one in another
    res1 = CompositePrimitive(children=[_atom("C1", 6), _atom("C2", 6)], label="res1")
    res2 = CompositePrimitive(children=[_atom("O3", 8)], label="res2")
    water = CompositePrimitive(children=[_atom("O1", 8)], label="water")
    universe = RootPrimitive(
        children=[
            CompositePrimitive(children=[res1, res2], label="chain"),
            CompositePrimitive(children=[water], label="solvent"),
        ],
        label="universe",
    )
    assign_SAAMR_roles(universe)

    records = list(iter_saamr_residue_records(build_saamr_role_topology_index(universe)))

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

#region Residue info
def test_residue_info_of_falls_back_on_label_and_index():
    assert residue_info_of(_residue(_atom("H"), label="head_styrene_000"), residue_idx=3) == ResidueInfo(
        name="head_styrene_000", number=3, chain_id="", monomer_class=""
    )

def test_residue_info_of_prefers_stored_metadata():
    residue = _residue(
        _atom("H"),
        label="ALA_000",
        metadata={"residue_name": "ALA", "residue_number": 101, "chain_id": "B", "monomer_class": "AA"},
    )
    info = residue_info_of(residue, residue_idx=1)

    assert (info.name, info.number, info.chain_id, info.monomer_class) == ("ALA", 101, "B", "AA")

def test_residue_info_identity_ignores_monomer_class():
    # N.B.: name, number, and chain identify a residue, so ResidueInfo can key residue groupings
    info, reclassed = ResidueInfo("ALA", 1, "A", monomer_class="AA"), ResidueInfo("ALA", 1, "A")

    assert info == reclassed
    assert len({info, reclassed, ResidueInfo("ALA", 2, "A"), ResidueInfo("ALA", 1, "B")}) == 3
