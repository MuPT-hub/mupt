"""Tests for shared SAAMR role topology traversal helpers."""
# ruff: noqa: D103 ("undocumented public function")

import pytest

from mupt.chemistry import ELEMENTS
from mupt.chemistry.core import BondType
from mupt.interfaces._shared.topology import (
    _pdb_resname,
    build_saamr_role_topology_index,
    iter_saamr_residue_records,
)
from mupt.mupr.connection.connectors import Connector
from mupt.mupr.primitives import CompositePrimitive, RootPrimitive
from mupt.mupr.primitives.simple.atomic import AtomicPrimitive
from mupt.mupr.primitives.primitives_legacy import PrimitiveLegacy
from mupt.mupr.primitives.roles import PrimitiveRole, assign_SAAMR_roles


def _particle(label: str) -> PrimitiveLegacy:
    return PrimitiveLegacy(
        label=label, element=ELEMENTS[1], role=PrimitiveRole.PARTICLE
    )


def test_build_saamr_role_topology_index_allows_unassigned_grouping_nodes():
    universe = PrimitiveLegacy(label="universe", role=PrimitiveRole.UNIVERSE)
    group = PrimitiveLegacy(label="group")
    segment = PrimitiveLegacy(label="segment", role=PrimitiveRole.SEGMENT)
    residue = PrimitiveLegacy(label="residue", role=PrimitiveRole.RESIDUE)
    atom = _particle("H")

    universe.attach_child(group)
    group.attach_child(segment)
    segment.attach_child(residue)
    residue.attach_child(atom)

    index = build_saamr_role_topology_index(universe)

    assert index.segments == [segment]
    assert index.residues_by_segment[id(segment)] == [residue]
    assert index.particles_by_residue[id(residue)] == [atom]
    assert index.segment_of_node[id(atom)] is segment


def test_build_saamr_role_topology_index_rejects_empty_segment():
    universe = PrimitiveLegacy(label="universe", role=PrimitiveRole.UNIVERSE)
    universe.attach_child(PrimitiveLegacy(label="empty", role=PrimitiveRole.SEGMENT))

    with pytest.raises(ValueError, match="contains no RESIDUE"):
        build_saamr_role_topology_index(universe)


def test_build_saamr_role_topology_index_rejects_nested_residue():
    universe = PrimitiveLegacy(label="universe", role=PrimitiveRole.UNIVERSE)
    segment = PrimitiveLegacy(label="segment", role=PrimitiveRole.SEGMENT)
    residue = PrimitiveLegacy(label="residue", role=PrimitiveRole.RESIDUE)
    nested = PrimitiveLegacy(label="nested", role=PrimitiveRole.RESIDUE)
    atom = _particle("H")

    universe.attach_child(segment)
    segment.attach_child(residue)
    residue.attach_child(nested)
    nested.attach_child(atom)

    with pytest.raises(ValueError, match="nested RESIDUE"):
        build_saamr_role_topology_index(universe)


def test_pdb_resname_prefers_residue_metadata_for_instance_labels():
    resname = _pdb_resname(
        "head_styrene_000",
        {"head_styrene": "PSH"},
        metadata={"residue_name": "PSH"},
    )

    assert resname == "PSH"


#region Primitive (non-legacy) hierarchies
# GG: mirror the PrimitiveLegacy tests above, for the patched role comparisons
def _atom(label: str, atomic_num: int = 1) -> AtomicPrimitive:
    return AtomicPrimitive(element=ELEMENTS[atomic_num], label=label)


def _bond(atom1: AtomicPrimitive, atom2: AtomicPrimitive) -> None:
    conn1, conn2 = Connector(bondtype=BondType.SINGLE), Connector(bondtype=BondType.SINGLE)
    conn1.neighbor = conn2
    atom1.add_connector(conn1)
    atom2.add_connector(conn2)


def test_build_saamr_role_topology_index_allows_unassigned_grouping_nodes_primitive():
    atom = _atom("H")
    residue = CompositePrimitive(children=[atom], label="residue", role=PrimitiveRole.RESIDUE)
    segment = CompositePrimitive(children=[residue], label="segment", role=PrimitiveRole.SEGMENT)
    group = CompositePrimitive(children=[segment], label="group")  # left unassigned
    universe = RootPrimitive(children=[group], label="universe", role=PrimitiveRole.UNIVERSE)
    atom.role = PrimitiveRole.PARTICLE

    index = build_saamr_role_topology_index(universe)

    assert index.segments == [segment]
    assert index.residues_by_segment[id(segment)] == [residue]
    assert index.particles_by_residue[id(residue)] == [atom]
    assert index.segment_of_node[id(atom)] is segment


def test_build_saamr_role_topology_index_rejects_unassigned_root_primitive():
    residue = CompositePrimitive(children=[_atom("H")], label="residue")
    universe = RootPrimitive(children=[CompositePrimitive(children=[residue], label="segment")], label="universe")

    with pytest.raises(ValueError, match="assign_SAAMR_roles"):
        build_saamr_role_topology_index(universe)


def test_build_saamr_role_topology_index_rejects_empty_segment_primitive():
    empty = CompositePrimitive(children=[], label="empty", role=PrimitiveRole.SEGMENT)
    universe = RootPrimitive(children=[empty], label="universe", role=PrimitiveRole.UNIVERSE)

    with pytest.raises(ValueError, match="contains no RESIDUE"):
        build_saamr_role_topology_index(universe)


def test_build_saamr_role_topology_index_rejects_nested_residue_primitive():
    atom = _atom("H")
    nested = CompositePrimitive(children=[atom], label="nested", role=PrimitiveRole.RESIDUE)
    residue = CompositePrimitive(children=[nested], label="residue", role=PrimitiveRole.RESIDUE)
    segment = CompositePrimitive(children=[residue], label="segment", role=PrimitiveRole.SEGMENT)
    universe = RootPrimitive(children=[segment], label="universe", role=PrimitiveRole.UNIVERSE)
    atom.role = PrimitiveRole.PARTICLE

    with pytest.raises(ValueError, match="nested RESIDUE"):
        build_saamr_role_topology_index(universe)


def test_iter_saamr_residue_records_primitive():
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


def test_build_saamr_role_topology_index_has_no_bond_nodes_primitive():
    # N.B.: Primitive bonds come from cross_section, not internal_connections, so none are indexed
    c1, c2 = _atom("C1", 6), _atom("C2", 6)
    _bond(c1, c2)
    universe = RootPrimitive(
        children=[CompositePrimitive(children=[CompositePrimitive(children=[c1, c2], label="res")], label="seg")],
        label="universe",
    )
    assign_SAAMR_roles(universe)

    index = build_saamr_role_topology_index(universe)

    assert index.bond_nodes == []
    assert all(nodes == [] for nodes in index.bond_nodes_by_segment.values())
