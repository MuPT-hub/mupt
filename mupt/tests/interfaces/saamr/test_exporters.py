"""Tests for flat, per-atom rows generated from SAAMR-like hierarchies, alone or on their atomic cross-section"""
# ruff: noqa: D103 ("undocumented public function")

from dataclasses import FrozenInstanceError
from itertools import groupby
from operator import attrgetter

import pytest

from mupt.chemistry.core import BOND_TYPE_ATTR, BondType
from mupt.interfaces._shared.linkers import linkers_by_anchor
from mupt.interfaces.saamr import SAAMR_ROW_ATTR, iter_saamr_atoms, saamr_cross_section
from mupt.mupr.primitives import CompositePrimitive, RootPrimitive
from mupt.mupr.primitives.roles import assign_SAAMR_roles
from mupt.mupr.primitives.predicates import has_strict_SAAMR_depth, is_atom
from mupt.tests.interfaces.conftest import bond, port, saamr_atom, saamr_residue, saamr_segment, saamr_universe


#region Rows
def test_iter_saamr_atoms():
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

    # positions are generated from 0: within the parent, and across the whole hierarchy
    assert [
        (
            row.segment.label, row.segment_position,
            row.residue.label, row.residue_position, row.residue_global_position,
            row.atom.label, row.atom_position, row.atom_global_position,
        )
        for row in iter_saamr_atoms(universe)
    ] == [
        ("chain", 0, "res1", 0, 0, "C1", 0, 0),
        ("chain", 0, "res1", 0, 0, "C2", 1, 1),
        ("chain", 0, "res2", 1, 1, "O3", 0, 2),
        ("solvent", 1, "water", 0, 2, "O1", 0, 3),
    ]

def test_rows_position_residues_through_block_nodes():
    # GG: e.g. a block copolymer chain; SAAMR-like, but not strict SAAMR
    block_a = CompositePrimitive(children=[saamr_residue(saamr_atom(), label="A") for _ in range(2)], label="blockA")
    block_b = CompositePrimitive(children=[saamr_residue(saamr_atom(), label="B") for _ in range(3)], label="blockB")
    universe = saamr_universe(saamr_segment(block_a, block_b))

    assert not has_strict_SAAMR_depth(universe)
    # residues are positioned through the blocks within their segment, not per block
    assert [(row.residue.label, row.residue_position) for row in iter_saamr_atoms(universe)] == [
        ("A", 0), ("A", 1), ("B", 2), ("B", 3), ("B", 4),
    ]

def test_rows_group_by_residue_identity():
    # N.B.: residues are grouped by identity, so repeated names stay apart
    universe = saamr_universe(
        saamr_segment(saamr_residue(saamr_atom(), saamr_atom()), saamr_residue(saamr_atom()), label="A"),
        saamr_segment(saamr_residue(saamr_atom()), label="B"),
    )
    grouped = [
        (segment.label, [len(list(residue_rows)) for _, residue_rows in groupby(segment_rows, key=attrgetter("residue"))])
        for segment, segment_rows in groupby(iter_saamr_atoms(universe), key=attrgetter("segment"))
    ]

    assert grouped == [("A", [2, 1]), ("B", [1])]

def test_validates_on_calling():
    # N.B.: raises on calling, before any rows are iterated over
    with pytest.raises(ValueError, match="contains no PARTICLE"):
        iter_saamr_atoms(saamr_universe(saamr_segment(saamr_residue())))

def test_rows_are_frozen():
    row = next(iter_saamr_atoms(saamr_universe(saamr_segment(saamr_residue(saamr_atom())))))

    with pytest.raises(FrozenInstanceError):
        row.atom_position = 1

def test_rows_store_nothing_on_primitives():
    universe = saamr_universe(saamr_segment(saamr_residue(saamr_atom())))
    list(iter_saamr_atoms(universe))

    assert all(not prim.metadata for prim in (universe, *universe.descendants))

#region Cross-section
def _bonded_universe():
    """
    universe
    └── segment
        ├── r1: a1 (port 1)
        ├── block
        │   └── r2: b1
        └── r3: c1

    Bonds: a1=b1 (DOUBLE), b1-c1; r2 sits deeper (inside the block) than r1 and r3
    """
    a1, b1, c1 = saamr_atom("C", "a1"), saamr_atom("C", "b1"), saamr_atom("C", "c1")
    bond(a1, b1, BondType.DOUBLE)
    bond(b1, c1)
    port(a1, label=1)
    universe = saamr_universe(saamr_segment(
        saamr_residue(a1, label="r1"),
        CompositePrimitive(children=[saamr_residue(b1, label="r2")], label="block"),
        saamr_residue(c1, label="r3"),
    ))
    return universe, (a1, b1, c1)

def test_saamr_cross_section_nodes_in_hierarchy_order():
    universe, (a1, b1, c1) = _bonded_universe()

    # N.B.: the plain cross-section is breadth-first, so the deeper b1 comes last
    assert list(universe.cross_section(predicate=is_atom).nodes) == [a1, c1, b1]
    assert list(saamr_cross_section(universe).nodes) == [a1, b1, c1]

def test_saamr_cross_section_rows_match_iter_saamr_atoms():
    universe, _ = _bonded_universe()
    graph = saamr_cross_section(universe)

    assert [graph.nodes[atom][SAAMR_ROW_ATTR] for atom in graph.nodes] == list(iter_saamr_atoms(universe))

def test_saamr_cross_section_keeps_edges_and_bond_types():
    universe, (a1, b1, c1) = _bonded_universe()
    graph = saamr_cross_section(universe)

    assert {frozenset(edge) for edge in graph.edges} == {frozenset((a1, b1)), frozenset((b1, c1))}
    assert graph.edges[a1, b1][BOND_TYPE_ATTR] == BondType.DOUBLE

def test_saamr_cross_section_works_with_linkers():
    # N.B.: rows are node attributes, so nodes are still Primitives
    universe, (a1, _, _) = _bonded_universe()
    graph = saamr_cross_section(universe)

    assert {anchor: len(conns) for anchor, conns in linkers_by_anchor(graph).items()} == {a1: 1}

def test_saamr_cross_section_validates():
    with pytest.raises(ValueError, match="contains no PARTICLE"):
        saamr_cross_section(saamr_universe(saamr_segment(saamr_residue())))

def test_saamr_cross_section_stores_nothing_on_primitives():
    universe, _ = _bonded_universe()
    saamr_cross_section(universe)

    assert all(not prim.metadata for prim in (universe, *universe.descendants))
