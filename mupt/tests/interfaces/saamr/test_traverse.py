"""Tests for role predicates and level-by-level validation of SAAMR-like hierarchies"""
# ruff: noqa: D103 ("undocumented public function")

import pytest

from mupt.interfaces.saamr import (
    is_residue,
    is_saamr_role_hierarchy,
    traverse_and_validate_saamr_levels,
)
from mupt.mupr.primitives import CompositePrimitive, RootPrimitive, SimplePrimitive
from mupt.mupr.primitives.roles import PrimitiveRole
from mupt.tests.interfaces.conftest import saamr_atom, saamr_residue, saamr_segment, saamr_universe


#region Role predicates
def test_role_predicates():
    residue = saamr_residue(saamr_atom())

    assert is_residue(residue)
    assert not is_residue(saamr_segment(residue))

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
                CompositePrimitive(
                    children=[saamr_segment(saamr_residue(saamr_atom()))],
                    label="inner",
                    role=PrimitiveRole.UNIVERSE,
                ),
            ),
            "contains UNIVERSE 'inner' where a SEGMENT was expected",
        ),
        (lambda: saamr_universe(saamr_segment()), "SEGMENT 'segment' contains no RESIDUE"),
        (lambda: saamr_universe(saamr_segment(saamr_residue())), "RESIDUE 'residue' contains no PARTICLE"),
        (
            lambda: saamr_universe(saamr_segment(saamr_segment(saamr_residue(saamr_atom()), label="inner"))),
            "contains SEGMENT 'inner' where a RESIDUE was expected",
        ),
        (
            lambda: saamr_universe(saamr_segment(saamr_residue(saamr_residue(saamr_atom(), label="inner")))),
            "contains RESIDUE 'inner' where a PARTICLE was expected",
        ),
        (
            lambda: saamr_universe(saamr_residue(saamr_atom())),
            "UNIVERSE 'universe' contains RESIDUE 'residue' where a SEGMENT was expected",
        ),
        # no segment anywhere
        (
            lambda: saamr_universe(CompositePrimitive(children=[saamr_atom(label="H1")], label="group")),
            "contains PARTICLE 'H1' where a SEGMENT was expected",
        ),
        # particle role on a Primitive with children
        (
            lambda: saamr_universe(saamr_segment(saamr_residue(
                CompositePrimitive(children=[saamr_atom()], label="p", role=PrimitiveRole.PARTICLE)
            ))),
            "PARTICLE 'p' is not an atom",
        ),
        # leaf without the particle role
        (
            lambda: saamr_universe(saamr_segment(saamr_residue(SimplePrimitive(label="H")))),
            "contains unassigned leaf 'H' where a PARTICLE was expected",
        ),
        # particle which isn't an atom
        (
            lambda: saamr_universe(saamr_segment(saamr_residue(
                SimplePrimitive(label="bead", role=PrimitiveRole.PARTICLE)
            ))),
            "PARTICLE 'bead' is not an atom",
        ),
        # atom directly under a segment, outside any residue
        (
            lambda: saamr_universe(saamr_segment(saamr_residue(saamr_atom()), saamr_atom(label="H1"))),
            "SEGMENT 'segment' contains PARTICLE 'H1' where a RESIDUE was expected",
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
def test_rejects_invalid_hierarchies(make_universe, match):
    with pytest.raises(ValueError, match=match):
        traverse_and_validate_saamr_levels(make_universe())

def test_validation_reports_errors_by_level():
    # the empty residue comes first in the hierarchy, but segment-level errors are checked before residue-level ones
    universe = saamr_universe(
        saamr_segment(saamr_residue(), label="first"),
        saamr_segment(saamr_atom(label="H1"), label="second"),
    )

    with pytest.raises(ValueError, match="SEGMENT 'second' contains PARTICLE 'H1'"):
        traverse_and_validate_saamr_levels(universe)

#region Levels
def test_levels_in_hierarchy_order():
    a1, a2, a3 = saamr_atom(label="A1"), saamr_atom(label="A2"), saamr_atom(label="A3")
    r1, r2 = saamr_residue(a1, a2, label="r1"), saamr_residue(a3, label="r2")
    s1 = saamr_segment(r1, r2, label="s1")
    segments, residues_of, atoms_of = traverse_and_validate_saamr_levels(saamr_universe(s1))

    assert segments == [s1]
    assert residues_of == {s1: [r1, r2]}
    assert atoms_of == {r1: [a1, a2], r2: [a3]}

def test_grouping_nodes_are_transparent():
    residue = saamr_residue(saamr_atom())
    segment = saamr_segment(residue)
    group = CompositePrimitive(children=[segment], label="group")  # left unassigned
    segments, residues_of, _ = traverse_and_validate_saamr_levels(saamr_universe(group))

    assert segments == [segment]
    assert residues_of[segment] == [residue]

def test_unrecognized_roles_are_transparent():
    # N.B.: unlike PrimitiveRole.from_str, an unrecognized role on a grouping node doesn't raise
    segment = saamr_segment(saamr_residue(saamr_atom()))
    group = CompositePrimitive(children=[segment], label="group", role="not_a_role")

    assert traverse_and_validate_saamr_levels(saamr_universe(group))[0] == [segment]

def test_residues_at_mixed_depths_keep_hierarchy_order():
    # N.B.: a breadth-first search would find r1 and r3 before r2, which sits deeper inside a block
    r1, r2, r3 = (saamr_residue(saamr_atom(), label=label) for label in ("r1", "r2", "r3"))
    segment = saamr_segment(r1, CompositePrimitive(children=[r2], label="block"), r3)
    _, residues_of, _ = traverse_and_validate_saamr_levels(saamr_universe(segment))

    assert residues_of[segment] == [r1, r2, r3]
