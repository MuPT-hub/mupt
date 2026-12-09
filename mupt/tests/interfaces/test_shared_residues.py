"""Tests for assigning cross-section nodes to residues, and ordering and splitting them into molecules"""
# ruff: noqa: D103 ("undocumented public function")

from typing import Iterable

import pytest

from anytree import PreOrderIter
from networkx import Graph

from mupt.mupr.primitives import RootPrimitive, SimplePrimitive
from mupt.mupr.primitives.roles import PrimitiveRole
from mupt.mupr.primitives.predicates import is_simple, has_depth_factory
from mupt.interfaces._shared.residues import (
    has_leaf_within_factory,
    is_residue,
    default_residue_predicate_factory,
    residue_map,
    contiguous_order,
    ordered_components,
    molecule_owner,
    split_residues,
)


#region Helpers
def _is_contiguous(ranks: Iterable[int]) -> bool:
    """Whether some ranks form one unbroken run"""
    ranks = sorted(ranks)
    return ranks == list(range(ranks[0], ranks[0] + len(ranks)))

def _residue_labels(xsec: Graph, root, residue_predicate=None) -> dict[str, str]:
    """Label of each node of a cross-section, mapped to the label of its residue"""
    return {
        node.label: residue.label
        for node, residue in residue_map(root, xsec, residue_predicate).items()
    }

def _has_label_in(*labels: str):
    """Residue predicate selecting Primitives by label"""
    return lambda prim: prim.label in labels

# N.B.: has_depth_factory counts depth from the tree root (sys); for the chain,
# depth 2 is A, B, c and depth 3 is a1, a2, B1, B2
XSEC_PREDICATES = {
    "leaves": is_simple,
    "depth-2": has_depth_factory(2),
    "depth-3": has_depth_factory(3),  # leaves c out of the cross-section
    "mixed": _has_label_in("A", "B1", "b3", "b4", "c", "P", "q"),
}

#region Predicates
@pytest.mark.parametrize(
    "label, height, expected",
    [
        ("a1", 0, True),   # a leaf counts even at height 0
        ("A", 0, False),
        ("A", 1, True),
        ("B", 1, False),   # only composite children
        ("B", 2, True),
    ],
)
def test_has_leaf_within(system, label, height, expected):
    assert has_leaf_within_factory(height)(system[label]) is expected

@pytest.mark.parametrize(
    "role, expected",
    [
        (None, False),  # left at the default role
        (PrimitiveRole.RESIDUE, True),
        ("not_a_role", False),  # unrecognized roles don't raise
    ],
)
def test_is_residue(system, role, expected):
    prim = system["B"]
    if role is not None:
        prim.role = role
    assert is_residue(prim) is expected

# N.B.: the only test which exercises the RootPrimitive exclusion; in `system`,
# sys has no direct leaf, so would never be selected anyway
def test_default_never_selects_root():
    leaf = SimplePrimitive(label="x")
    root = RootPrimitive(children=[leaf], label="sys")
    root.role = PrimitiveRole.RESIDUE  # not even when tagged
    predicate = default_residue_predicate_factory(root)

    assert not predicate(root)
    assert predicate(leaf)

@pytest.mark.parametrize(
    "tagged, expected",
    [
        # the root is skipped, and M1 has a direct leaf (c), so the chain is one residue
        (None, {"a1": "M1", "a2": "M1", "b1": "M1", "b2": "M1", "b3": "M1", "b4": "M1", "c": "M1"}),
        # M1 is blocked; B has no direct leaf, so B1 and B2 fall back; c is its own residue
        ("A", {"a1": "A", "a2": "A", "b1": "B1", "b2": "B1", "b3": "B2", "b4": "B2", "c": "c"}),
        # M1 is blocked; B is selected though it has no direct leaf; A falls back on its direct leaves
        ("B", {"a1": "A", "a2": "A", "b1": "B", "b2": "B", "b3": "B", "b4": "B", "c": "c"}),
    ],
)
def test_default_residues(system, tagged, expected):
    if tagged is not None:
        system[tagged].role = PrimitiveRole.RESIDUE
    root = system["sys"]

    assert _residue_labels(root.cross_section(is_simple), root) == expected

#region Residue assignment
# N.B.: the odd cross-sections, where a node left without an owner would raise KeyError
@pytest.mark.parametrize("xsec_name", ["depth-3", "mixed"])
def test_residue_map_covers_exactly_the_nodes(multi_system, xsec_name):
    root = multi_system["sys"]
    xsec = root.cross_section(XSEC_PREDICATES[xsec_name])

    assert set(residue_map(root, xsec)) == set(xsec.nodes)

@pytest.mark.parametrize(
    "start, xsec_predicate, residue_predicate, expected",
    [
        # residues are never finer than the cross-section nodes: B1 lies below node B
        ("sys", has_depth_factory(2), _has_label_in("B1"), {"A": "A", "B": "B", "c": "c"}),
        # a residue above the nodes owns all the nodes below it; unselected nodes own themselves
        (
            "sys", is_simple, _has_label_in("B"),
            {"a1": "a1", "a2": "a2", "b1": "B", "b2": "B", "b3": "B", "b4": "B", "c": "c"},
        ),
        # exporting part of the hierarchy, with the default (B has no direct leaf)
        ("B", is_simple, None, {"b1": "B1", "b2": "B1", "b3": "B2", "b4": "B2"}),
    ],
    ids=["never-finer-than-nodes", "above-nodes", "subtree-default"],
)
def test_residue_map(system, start, xsec_predicate, residue_predicate, expected):
    prim = system[start]
    xsec = prim.cross_section(xsec_predicate)

    assert _residue_labels(xsec, prim, residue_predicate) == expected

#region Ordering
def test_contiguous_order_is_preorder(system):
    root = system["sys"]
    xsec = root.cross_section(is_simple)

    # N.B.: nodes inserted in reverse, so the order can't come from the graph
    reversed_xsec = Graph()
    reversed_xsec.add_nodes_from(reversed(list(xsec.nodes)))
    reversed_xsec.add_edges_from(xsec.edges)
    rank = contiguous_order(reversed_xsec, root)

    assert sorted(rank.values()) == list(range(xsec.number_of_nodes()))
    assert [node.label for node in sorted(rank, key=rank.__getitem__)] == ["a1", "a2", "b1", "b2", "b3", "b4", "c"]

# N.B.: residues are Primitives (or nodes) owning exactly the nodes under them,
# so this also keeps every residue contiguous, whatever the residue predicate
@pytest.mark.parametrize("xsec_predicate", XSEC_PREDICATES.values(), ids=XSEC_PREDICATES.keys())
def test_contiguous_order_keeps_every_subtree_contiguous(multi_system, xsec_predicate):
    root = multi_system["sys"]
    xsec = root.cross_section(xsec_predicate)
    rank = contiguous_order(xsec, root)

    for prim in PreOrderIter(root):
        under = [rank[node] for node in (prim, *prim.descendants) if node in rank]
        if under:
            assert _is_contiguous(under), prim.label

#region Molecules
def test_ordered_components():
    graph = Graph([("a", "b"), ("c", "d")])
    graph.add_node("e")  # isolated
    rank = {"d": 0, "e": 1, "b": 2, "c": 3, "a": 4}

    assert ordered_components(graph, rank) == [["d", "c"], ["e"], ["b", "a"]]

@pytest.mark.parametrize(
    "start, node_labels, expected",
    [
        ("sys", ["a1", "c"], "M1"),  # deepest common ancestor: stops at the chain, not the root
        ("sys", ["b1"], "B1"),  # a single node is owned by its parent
        ("sys", ["a1", "p1"], "sys"),  # only the root in common
        ("B", ["b1", "b3"], "B"),  # never above the exported Primitive
        ("B", ["B"], "B"),  # no common ancestor within it, so falls back to it
    ],
)
def test_molecule_owner(multi_system, start, node_labels, expected):
    nodes = [multi_system[label] for label in node_labels]

    assert molecule_owner(nodes, multi_system[start]).label == expected

@pytest.mark.parametrize(
    "components, residue_of, expected",
    [
        ([[1, 2], [3]], {1: "x", 2: "x", 3: "y"}, {}),
        ([[1, 2], [3]], {1: "x", 2: "y", 3: "x"}, {"x": {0, 1}}),
    ],
    ids=["none-split", "one-split"],
)
def test_split_residues(components, residue_of, expected):
    assert split_residues(components, residue_of) == expected

def test_split_residues_of_hierarchy(multi_system):
    # G has a direct leaf (q), so is selected by default, spanning molecules {p1, p2} and {q}
    root = multi_system["sys"]
    xsec = root.cross_section(is_simple)
    components = ordered_components(xsec, contiguous_order(xsec, root))
    split = split_residues(components, residue_map(root, xsec))

    assert {residue.label: idxs for residue, idxs in split.items()} == {"G": {1, 2}}
