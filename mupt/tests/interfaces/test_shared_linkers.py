"""Tests for finding the linkers (external Connectors) of a cross-section graph"""
# ruff: noqa: D103 ("undocumented public function")

from typing import Hashable

import pytest

from networkx import connected_components

from mupt.mupr.connection.connectors import Connector
from mupt.mupr.primitives.predicates import is_simple, has_depth_factory
from mupt.interfaces._shared.linkers import external_connectors, linkers_by_anchor


def _describe(conn: Connector) -> Hashable:
    """Free Connectors by their label; outward bonds by the leaf they lead to"""
    return f"->{conn.neighbor.holder.label}" if conn.has_neighbor else conn.label


# N.B.: has_depth_factory counts depth from the tree root (sys), whichever Primitive
# the cross-section starts from; depth 2 is A, B, c and depth 3 is a1, a2, B1, B2
@pytest.mark.parametrize(
    "start, xsec_predicate, expected",
    [
        # GG: FLAG:REVIEW second person confirmation of
        # expected behavior needed
        
        # whole hierarchy: only free ports are linkers
        ("sys", is_simple, {"a1": [1], "c": [2]}),
        ("M1", is_simple, {"a1": [1], "c": [2]}),
        # coarse nodes hold their descendants' ports; bonds between nodes are internal
        ("sys", has_depth_factory(2), {"A": [1], "c": [2]}),
        # c is left out of the cross-section, so B2's bond to it becomes a linker
        # N.B.: B1-B2 share two bonds and give no linkers
        ("sys", has_depth_factory(3), {"a1": [1], "B2": ["->c"]}),
        # exporting part of the hierarchy: bonds out of it become linkers
        ("B", is_simple, {"b1": ["->a2"], "b4": ["->c"]}),
        ("B", has_depth_factory(2), {"B": ["->a2", "->c"]}),
        ("B", has_depth_factory(3), {"B1": ["->a2"], "B2": ["->c"]}),
        ("A", is_simple, {"a1": [1], "a2": ["->b1"]}),
        ("A", has_depth_factory(2), {"A": [1, "->b1"]}),
    ],
    ids=[
        "root-leaves",
        "chain-leaves",
        "root-coarse",
        "root-node-left-out",
        "B-leaves",
        "B-self",
        "B-children",
        "A-leaves",
        "A-self",
    ],
)
def test_linkers_by_anchor(system, start, xsec_predicate, expected):
    xsec = system[start].cross_section(xsec_predicate)
    linkers_of = linkers_by_anchor(xsec)

    ## 1) expected anchors and linkers, with each anchor's linkers in order
    assert {
        anchor.label: [_describe(conn) for conn in conns]
        for anchor, conns in linkers_of.items()
    } == expected

    ## 2) a plain dict, so looking up an anchor without linkers can't insert it
    assert type(linkers_of) is dict

    ## 3) external_connectors yields the same linkers, in the same order
    assert [
        (anchor, conn)
        for anchor, conns in linkers_of.items()
        for conn in conns
    ] == list(external_connectors(xsec))

    ## 4) looking up one molecule at a time gives the same linkers (as the exporter does)
    for molecule in connected_components(xsec):
        assert linkers_by_anchor(xsec.subgraph(molecule)) == {
            anchor: conns
            for anchor, conns in linkers_of.items()
            if anchor in molecule
        }
