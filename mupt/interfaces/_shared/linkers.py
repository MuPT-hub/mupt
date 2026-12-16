"""
Shared helpers for finding the Connectors which leave a cross-section of a
Primitive hierarchy, for export as "linkers" (e.g. "*" atoms in RDKit)

N.B.: linkers are kept out of the cross-section graph itself, so that its nodes
are always Primitives; they are instead returned alongside it, keyed by the node
which holds them (their anchor)
"""

from typing import Iterator
from collections import defaultdict

from networkx import Graph

from ...mupr.connection.connectors import Connector
from ...mupr.primitives.primitive import Primitive

# GG: for exports to get linkers from a cross section
# should work for coarse and atomistic graphs
def external_connectors(xsec: Graph) -> Iterator[tuple[Primitive, Connector]]:
    """
    Find every Connector on the nodes of a cross-section which does not lead to another node

    A Connector is external if it is free, or if its neighbor is not held under any
    node of the cross-section (e.g. it bonds out of the exported Primitive, or into
    a branch the cross-section's predicate skipped). Connectors between two nodes
    (i.e. edges) or within a single node are not external

    Parameters
    ----------
    xsec : Graph
        A cross-section graph whose nodes are Primitives, e.g. from `Primitive.cross_section`

    Yields
    ------
    anchor : Primitive
        The cross-section node holding the Connector
    conn : Connector
        The external Connector itself

    Connectors are yielded in node order, then in each node's Connector order
    """
    ## 1) map every Primitive under a node to that node
    # N.B.: a node's Connectors include those of all its descendants (internal bonds included),
    # so membership in this map is what tells internal Connectors apart from external ones
    owner_of: dict[Primitive, Primitive] = {
        prim: node
        for node in xsec.nodes
        for prim in (node, *node.descendants)
    }

    ## 2) a Connector is external if free, or if its neighbor's holder lies under no node
    for node in xsec.nodes:
        for conn in node.connections.connectors:
            if (not conn.has_neighbor) or (conn.neighbor.holder not in owner_of):
                yield node, conn

def linkers_by_anchor(xsec: Graph) -> dict[Primitive, list[Connector]]:
    """
    Group the external Connectors of a cross-section by the node which holds them

    Parameters
    ----------
    xsec : Graph
        A cross-section graph whose nodes are Primitives, e.g. from `Primitive.cross_section`

    Returns
    -------
    linkers_of : dict[Primitive, list[Connector]]
        The external Connectors held by each node, in Connector order;
        nodes without any external Connectors are left out
    """
    linkers_of: dict[Primitive, list[Connector]] = defaultdict(list)
    for anchor, conn in external_connectors(xsec):
        linkers_of[anchor].append(conn)

    return dict(linkers_of)  # N.B.: plain dict, so lookups of missing nodes don't add empty entries
