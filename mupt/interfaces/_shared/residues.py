"""
Shared helpers for assigning the nodes of a cross-section graph to residues
(whether or not residues have been explicitly tagged in the Primitive hierarchy),
and for ordering and splitting those nodes into molecules such that
the nodes of each residue are contiguous
"""

from typing import Callable, Hashable, Mapping, Optional, Sequence
from collections import defaultdict

from anytree import LevelOrderIter, PreOrderIter
from anytree.util import commonancestors
from networkx import Graph, connected_components

from ...mupr.primitives.primitive import Primitive
from ...mupr.primitives.root import RootPrimitive
from ...mupr.primitives.roles import PrimitiveRole
from ...trees.subselect import NodePredicate, primoprogenitors


## Predicates
# GG: kept here (rather than in mupr predicates) while residue handling is interface-only
def has_leaf_within_factory(height: int) -> Callable[[Primitive], bool]:
    """Create predicates for whether a Primitive has some leaf at most `height` levels below it"""

    def has_leaf_within(prim: Primitive) -> bool:
        # N.B.: anytree's height is the distance to the FARTHEST leaf; this is the NEAREST
        # searches level by level only down to `height` levels, stopping at the first leaf found,
        # rather than visiting every leaf below; for height=1 this reduces to
        # prim.is_leaf or any(child.is_leaf for child in prim.children)
        return any(node.is_leaf for node in LevelOrderIter(prim, maxlevel=height + 1))

    has_leaf_within.__doc__ = f"""
    Whether a Primitive has some leaf at most
    {height} levels below it (or is itself a leaf)"""

    return has_leaf_within


def is_residue(prim: Primitive) -> bool:
    """Whether a Primitive has been assigned the residue role"""
    # N.B.: compares raw strings, since role_sanctioned raises on unrecognized roles
    return prim.role == PrimitiveRole.RESIDUE.value

# GG: this is the most intuitive default behavior I could come up with.

# Essentially: any labelled resdiue roles are respected 
# and any atoms not under a residue labelled ancestor 
# get assigned to the highest ancestor that has a direct
# leaf child.

# If you have a heirarchy where atoms are super split across depths
# and there are no annotated residues, this can give very large residues
# however, in those cases that is the users responsibility to supply
# a custom residue predicate or change their heirarchy 
def default_residue_predicate_factory(primitive: Primitive) -> NodePredicate[Primitive]:
    """
    Create the default residue predicate for a Primitive hierarchy

    Selects residue-tagged Primitives where present, and elsewhere the highest
    Primitives with a direct leaf. Ancestors of residue-tagged Primitives are never
    selected, so they can't swallow them; a RootPrimitive groups whole molecules,
    so is never selected either

    Parameters
    ----------
    primitive : Primitive
        The Primitive whose hierarchy residues will be selected from

    Returns
    -------
    default_residue_predicate : NodePredicate[Primitive]
        Whether a Primitive in the hierarchy of `primitive` should be a residue
    """
    # N.B.: built once per hierarchy, so the ancestor check is one pass (not per-candidate)
    blocked: set[Primitive] = {
        ancestor
        for prim in PreOrderIter(primitive)
        if is_residue(prim)
        for ancestor in prim.ancestors
    }
    has_direct_leaf = has_leaf_within_factory(1)

    def default_residue_predicate(prim: Primitive) -> bool:
        if isinstance(prim, RootPrimitive):
            return False
        return is_residue(prim) or ((prim not in blocked) and has_direct_leaf(prim))

    return default_residue_predicate


## Residue assignment
def residue_map(
    primitive: Primitive,
    graph: Graph,
    residue_predicate: Optional[NodePredicate[Primitive]] = None,
) -> dict[Primitive, Primitive]:
    """
    Map every node of a cross-section graph to the residue which owns it

    Residues are the first Primitives along each branch below `primitive` which satisfy
    `residue_predicate`. The search also stops at cross-section nodes, so residues are
    never finer than the nodes; a node not under any selected Primitive becomes its own
    residue. Linkers (see `linkers_by_anchor`) belong to the residue of their anchor

    Parameters
    ----------
    primitive : Primitive
        The Primitive the cross-section was taken from
    graph : Graph
        A cross-section graph of `primitive`
    residue_predicate : NodePredicate[Primitive], optional
        Selects residues; if None, the default from `default_residue_predicate_factory`

    Returns
    -------
    residue_of : dict[Primitive, Primitive]
        The residue owning each node of `graph`
    """
    ## 1) resolve default
    if residue_predicate is None:
        residue_predicate = default_residue_predicate_factory(primitive)

    ## 2) select residues; a node not under any residue becomes its own residue
    # N.B.: primoprogenitors never selects nested Primitives, so each node gets exactly one residue
    residues = primoprogenitors(
        primitive,
        predicate=lambda prim: residue_predicate(prim) or (prim in graph),
    )
    owner_of: dict[Primitive, Primitive] = {
        prim: residue
        for residue in residues
        for prim in (residue, *residue.descendants)
    }

    return {node: owner_of[node] for node in graph.nodes}


## Ordering and molecules
def _hierarchy_order(primitive: Primitive) -> dict[Primitive, int]:
    """Depth-first (pre-order) index of every Primitive in a hierarchy, starting from 0 at `primitive`"""
    return {prim: idx for idx, prim in enumerate(PreOrderIter(primitive))}


def contiguous_order(
    graph: Graph,
    primitive: Primitive,
) -> dict[Primitive, int]:
    """
    Rank every node of a cross-section graph of a Primitive in hierarchy pre-order

    Pre-order visits each subtree in one unbroken run, and cross-section nodes never
    contain one another, so the nodes under any one Primitive (e.g. a residue)
    always occupy a contiguous run of ranks

    N.B.: exporters which add linkers should add each one directly after its anchor,
    which keeps it within the anchor's run

    Parameters
    ----------
    graph : Graph
        A cross-section graph of `primitive`
    primitive : Primitive
        The Primitive the cross-section was taken from

    Returns
    -------
    rank : dict[Primitive, int]
        The position of each node in the contiguous order, from 0
    """
    order = _hierarchy_order(primitive)
    return {
        node: rank
        for rank, node in enumerate(sorted(graph.nodes, key=order.__getitem__))
    }


def ordered_components(
    graph: Graph,
    rank: Mapping[Hashable, int],
) -> list[list[Hashable]]:
    """
    Connected components (i.e. molecules, for an atomic cross-section) of a graph,
    with the nodes of each sorted by rank, and the components sorted by their first node

    Parameters
    ----------
    graph : Graph
        The graph to split
    rank : Mapping[Hashable, int]
        A rank for every node of `graph`, e.g. from `contiguous_order`

    Returns
    -------
    components : list[list[Hashable]]
        The nodes of each connected component, in rank order
    """
    # N.B.: components are unordered sets, and come out in the graph's node order
    components = [
        sorted(component, key=rank.__getitem__)
        for component in connected_components(graph)
    ]
    return sorted(components, key=lambda nodes: rank[nodes[0]])


def molecule_owner(
    nodes: Sequence[Primitive],
    primitive: Primitive,
) -> Primitive:
    """
    Deepest Primitive at or below `primitive` which contains all the given nodes
    Falls back to `primitive` itself if no shared ancestor lies within it
    """
    owners = [
        ancestor
        for ancestor in commonancestors(*nodes)
        if (ancestor is primitive) or (primitive in ancestor.ancestors)
    ]
    return owners[-1] if owners else primitive


def split_residues(
    components: Sequence[Sequence[Hashable]],
    residue_of: Mapping[Hashable, Primitive],
) -> dict[Primitive, set[int]]:
    """
    Find residues whose nodes are spread across more than one connected component (molecule)

    Parameters
    ----------
    components : Sequence[Sequence[Hashable]]
        The nodes of each component, e.g. from `ordered_components`
    residue_of : Mapping[Hashable, Primitive]
        The residue owning each node, e.g. from `residue_map`

    Returns
    -------
    split : dict[Primitive, set[int]]
        Each split residue, with the indices of the components it touches
    """
    component_idxs_of_residue: dict[Primitive, set[int]] = defaultdict(set)
    for component_idx, nodes in enumerate(components):
        for node in nodes:
            component_idxs_of_residue[residue_of[node]].add(component_idx)

    return {
        residue: component_idxs
        for residue, component_idxs in component_idxs_of_residue.items()
        if len(component_idxs) > 1
    }
