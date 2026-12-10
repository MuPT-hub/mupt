"""Fixtures shared by the interface tests: small, interface-free Primitive hierarchies"""

import pytest

from anytree import PreOrderIter

from typing import Optional

from mupt.chemistry import ELEMENTS
from mupt.chemistry.core import BondType
from mupt.mupr.connection.connectors import Connector
from mupt.mupr.primitives import CompositePrimitive, RootPrimitive, SimplePrimitive
from mupt.mupr.primitives.primitive import Primitive
from mupt.mupr.primitives.roles import PrimitiveRole
from mupt.mupr.primitives.simple.atomic import AtomicPrimitive


#region Builders
def bond(prim1: SimplePrimitive, prim2: SimplePrimitive, bondtype: BondType = BondType.SINGLE) -> None:
    """Join two leaves with a pair of neighboring Connectors"""
    conn1, conn2 = Connector(bondtype=bondtype), Connector(bondtype=bondtype)
    conn1.neighbor = conn2
    prim1.add_connector(conn1)
    prim2.add_connector(conn2)

def port(prim: SimplePrimitive, label: int, bondtype: BondType = BondType.SINGLE) -> None:
    """
    Give a leaf a free (unbonded) Connector, with `label` as both its label
    and its linker marker (as the RDKit importer would for "[*:<label>]")
    """
    conn = Connector(bondtype=bondtype, label=label)
    conn.linker.markers.add(label)
    prim.add_connector(conn)

def leaves(*labels: str) -> tuple[SimplePrimitive, ...]:
    """Make one leaf per label"""
    return tuple(SimplePrimitive(label=label) for label in labels)

def by_label(root: Primitive) -> dict[str, Primitive]:
    """Every Primitive in a hierarchy, keyed by label (labels must be unique)"""
    prims = {prim.label: prim for prim in PreOrderIter(root)}
    assert len(prims) == len(root.descendants) + 1, "test hierarchy labels must be unique"

    return prims

def build_chain() -> CompositePrimitive:
    """
    M1                          depth 1 (under the root)
    ├── A                       depth 2
    │   ├── a1  (port 1)        depth 3
    │   └── a2                  depth 3
    ├── B                       depth 2
    │   ├── B1                  depth 3
    │   │   ├── b1              depth 4
    │   │   └── b2              depth 4
    │   └── B2                  depth 3
    │       ├── b3              depth 4
    │       └── b4              depth 4
    └── c   (port 2)            depth 2   <- leaf directly under the chain

    Leaf bonds: a1=a2 (DOUBLE), a2-b1, b1-b2, b2-b3, b3-b4, b4-b1, b4-c
    b1-b2-b3-b4 is a ring, so B1 and B2 share TWO bonds
    """
    a1, a2, b1, b2, b3, b4, c = leaves("a1", "a2", "b1", "b2", "b3", "b4", "c")
    bond(a1, a2, BondType.DOUBLE)
    bond(a2, b1)
    bond(b1, b2)
    bond(b2, b3)
    bond(b3, b4)
    bond(b4, b1)
    bond(b4, c)
    port(a1, label=1)
    port(c, label=2)

    A = CompositePrimitive(children=[a1, a2], label="A")
    B1 = CompositePrimitive(children=[b1, b2], label="B1")
    B2 = CompositePrimitive(children=[b3, b4], label="B2")
    B = CompositePrimitive(children=[B1, B2], label="B")

    return CompositePrimitive(children=[A, B, c], label="M1")

def build_group() -> CompositePrimitive:
    """
    G                           depth 1 (under the root)
    ├── P                       depth 2
    │   ├── p1                  depth 3
    │   └── p2                  depth 3
    └── q                       depth 2

    Leaf bonds: p1-p2 only; G groups TWO molecules, {p1, p2} and {q}
    """
    p1, p2, q = leaves("p1", "p2", "q")
    bond(p1, p2)
    P = CompositePrimitive(children=[p1, p2], label="P")

    return CompositePrimitive(children=[P, q], label="G")

#region SAAMR builders
def saamr_atom(element: int | str = "H", label: Optional[str] = None) -> AtomicPrimitive:
    """A PARTICLE-role atom, from its atomic number or element symbol"""
    kwargs = {} if (label is None) else {"label": label}
    element = ELEMENTS.symbol(element) if isinstance(element, str) else ELEMENTS[element]
    return AtomicPrimitive(element=element, role=PrimitiveRole.PARTICLE, **kwargs)

def saamr_residue(*children: Primitive, label: str = "residue", **kwargs) -> CompositePrimitive:
    """A RESIDUE-role Primitive; extra kwargs (e.g. metadata) are passed through"""
    return CompositePrimitive(children=list(children), label=label, role=PrimitiveRole.RESIDUE, **kwargs)

def saamr_segment(*children: Primitive, label: str = "segment") -> CompositePrimitive:
    """A SEGMENT-role Primitive"""
    return CompositePrimitive(children=list(children), label=label, role=PrimitiveRole.SEGMENT)

def saamr_universe(*children: Primitive) -> RootPrimitive:
    """A UNIVERSE-role root"""
    return RootPrimitive(children=list(children), label="universe", role=PrimitiveRole.UNIVERSE)

#region Fixtures
# N.B.: function-scoped, since tests may mutate the hierarchy (e.g. assign roles)
@pytest.fixture
def system() -> dict[str, Primitive]:
    """
    One chain under a root, keyed by label; system["sys"] is the RootPrimitive

    sys (RootPrimitive)
    └── M1 (see `build_chain`)
    """
    return by_label(RootPrimitive(children=[build_chain()], label="sys"))

@pytest.fixture
def multi_system() -> dict[str, Primitive]:
    """
    A chain plus a group spanning two molecules under a root, keyed by label;
    multi_system["sys"] is the RootPrimitive

    sys (RootPrimitive)
    ├── M1 (see `build_chain`)
    └── G  (see `build_group`)

    Molecules (in hierarchy order): {a1, a2, b1, b2, b3, b4, c}, {p1, p2}, {q}
    """
    return by_label(RootPrimitive(children=[build_chain(), build_group()], label="sys"))
