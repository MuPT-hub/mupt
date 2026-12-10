"""Tests for the plain (residue-unaware) RDKit exporter: molecule splitting and ordering"""
# ruff: noqa: D103 ("undocumented public function")

import pytest
from networkx import Graph
from rdkit import Chem

from mupt.mupr.primitives.predicates import is_simple
from mupt.interfaces.rdkit.importers import primitive_from_rdkit, saamr_primitive_from_rdkit
from mupt.interfaces.rdkit.exporters import _molecules, _molecule_owner, primitive_to_rdkit, primitive_to_rdkit_mols


#region Molecules
def test_molecules_in_hierarchy_order(multi_system):
    root = multi_system["sys"]
    xsec = root.cross_section(is_simple)

    # N.B.: nodes inserted in reverse, so the order can't come from the graph
    reversed_xsec = Graph()
    reversed_xsec.add_nodes_from(reversed(list(xsec.nodes)))
    reversed_xsec.add_edges_from(xsec.edges)

    assert [[node.label for node in nodes] for nodes in _molecules(reversed_xsec, root)] == [
        ["a1", "a2", "b1", "b2", "b3", "b4", "c"],
        ["p1", "p2"],
        ["q"],
    ]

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

    assert _molecule_owner(nodes, multi_system[start]).label == expected

def test_mols_labelled_by_owner():
    root = primitive_from_rdkit(Chem.MolFromSmiles("CCO.[Na+]"), label="root")

    assert [mol.GetProp("_Name") for mol in primitive_to_rdkit_mols(root)] == [child.label for child in root.children]


#region No residue info
def test_writes_no_residue_info():
    """Even a SAAMR hierarchy exports without residue info (or residue props) from the plain exporter"""
    universe = saamr_primitive_from_rdkit(Chem.AddHs(Chem.MolFromSequence("AG"), addResidueInfo=True))
    mol = primitive_to_rdkit(universe)

    assert all(atom.GetMonomerInfo() is None for atom in mol.GetAtoms())
    assert not any(prop.startswith("mupt_residue") for atom in mol.GetAtoms() for prop in atom.GetPropNames())
