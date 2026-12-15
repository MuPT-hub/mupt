"""Tests for the plain (residue-unaware) RDKit exporter: molecule splitting and ordering"""
# ruff: noqa: D103 ("undocumented public function")

import numpy as np
import pytest
from networkx import Graph
from rdkit import Chem
from rdkit.Chem import AllChem

from mupt.mupr.primitives.predicates import is_atom, is_simple
from mupt.mupr.primitives.roles import PrimitiveRole
from mupt.interfaces.smiles import primitive_from_smiles
from mupt.interfaces.rdkit.importers import primitive_from_rdkit, saamr_primitive_from_rdkit
from mupt.interfaces.rdkit.exporters import _molecules, _molecule_owner, primitive_to_rdkit, primitive_to_rdkit_mols
from mupt.tests.interfaces.conftest import saamr_segment, saamr_universe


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


#region Without SAAMR information
def test_writes_no_residue_info():
    """With SAAMR information off, even a SAAMR hierarchy exports without residue info (or residue props)"""
    universe = saamr_primitive_from_rdkit(Chem.AddHs(Chem.MolFromSequence("AG"), addResidueInfo=True))
    mol = primitive_to_rdkit(universe, saamr="off")

    assert all(atom.GetMonomerInfo() is None for atom in mol.GetAtoms())
    assert not any(prop.startswith("mupt_residue") for atom in mol.GetAtoms() for prop in atom.GetPropNames())


#region Geometry
def test_conformer_only_with_positions():
    """Mols get a conformer only if some atom has a position, rather than one of default (origin) positions"""
    mol = Chem.MolFromSmiles("[*:1]CC(=O)O")
    assert primitive_to_rdkit(primitive_from_rdkit(mol)).GetNumConformers() == 0

    conformer_idx = AllChem.Compute2DCoords(mol)
    out = primitive_to_rdkit(primitive_from_rdkit(mol, conformer_idx=conformer_idx))
    assert out.GetNumConformers() == 1
    # N.B.: compared as sorted rows, since the exporter places each linker after its anchor atom
    def sorted_rows(positions: np.ndarray) -> np.ndarray:
        return positions[np.lexsort(positions.T[::-1])]
    assert np.allclose(sorted_rows(out.GetConformer().GetPositions()), sorted_rows(mol.GetConformer(conformer_idx).GetPositions()))


#region Chemistry
# GG: ported from the legacy exporter's tests (issue #31: https://github.com/MuPT-hub/mupt/issues/31),
# for both the plain and the SAAMR (role-aware) paths, which should export identical chemistry
HETEROAROMATICS = [
    ("mid_thiophene", "*-[C:1]1=C-C=[C:2](-S-1)-*"),
    ("mid_pyrrole", "*-[C:1]1=C-C=[C:2](-[NH]-1)-*"),
    ("mid_pyromellitimide", "*-[N:1]1C(=O)c2c(C(=O)1)cc3c(c2)C(=O)[N:2](C(=O)3)-*"),
]

def _monomer(label: str, smiles: str, saamr: bool):
    """A monomer from SMILES with two linkers; if `saamr`, made the sole residue of a SAAMR universe"""
    residue = primitive_from_smiles(smiles, ensure_explicit_Hs=True, label=label)
    if not saamr:
        return residue, residue

    residue.role = PrimitiveRole.RESIDUE
    for atom in residue.children:
        atom.role = PrimitiveRole.PARTICLE
    return residue, saamr_universe(saamr_segment(residue))

@pytest.mark.parametrize("saamr", [False, True], ids=["plain", "saamr"])
@pytest.mark.parametrize("label, smiles", HETEROAROMATICS, ids=[label for label, _ in HETEROAROMATICS])
def test_exports_heterocyclic_aromatics(label: str, smiles: str, saamr: bool):
    """Every atom and bond is exported, plus a "*" linker (and its bond) per free Connector"""
    residue, root = _monomer(label, smiles, saamr)
    (mol,) = primitive_to_rdkit_mols(root, saamr="require" if saamr else "off")

    n_linkers = 2
    assert mol.GetNumAtoms() == len(residue.leaves) + n_linkers
    assert mol.GetNumBonds() == residue.cross_section(is_atom).number_of_edges() + n_linkers

@pytest.mark.parametrize("saamr", [False, True], ids=["plain", "saamr"])
def test_preserves_valid_thiophene_chemistry(saamr: bool):
    """Heteroaromatic thiophene exports remain RDKit-sanitizable, with aromaticity and valences intact"""
    _, root = _monomer("mid_thiophene", "*-[C:1]1=C-C=[C:2](-S-1)-*", saamr)
    mol = primitive_to_rdkit(root, saamr="require" if saamr else "off")
    Chem.SanitizeMol(mol)

    assert [atom.GetAtomicNum() for atom in mol.GetAtoms()].count(0) == 2
    assert any(bond.GetIsAromatic() for bond in mol.GetBonds())
    sulfur = next(atom for atom in mol.GetAtoms() if atom.GetSymbol() == "S")
    assert sulfur.GetTotalValence() == 2

