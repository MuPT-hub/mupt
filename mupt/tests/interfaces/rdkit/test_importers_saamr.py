"""Tests for importing RDKit Mols carrying residue info (AtomMonomerInfo) as SAAMR Primitive hierarchies"""

import random

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.rdchem import Mol

from mupt.mupr.primitives.root import RootPrimitive
from mupt.mupr.primitives.roles import PrimitiveRole
from mupt.mupr.primitives.predicates import is_atom
from mupt.interfaces._shared.saamr import (
    RESIDUE_NAME_KEY,
    RESIDUE_NUMBER_KEY,
    CHAIN_ID_KEY,
    ATOM_NAME_KEY,
    is_saamr_role_hierarchy,
)
from mupt.interfaces.rdkit.importers import saamr_primitive_from_rdkit


#region Helpers
def _peptide(sequence: str, add_residue_info: bool = True) -> Mol:
    """Explicit-H peptide; hydrogens carry residue info only if requested"""
    return Chem.AddHs(Chem.MolFromSequence(sequence), addResidueInfo=add_residue_info)

def _set_chain(mol: Mol, chain_id: str, first_number: int) -> Mol:
    """Reassign the chain ID of all atoms, and renumber residues to start at first_number"""
    offset = first_number - min(atom.GetMonomerInfo().GetResidueNumber() for atom in mol.GetAtoms())
    for atom in mol.GetAtoms():
        info = atom.GetMonomerInfo()
        info.SetChainId(chain_id)
        info.SetResidueNumber(info.GetResidueNumber() + offset)
        atom.SetMonomerInfo(info)  # N.B.: GetMonomerInfo returns a copy on the Python side
    return mol

def _residue_summary(universe: RootPrimitive) -> list[list[tuple[str, int]]]:
    """(label, number of atoms) of each residue, for each segment"""
    return [
        [(residue.label, len(residue.children)) for residue in segment.children]
            for segment in universe.children
    ]


#region Hierarchy
AGA_SUMMARY = [[("ALA1", 11), ("GLY2", 7), ("ALA3", 12)]]

def test_peptide_hierarchy() -> None:
    """Residues, roles, and residue metadata come out as expected; no atoms or bonds are lost"""
    mol = _peptide("AGA")
    universe = saamr_primitive_from_rdkit(mol)

    assert is_saamr_role_hierarchy(universe)
    assert universe.role == PrimitiveRole.UNIVERSE.value
    assert _residue_summary(universe) == AGA_SUMMARY

    (segment,) = universe.children
    assert (segment.label, segment.role) == ("A", PrimitiveRole.SEGMENT.value)
    gly = segment.children[1]
    assert gly.role == PrimitiveRole.RESIDUE.value
    assert (gly.metadata[RESIDUE_NAME_KEY], gly.metadata[RESIDUE_NUMBER_KEY], gly.metadata[CHAIN_ID_KEY]) == ("GLY", 2, "A")

    xsec = universe.cross_section(predicate=is_atom)
    assert (xsec.number_of_nodes(), xsec.number_of_edges()) == (mol.GetNumAtoms(), mol.GetNumBonds())

def test_hydrogens_without_info_inherit_from_neighbors() -> None:
    """Hydrogens added without residue info are assigned to their heavy atom's residue"""
    assert _residue_summary(saamr_primitive_from_rdkit(_peptide("AGA", add_residue_info=False))) == AGA_SUMMARY

def test_multiple_chains() -> None:
    """Each chain becomes a segment, with residue numbers and chain IDs preserved and residue labels chain-prefixed"""
    mol = Chem.CombineMols(
        _set_chain(_peptide("AG"), "A", first_number=101),
        _set_chain(_peptide("G"), "B", first_number=1),
    )
    universe = saamr_primitive_from_rdkit(mol)

    assert [segment.label for segment in universe.children] == ["A", "B"]
    assert _residue_summary(universe) == [[("A:ALA101", 11), ("A:GLY102", 9)], [("B:GLY1", 10)]]
    assert universe.children[0].children[1].metadata[RESIDUE_NUMBER_KEY] == 102

def test_scattered_residue_atoms_are_grouped() -> None:
    """Atoms of a residue are grouped together regardless of their order in the Mol"""
    mol = _peptide("AGA")
    new_order = list(range(mol.GetNumAtoms()))
    random.Random(0).shuffle(new_order)

    universe = saamr_primitive_from_rdkit(Chem.RenumberAtoms(mol, new_order))
    assert sorted(_residue_summary(universe)[0]) == sorted(AGA_SUMMARY[0])

def test_atom_names_stored_stripped() -> None:
    """Atom names are stored on particles without PDB whitespace padding"""
    universe = saamr_primitive_from_rdkit(_peptide("G"))
    atom_names = {atom.metadata.get(ATOM_NAME_KEY) for atom in universe.leaves}
    assert {"N", "CA", "C", "O"} <= atom_names
    assert all(name == name.strip() for name in atom_names if name is not None)


#region Linkers and geometry
def test_linker_becomes_free_connector() -> None:
    """A mapped linker atom is not imported as an atom, but leaves a free Connector carrying its map number as a marker"""
    mol = _peptide("G")
    amine_h = next(nb_atom for nb_atom in mol.GetAtomWithIdx(0).GetNeighbors() if nb_atom.GetAtomicNum() == 1)  # N.B.: atom 0 is the backbone N
    amine_h.SetAtomicNum(0)
    amine_h.SetAtomMapNum(1)

    universe = saamr_primitive_from_rdkit(mol)
    assert len(list(universe.leaves)) == mol.GetNumAtoms() - 1

    nitrogen = next(atom for atom in universe.leaves if atom.metadata.get(ATOM_NAME_KEY) == "N")
    free_connectors = nitrogen.connections.connectors_free
    assert len(free_connectors) == 1
    assert free_connectors[0].linker.markers == {1}

def test_conformer_positions() -> None:
    """With a conformer, atoms and residues are given positions matching the Mol's"""
    mol = _peptide("AG")
    conformer_idx = AllChem.EmbedMolecule(mol, randomSeed=0)
    universe = saamr_primitive_from_rdkit(mol, conformer_idx=conformer_idx)

    for residue in universe.children[0].children:
        assert residue.shape is not None
        assert residue.shape.positions.shape == (len(residue.children), 3)

    all_positions = np.vstack([atom.shape.centroid for atom in universe.leaves])
    assert np.allclose(np.sort(all_positions, axis=0), np.sort(mol.GetConformer(conformer_idx).GetPositions(), axis=0))


#region Errors
def test_rejects_mol_without_residue_info() -> None:
    """Mols without any residue info are refused (and pointed to primitive_from_rdkit)"""
    with pytest.raises(ValueError, match="primitive_from_rdkit"):
        saamr_primitive_from_rdkit(Chem.MolFromSmiles("CCO"))

def test_rejects_ambiguous_atom_without_info() -> None:
    """An atom without residue info, bonded into two different residues, can't be assigned"""
    rwmol = Chem.RWMol(Chem.MolFromSequence("AG"))
    bridge_idx = rwmol.AddAtom(Chem.Atom(6))
    ala_atom, gly_atom = [
        next(atom.GetIdx() for atom in rwmol.GetAtoms() if atom.GetMonomerInfo().GetResidueNumber() == number)
            for number in (1, 2)
    ]
    rwmol.AddBond(ala_atom, bridge_idx, Chem.BondType.SINGLE)
    rwmol.AddBond(gly_atom, bridge_idx, Chem.BondType.SINGLE)

    with pytest.raises(ValueError, match=f"atom {bridge_idx}"):
        saamr_primitive_from_rdkit(rwmol.GetMol(), sanitize_frags=False)
