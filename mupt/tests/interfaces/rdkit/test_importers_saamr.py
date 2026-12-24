"""Tests for importing RDKit Mols carrying residue info (AtomMonomerInfo) as SAAMR Primitive hierarchies"""
# ruff: noqa: D103 ("undocumented public function")

import random

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.rdchem import Mol

from mupt.mupr.primitives.root import RootPrimitive
from mupt.mupr.primitives.roles import PrimitiveRole
from mupt.mupr.primitives.predicates import is_atom
from mupt.interfaces.saamr import is_saamr_role_hierarchy
from mupt.interfaces.rdkit import components_in, importers
from mupt.interfaces.rdkit.metadata import ATOM_NAME, CHAIN_ID, MONOMER_CLASS, RESIDUE_NAME
from mupt.interfaces.saamr import MetadataLabelAlias
from mupt.interfaces.rdkit.importers import saamr_primitive_from_rdkit
from mupt.interfaces.rdkit.exporters import primitive_to_rdkit_mols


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
AGA_SUMMARY = [[("ALA", 11), ("GLY", 7), ("ALA", 12)]]

def test_peptide_hierarchy() -> None:
    """Roles and residues come out as expected, each level labelled by its own name; no atoms or bonds are lost"""
    mol = _peptide("AGA")
    universe = saamr_primitive_from_rdkit(mol)

    assert is_saamr_role_hierarchy(universe)
    assert universe.role == PrimitiveRole.UNIVERSE.value
    # N.B.: the two ALA residues share a name, but are kept apart by residue number during import
    assert _residue_summary(universe) == AGA_SUMMARY

    (segment,) = universe.children
    assert (segment.label, segment.role) == ("A", PrimitiveRole.SEGMENT.value)
    assert all(residue.role == PrimitiveRole.RESIDUE.value for residue in segment.children)

    xsec = universe.cross_section(predicate=is_atom)
    assert (xsec.number_of_nodes(), xsec.number_of_edges()) == (mol.GetNumAtoms(), mol.GetNumBonds())

def test_no_indices_stored() -> None:
    """Residue numbers (and other index-like data) only tell residues apart on import; none are stored"""
    universe = saamr_primitive_from_rdkit(_peptide("AGA"))

    assert all(not residue.metadata for residue in universe.children[0].children)
    # N.B.: atoms keep only RDKit's own atom props (here, "isImplicit" on hydrogens added by AddHs)
    assert all(set(atom.metadata) <= {"isImplicit"} for atom in universe.leaves)

def test_hydrogens_without_info_inherit_from_neighbors() -> None:
    """Hydrogens added without residue info are assigned to their heavy atom's residue"""
    assert _residue_summary(saamr_primitive_from_rdkit(_peptide("AGA", add_residue_info=False))) == AGA_SUMMARY

def test_multiple_chains() -> None:
    """Each chain becomes a segment labelled by its chain ID, with residues labelled by name alone"""
    mol = Chem.CombineMols(
        _set_chain(_peptide("AG"), "A", first_number=101),
        _set_chain(_peptide("G"), "B", first_number=1),
    )
    universe = saamr_primitive_from_rdkit(mol)

    assert [segment.label for segment in universe.children] == ["A", "B"]
    assert _residue_summary(universe) == [[("ALA", 11), ("GLY", 9)], [("GLY", 10)]]

def test_segment_without_chain_labelled_by_smiles() -> None:
    """A molecule whose residues aren't all of one named chain is labelled by its SMILES instead"""
    universe = saamr_primitive_from_rdkit(_set_chain(_peptide("G"), "", first_number=1))
    (segment,) = universe.children

    assert segment.label != ""
    assert Chem.MolFromSmiles(segment.label) is not None

def test_scattered_residue_atoms_are_grouped() -> None:
    """Atoms of a residue are grouped together regardless of their order in the Mol"""
    mol = _peptide("AGA")
    new_order = list(range(mol.GetNumAtoms()))
    random.Random(0).shuffle(new_order)

    universe = saamr_primitive_from_rdkit(Chem.RenumberAtoms(mol, new_order))
    assert sorted(_residue_summary(universe)[0]) == sorted(AGA_SUMMARY[0])

def test_atom_names_are_labels() -> None:
    """Atom names are the atoms' labels, without PDB whitespace padding"""
    universe = saamr_primitive_from_rdkit(_peptide("G"))
    atom_names = {atom.label for atom in universe.leaves}

    assert {"N", "CA", "C", "O"} <= atom_names
    assert all(name == name.strip() for name in atom_names)

def test_monomer_class_imported() -> None:
    """A residue's monomer class is kept as metadata (only when not the default)"""
    mol = _peptide("G")
    for atom in mol.GetAtoms():
        info = atom.GetMonomerInfo()
        info.SetMonomerClass("AA")
        atom.SetMonomerInfo(info)
    (residue,) = saamr_primitive_from_rdkit(mol).children[0].children

    assert MONOMER_CLASS.read(residue) == "AA"


#region Linkers and geometry
def test_linker_becomes_free_connector() -> None:
    """A mapped linker atom is not imported as an atom, but leaves a free Connector carrying its map number as a marker"""
    mol = _peptide("G")
    amine_h = next(nb_atom for nb_atom in mol.GetAtomWithIdx(0).GetNeighbors() if nb_atom.GetAtomicNum() == 1)  # N.B.: atom 0 is the backbone N
    amine_h.SetAtomicNum(0)
    amine_h.SetAtomMapNum(1)

    universe = saamr_primitive_from_rdkit(mol)
    assert len(list(universe.leaves)) == mol.GetNumAtoms() - 1

    nitrogen = next(atom for atom in universe.leaves if atom.label == "N")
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


#region Label aliases
def test_names_as_metadata_when_not_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    """With label aliases not writing to labels, names go to metadata and labels keep their fallbacks"""
    monkeypatch.setattr(importers, "ATOM_NAME", MetadataLabelAlias(ATOM_NAME.key, as_label=False))
    monkeypatch.setattr(importers, "CHAIN_ID", MetadataLabelAlias(CHAIN_ID.key, as_label=False))
    monkeypatch.setattr(components_in, "RESIDUE_NAME", MetadataLabelAlias(RESIDUE_NAME.key, as_label=False))
    universe = saamr_primitive_from_rdkit(_peptide("G"))
    (segment,) = universe.children
    (residue,) = segment.children
    alias = MetadataLabelAlias(ATOM_NAME.key, as_label=False)
    alpha_carbon = next(atom for atom in residue.children if alias.read(atom) == "CA")
    nitrogen = next(atom for atom in residue.children if alias.read(atom) == "N")

    assert segment.metadata[CHAIN_ID.key] == "A"
    assert residue.metadata[RESIDUE_NAME.key] == "GLY"
    assert all(atom.label == atom.element.symbol for atom in residue.children)  # element symbols, as fallbacks
    assert (alpha_carbon.label, alpha_carbon.metadata[ATOM_NAME.key]) == ("C", "CA")
    # N.B.: a name equal to the label (here, the element symbol) isn't stored again in metadata
    assert ATOM_NAME.key not in nitrogen.metadata

def test_round_trip_with_names_as_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    """Names imported into metadata are read back on export (the exporter reads via the same aliases)"""
    monkeypatch.setattr(importers, "ATOM_NAME", MetadataLabelAlias(ATOM_NAME.key, as_label=False))
    monkeypatch.setattr(components_in, "RESIDUE_NAME", MetadataLabelAlias(RESIDUE_NAME.key, as_label=False))
    mol = _peptide("AG")
    (out,) = primitive_to_rdkit_mols(saamr_primitive_from_rdkit(mol))

    def residue_keys(mol: Mol) -> list[tuple]:
        return sorted(
            (info.GetResidueName(), info.GetName().strip())
                for info in (atom.GetMonomerInfo() for atom in mol.GetAtoms())
        )
    assert residue_keys(out) == residue_keys(mol)



#region Embedding
def test_embed_conformer() -> None:
    """Positions can be embedded for the import, rather than read from an existing conformer"""
    mol = _peptide("AG")
    universe = saamr_primitive_from_rdkit(mol, conformer_idx=importers.EMBED_CONFORMER, embed_random_seed=0)

    atoms = list(universe.search_hierarchy_by(is_atom))
    assert len(atoms) == mol.GetNumAtoms()
    assert all(atom.shape is not None for atom in atoms)
    assert mol.GetNumConformers() == 0  # the caller's Mol is left alone
