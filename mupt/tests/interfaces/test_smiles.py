"""Tests for converting between SMILES strings and Primitive hierarchies"""
# ruff: noqa: D103 ("undocumented public function")

import numpy as np
import pytest
from rdkit import Chem

from mupt.interfaces.smiles import primitive_from_smiles, primitive_to_smiles
from mupt.interfaces.rdkit import saamr_primitive_from_rdkit
from mupt.tests.interfaces.conftest import saamr_atom, saamr_segment, saamr_universe


#region Helpers
def _canonical(smiles: str) -> str:
    """Canonical SMILES, without explicit hydrogens or stereochemistry (which MuPT doesn't carry)"""
    mol = Chem.MolFromSmiles(smiles)  # N.B.: removes explicit hydrogens by default
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol)


#region Round trips
@pytest.mark.parametrize("smiles", ["CCO", "c1ccccc1O", "CC(=O)[O-]", "[13CH4]", "[NH4+]"])
def test_single_molecule_round_trip(smiles: str):
    primitive = primitive_from_smiles(smiles, ensure_explicit_Hs=True)

    assert _canonical(primitive_to_smiles(primitive)) == _canonical(smiles)

# N.B.: without explicit hydrogens, the hydrogen counts of bracket atoms (e.g. "[NH4+]") aren't yet
# carried through export, so implicit-H round trips are only checked for SMILES without them
@pytest.mark.parametrize("smiles", ["CCO", "c1ccccc1O", "CC(=O)[O-]"])
def test_single_molecule_round_trip_implicit_hydrogens(smiles: str):
    primitive = primitive_from_smiles(smiles, ensure_explicit_Hs=False)

    assert _canonical(primitive_to_smiles(primitive)) == _canonical(smiles)

def test_linkers_round_trip():
    """Linker atoms become free Connectors on import, and "*" atoms (with their map numbers) again on export"""
    primitive = primitive_from_smiles("[*:1]CC[*:2]", ensure_explicit_Hs=False)

    assert _canonical(primitive_to_smiles(primitive)) == _canonical("[*:1]CC[*:2]")


#region Several molecules
def test_several_molecules_joined_by_dots(recwarn: pytest.WarningsRecorder):
    """Several molecules export as one dotted SMILES, in hierarchy order, without warning"""
    root = primitive_from_smiles("CCO.[Na+]", ensure_explicit_Hs=False)
    smiles = primitive_to_smiles(root)

    assert smiles.split(".") == [_canonical(child.label) for child in root.children]
    assert not recwarn.list

def test_salt_round_trip():
    smiles = "[Na+].[Cl-]"

    assert sorted(primitive_to_smiles(primitive_from_smiles(smiles)).split(".")) == sorted(smiles.split("."))


#region SAAMR hierarchies
def test_saamr_hierarchy_exports_plainly(recwarn: pytest.WarningsRecorder):
    """SMILES can't carry residue info, so SAAMR hierarchies export their chemistry alone, without warning"""
    mol = Chem.AddHs(Chem.MolFromSequence("AG"), addResidueInfo=True)
    universe = saamr_primitive_from_rdkit(mol)

    assert _canonical(primitive_to_smiles(universe)) == _canonical(Chem.MolToSmiles(mol))
    assert not recwarn.list

def test_invalid_saamr_roles_ignored(recwarn: pytest.WarningsRecorder):
    """SAAMR roles aren't validated, so invalid ones raise no warning (as they would under saamr="auto")"""
    universe = saamr_universe(saamr_segment(saamr_atom("C")))  # no residue

    primitive_to_smiles(universe)
    assert not recwarn.list


#region Embedding
def _linker_bond_lengths(primitive) -> list[float]:
    return [
        float(np.linalg.norm(conn.linker.position - conn.anchor.position))
        for conn in primitive.connections.connectors_free
    ]

@pytest.mark.parametrize("smiles", ["[*:1]CC(c1ccccc1)[*:2]", "[*:1]CCC[*:2]"])
def test_embedded_linkers_at_bond_length(smiles: str):
    """Linkers are embedded as placeholder atoms, so they sit at a bond length from their anchors"""
    primitive = primitive_from_smiles(smiles, embed_positions=True, embed_random_seed=0)

    assert all(length > 1.3 for length in _linker_bond_lengths(primitive))

def test_embedding_is_seeded():
    first, second = (
        primitive_from_smiles("[*:1]CC(c1ccccc1)[*:2]", embed_positions=True, embed_random_seed=3)
        for _ in range(2)
    )

    assert np.allclose(
        np.vstack([atom.shape.centroid for atom in first.leaves]),
        np.vstack([atom.shape.centroid for atom in second.leaves]),
    )

def test_no_positions_by_default():
    assert all(atom.shape is None for atom in primitive_from_smiles("[*:1]CC[*:2]").leaves)
