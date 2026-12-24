"""Test that no information is lost when converting from and then back to RDKit Mols"""

import numpy as np
import pytest
from rdkit.Chem import FindMolChiralCenters
from rdkit.Chem.rdchem import Mol
from rdkit.Chem.rdmolfiles import MolFromSmiles
from rdkit.Chem.rdmolops import AddHs, AssignStereochemistryFrom3D, SanitizeMol

from mupt.chemistry.core import valence_allowed
from mupt.mupr.primitives import CompositePrimitive
from mupt.interfaces.rdkit import EMBED_CONFORMER, embed_positions_for_rdkit, primitive_to_rdkit
from mupt.interfaces.rdkit.importers import primitive_from_rdkit


# TODO: test chemical info (e.g. charge, isotope, etc.) is preserved on atoms
@pytest.fixture(scope="function")
def mol() -> Mol:
    """A simple test molecule with nontrivial chemical features"""
    rdmol = MolFromSmiles("[NH3+]Cc1c(C#N)c(C-[*:34])ccc1C(-[O-])=O")
    rdmol = AddHs(rdmol)
    # conf_id = EmbedMolecule(mol)

    return rdmol


@pytest.fixture(scope="function")
def primitive(mol: Mol) -> CompositePrimitive:
    """Example MuPT repr instance created from example RDKit Mol"""
    return primitive_from_rdkit(mol)


def test_valences_permissible(primitive: CompositePrimitive) -> None:
    """
    Check that chemical valences for all atomic Primitives
    are among those allowable for their assigned element
    """
    # DEV: break off into parameterized test for individual atomic Primitive?
    assert all(
        valence_allowed(
            atomprim.element.number,
            atomprim.element.charge,
            atomprim.connections.valence,
        )
        for atomprim in primitive.children
    )


#region Embedding
STYRENE = "[*:1]CC(c1ccccc1)[*:2]"


def _explicit_H_mol(smiles: str) -> Mol:
    return AddHs(MolFromSmiles(smiles))


def _linker_bond_lengths(primitive) -> list[float]:
    """Distance from each free Connector's anchor to its linker"""
    return [
        float(np.linalg.norm(conn.linker.position - conn.anchor.position))
        for conn in primitive.connections.connectors_free
    ]


def _atom_positions(primitive) -> np.ndarray:
    return np.vstack([atom.shape.centroid for atom in primitive.leaves])


def test_embed_places_linkers_at_bond_length() -> None:
    primitive = primitive_from_rdkit(_explicit_H_mol(STYRENE), conformer_idx=EMBED_CONFORMER, embed_random_seed=0)

    assert all(atom.shape is not None for atom in primitive.leaves)
    assert all(length > 1.3 for length in _linker_bond_lengths(primitive))


def test_embed_keeps_linker_markers() -> None:
    primitive = primitive_from_rdkit(_explicit_H_mol(STYRENE), conformer_idx=EMBED_CONFORMER, embed_random_seed=0)

    # the placeholder atoms are only used while embedding; linkers still become marked Connectors
    assert [conn.linker.markers for conn in primitive.connections.connectors_free] == [{1}, {2}]
    assert all(atom.element.symbol in {"C", "H"} for atom in primitive.leaves)
    assert len(primitive.leaves) == 16


def test_embed_linkers_four_bonds_apart() -> None:
    # plain RDKit embedding fails on this Mol ("Invariant Violation")
    primitive = primitive_from_rdkit(_explicit_H_mol("[*:1]CCC[*:2]"), conformer_idx=EMBED_CONFORMER, embed_random_seed=0)
    assert all(length > 1.3 for length in _linker_bond_lengths(primitive))


def test_embed_without_placeholder_can_fail() -> None:
    with pytest.raises(ValueError, match="linker_placeholder='C'"):
        primitive_from_rdkit(_explicit_H_mol("[*:1]CCC[*:2]"), conformer_idx=EMBED_CONFORMER, linker_placeholder=None)


def test_embed_is_seeded() -> None:
    first, second = (
        primitive_from_rdkit(_explicit_H_mol(STYRENE), conformer_idx=EMBED_CONFORMER, embed_random_seed=7)
        for _ in range(2)
    )
    assert np.allclose(_atom_positions(first), _atom_positions(second))


def test_embed_placeholder_by_number_or_symbol() -> None:
    by_symbol, by_number = (
        primitive_from_rdkit(
            _explicit_H_mol(STYRENE),
            conformer_idx=EMBED_CONFORMER,
            linker_placeholder=placeholder,
            embed_random_seed=0,
        )
        for placeholder in ("O", 8)
    )
    assert np.allclose(_atom_positions(by_symbol), _atom_positions(by_number))


def _cip_labels(mol: Mol) -> list[str]:
    return [cip for _, cip in FindMolChiralCenters(mol, useLegacyImplementation=False)]


@pytest.mark.parametrize("tag", ["@", "@@"])
def test_embed_respects_chiral_tags(tag: str) -> None:
    mol = _explicit_H_mol(f"[*:1]C[C{tag}H](C)[*:2]")
    primitive = primitive_from_rdkit(mol, conformer_idx=EMBED_CONFORMER, embed_random_seed=0)

    exported = primitive_to_rdkit(primitive, saamr="off")
    SanitizeMol(exported)
    AssignStereochemistryFrom3D(exported)

    # N.B.: compared on the explicit-H Mol; RDKit ranks "*" against an implicit H differently, so CIP labels can differ
    assert _cip_labels(exported) == _cip_labels(mol)


def test_embed_chiral_tags_give_distinct_geometries() -> None:
    labels = []
    for tag in ("@", "@@"):
        primitive = primitive_from_rdkit(
            _explicit_H_mol(f"[*:1]C[C{tag}H](C)[*:2]"),
            conformer_idx=EMBED_CONFORMER,
            embed_random_seed=0,
        )
        exported = primitive_to_rdkit(primitive, saamr="off")
        SanitizeMol(exported)
        AssignStereochemistryFrom3D(exported)
        labels.append(_cip_labels(exported))

    assert labels[0] != labels[1]


def test_embed_does_not_modify_mol() -> None:
    mol = _explicit_H_mol(STYRENE)
    primitive_from_rdkit(mol, conformer_idx=EMBED_CONFORMER, embed_random_seed=0)
    assert mol.GetNumConformers() == 0


def test_no_conformer_means_no_positions() -> None:
    primitive = primitive_from_rdkit(_explicit_H_mol(STYRENE))
    assert all(atom.shape is None for atom in primitive.leaves)


@pytest.mark.parametrize(
    "placeholder, error",
    [(0, ValueError), (119, ValueError), ("*", ValueError), ("c", ValueError), ("Xx", ValueError), (True, TypeError), (6.0, TypeError)],
)
def test_embed_rejects_invalid_placeholders(placeholder, error) -> None:
    with pytest.raises(error):
        primitive_from_rdkit(_explicit_H_mol(STYRENE), conformer_idx=EMBED_CONFORMER, linker_placeholder=placeholder)


def test_embed_positions_for_rdkit_adds_one_conformer() -> None:
    mol = _explicit_H_mol(STYRENE)
    atomic_nums = [atom.GetAtomicNum() for atom in mol.GetAtoms()]

    conformer_idx = embed_positions_for_rdkit(mol, random_seed=0)
    assert mol.GetNumConformers() == 1
    assert mol.GetConformer(conformer_idx) is not None
    assert [atom.GetAtomicNum() for atom in mol.GetAtoms()] == atomic_nums  # linkers stay "*"
