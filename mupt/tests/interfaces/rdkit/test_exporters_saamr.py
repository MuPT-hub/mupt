"""Tests for exporting SAAMR(-like) Primitive hierarchies to RDKit Mols carrying residue info"""
# ruff: noqa: D103 ("undocumented public function")

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.rdchem import Mol

from mupt.mupr.primitives import CompositePrimitive
from mupt.mupr.primitives.roles import PrimitiveRole
from mupt.interfaces._shared.saamr import RESIDUE_NUMBER_KEY, CHAIN_ID_KEY
from mupt.interfaces.rdkit.components_out import pdb_padded_atom_name
from mupt.interfaces.rdkit.importers import saamr_primitive_from_rdkit
from mupt.interfaces.rdkit.exporters import saamr_primitive_to_rdkit, saamr_primitive_to_rdkit_mols
from mupt.tests.interfaces.conftest import bond, port, saamr_atom, saamr_universe


#region Helpers
def _peptide(sequence: str) -> Mol:
    """Explicit-H peptide whose atoms all carry residue info"""
    return Chem.AddHs(Chem.MolFromSequence(sequence), addResidueInfo=True)

def _residue_keys(mol: Mol) -> list[tuple]:
    """(chain, residue number, residue name, atom name) of each atom, with name padding stripped"""
    keys = []
    for atom in mol.GetAtoms():
        info = atom.GetMonomerInfo()
        keys.append((info.GetChainId(), info.GetResidueNumber(), info.GetResidueName(), info.GetName().strip()))
    return keys

def _smiles_without_stereo(mol: Mol) -> str:
    # N.B.: stereo is not carried by MuPT's representation, so is not expected to survive the round trip
    mol = Chem.Mol(mol)
    Chem.SanitizeMol(mol)
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol)

def _composite(*children, label: str, role: PrimitiveRole | None = None) -> CompositePrimitive:
    kwargs = {} if role is None else {"role": role}
    return CompositePrimitive(children=list(children), label=label, **kwargs)


#region Round trips
def test_peptide_round_trip() -> None:
    """Residue info, atom names, and chemistry survive import then export"""
    mol = _peptide("AGA")
    (out,) = saamr_primitive_to_rdkit_mols(saamr_primitive_from_rdkit(mol))

    assert out.GetProp("_Name") == "A"  # the segment's label
    assert sorted(_residue_keys(out)) == sorted(_residue_keys(mol))
    assert _smiles_without_stereo(out) == _smiles_without_stereo(mol)

def test_residues_are_contiguous() -> None:
    """Atoms are indexed residue by residue, even if a residue's atoms were scattered in the source Mol"""
    mol = _peptide("AGA")
    (out,) = saamr_primitive_to_rdkit_mols(saamr_primitive_from_rdkit(mol))

    residue_numbers = [atom.GetMonomerInfo().GetResidueNumber() for atom in out.GetAtoms()]
    assert residue_numbers == sorted(residue_numbers)

def test_multiple_chains() -> None:
    """Each segment becomes a Mol, keeping its chain ID and residue numbering"""
    universe = saamr_primitive_from_rdkit(Chem.CombineMols(_peptide("AG"), _peptide("G")))
    chain_b = universe.children[1]
    chain_b.label = "B"
    for number, residue in enumerate(chain_b.children, start=101):
        residue.metadata.update({CHAIN_ID_KEY: "B", RESIDUE_NUMBER_KEY: number})

    mol_a, mol_b = saamr_primitive_to_rdkit_mols(universe)
    assert (mol_a.GetProp("_Name"), mol_b.GetProp("_Name")) == ("A", "B")
    assert {key[:3] for key in _residue_keys(mol_a)} == {("A", 1, "ALA"), ("A", 2, "GLY")}
    assert {key[:3] for key in _residue_keys(mol_b)} == {("B", 101, "GLY")}

def test_pdb_round_trip() -> None:
    """Exported residue info (and PDB-padded atom names) survive writing and reading a PDB block"""
    mol = _peptide("AG")
    conformer_idx = AllChem.EmbedMolecule(mol, randomSeed=0)
    out = saamr_primitive_to_rdkit(saamr_primitive_from_rdkit(mol, conformer_idx=conformer_idx))
    Chem.SanitizeMol(out)

    reread = Chem.MolFromPDBBlock(Chem.MolToPDBBlock(out), removeHs=False)
    assert _residue_keys(reread) == _residue_keys(out)
    assert reread.GetAtomWithIdx(1).GetMonomerInfo().GetName() == " CA "


#region Fallbacks
def test_block_copolymer_fallbacks() -> None:
    """Without residue metadata, names come from labels, numbers run through blocks, and atom names are generated"""
    def monomer(label: str) -> CompositePrimitive:
        carbon, oxygen = saamr_atom("C"), saamr_atom("O")
        bond(carbon, oxygen)
        return _composite(carbon, oxygen, label=label, role=PrimitiveRole.RESIDUE)

    block_a = _composite(*(monomer("PEO") for _ in range(2)), label="blockA")
    block_b = _composite(*(monomer("PPO") for _ in range(3)), label="blockB")
    (out,) = saamr_primitive_to_rdkit_mols(
        saamr_universe(_composite(block_a, block_b, label="chain", role=PrimitiveRole.SEGMENT))
    )

    residues = sorted({key[1:3] for key in _residue_keys(out)})
    assert residues == [(1, "PEO"), (2, "PEO"), (3, "PPO"), (4, "PPO"), (5, "PPO")]
    assert [atom.GetMonomerInfo().GetName() for atom in out.GetAtoms()][:2] == [" C1 ", " O1 "]

@pytest.mark.parametrize(
    "atom_name, element_symbol, expected",
    [
        ("CA", "C", " CA "),
        ("C1", "C", " C1 "),
        ("FE", "Fe", "FE  "),
        ("HD21", "H", "HD21"),  # already 4 characters
        ("LONGER", "C", "LONGER"),  # not truncated
    ],
)
def test_pdb_padded_atom_name(atom_name: str, element_symbol: str, expected: str) -> None:
    assert pdb_padded_atom_name(atom_name, element_symbol) == expected


#region Linkers and bonds between segments
def test_linkers_take_anchor_residue() -> None:
    """Linkers sit in the residue of the atom they hang off; excluding them leaves no "*" atoms"""
    carbon = saamr_atom("C")
    port(carbon, label=1)
    universe = saamr_universe(
        _composite(_composite(carbon, label="RES", role=PrimitiveRole.RESIDUE), label="seg", role=PrimitiveRole.SEGMENT)
    )

    (with_linker,) = saamr_primitive_to_rdkit_mols(universe)
    linker = with_linker.GetAtomWithIdx(1)
    assert (linker.GetAtomicNum(), linker.GetAtomMapNum()) == (0, 1)
    assert linker.GetMonomerInfo().GetResidueName() == "RES"
    assert linker.GetMonomerInfo().GetName().strip() == "*"

    (without_linker,) = saamr_primitive_to_rdkit_mols(universe, include_linkers=False)
    assert [atom.GetAtomicNum() for atom in without_linker.GetAtoms()] == [6]

def test_bond_between_segments() -> None:
    """Per-segment Mols turn a bond between segments into linkers (with a warning); the single Mol keeps it"""
    carbon1, carbon2 = saamr_atom("C"), saamr_atom("C")
    bond(carbon1, carbon2)
    universe = saamr_universe(*(
        _composite(_composite(carbon, label="RES", role=PrimitiveRole.RESIDUE), label=f"seg{i}", role=PrimitiveRole.SEGMENT)
            for i, carbon in enumerate((carbon1, carbon2))
    ))

    with pytest.warns(UserWarning, match="1 bond"):
        mols = list(saamr_primitive_to_rdkit_mols(universe))
    assert [[atom.GetAtomicNum() for atom in mol.GetAtoms()] for mol in mols] == [[6, 0], [6, 0]]

    single = saamr_primitive_to_rdkit(universe)
    assert [atom.GetAtomicNum() for atom in single.GetAtoms()] == [6, 6]
    assert single.GetNumBonds() == 1


#region Errors
def test_rejects_non_saamr_hierarchy_on_call() -> None:
    """Invalid hierarchies raise when the exporter is called, before any Mol is iterated over"""
    universe = saamr_universe(_composite(saamr_atom("C"), label="seg", role=PrimitiveRole.SEGMENT))  # no residue
    with pytest.raises(ValueError, match="RESIDUE"):
        saamr_primitive_to_rdkit_mols(universe)
