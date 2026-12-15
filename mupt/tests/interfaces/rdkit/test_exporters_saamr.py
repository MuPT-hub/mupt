"""Tests for exporting SAAMR(-like) Primitive hierarchies to RDKit Mols carrying residue info, and for SAAMR modes"""
# ruff: noqa: D103 ("undocumented public function")

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.rdchem import Mol

from mupt.mupr.primitives import CompositePrimitive
from mupt.mupr.primitives.roles import PrimitiveRole
from mupt.interfaces.saamr import SAAMRMode
from mupt.interfaces.rdkit.metadata import ATOM_NAME, CHAIN_ID, MONOMER_CLASS, RESIDUE_NAME
from mupt.interfaces.rdkit.components_out import atom_names_for_rdkit, pdb_padded_atom_name
from mupt.interfaces.rdkit.importers import saamr_primitive_from_rdkit
from mupt.interfaces.rdkit.exporters import primitive_to_rdkit, primitive_to_rdkit_mols
from mupt.interfaces.rdkit.importers import primitive_from_rdkit
from mupt.tests.interfaces.conftest import bond, port, saamr_atom, saamr_residue, saamr_segment, saamr_universe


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


#region Round trips
def test_peptide_round_trip() -> None:
    """Residue info, atom names, and chemistry survive import then export"""
    mol = _peptide("AGA")
    (out,) = primitive_to_rdkit_mols(saamr_primitive_from_rdkit(mol))

    assert out.GetProp("_Name") == "A"  # the segment's label
    assert sorted(_residue_keys(out)) == sorted(_residue_keys(mol))
    assert _smiles_without_stereo(out) == _smiles_without_stereo(mol)

def test_residues_are_contiguous() -> None:
    """Atoms are indexed residue by residue, even if a residue's atoms were scattered in the source Mol"""
    mol = _peptide("AGA")
    (out,) = primitive_to_rdkit_mols(saamr_primitive_from_rdkit(mol))

    residue_numbers = [atom.GetMonomerInfo().GetResidueNumber() for atom in out.GetAtoms()]
    assert residue_numbers == sorted(residue_numbers)

def test_multiple_chains() -> None:
    """Each segment becomes a Mol, with its label as chain ID and residues numbered within it from 1"""
    universe = saamr_primitive_from_rdkit(Chem.CombineMols(_peptide("AG"), _peptide("G")))
    universe.children[1].label = "B"

    mol_a, mol_b = primitive_to_rdkit_mols(universe)
    assert (mol_a.GetProp("_Name"), mol_b.GetProp("_Name")) == ("A", "B")
    assert {key[:3] for key in _residue_keys(mol_a)} == {("A", 1, "ALA"), ("A", 2, "GLY")}
    assert {key[:3] for key in _residue_keys(mol_b)} == {("B", 1, "GLY")}

def test_pdb_round_trip() -> None:
    """Exported residue info (and PDB-padded atom names) survive writing and reading a PDB block"""
    mol = _peptide("AG")
    conformer_idx = AllChem.EmbedMolecule(mol, randomSeed=0)
    out = primitive_to_rdkit(saamr_primitive_from_rdkit(mol, conformer_idx=conformer_idx))
    Chem.SanitizeMol(out)

    reread = Chem.MolFromPDBBlock(Chem.MolToPDBBlock(out), removeHs=False)
    assert _residue_keys(reread) == _residue_keys(out)
    assert reread.GetAtomWithIdx(1).GetMonomerInfo().GetName() == " CA "


#region Residue info from labels and positions
def test_block_copolymer_fallbacks() -> None:
    """Residue names come from labels, numbers run through blocks, and unnamed atoms get generated names"""
    def monomer(label: str) -> CompositePrimitive:
        carbon, oxygen = saamr_atom("C"), saamr_atom("O")
        bond(carbon, oxygen)
        return saamr_residue(carbon, oxygen, label=label)

    block_a = CompositePrimitive(children=[monomer("PEO") for _ in range(2)], label="blockA")
    block_b = CompositePrimitive(children=[monomer("PPO") for _ in range(3)], label="blockB")
    out = primitive_to_rdkit(saamr_universe(saamr_segment(block_a, block_b, label="chain")))  # N.B.: residues unbonded

    residues = sorted({key[1:3] for key in _residue_keys(out)})
    assert residues == [(1, "PEO"), (2, "PEO"), (3, "PPO"), (4, "PPO"), (5, "PPO")]
    assert [atom.GetMonomerInfo().GetName() for atom in out.GetAtoms()][:2] == [" C1 ", " O1 "]
    assert {key[0] for key in _residue_keys(out)} == {"chain"}

def test_residues_inside_blocks_keep_hierarchy_order() -> None:
    """Atoms are ordered depth-first, even when residues sit at different depths (unlike a plain cross-section)"""
    r1, r2, r3 = (saamr_residue(saamr_atom("C", "C1"), label=label) for label in ("R1", "R2", "R3"))
    block = CompositePrimitive(children=[r2], label="block")
    out = primitive_to_rdkit(saamr_universe(saamr_segment(r1, block, r3)))

    assert [key[1:3] for key in _residue_keys(out)] == [(1, "R1"), (2, "R2"), (3, "R3")]

def test_monomer_class_exported() -> None:
    residue = saamr_residue(saamr_atom("C", "C1"))
    MONOMER_CLASS.write(residue, "AA")
    (out,) = primitive_to_rdkit_mols(saamr_universe(saamr_segment(residue)))

    assert out.GetAtomWithIdx(0).GetMonomerInfo().GetMonomerClass() == "AA"

def test_atom_names_for_rdkit() -> None:
    """Default-labelled atoms get generated names which skip names already taken; given labels are kept"""
    named_c1, named_n = saamr_atom("C", "C1"), saamr_atom("N", "N")
    unnamed_c, unnamed_h = saamr_atom("C"), saamr_atom("H")

    names = atom_names_for_rdkit([named_c1, unnamed_c, named_n, unnamed_h])
    assert [names[atom] for atom in (named_c1, unnamed_c, named_n, unnamed_h)] == ["C1", "C2", "N", "H1"]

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
    universe = saamr_universe(saamr_segment(saamr_residue(carbon, label="RES"), label="seg"))

    (with_linker,) = primitive_to_rdkit_mols(universe)
    linker = with_linker.GetAtomWithIdx(1)
    assert (linker.GetAtomicNum(), linker.GetAtomMapNum()) == (0, 1)
    assert linker.GetMonomerInfo().GetResidueName() == "RES"
    assert linker.GetMonomerInfo().GetName().strip() == "*"

    (without_linker,) = primitive_to_rdkit_mols(universe, include_linkers=False)
    assert [atom.GetAtomicNum() for atom in without_linker.GetAtoms()] == [6]

def test_bond_between_segments_kept_in_one_mol() -> None:
    """A molecule spanning two segments is one Mol, keeping the bond, with its atoms carrying both chain IDs"""
    carbon1, carbon2 = saamr_atom("C"), saamr_atom("C")
    bond(carbon1, carbon2)
    universe = saamr_universe(*(
        saamr_segment(saamr_residue(carbon, label="RES"), label=chain)
            for chain, carbon in zip(("A", "B"), (carbon1, carbon2))
    ))

    (mol,) = primitive_to_rdkit_mols(universe)
    assert [atom.GetAtomicNum() for atom in mol.GetAtoms()] == [6, 6]
    assert mol.GetNumBonds() == 1
    assert [key[0] for key in _residue_keys(mol)] == ["A", "B"]
    assert mol.GetProp("_Name") == universe.label  # N.B.: no single segment owns it

def test_segment_with_two_molecules_gives_two_mols() -> None:
    """Mols are split by molecule (bonds), not by segment; both keep the segment's chain ID and label"""
    universe = saamr_universe(saamr_segment(
        saamr_residue(saamr_atom("Na"), label="NA"),
        saamr_residue(saamr_atom("Cl"), label="CL"),
        label="ions",
    ))
    mols = list(primitive_to_rdkit_mols(universe))

    assert [mol.GetProp("_Name") for mol in mols] == ["ions", "ions"]
    assert [_residue_keys(mol) for mol in mols] == [[("ions", 1, "NA", "Na1")], [("ions", 2, "CL", "Cl1")]]

def test_single_residue_molecule_named_after_segment() -> None:
    """A molecule within one residue (e.g. a water) is named after its segment, not its residue"""
    oxygen, h1, h2 = saamr_atom("O", "O"), saamr_atom("H", "H1"), saamr_atom("H", "H2")
    bond(oxygen, h1)
    bond(oxygen, h2)
    (mol,) = primitive_to_rdkit_mols(saamr_universe(saamr_segment(saamr_residue(oxygen, h1, h2, label="HOH"), label="W")))

    assert mol.GetProp("_Name") == "W"


#region Errors
def test_rejects_non_saamr_hierarchy_on_call() -> None:
    """Invalid hierarchies raise when the exporter is called, before any Mol is iterated over"""
    universe = saamr_universe(saamr_segment(saamr_atom("C"), label="seg"))  # no residue
    with pytest.raises(ValueError, match="RESIDUE"):
        primitive_to_rdkit_mols(universe, saamr="require")

@pytest.mark.parametrize(
    "make_root, match",
    [
        (lambda: saamr_universe(saamr_segment(label="empty")), "contains no RESIDUE"),
        (lambda: saamr_universe(saamr_segment(saamr_residue(label="empty"))), "contains no PARTICLE"),
        (lambda: CompositePrimitive(children=[saamr_segment(saamr_residue(saamr_atom("He")))]), "UNIVERSE"),
    ],
    ids=["empty-segment", "empty-residue", "unassigned-root"],
)
def test_require_rejects_invalid_hierarchies(make_root, match: str) -> None:
    # GG: ported from the legacy exporter's tests
    with pytest.raises(ValueError, match=match):
        primitive_to_rdkit(make_root(), saamr="require")

def test_stores_nothing_on_primitives() -> None:
    universe = saamr_universe(saamr_segment(saamr_residue(saamr_atom("C"))))
    primitive_to_rdkit(universe)

    assert all(not prim.metadata for prim in (universe, *universe.descendants))


#region Label aliases
def test_names_read_from_metadata_over_labels() -> None:
    """Names stored in metadata under the label aliases' keys take precedence over labels"""
    atom = saamr_atom("C", "C1")
    residue = saamr_residue(atom, label="R")
    segment = saamr_segment(residue, label="seg")
    atom.metadata[ATOM_NAME.key] = "CA"
    residue.metadata[RESIDUE_NAME.key] = "ALA"
    segment.metadata[CHAIN_ID.key] = "B"
    (out,) = primitive_to_rdkit_mols(saamr_universe(segment))

    assert _residue_keys(out) == [("B", 1, "ALA", "CA")]


#region SAAMR modes
def _has_residue_info(mol: Mol) -> bool:
    return any(atom.GetMonomerInfo() is not None for atom in mol.GetAtoms())

def _saamr_peptide_universe():
    return saamr_primitive_from_rdkit(_peptide("AG"))

@pytest.mark.parametrize("export", [primitive_to_rdkit, lambda prim, **kwargs: next(primitive_to_rdkit_mols(prim, **kwargs))])
@pytest.mark.parametrize(
    "saamr, expected",
    [("auto", True), ("require", True), ("off", False), (SAAMRMode.AUTO, True), (SAAMRMode.OFF, False)],
)
def test_modes_on_saamr_hierarchy(export, saamr, expected: bool) -> None:
    assert _has_residue_info(export(_saamr_peptide_universe(), saamr=saamr)) == expected

def test_auto_on_plain_hierarchy_is_silent(recwarn: pytest.WarningsRecorder) -> None:
    """Without any SAAMR roles, AUTO exports plainly, without warning"""
    mol = primitive_to_rdkit(primitive_from_rdkit(Chem.MolFromSmiles("CCO")))

    assert not _has_residue_info(mol)
    assert not recwarn.list

def test_require_on_plain_hierarchy_raises() -> None:
    with pytest.raises(ValueError, match="UNIVERSE"):
        primitive_to_rdkit(primitive_from_rdkit(Chem.MolFromSmiles("CCO")), saamr="require")

def test_auto_on_invalid_saamr_roles_warns() -> None:
    """With SAAMR roles which don't form a valid hierarchy, AUTO warns and exports plainly"""
    universe = saamr_universe(saamr_segment(saamr_atom("C"), label="seg"))  # no residue

    with pytest.warns(UserWarning, match="SAAMR roles are invalid"):
        mol = primitive_to_rdkit(universe)
    assert not _has_residue_info(mol)

def test_mols_raise_on_calling() -> None:
    """Mode errors are raised on calling, before any Mol is iterated over"""
    with pytest.raises(ValueError):
        primitive_to_rdkit_mols(primitive_from_rdkit(Chem.MolFromSmiles("CCO")), saamr="require")

def test_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="'sometimes'"):
        primitive_to_rdkit(_saamr_peptide_universe(), saamr="sometimes")

