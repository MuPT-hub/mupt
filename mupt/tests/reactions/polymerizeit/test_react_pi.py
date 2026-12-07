'''Chemistry unit tests for react_pi (real RDKit, no mocks).

Second rung of the PolymerizeIt! test pyramid: where test_make_pi mocks the workers to check the
orchestrator, this runs the real react_pi chemistry and pins what it produces. Self-contained: the
inline YAML models the real MPD + TMC -> polyamide reaction (mupt-examples polyamide_mpd-tmc.yaml),
so no checked-out mupt-examples is required.
'''

__author__ = 'Salman Bin Kashif'
__email__ = 'salmanbinkashif@gmail.com'

import copy
import textwrap

import yaml
import pytest
from rdkit import Chem
from rdkit.Chem import rdChemReactions

from mupt.reactions.polymerizeit import react_pi


# Real polyamide condensation: MPD (m-phenylenediamine) + TMC (trimesoyl chloride) -> amide dimer + HCl.
POLYAMIDE_INPUTS_YAML = textwrap.dedent('''\
    dirname: test_poly
    monomers:
      - {name: MPD, smiles: 'c1ccc(N)cc1N'}
      - {name: TMC, smiles: 'c1c(C(=O)Cl)cc(C(=O)Cl)cc1C(=O)Cl'}
    reactions:
      polyamide:
        reactants: [MPD, TMC]
        react_template: ['[N:1]', '[C:2](=[O:3])[Cl:4]']
        react_idx: [0, 0]
        products: [DIM, HCL]
        prod_template: ['[N:1][C:2]=[O:3]', '[Cl:4]']
        prod_idx: [0, 1]
    ''')

REACTION = 'polyamide'

# Ground truth captured from a real react_pi run (deterministic; RDKit-canonical).
DIM_SMILES = 'Nc1cccc(NC(=O)c2cc(C(=O)Cl)cc(C(=O)Cl)c2)c1'

# 1-based dimer atom indices assigned to each reactant, in reactant order (MPD, TMC).
MAPPED_INDICES = [
    [1, 2, 3, 4, 5, 6, 7, 22, 23, 24, 25, 26, 27, 28, 32],
    [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 29, 30, 31],
]


@pytest.fixture(scope='function')
def seeded_inputs():
    '''make_pi-style seeded inputs: monomers loaded, molecules deep-copied, working lists empty.'''
    inputs = yaml.safe_load(POLYAMIDE_INPUTS_YAML)
    inputs['molecules'] = copy.deepcopy(inputs['monomers'])
    inputs['repeat_units'] = []
    inputs['byproducts'] = []
    return inputs


@pytest.fixture(scope='function')
def reacted_inputs(seeded_inputs):
    '''After react_molecules_to_product: DIM/HCL appended, primitives + RDKit mols attached in place.'''
    react_pi.react_molecules_to_product(seeded_inputs, REACTION)
    return seeded_inputs


@pytest.fixture(scope='function')
def identified_inputs(reacted_inputs):
    '''After identify_reactive_sites: reactant_indices / product_indices set on the reaction.'''
    react_pi.identify_reactive_sites(reacted_inputs, REACTION)
    return reacted_inputs


def test_react_molecules_to_product_forms_dimer_and_byproduct(reacted_inputs):
    '''MPD + TMC reacts to the polyamide dimer (repeat unit) and HCl (byproduct), attaching prim + mol.'''
    inputs = reacted_inputs

    # products appended to the working molecule list, after the two monomers, in template order
    assert [m['name'] for m in inputs['molecules']] == ['MPD', 'TMC', 'DIM', 'HCL']

    # the dimer is the repeat unit and HCl the byproduct
    assert len(inputs['repeat_units']) == 1
    assert len(inputs['byproducts']) == 1
    dim = inputs['repeat_units'][0]
    hcl = inputs['byproducts'][0]
    assert dim['name'] == 'DIM'
    assert hcl['name'] == 'HCL'

    # structural: an amide bond (C(=O)N) formed in the dimer; HCl was split out
    assert dim['mol'].HasSubstructMatch(Chem.MolFromSmarts('C(=O)N'))
    assert hcl['smiles'] == 'Cl'

    # exact ground truth: canonical SMILES of the dimer (flag for review if RDKit canonicalization shifts)
    assert dim['smiles'] == DIM_SMILES

    # react_pi's real side effects: each product carries a mupt Primitive and an RDKit mol
    assert dim['prim'] is not None and dim['mol'] is not None


def _polyamide_outcome(prod_template):
    '''First RunReactants outcome of MPD + TMC for the given product templates.'''
    rxn = rdChemReactions.ReactionFromSmarts('[N:1].[C:2](=[O:3])[Cl:4]>>' + '.'.join(prod_template))
    mpd = Chem.MolFromSmiles('c1ccc(N)cc1N')
    tmc = Chem.MolFromSmiles('c1c(C(=O)Cl)cc(C(=O)Cl)cc1C(=O)Cl')
    return rxn.RunReactants((mpd, tmc))[0]


@pytest.mark.parametrize('prod_template, expected', [
    (['[N:1][C:2]=[O:3]', '[Cl:4]'], 0),
    (['[Cl:4]', '[N:1][C:2]=[O:3]'], 1),
])
def test_repeat_unit_index_ignores_product_order(prod_template, expected):
    '''The product carrying the reacting N and C is the repeat unit, wherever it sits in the outcome.'''
    assert react_pi._repeat_unit_index(_polyamide_outcome(prod_template), {1, 2}) == expected


def test_repeat_unit_index_rejects_reacting_atom_in_condensate():
    '''If a "reacting" atom left with the condensate, no product carries them all: refuse to guess.'''
    with pytest.raises(ValueError, match='No product carries all reacting atoms'):
        react_pi._repeat_unit_index(_polyamide_outcome(['[N:1][C:2]=[O:3]', '[Cl:4]']), {1, 4})


def test_react_molecules_to_product_with_byproduct_listed_first(seeded_inputs):
    '''Listing HCl before the dimer in the templates still makes the dimer the repeat unit.'''
    reaction = seeded_inputs['reactions'][REACTION]
    reaction['products'] = ['HCL', 'DIM']
    reaction['prod_template'] = ['[Cl:4]', '[N:1][C:2]=[O:3]']

    react_pi.react_molecules_to_product(seeded_inputs, REACTION)

    assert [ru['name'] for ru in seeded_inputs['repeat_units']] == ['DIM']
    assert [bp['name'] for bp in seeded_inputs['byproducts']] == ['HCL']
    assert seeded_inputs['repeat_units'][0]['smiles'] == DIM_SMILES


def test_identify_reactive_sites_records_indices(identified_inputs):
    '''identify_reactive_sites pins the reacting-atom indices on monomers (reactant_indices) and dimer.'''
    reaction_info = identified_inputs['reactions'][REACTION]

    # one reactive-site index per reactant, one product-site index per prod_idx entry
    assert len(reaction_info['reactant_indices']) == len(reaction_info['reactants'])
    assert len(reaction_info['product_indices']) == len(reaction_info['prod_idx'])

    # exact ground truth (1-based atom indices react_pi hands to PolymerizeIt!)
    assert reaction_info['reactant_indices'] == [5, 3]
    assert reaction_info['product_indices'] == [7, 8]


def test_map_product_atoms_to_reactants(identified_inputs):
    '''map_product_atoms_to_reactants partitions the dimer's atoms between the two reactants.

    map_product_atoms_to_reactants(inputs, REACTION) mutates the reaction dict in place, setting
    reaction_info['mapped_indices'] to a list of ONE sublist per reactant, where each sublist holds the
    1-based dimer atom indices assigned to that reactant (by graph distance to each reactant's site).

    Ground truth from a real run:
      - two sublists (one per reactant: MPD, TMC)
      - lengths [15, 17], summing to 32 (every atom in the dimer is assigned to exactly one reactant)
    '''
    react_pi.map_product_atoms_to_reactants(identified_inputs, REACTION)
    reaction_info = identified_inputs['reactions'][REACTION]
    mapped = reaction_info['mapped_indices']

    # structural: one bucket per reactant
    assert len(mapped) == len(reaction_info['reactants'])

    # structural: the buckets partition the dimer — every atom assigned exactly once, none dropped
    flat = [idx for bucket in mapped for idx in bucket]
    n_dimer_atoms = len(identified_inputs['repeat_units'][0]['prim'].topology.nodes())
    assert len(flat) == len(set(flat)), 'an atom was assigned to more than one reactant'
    assert sorted(flat) == list(range(1, n_dimer_atoms + 1)), 'buckets do not cover every dimer atom'

    # exact ground truth (1-based dimer atom indices, captured from a real run)
    assert [len(bucket) for bucket in mapped] == [15, 17]
    assert mapped == MAPPED_INDICES


# --------------------------------------------------------------------------------------------------
# Error paths
#
# react_pi reports problems by printing and returning early rather than raising, so these tests pin
# that behaviour: the call is a no-op on the inputs dict, and the reason reaches stdout. If these
# ever become exceptions, these tests are the ones that should be rewritten first.
# --------------------------------------------------------------------------------------------------

def test_react_molecules_to_product_bails_when_reactant_lacks_smiles(seeded_inputs, capsys):
    '''A reactant with no SMILES string aborts the reaction instead of producing a partial result.'''
    del seeded_inputs['molecules'][0]['smiles']

    react_pi.react_molecules_to_product(seeded_inputs, REACTION)

    assert 'does not have a SMILES string defined' in capsys.readouterr().out
    # nothing was produced
    assert seeded_inputs['repeat_units'] == []
    assert seeded_inputs['byproducts'] == []


def test_react_molecules_to_product_bails_on_unknown_reactant(seeded_inputs, capsys):
    '''A reactant naming a molecule that is not present yields no products.'''
    seeded_inputs['reactions'][REACTION]['reactants'] = ['MPD', 'NOT_A_MOLECULE']

    react_pi.react_molecules_to_product(seeded_inputs, REACTION)

    assert 'does not match number of reactants' in capsys.readouterr().out
    assert seeded_inputs['repeat_units'] == []


def test_react_molecules_to_product_attaches_prim_and_mol_to_molecules_only(reacted_inputs):
    '''A reactant's primitive and RDKit mol live on `molecules`; `monomers` stays as the config gave it.'''
    mpd = reacted_inputs['molecules'][0]
    assert mpd['prim'] is not None and mpd['mol'] is not None
    assert reacted_inputs['monomers'][0] == {'name': 'MPD', 'smiles': 'c1ccc(N)cc1N'}


def test_build_monomers_builds_a_monomer_no_reaction_uses(seeded_inputs):
    '''A spectator carries a primitive and an RDKit mol like the reactants do.'''
    seeded_inputs['molecules'].append({'name': 'WAT', 'smiles': 'O'})

    react_pi.build_monomers(seeded_inputs)

    for molecule in seeded_inputs['molecules']:
        assert molecule['prim'] is not None and molecule['mol'] is not None


def test_react_molecules_to_product_reuses_built_monomers(seeded_inputs):
    '''Reacting a monomer built up front keeps the primitive it already has.'''
    react_pi.build_monomers(seeded_inputs)
    mpd_prim = seeded_inputs['molecules'][0]['prim']

    react_pi.react_molecules_to_product(seeded_inputs, REACTION)

    assert seeded_inputs['molecules'][0]['prim'] is mpd_prim


def test_react_molecules_to_product_skips_regenerating_known_molecules(seeded_inputs, capsys):
    '''Molecules that already carry a primitive and RDKit mol are not rebuilt.'''
    react_pi.react_molecules_to_product(seeded_inputs, REACTION)
    first_pass_prim = seeded_inputs['molecules'][0]['prim']
    first_pass_mol = seeded_inputs['molecules'][0]['mol']
    capsys.readouterr()  # discard first-pass output

    react_pi.react_molecules_to_product(seeded_inputs, REACTION)
    output = capsys.readouterr().out

    # keeping an existing monomer is not news; only the products are reported
    assert 'Primitive already exists' not in output
    assert 'already known' in output
    # the existing primitive and RDKit mol objects were reused, not replaced
    assert seeded_inputs['molecules'][0]['prim'] is first_pass_prim
    assert seeded_inputs['molecules'][0]['mol'] is first_pass_mol


def test_identify_reactive_sites_bails_when_molecule_unprocessed(seeded_inputs, capsys):
    '''Without RDKit molecules attached, site identification reports and returns.'''
    react_pi.identify_reactive_sites(seeded_inputs, REACTION)

    assert 'does not have an RDKit molecule defined' in capsys.readouterr().out
    assert 'reactant_indices' not in seeded_inputs['reactions'][REACTION]


def test_identify_reactive_sites_bails_on_unmatched_reactant(reacted_inputs, capsys):
    '''If a reactant yields no reactive site, no indices are recorded at all.'''
    reacted_inputs['reactions'][REACTION]['reactants'] = ['MPD', 'NOT_A_MOLECULE']

    react_pi.identify_reactive_sites(reacted_inputs, REACTION)

    assert 'does not match number of reactants' in capsys.readouterr().out
    assert 'reactant_indices' not in reacted_inputs['reactions'][REACTION]


def test_react_molecules_to_product_rejects_explicit_h_templates_here(seeded_inputs):
    '''ex_h_template=True is unusable with an implicit-hydrogen template like this one.

    The flag skips the SMILES round trip and hands the explicit-hydrogen molecule to the reaction
    directly. This reaction's templates ('[N:1]', '[C:2](=[O:3])[Cl:4]') are written without explicit
    hydrogens, so the nitrogen keeps its Hs *and* gains the amide bond, giving a 4-valent N that fails
    sanitization when the product primitive is built.

    Pinned as current behaviour, not as desired behaviour: the flag would need templates written
    against explicit hydrogens to be meaningful. Covers the else-branch either way.
    '''
    with pytest.raises(Chem.rdchem.AtomValenceException, match='atom # 11 N'):
        react_pi.react_molecules_to_product(seeded_inputs, REACTION, ex_h_template=True)


def test_identify_reactive_sites_bails_when_product_unprocessed(reacted_inputs, capsys):
    '''A product missing its RDKit molecule stops site identification before indices are written.'''
    for molecule in reacted_inputs['molecules']:
        if molecule['name'] == 'DIM':
            del molecule['mol']

    react_pi.identify_reactive_sites(reacted_inputs, REACTION)

    assert 'does not have an RDKit molecule defined' in capsys.readouterr().out
    assert 'product_indices' not in reacted_inputs['reactions'][REACTION]


def test_map_product_atoms_to_reactants_bails_without_product_primitive(identified_inputs, capsys):
    '''Mapping needs the product's primitive topology; without it the call is a no-op.'''
    for molecule in identified_inputs['molecules']:
        if molecule['name'] == 'DIM':
            del molecule['prim']

    react_pi.map_product_atoms_to_reactants(identified_inputs, REACTION)

    assert 'does not have a primitive defined' in capsys.readouterr().out
    assert 'mapped_indices' not in identified_inputs['reactions'][REACTION]
