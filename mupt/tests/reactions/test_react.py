'''Unit tests for the engine-agnostic reaction dispatcher and config validation'''

__author__ = 'Salman Bin Kashif'
__email__ = 'salmanbinkashif@gmail.com'

import textwrap
from unittest.mock import patch

import pytest
import yaml

from mupt.reactions.react import prepare_reactions, validate_config


# Minimal reactions config carrying exactly what validate_config requires and nothing more, so a test
# that drops one key is dropping the only copy of it.
MINIMAL_CONFIG_YAML = textwrap.dedent('''\
    dirname: test_poly
    monomers:
      - {name: A, smiles: 'CCO'}
      - {name: B, smiles: 'CCN'}
    reactions:
      rxn1:
        reactants: [A, B]
        react_template: ['[O:1]', '[N:2]']
        react_idx: [0, 0]
        products: [DIM]
        prod_template: ['[O:1][N:2]']
        prod_idx: [0]
    reaction_engine:
      name: polymerizeit
      inputs: {protocol: default, ff_tool: ambertools, force_field: gaff}
    system_parameters:
      - {name: sysA, temperature: 300, total_atoms: 1000, monomer_ratios: {A: 1.0, B: 1.0}}
    ''')


@pytest.fixture(scope='function')
def minimal_config_file(tmp_path):
    '''Write a minimal reactions config (prepare_reactions accepts a path) and return it.'''
    path = tmp_path / 'inputs.yaml'
    path.write_text(MINIMAL_CONFIG_YAML)
    return path


def _config(engine='polymerizeit'):
    '''Build a valid config selecting `engine`, or naming no engine when it is None.'''
    config = yaml.safe_load(MINIMAL_CONFIG_YAML)
    if engine is None:
        del config['reaction_engine']['name']
    else:
        config['reaction_engine']['name'] = engine
    return config


# --- dispatch -------------------------------------------------------------------------------------

def test_prepare_reactions_hands_a_polymerizeit_config_to_make_pi():
    '''The polymerizeit engine routes to make_pi, which receives the config dict the dispatcher read.'''
    inputs = _config('polymerizeit')

    # make_pi is imported inside prepare_reactions, so patching its defining module is what takes effect
    with patch('mupt.reactions.polymerizeit.make_pi.make_pi') as m_make_pi:
        result = prepare_reactions(inputs)

    m_make_pi.assert_called_once_with(inputs)
    assert result is m_make_pi.return_value


@pytest.mark.parametrize('engine', ['polymerizeit', 'PolymerizeIt', 'POLYMERIZEIT', '  polymerizeit  '])
def test_prepare_reactions_matches_engine_names_case_insensitively(engine):
    '''Engine selection tolerates the casing and padding differences across the shared schema.'''
    with patch('mupt.reactions.polymerizeit.make_pi.make_pi') as m_make_pi:
        prepare_reactions(_config(engine))

    assert m_make_pi.called


@pytest.mark.parametrize('engine', ['reacter', 'REACTER'])
def test_prepare_reactions_rejects_the_unimplemented_reacter_engine(engine):
    '''REACTER is a recognized engine, so selecting it fails as unimplemented rather than unknown.'''
    with pytest.raises(NotImplementedError, match='AutoREACTER'):
        prepare_reactions(_config(engine))


def test_prepare_reactions_rejects_an_unrecognized_engine():
    '''An engine outside the schema fails with a message naming the ones that are in it.'''
    with pytest.raises(ValueError, match="Unrecognized reaction engine 'lammps'"):
        prepare_reactions(_config('lammps'))


def test_prepare_reactions_loads_the_config_from_a_file_path(minimal_config_file):
    '''Given a path, prepare_reactions loads it and dispatches on what it finds.'''
    with patch('mupt.reactions.polymerizeit.make_pi.make_pi') as m_make_pi:
        prepare_reactions(str(minimal_config_file))

    passed = m_make_pi.call_args.args[0]
    assert [monomer['name'] for monomer in passed['monomers']] == ['A', 'B']


# --- validation -----------------------------------------------------------------------------------

def test_validate_config_accepts_a_complete_config():
    '''The minimal fixture is genuinely minimal: it validates as-is.'''
    validate_config(_config())


def test_prepare_reactions_validates_before_choosing_an_engine():
    '''A structurally broken config is rejected without any engine being consulted.'''
    inputs = _config()
    del inputs['monomers']

    with patch('mupt.reactions.polymerizeit.make_pi.make_pi') as m_make_pi:
        with pytest.raises(ValueError, match="'monomers' must be a non-empty list"):
            prepare_reactions(inputs)

    assert not m_make_pi.called


@pytest.mark.parametrize('section', ['monomers', 'reactions', 'reaction_engine'])
def test_validate_config_rejects_a_missing_top_level_section(section):
    '''Each engine-agnostic section is required, and named in the message when absent.'''
    inputs = _config()
    del inputs[section]

    with pytest.raises(ValueError, match=section):
        validate_config(inputs)


def test_validate_config_requires_the_engine_to_be_named():
    '''An engine block with no name cannot select a workflow.'''
    with pytest.raises(ValueError, match="reaction_engine is missing 'name'"):
        validate_config(_config(None))


@pytest.mark.parametrize('key', ['reactants', 'react_template', 'react_idx',
                                 'products', 'prod_template', 'prod_idx'])
def test_validate_config_requires_every_reaction_template_key(key):
    '''react_pi reads all six template keys, so a reaction missing any one is rejected up front.'''
    inputs = _config()
    del inputs['reactions']['rxn1'][key]

    with pytest.raises(ValueError, match=f"reactions.rxn1 is missing '{key}'"):
        validate_config(inputs)


@pytest.mark.parametrize('key', ['name', 'smiles'])
def test_validate_config_requires_each_monomer_to_be_named_and_have_smiles(key):
    '''A monomer without a name or a SMILES string cannot be built into a primitive.'''
    inputs = _config()
    del inputs['monomers'][1][key]

    with pytest.raises(ValueError, match=f"monomers\\[1\\] is missing '{key}'"):
        validate_config(inputs)


@pytest.mark.parametrize('smiles', ['not smiles', 'C(C)(C)(C)(C)C', '', 5, None])
def test_validate_config_rejects_a_monomer_that_cannot_be_built(smiles):
    '''A SMILES RDKit cannot read is a config problem, reported before any chemistry.'''
    inputs = _config()
    inputs['monomers'][1]['smiles'] = smiles

    with pytest.raises(ValueError, match=r'monomers\[1\] has a SMILES that cannot be parsed'):
        validate_config(inputs)


def test_validate_config_checks_a_monomer_no_reaction_uses():
    '''Every monomer is built, so a spectator needs a valid representation too.'''
    inputs = _config()
    inputs['monomers'].append({'name': 'S', 'smiles': 'not smiles'})

    with pytest.raises(ValueError, match=r'monomers\[2\] has a SMILES that cannot be parsed'):
        validate_config(inputs)


def test_validate_config_accepts_a_monomer_no_reaction_uses():
    '''A spectator such as a solvent is a monomer like any other.'''
    inputs = _config()
    inputs['monomers'].append({'name': 'S', 'smiles': 'O'})

    validate_config(inputs)


def test_validate_config_reports_an_unparsable_smiles_with_the_other_problems():
    '''The representation check joins the same list as every other problem.'''
    inputs = _config()
    inputs['monomers'][0]['smiles'] = 'not smiles'
    del inputs['reactions']['rxn1']['prod_template']

    with pytest.raises(ValueError) as excinfo:
        validate_config(inputs)

    assert 'monomers[0] has a SMILES that cannot be parsed' in str(excinfo.value)
    assert "reactions.rxn1 is missing 'prod_template'" in str(excinfo.value)


def test_validate_config_reports_every_problem_at_once():
    '''One run surfaces the whole list, so a broken config is not fixed one error per attempt.'''
    inputs = _config()
    del inputs['monomers'][0]['smiles']
    del inputs['reactions']['rxn1']['prod_idx']
    del inputs['reaction_engine']['inputs']

    with pytest.raises(ValueError) as excinfo:
        validate_config(inputs)

    message = str(excinfo.value)
    assert "monomers[0] is missing 'smiles'" in message
    assert "reactions.rxn1 is missing 'prod_idx'" in message
    assert "reaction_engine is missing an 'inputs' mapping" in message
