'''Unit tests for the engine-agnostic reaction dispatcher and config validation'''

__author__ = 'Salman Bin Kashif'
__email__ = 'salmanbinkashif@gmail.com'

import subprocess
import sys
import textwrap
from unittest.mock import patch

import pytest
import yaml

from mupt.reactions.react import prepare_reactions, validate_config


# Minimal reactions config carrying exactly what validate_config requires and nothing more, so a test
# that drops one key is dropping the only copy of it.
MINIMAL_CONFIG_YAML = textwrap.dedent('''\
    project_name: test_poly
    monomers:
      - {name: A, smiles: 'CCO'}
      - {name: B, smiles: 'CCN'}
    reactions:
      rxn1:
        reactants: [A, B]
        react_template: ['[O:1]', '[N:2]']
        react_idx: [0, 0]
        prod_template: ['[O:1][N:2]']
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


def test_validate_config_accepts_monomer_counts_in_place_of_ratios():
    '''A system may give its molecule counts directly.'''
    inputs = _config()
    inputs['system_parameters'][0] = {'name': 'sysA', 'monomer_counts': {'A': 10, 'B': 10}}

    validate_config(inputs)


def test_validate_config_rejects_a_system_giving_both_size_modes():
    '''Counts and ratios could disagree, so a system may not give both.'''
    inputs = _config()
    inputs['system_parameters'][0]['monomer_counts'] = {'A': 10, 'B': 10}

    with pytest.raises(ValueError, match=r"system_parameters\[0\] must give .* not both"):
        validate_config(inputs)


@pytest.mark.parametrize('system', [{'name': 'sysA'}, {'name': 'sysA', 'box_size': [5.0, 5.0, 5.0]},
                                    {'name': 'sysA', 'total_monomers': 100}])
def test_validate_config_rejects_a_system_giving_no_size_mode(system):
    '''Nothing else sizes a system, so it is rejected rather than failing inside the engine.'''
    inputs = _config()
    inputs['system_parameters'][0] = system

    with pytest.raises(ValueError, match=r"system_parameters\[0\] must give 'monomer_counts' or 'monomer_ratios'"):
        validate_config(inputs)


@pytest.mark.parametrize('missing', ['total_atoms', 'monomer_ratios'])
def test_validate_config_requires_ratios_and_total_atoms_together(missing):
    '''Each of the pair is useless without the other.'''
    inputs = _config()
    del inputs['system_parameters'][0][missing]

    with pytest.raises(ValueError, match=rf"system_parameters\[0\] is missing '{missing}'"):
        validate_config(inputs)


def test_validate_config_reports_system_problems_with_the_others():
    '''A sizing problem joins the same list as every other problem.'''
    inputs = _config()
    del inputs['monomers'][0]['smiles']
    inputs['system_parameters'][0] = {'name': 'sysA'}

    with pytest.raises(ValueError) as excinfo:
        validate_config(inputs)

    assert "monomers[0] is missing 'smiles'" in str(excinfo.value)
    assert "system_parameters[0] must give 'monomer_counts'" in str(excinfo.value)


@pytest.mark.parametrize('system, key', [
    ({'monomer_counts': {}}, 'monomer_counts'),
    ({'monomer_counts': {'A': 0, 'B': 0}}, 'monomer_counts'),
    ({'monomer_ratios': {'A': 0, 'B': 0}, 'total_atoms': 100}, 'monomer_ratios'),
], ids=['empty-counts', 'zero-counts', 'zero-ratios'])
def test_validate_config_rejects_a_system_with_no_molecules(system, key):
    '''Nothing above 0 would crash on the ratios or write an empty box, so it fails before any chemistry.'''
    inputs = _config()
    inputs['system_parameters'][0] = {'name': 'sysA', **system}
    with pytest.raises(ValueError, match=rf"system_parameters\[0\] has no molecules: .* in '{key}'"):
        validate_config(inputs)


def test_validate_config_accepts_one_monomer_at_zero():
    '''0 for one monomer is a valid choice: it only leaves that monomer out of the system.'''
    inputs = _config()
    inputs['system_parameters'][0] = {'name': 'sysA', 'monomer_counts': {'A': 10, 'B': 0}}
    validate_config(inputs)


@pytest.mark.parametrize('system', [{'monomer_counts': {'A': 10, 'TYPO': 10}},
                                    {'total_atoms': 1000, 'monomer_ratios': {'A': 1.0, 'TYPO': 1.0}}])
def test_validate_config_rejects_a_system_naming_an_unknown_monomer(system):
    '''A misspelled monomer is caught before any chemistry, not as a bare KeyError after it.'''
    inputs = _config()
    inputs['system_parameters'][0] = {'name': 'sysA', **system}

    with pytest.raises(ValueError, match=r"system_parameters\[0\]\.monomer_\w+ names 'TYPO', which is not a monomer"):
        validate_config(inputs)


def test_validate_config_accepts_a_system_leaving_out_a_monomer():
    '''Leaving a monomer out is how a system asks for none of it.'''
    inputs = _config()
    inputs['system_parameters'][0] = {'name': 'sysA', 'monomer_counts': {'A': 10}}

    validate_config(inputs)


def test_validate_config_reports_an_unknown_monomer_with_the_other_problems():
    '''An unknown name joins the same list, even in a system with a size problem of its own.'''
    inputs = _config()
    inputs['system_parameters'][0] = {'name': 'sysA', 'monomer_counts': {'TYPO': 10}, 'total_atoms': 100}

    with pytest.raises(ValueError) as excinfo:
        validate_config(inputs)

    assert "not both" in str(excinfo.value)
    assert "names 'TYPO'" in str(excinfo.value)


def test_validate_config_requires_the_engine_to_be_named():
    '''An engine block with no name cannot select a workflow.'''
    with pytest.raises(ValueError, match="reaction_engine is missing 'name'"):
        validate_config(_config(None))


@pytest.mark.parametrize('key', ['reactants', 'react_template', 'react_idx', 'prod_template'])
def test_validate_config_requires_every_reaction_template_key(key):
    '''react_pi reads all four template keys, so a reaction missing any one is rejected up front.'''
    inputs = _config()
    del inputs['reactions']['rxn1'][key]

    with pytest.raises(ValueError, match=f"reactions.rxn1 is missing '{key}'"):
        validate_config(inputs)


@pytest.mark.parametrize('name', ['polyamide', 'epoxy_primary', 'a-b', 'a b/c', '1rxn', 1])
def test_validate_config_leaves_reaction_names_unrestricted(name):
    '''A reaction name only labels its reference reactions, so no rule applies to it.'''
    inputs = _config()
    inputs['reactions'] = {name: inputs['reactions']['rxn1']}

    validate_config(inputs)


def test_validate_config_rejects_a_reactant_that_is_not_a_monomer():
    '''A reactant must name a monomer. The message quotes the reactant, so a typo is easy to find.'''
    inputs = _config()
    inputs['reactions']['rxn1']['reactants'] = ['A', 'DIM']

    with pytest.raises(ValueError, match="reactions.rxn1 reactant 'DIM' is not a monomer"):
        validate_config(inputs)


def test_validate_config_explains_both_reasons_a_reactant_may_not_be_a_monomer():
    '''A typo and a chained reaction land on the same line, so the message serves both.'''
    inputs = _config()
    inputs['reactions']['rxn1']['reactants'] = ['A', 'DIM']

    with pytest.raises(ValueError) as excinfo:
        validate_config(inputs)

    message = str(excinfo.value)
    assert 'check the spelling' in message
    assert "PolymerizeIt! supports reactions on another reaction's product" in message
    assert 'gap is on the mupt side and is being worked on' in message


def test_validate_config_leaves_the_simulation_engine_to_polymerizeit():
    '''`simulation_engine` is a PolymerizeIt! input: another engine's config never meets that check.'''
    inputs = _config('reacter')
    inputs['reaction_engine']['inputs']['simulation_engine'] = 'lammps'

    validate_config(inputs)


def test_validate_config_leaves_the_old_product_keys_to_the_engine():
    '''A REACTER config may still carry `products` and `prod_idx`: only PolymerizeIt! rejects them.'''
    inputs = _config('reacter')
    inputs['reactions']['rxn1'].update({'products': ['AB'], 'prod_idx': [0, 1]})

    validate_config(inputs)
    with pytest.raises(NotImplementedError, match='AutoREACTER'):
        prepare_reactions(inputs)


@pytest.mark.parametrize('key, value', [
    ('reactants', ['A']),
    ('react_template', ['[O:1]', '[N:2]', '[C:3]']),
    ('react_idx', [0]),
])
def test_validate_config_rejects_lists_of_different_lengths(key, value):
    '''The per-reactant lists pair by position, so one of a different length cannot be matched up.'''
    inputs = _config()
    inputs['reactions']['rxn1'][key] = value

    with pytest.raises(ValueError, match='reactions.rxn1 lists must have one entry per reactant'):
        validate_config(inputs)


@pytest.mark.parametrize('key, value', [('reactants', 'AB'), ('react_template', '[O:1]'), ('react_idx', 0)])
def test_validate_config_rejects_a_per_reactant_entry_that_is_not_a_list(key, value):
    '''A scalar has no entry per reactant; a string must not pass as a list of its characters.'''
    inputs = _config()
    inputs['reactions']['rxn1'][key] = value

    with pytest.raises(ValueError, match=f'reactions.rxn1.{key} must be a list'):
        validate_config(inputs)


def test_validate_config_compares_only_the_lists_that_are_present():
    '''A missing list is reported as missing, and the two left are still compared with each other.'''
    inputs = _config()
    del inputs['reactions']['rxn1']['react_template']
    inputs['reactions']['rxn1']['react_idx'] = [0]

    with pytest.raises(ValueError) as excinfo:
        validate_config(inputs)

    message = str(excinfo.value)
    assert "reactions.rxn1 is missing 'react_template'" in message
    assert 'one entry per reactant' in message


@pytest.mark.parametrize('monomers', [None, [], 'A'])
def test_validate_config_skips_the_reactant_check_without_usable_monomers(monomers):
    '''With no monomers to compare to, only that is reported, not every reactant as well.'''
    inputs = _config()
    inputs['monomers'] = monomers

    with pytest.raises(ValueError) as excinfo:
        validate_config(inputs)

    message = str(excinfo.value)
    assert "'monomers' must be a non-empty list" in message
    assert 'is not a monomer' not in message


def test_validate_config_survives_a_malformed_monomer_entry():
    '''A monomer that is not a mapping is reported, and does not crash the reactant check.'''
    inputs = _config()
    inputs['monomers'][1] = 'B'

    with pytest.raises(ValueError) as excinfo:
        validate_config(inputs)

    message = str(excinfo.value)
    assert 'monomers[1] must be a mapping' in message
    assert "reactant 'B' is not a monomer" in message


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


def test_importing_the_dispatcher_does_not_import_rdkit():
    '''This module only dispatches, so RDKit stays out of it until a config is checked.'''
    code = "import sys, mupt.reactions.react; sys.exit('rdkit' in sys.modules)"

    assert subprocess.run([sys.executable, '-c', code], check=False).returncode == 0


def test_validate_config_reports_every_problem_at_once():
    '''One run surfaces the whole list, so a broken config is not fixed one error per attempt.'''
    inputs = _config()
    del inputs['monomers'][0]['smiles']
    del inputs['reactions']['rxn1']['prod_template']
    del inputs['reaction_engine']['inputs']
    inputs['reactions']['rxn1']['reactants'] = ['A', 'C']
    inputs['reactions']['rxn1']['react_idx'] = [0]

    with pytest.raises(ValueError) as excinfo:
        validate_config(inputs)

    message = str(excinfo.value)
    assert "monomers[0] is missing 'smiles'" in message
    assert "reactions.rxn1 is missing 'prod_template'" in message
    assert "reactions.rxn1 reactant 'C' is not a monomer" in message
    assert 'reactions.rxn1 lists must have one entry per reactant' in message
    assert "reaction_engine is missing an 'inputs' mapping" in message
