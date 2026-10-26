'''Contract and integration tests against the real PolymerizeIt! tool.

PolymerizeIt! is an external dependency, not a mupt one, so the rest of this package's tests mock it
away or read a frozen copy of its output (data/pristine_inputs.yaml). That keeps them fast and lets
them run in CI, but it means nothing would notice if PolymerizeIt! changed the config schema mupt
writes into -- the mocks would keep agreeing with a stale picture of the tool.

These tests close that gap. They call the real PolymerizeIt! project builder and check the two things
mupt actually depends on:

  1. the *contract* -- `create_project_directory` still accepts the arguments init_pi passes, and
     still emits a config containing every key fill_config later indexes into;
  2. the *integration* -- a full make_pi run over the mupt-examples polyamide input succeeds.

Every test here is marked `requires_polymerizeit` and skips when the package is not importable, so a
plain `pytest mupt/tests/` stays green without the external tool installed. To run them, install
PolymerizeIt! and use `pytest -m requires_polymerizeit`.
'''

__author__ = 'Salman Bin Kashif'
__email__ = 'salmanbinkashif@gmail.com'

import contextlib
import copy
import textwrap

import pytest
import yaml as pyyaml
from ruamel.yaml import YAML

from mupt.reactions.polymerizeit import init_pi, react_pi
from mupt.reactions.polymerizeit.make_pi import make_pi


def _polymerizeit_available():
    '''Probe the exact thing mupt depends on: the project builder, importable.'''
    try:
        from polymerizeit.commands.init import create_project_directory  # noqa: F401
    except ImportError:
        return False
    return True


pytestmark = [
    pytest.mark.requires_polymerizeit,
    pytest.mark.skipif(not _polymerizeit_available(),
                       reason='PolymerizeIt! project builder not importable'),
]


# Mirrors mupt-examples/examples_reactions/polymerizeit/polyamide_mpd-tmc.yaml, trimmed to one system
# so a contract run stays quick. Kept inline so these tests do not require a mupt-examples checkout.
POLYAMIDE_INPUTS_YAML = textwrap.dedent('''\
    dirname: polyamide_mpd-tmc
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
    reaction_engine:
      name: polymerizeit
      inputs: {num_iterations: 10, protocol: default, distance_cutoff: 0.5,
               simulation_engine: gromacs, ff_tool: ambertools, force_field: gaff}
    system_parameters:
      - name: 10k_base
        temperature: 300
        density: 0.8
        total_atoms: 10000
        monomer_ratios: {MPD: 3.0, TMC: 2.0}
    ''')

# Every path fill_config writes into. If `polymerizeit init` stops emitting one of these, fill_config
# would raise (or silently create a key PolymerizeIt! ignores) -- this list is the actual coupling.
REQUIRED_CONFIG_PATHS = [
    ('preprocessing',),
    ('init_system', 'n_molecules'),
    ('init_system', 'box_dimensions'),
    ('reactions',),
    ('equilibration', 'nvt', 'external_software_files', 'nvt_mdp', 'file_variables', 'ref_t'),
]


def _resolve(data, path):
    '''Walk a nested-key path, returning (found, value).'''
    node = data
    for key in path:
        if not hasattr(node, '__getitem__') or key not in node:
            return False, None
        node = node[key]
    return True, node


@pytest.fixture(scope='module')
def real_project_dir(tmp_path_factory):
    '''Scaffold a real PolymerizeIt! project by running the actual `polymerizeit init`.

    Stops after generate_config_file, so the config here is exactly what the external tool emits,
    before fill_config edits it. Module-scoped: this shells out and does real RDKit work.
    '''
    workdir = tmp_path_factory.mktemp('contract')
    inputs = pyyaml.safe_load(POLYAMIDE_INPUTS_YAML)
    inputs['molecules'] = copy.deepcopy(inputs['monomers'])
    inputs['repeat_units'] = []
    inputs['byproducts'] = []

    # PolymerizeIt! builds into the current working directory, so run this from the temp dir
    with contextlib.chdir(workdir):
        for reaction in inputs['reactions']:
            react_pi.react_molecules_to_product(inputs, reaction)
            react_pi.identify_reactive_sites(inputs, reaction)
            react_pi.map_product_atoms_to_reactants(inputs, reaction)
        init_pi.generate_config_file(inputs, inputs['system_parameters'][0])

    return workdir / 'polyamide_mpd-tmc_10k_base'


def test_polymerizeit_builds_a_project_from_our_arguments(real_project_dir):
    '''The arguments init_pi passes still drive the real builder to a complete project.

    This is the test that fails first if PolymerizeIt! changes `create_project_directory`'s
    signature or its molecule-source schema -- the stubbed unit tests cannot see that, because they
    assert against a stub we wrote.
    '''
    assert real_project_dir.is_dir()
    assert (real_project_dir / 'inputs.yaml').is_file()


@pytest.mark.parametrize('path', REQUIRED_CONFIG_PATHS, ids=lambda p: '.'.join(p))
def test_generated_config_contains_key_fill_config_writes(real_project_dir, path):
    '''Every key fill_config indexes into is present in a freshly generated config.'''
    yaml = YAML()
    with open(real_project_dir / 'inputs.yaml') as f:
        data = yaml.load(f)

    found, _ = _resolve(data, path)
    assert found, f"`polymerizeit init` no longer emits {'.'.join(path)}; fill_config depends on it"


def test_frozen_fixture_matches_generated_config_shape(real_project_dir):
    '''The checked-in pristine_inputs.yaml still reflects what the live tool emits.

    The unit tests in test_init_pi.py read that frozen file. If PolymerizeIt! drifts, this test flags
    that the fixture needs regenerating -- otherwise those tests would keep passing against a config
    shape that no longer exists.
    '''
    from .test_init_pi import DATA_DIR

    yaml = YAML()
    with open(real_project_dir / 'inputs.yaml') as f:
        live = yaml.load(f)
    with open(DATA_DIR / 'pristine_inputs.yaml') as f:
        frozen = yaml.load(f)

    assert set(live.keys()) == set(frozen.keys()), 'top-level config sections drifted'
    assert set(live['molecules'].keys()) == set(frozen['molecules'].keys())
    assert set(live['preprocessing'].keys()) == set(frozen['preprocessing'].keys())


def test_make_pi_end_to_end_produces_filled_config(tmp_path, monkeypatch):
    '''Full pipeline: YAML in, a populated PolymerizeIt! project directory out.'''
    monkeypatch.chdir(tmp_path)
    inputs_file = tmp_path / 'polyamide_mpd-tmc.yaml'
    inputs_file.write_text(POLYAMIDE_INPUTS_YAML)

    result = make_pi(str(inputs_file))

    # react_pi resolved the chemistry
    assert [m['name'] for m in result['molecules']] == ['MPD', 'TMC', 'DIM', 'HCL']
    assert result['reactions']['polyamide']['reactant_indices'] == [5, 3]

    # init_pi produced a config carrying those results through to PolymerizeIt!
    config_path = tmp_path / 'polyamide_mpd-tmc_10k_base' / 'inputs.yaml'
    assert config_path.is_file()

    yaml = YAML()
    with open(config_path) as f:
        data = yaml.load(f)

    reference = data['preprocessing']['reference_reactions'][0]
    assert reference['name'] == 'polyamide'
    assert reference['reactants'] == [{'monomer': 'A', 'atom': 5}, {'monomer': 'B', 'atom': 3}]
    assert data['reactions']['distance_cutoff'] == 0.5
    assert data['init_system']['n_molecules']['MPD'] == 357
    assert data['init_system']['n_molecules']['TMC'] == 238
