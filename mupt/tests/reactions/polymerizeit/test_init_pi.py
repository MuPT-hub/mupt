'''Unit tests for init_pi, the PolymerizeIt! project scaffolding and config-filling module.

Third rung of the PolymerizeIt! test pyramid. PolymerizeIt! is an external tool, so these tests never
invoke it: `generate_config_file` runs against a mocked `subprocess`, and `fill_config` runs against a
frozen copy of a real `polymerizeit init` config (data/pristine_inputs.yaml). That keeps the suite
runnable wherever mupt is installed. The companion contract tests in test_polymerizeit_contract.py
check that frozen copy against the live tool, and are skipped when it is absent.
'''

__author__ = 'Salman Bin Kashif'
__email__ = 'salmanbinkashif@gmail.com'

import sys
import types
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock

import pytest
from ruamel.yaml import YAML

from mupt.interfaces.rdkit import primitive_to_rdkit
from mupt.interfaces.smiles import primitive_from_smiles
from mupt.reactions.polymerizeit import init_pi


DATA_DIR = Path(__file__).parent / 'data'


@pytest.fixture(scope='function')
def scaffold_inputs():
    '''Minimal inputs for generate_config_file: monomers + repeat units + a default protocol.'''
    return {
        'dirname': 'test_poly',
        'monomers': [{'name': 'MPD', 'smiles': 'c1ccc(N)cc1N'}, {'name': 'TMC', 'smiles': 'CCCl'}],
        'repeat_units': [{'name': 'DIM', 'smiles': 'CCN'}],
        'reaction_engine': {'inputs': {'protocol': 'default'}},
    }


@pytest.fixture(scope='function')
def fake_polymerizeit(tmp_path, monkeypatch):
    '''Stand in for PolymerizeIt!'s project builder, and return the mock that recorded the call.

    generate_config_file imports `create_project_directory` *inside* the function, so the name is
    resolved through sys.modules at call time. Injecting a stub module there means these tests never
    import the real PolymerizeIt! -- which is the point: they must run wherever mupt is installed.

    The stub reproduces the builder's two observable effects: it creates the project directory using
    PolymerizeIt!'s own <polymer>_<author>_<date> naming, and it returns that path.
    '''
    monkeypatch.chdir(tmp_path)

    def build_project(metadata, monomers, repeat_units, ref_protocol, protocol_file, config_file):
        project = tmp_path / f"{metadata['polymer_name']}_{metadata['author_name']}_{metadata['date']}"
        project.mkdir(exist_ok=True)
        return str(project)

    builder = Mock(side_effect=build_project)
    for name in ('polymerizeit', 'polymerizeit.commands', 'polymerizeit.commands.init'):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules['polymerizeit.commands.init'].create_project_directory = builder
    return builder


# --------------------------------------------------------------------------------------------------
# rename_no_overwrite
# --------------------------------------------------------------------------------------------------

def test_rename_no_overwrite_uses_requested_name_when_free(tmp_path):
    '''With no collision the source is renamed to exactly the requested destination.'''
    src = tmp_path / 'project'
    src.mkdir()

    result = init_pi.rename_no_overwrite(src, tmp_path / 'archive')

    assert result == tmp_path / 'archive'
    assert result.exists() and not src.exists()


def test_rename_no_overwrite_suffixes_on_collision(tmp_path):
    '''Existing destinations are never clobbered -- a numeric suffix is appended until one is free.'''
    (tmp_path / 'archive').mkdir()
    (tmp_path / 'archive_1').mkdir()
    src = tmp_path / 'project'
    src.mkdir()

    result = init_pi.rename_no_overwrite(src, tmp_path / 'archive')

    # first free candidate after archive and archive_1
    assert result == tmp_path / 'archive_2'
    assert result.exists()
    # the pre-existing directories survived untouched
    assert (tmp_path / 'archive').exists() and (tmp_path / 'archive_1').exists()


def test_rename_no_overwrite_rejects_missing_source(tmp_path):
    '''A missing source is an error, not a silent no-op.'''
    with pytest.raises(FileNotFoundError):
        init_pi.rename_no_overwrite(tmp_path / 'does_not_exist', tmp_path / 'archive')


# --------------------------------------------------------------------------------------------------
# generate_config_file
# --------------------------------------------------------------------------------------------------

def test_generate_config_file_describes_molecules_as_smiles_sources(scaffold_inputs, fake_polymerizeit):
    '''Monomers and repeat units reach PolymerizeIt! as {name, source, value} SMILES entries.

    This is the interface contract: it pins the argument shape the external builder receives, in the
    order it expects. Previously this was a heredoc of keystrokes fed to an interactive prompt.
    '''
    init_pi.generate_config_file(scaffold_inputs, {'name': 'sysA'})

    metadata, monomers, repeat_units, *_ = fake_polymerizeit.call_args.args

    # polymer_name carries the system, so each entry in system_parameters is scaffolded under its own
    # name rather than every one of them announcing the same project
    assert metadata == {'polymer_name': 'test_poly_sysA', 'author_name': 'unknown',
                        'date': datetime.today().strftime('%Y-%m-%d')}
    assert monomers == [
        {'name': 'MPD', 'source': 'smiles', 'value': 'c1ccc(N)cc1N'},
        {'name': 'TMC', 'source': 'smiles', 'value': 'CCCl'},
    ]
    assert repeat_units == [{'name': 'DIM', 'source': 'smiles', 'value': 'CCN'}]


def test_generate_config_file_requests_a_custom_protocol(scaffold_inputs, fake_polymerizeit):
    '''Passing no reference protocol is what selects "build from scratch".'''
    init_pi.generate_config_file(scaffold_inputs, {'name': 'sysA'})

    *_, ref_protocol, protocol_file, config_file = fake_polymerizeit.call_args.args
    assert (ref_protocol, protocol_file, config_file) == (None, None, None)


def test_generate_config_file_renames_to_system_directory(scaffold_inputs, fake_polymerizeit, tmp_path):
    '''The directory PolymerizeIt! creates is renamed to <dirname>_<system>.'''
    today = datetime.today().strftime('%Y-%m-%d')

    system = {'name': 'sysA'}
    init_pi.generate_config_file(scaffold_inputs, system)

    assert (tmp_path / 'test_poly_sysA').is_dir()
    assert not (tmp_path / f'test_poly_sysA_unknown_{today}').exists()
    # the resolved directory is recorded back onto the system for downstream steps
    assert system['directory'] == 'test_poly_sysA'


def test_generate_config_file_records_a_directory_per_system(scaffold_inputs, fake_polymerizeit):
    """Each system keeps the directory built for it, rather than sharing one key that overwrites."""
    small, large = {'name': '10k_base'}, {'name': '100k_base'}

    init_pi.generate_config_file(scaffold_inputs, small)
    init_pi.generate_config_file(scaffold_inputs, large)

    assert small['directory'] == 'test_poly_10k_base'
    assert large['directory'] == 'test_poly_100k_base'


def test_generate_config_file_uses_the_returned_path(scaffold_inputs, fake_polymerizeit, tmp_path):
    '''The renamed directory is the one PolymerizeIt! reported, not a reconstructed name.

    PolymerizeIt! deduplicates against existing directories, so the path it returns may carry a
    suffix. Recomputing <dirname>_unknown_<today> instead -- as this code used to -- also broke
    across midnight, when the date sampled after the call no longer matched the one used during it.
    '''
    deduplicated = tmp_path / 'somewhere_else_entirely_2'
    fake_polymerizeit.side_effect = None
    deduplicated.mkdir()
    fake_polymerizeit.return_value = str(deduplicated)

    init_pi.generate_config_file(scaffold_inputs, {'name': 'sysA'})

    assert (tmp_path / 'test_poly_sysA').is_dir()
    assert not deduplicated.exists()


def test_generate_config_file_archives_existing_directory(scaffold_inputs, fake_polymerizeit, tmp_path):
    '''A previous run's output is archived rather than overwritten.'''
    stale = tmp_path / 'test_poly_sysA'
    stale.mkdir()
    (stale / 'marker.txt').write_text('from a previous run')

    init_pi.generate_config_file(scaffold_inputs, {'name': 'sysA'})

    # the old directory survives under an archive name, contents intact
    assert (tmp_path / 'test_poly_sysA_archive' / 'marker.txt').read_text() == 'from a previous run'
    # and the fresh directory took its place
    assert (tmp_path / 'test_poly_sysA').is_dir()


def test_generate_config_file_defaults_missing_dirname(fake_polymerizeit):
    '''Omitting dirname falls back to 'polymer' rather than raising.'''
    inputs = {
        'monomers': [{'name': 'MPD', 'smiles': 'c1ccc(N)cc1N'}],
        'repeat_units': [],
        'reaction_engine': {'inputs': {'protocol': 'default'}},
    }

    system = {'name': 'sysA'}
    init_pi.generate_config_file(inputs, system)

    assert inputs['dirname'] == 'polymer'
    assert system['directory'] == 'polymer_sysA'
    # the default also reaches PolymerizeIt!, not just mupt's own bookkeeping
    assert fake_polymerizeit.call_args.args[0]['polymer_name'] == 'polymer_sysA'


def test_generate_config_file_defaults_missing_protocol(scaffold_inputs, fake_polymerizeit):
    '''Omitting protocol fills in 'default' and still requests a custom project.'''
    del scaffold_inputs['reaction_engine']['inputs']['protocol']

    init_pi.generate_config_file(scaffold_inputs, {'name': 'sysA'})

    assert scaffold_inputs['reaction_engine']['inputs']['protocol'] == 'default'
    assert fake_polymerizeit.call_args.args[3:] == (None, None, None)


def test_generate_config_file_falls_back_on_unsupported_protocol(scaffold_inputs, fake_polymerizeit, capsys):
    '''An unsupported protocol is not passed through -- it degrades to the custom project.'''
    scaffold_inputs['reaction_engine']['inputs']['protocol'] = 'something_exotic'

    init_pi.generate_config_file(scaffold_inputs, {'name': 'sysA'})

    assert 'currently not supported' in capsys.readouterr().out
    # the exotic name never reaches PolymerizeIt!
    assert fake_polymerizeit.call_args.args[3:] == (None, None, None)


# --------------------------------------------------------------------------------------------------
# fill_config
# --------------------------------------------------------------------------------------------------

def _molecule(name, smiles):
    '''Build a molecule entry the way react_pi does, so fill_config sees real prim/mol objects.'''
    prim = primitive_from_smiles(smiles, ensure_explicit_Hs=True, embed_positions=True)
    return {'name': name, 'smiles': smiles, 'prim': prim, 'mol': primitive_to_rdkit(prim)}


@pytest.fixture(scope='module')
def polyamide_molecules():
    '''Real MPD/TMC molecules (module-scoped: RDKit embedding is the slow part of these tests).'''
    return [_molecule('MPD', 'c1ccc(N)cc1N'), _molecule('TMC', 'c1c(C(=O)Cl)cc(C(=O)Cl)cc1C(=O)Cl')]


@pytest.fixture(scope='function')
def filled_config(tmp_path, monkeypatch, polyamide_molecules):
    '''Run fill_config over a frozen `polymerizeit init` config and return the reloaded result.

    Mirrors the state make_pi hands to fill_config: reaction indices already resolved by react_pi,
    molecules carrying primitives and RDKit mols.
    '''
    monkeypatch.chdir(tmp_path)
    project = tmp_path / 'test_poly_sysA'
    project.mkdir()
    (project / 'inputs.yaml').write_text((DATA_DIR / 'pristine_inputs.yaml').read_text())

    inputs = {
        'dirname': 'test_poly',
        'monomers': [{'name': 'MPD'}, {'name': 'TMC'}],
        'molecules': list(polyamide_molecules),
        'reactions': {
            'polyamide': {
                'reactants': ['MPD', 'TMC'],
                'reactant_indices': [5, 3],
                'product_indices': [7, 8],
            },
        },
        'reaction_engine': {'inputs': {'distance_cutoff': 0.5}},
    }
    system = {
        'name': 'sysA',
        'temperature': 300,
        'density': 0.8,
        'total_atoms': 10000,
        'monomer_ratios': {'MPD': 3.0, 'TMC': 2.0},
    }

    init_pi.fill_config(inputs, system)

    yaml = YAML()
    with open(project / 'inputs.yaml') as f:
        return yaml.load(f)


def test_fill_config_writes_reference_reactions_from_resolved_indices(filled_config):
    '''Reactant/product atom indices found by react_pi are written into the PolymerizeIt! config.'''
    reactions = filled_config['preprocessing']['reference_reactions']

    assert len(reactions) == 1
    assert reactions[0]['name'] == 'polyamide'
    # reactants are labelled A, B, ... in reactant order, carrying their reactive atom index
    assert reactions[0]['reactants'] == [{'monomer': 'A', 'atom': 5}, {'monomer': 'B', 'atom': 3}]
    assert reactions[0]['products'] == [{'monomer': 1, 'atom': 7}, {'monomer': 1, 'atom': 8}]


def test_fill_config_computes_molecule_counts_from_ratios_and_total_atoms(filled_config):
    '''Monomer counts are apportioned by ratio weighted by each monomer's atom count.

    MPD (16 atoms) and TMC (16 atoms) at ratios 3:2 over a 10000-atom budget. Ground truth captured
    from a real run of the mupt-examples polyamide input.
    '''
    n_molecules = filled_config['init_system']['n_molecules']

    assert n_molecules['MPD'] == 357
    assert n_molecules['TMC'] == 238
    # the requested split is preserved (3:2 within integer truncation)
    assert n_molecules['MPD'] / n_molecules['TMC'] == pytest.approx(1.5, abs=0.01)


def test_fill_config_derives_cubic_box_when_size_absent(filled_config):
    '''With no box_size the box is computed from density and written as three equal dimensions.

    The exact value characterises current behaviour rather than endorsing it: the mass sum in
    init_pi.fill_config squares n_molecules instead of weighting it by the monomer mass it computed,
    so this number is not the physical box length implied by density 0.8. Pinned so that fixing the
    formula shows up as a deliberate change here.
    '''
    dims = filled_config['init_system']['box_dimensions']

    assert len(dims) == 3
    assert dims[0] == dims[1] == dims[2]
    assert dims[0] == pytest.approx(7.25664)


def test_fill_config_defaults_density_when_absent(tmp_path, monkeypatch, polyamide_molecules):
    '''With neither box_size nor density, density falls back to 1 g/cc and is recorded on the system.'''
    monkeypatch.chdir(tmp_path)
    project = tmp_path / 'test_poly_sysA'
    project.mkdir()
    (project / 'inputs.yaml').write_text((DATA_DIR / 'pristine_inputs.yaml').read_text())

    inputs = {
        'dirname': 'test_poly',
        'monomers': [{'name': 'MPD'}, {'name': 'TMC'}],
        'molecules': list(polyamide_molecules),
        'reactions': {'polyamide': {'reactants': ['MPD', 'TMC'],
                                    'reactant_indices': [5, 3], 'product_indices': [7, 8]}},
        'reaction_engine': {'inputs': {}},
    }
    system = {'name': 'sysA', 'total_atoms': 10000, 'monomer_ratios': {'MPD': 3.0, 'TMC': 2.0}}

    init_pi.fill_config(inputs, system)

    # the default is written back onto the system dict, not just used locally
    assert system['density'] == 1.0

    yaml = YAML()
    with open(project / 'inputs.yaml') as f:
        data = yaml.load(f)
    # same molecule counts as the density-0.8 case, but a denser box is a smaller box
    assert data['init_system']['box_dimensions'][0] == pytest.approx(6.73647)


def test_fill_config_honours_explicit_box_size(tmp_path, monkeypatch, polyamide_molecules):
    '''An explicit box_size is used verbatim instead of being derived from density.'''
    monkeypatch.chdir(tmp_path)
    project = tmp_path / 'test_poly_sysA'
    project.mkdir()
    (project / 'inputs.yaml').write_text((DATA_DIR / 'pristine_inputs.yaml').read_text())

    inputs = {
        'dirname': 'test_poly',
        'monomers': [{'name': 'MPD'}, {'name': 'TMC'}],
        'molecules': list(polyamide_molecules),
        'reactions': {'polyamide': {'reactants': ['MPD', 'TMC'],
                                    'reactant_indices': [5, 3], 'product_indices': [7, 8]}},
        'reaction_engine': {'inputs': {}},
    }
    system = {'name': 'sysA', 'total_atoms': 10000, 'monomer_ratios': {'MPD': 3.0, 'TMC': 2.0},
              'box_size': [4.0, 5.0, 6.0]}

    init_pi.fill_config(inputs, system)

    yaml = YAML()
    with open(project / 'inputs.yaml') as f:
        data = yaml.load(f)
    assert list(data['init_system']['box_dimensions']) == [4.0, 5.0, 6.0]


def test_fill_config_propagates_distance_cutoff(filled_config):
    '''A distance_cutoff given in the reaction engine inputs overrides the template default (0.7).'''
    assert filled_config['reactions']['distance_cutoff'] == 0.5


def test_fill_config_defaults_reaction_criteria(filled_config):
    '''With no criteria supplied the config gets exactly DistanceCutoff.

    Note this *replaces* the template's criteria list, dropping the MyCustomCriterion placeholder.
    '''
    assert filled_config['reactions']['detection_criteria'] == [{'name': 'DistanceCutoff'}]


def test_fill_config_honours_explicit_reaction_criteria(tmp_path, monkeypatch, polyamide_molecules):
    '''Supplied criteria are written through in order.'''
    monkeypatch.chdir(tmp_path)
    project = tmp_path / 'test_poly_sysA'
    project.mkdir()
    (project / 'inputs.yaml').write_text((DATA_DIR / 'pristine_inputs.yaml').read_text())

    inputs = {
        'dirname': 'test_poly',
        'monomers': [{'name': 'MPD'}, {'name': 'TMC'}],
        'molecules': list(polyamide_molecules),
        'reactions': {'polyamide': {'reactants': ['MPD', 'TMC'],
                                    'reactant_indices': [5, 3], 'product_indices': [7, 8]}},
        'reaction_engine': {'inputs': {'reaction_criteria': ['DistanceCutoff', 'MyCustomCriterion']}},
    }
    system = {'name': 'sysA', 'total_atoms': 10000, 'monomer_ratios': {'MPD': 3.0, 'TMC': 2.0}}

    init_pi.fill_config(inputs, system)

    yaml = YAML()
    with open(project / 'inputs.yaml') as f:
        data = yaml.load(f)
    assert data['reactions']['detection_criteria'] == [{'name': 'DistanceCutoff'},
                                                       {'name': 'MyCustomCriterion'}]


def test_fill_config_sets_nvt_temperature(filled_config):
    '''System temperature lands on the NVT mdp variable (template default is 500).'''
    ref_t = filled_config['equilibration']['nvt']['external_software_files']['nvt_mdp']['file_variables']['ref_t']
    assert ref_t == 300


# --------------------------------------------------------------------------------------------------
# fill_config: unsupported system-parameter combinations
#
# Only one route through fill_config's sizing logic currently works: monomer_ratios together with
# total_atoms. Every other documented combination raises before writing anything. These tests pin
# that so the failures are visible and attributable rather than surfacing as a confusing traceback
# from a user's input file. Each will start failing the moment the underlying branch is implemented
# or fixed -- at which point it should be rewritten to assert the new correct behaviour.
# --------------------------------------------------------------------------------------------------

@pytest.fixture(scope='function')
def fill_config_inputs(tmp_path, monkeypatch, polyamide_molecules):
    '''A project directory plus the inputs dict fill_config expects, ready for any system dict.'''
    monkeypatch.chdir(tmp_path)
    project = tmp_path / 'test_poly_sysA'
    project.mkdir()
    (project / 'inputs.yaml').write_text((DATA_DIR / 'pristine_inputs.yaml').read_text())
    return {
        'dirname': 'test_poly',
        'monomers': [{'name': 'MPD'}, {'name': 'TMC'}],
        'molecules': list(polyamide_molecules),
        'reactions': {'polyamide': {'reactants': ['MPD', 'TMC'],
                                    'reactant_indices': [5, 3], 'product_indices': [7, 8]}},
        'reaction_engine': {'inputs': {}},
    }


def test_fill_config_rejects_explicit_monomer_counts(fill_config_inputs):
    '''n_monomers is unusable: per-monomer stats are assigned before the entry is created.

    init_pi.fill_config writes monomer_data[monomer]['n_atoms'] and only afterwards sets
    monomer_data[monomer] = {...}, so any monomer that matches a known molecule raises KeyError.
    '''
    system = {'name': 'sysA', 'n_monomers': {'MPD': 10, 'TMC': 10}}

    with pytest.raises(KeyError, match='MPD'):
        init_pi.fill_config(fill_config_inputs, system)


def test_fill_config_rejects_total_monomers(fill_config_inputs):
    '''monomer_ratios + total_monomers is an unimplemented branch (marked TODO in init_pi).

    It prints an intention to calculate, computes nothing, then fails when the write-out step looks
    for the n_molecules it never set.
    '''
    system = {'name': 'sysA', 'monomer_ratios': {'MPD': 3.0, 'TMC': 2.0}, 'total_monomers': 100}

    with pytest.raises(KeyError, match='n_molecules'):
        init_pi.fill_config(fill_config_inputs, system)


def test_fill_config_rejects_box_size_without_a_total(fill_config_inputs):
    '''Sizing the system from box_size + density is likewise unimplemented.'''
    system = {'name': 'sysA', 'monomer_ratios': {'MPD': 3.0, 'TMC': 2.0},
              'box_size': [5.0, 5.0, 5.0], 'density': 0.8}

    with pytest.raises(KeyError, match='n_molecules'):
        init_pi.fill_config(fill_config_inputs, system)


def test_fill_config_rejects_box_size_without_density(fill_config_inputs):
    '''The box_size-without-density variant is the same unimplemented branch as above.'''
    system = {'name': 'sysA', 'monomer_ratios': {'MPD': 3.0, 'TMC': 2.0}, 'box_size': [5.0, 5.0, 5.0]}

    with pytest.raises(KeyError, match='n_molecules'):
        init_pi.fill_config(fill_config_inputs, system)


def test_fill_config_rejects_ratios_with_no_sizing_information(fill_config_inputs):
    '''With ratios but no total and no box, defaulting the monomer count is unimplemented.

    The branch announces a default and then falls through without computing one, so it fails on the
    `n_molecules` it never set -- the same way as the other unimplemented sizing routes.
    '''
    system = {'name': 'sysA', 'monomer_ratios': {'MPD': 3.0, 'TMC': 2.0}}

    with pytest.raises(KeyError, match='n_molecules'):
        init_pi.fill_config(fill_config_inputs, system)


def test_fill_config_rejects_omitted_monomer_ratios(fill_config_inputs):
    '''Omitting ratios entirely iterates inputs['monomers'], which holds dicts, not names.

    The equal-ratios fallback does `for monomer in inputs['monomers']` and then uses each item as a
    dictionary key, so it fails on the unhashable dict rather than defaulting as documented.
    '''
    system = {'name': 'sysA', 'total_atoms': 10000}

    with pytest.raises(TypeError, match='unhashable'):
        init_pi.fill_config(fill_config_inputs, system)


def test_fill_config_preserves_untouched_template_sections(filled_config):
    '''fill_config edits targeted keys only -- unrelated template content survives the round trip.'''
    # molecule definitions written by `polymerizeit init` are left alone
    assert set(filled_config['molecules']) == {'MPD', 'TMC', 'DIM'}
    assert filled_config['molecules']['MPD']['init_file'] == 'init-files/gen-MPD/MPD.mol2'
    # as are unrelated scalars elsewhere in the file
    assert filled_config['md_engine'] == 'gromacs'
    assert filled_config['ambertools']['charge_method'] == 'bcc'


# --- forwarding the engine's own inputs ------------------------------------------------------------

@pytest.fixture(scope='function')
def wired_config(tmp_path, monkeypatch, polyamide_molecules):
    '''Run fill_config with a fully populated reaction_engine.inputs and return the reloaded result.'''
    monkeypatch.chdir(tmp_path)
    project = tmp_path / 'test_poly_sysA'
    project.mkdir()
    (project / 'inputs.yaml').write_text((DATA_DIR / 'pristine_inputs.yaml').read_text())

    inputs = {
        'dirname': 'test_poly',
        'monomers': [{'name': 'MPD'}, {'name': 'TMC'}],
        'molecules': list(polyamide_molecules),
        'reactions': {
            'polyamide': {
                'reactants': ['MPD', 'TMC'],
                'reactant_indices': [5, 3],
                'product_indices': [7, 8],
            },
        },
        'reaction_engine': {'inputs': {
            'num_iterations': 42,
            'simulation_engine': 'openmm',
            'ff_tool': 'ambertools',
            'force_field': 'gaff2',
        }},
    }
    system = {
        'name': 'sysA',
        'temperature': 300,
        'density': 0.8,
        'total_atoms': 10000,
        'monomer_ratios': {'MPD': 3.0, 'TMC': 2.0},
    }

    init_pi.fill_config(inputs, system)

    yaml = YAML()
    with open(project / 'inputs.yaml') as f:
        return yaml.load(f)


def test_fill_config_forwards_iteration_count_to_the_top_level(wired_config):
    '''PolymerizeIt! exposes top-level config entries to the protocol, which is where iterations live.'''
    assert wired_config['num_iterations'] == 42


def test_fill_config_forwards_the_simulation_engine(wired_config):
    '''The engine the relaxation steps run under is PolymerizeIt!'s `md_engine`.'''
    assert wired_config['md_engine'] == 'openmm'


def test_fill_config_forwards_force_field_into_the_named_parameterization_tool(wired_config):
    '''`ff_tool` names the section to parameterize with, `force_field` fills its forcefield entry.'''
    assert wired_config['ambertools']['forcefield'] == 'gaff2'


def test_fill_config_forwards_force_field_to_every_molecule_template(wired_config):
    '''The per-molecule template variables feed the same tool and must agree with its section.'''
    written = [molecule['external_software_files']['tleap_template']['file_variables']['forcefield']
               for molecule in wired_config['molecules'].values()]

    assert written and set(written) == {'gaff2'}


def test_fill_config_leaves_defaults_when_engine_inputs_are_absent(filled_config):
    '''With none of these keys supplied, the generated config keeps whatever PolymerizeIt! emitted.'''
    assert filled_config['ambertools']['forcefield'] == 'gaff'
    assert filled_config['md_engine'] == 'gromacs'
    assert 'num_iterations' not in filled_config


def test_fill_config_rejects_a_parameterization_tool_the_config_has_no_section_for(
        tmp_path, monkeypatch, polyamide_molecules):
    '''Naming a tool PolymerizeIt! did not scaffold fails loudly rather than creating a dead section.'''
    monkeypatch.chdir(tmp_path)
    project = tmp_path / 'test_poly_sysA'
    project.mkdir()
    (project / 'inputs.yaml').write_text((DATA_DIR / 'pristine_inputs.yaml').read_text())

    inputs = {
        'dirname': 'test_poly',
        'monomers': [{'name': 'MPD'}, {'name': 'TMC'}],
        'molecules': list(polyamide_molecules),
        'reactions': {'polyamide': {'reactants': ['MPD', 'TMC'],
                                    'reactant_indices': [5, 3], 'product_indices': [7, 8]}},
        'reaction_engine': {'inputs': {'ff_tool': 'foyer', 'force_field': 'oplsaa'}},
    }
    system = {'name': 'sysA', 'temperature': 300, 'density': 0.8,
              'total_atoms': 10000, 'monomer_ratios': {'MPD': 3.0, 'TMC': 2.0}}

    with pytest.raises(KeyError, match='foyer'):
        init_pi.fill_config(inputs, system)


# --- engine-level config validation ----------------------------------------------------------------

def _valid_engine_config():
    '''A config carrying exactly what the PolymerizeIt! workflow requires, and nothing more.'''
    return {
        'reaction_engine': {'inputs': {'ff_tool': 'ambertools', 'force_field': 'gaff'}},
        'system_parameters': [
            {'name': 'sysA', 'monomer_ratios': {'MPD': 3.0, 'TMC': 2.0}, 'total_atoms': 10000},
        ],
    }


def test_validate_config_accepts_a_complete_engine_config():
    '''The minimal engine fixture is genuinely minimal: it validates as-is.'''
    init_pi.validate_config(_valid_engine_config())


@pytest.mark.parametrize('key', ['ff_tool', 'force_field'])
def test_validate_config_requires_force_field_parameterization_keys(key):
    '''fill_config forwards both, so a config supplying neither cannot parameterize the monomers.'''
    inputs = _valid_engine_config()
    del inputs['reaction_engine']['inputs'][key]

    with pytest.raises(ValueError, match=f"reaction_engine.inputs is missing '{key}'"):
        init_pi.validate_config(inputs)


def test_validate_config_requires_engine_inputs_to_exist():
    '''generate_config_file indexes reaction_engine.inputs directly, so it must be a mapping.'''
    inputs = _valid_engine_config()
    del inputs['reaction_engine']['inputs']

    with pytest.raises(ValueError, match="must carry an 'inputs' mapping"):
        init_pi.validate_config(inputs)


def test_validate_config_requires_at_least_one_system():
    '''Each system becomes a project directory, so a config with none builds nothing.'''
    inputs = _valid_engine_config()
    inputs['system_parameters'] = []

    with pytest.raises(ValueError, match='non-empty list'):
        init_pi.validate_config(inputs)


@pytest.mark.parametrize('key', ['name', 'monomer_ratios', 'total_atoms'])
def test_validate_config_requires_the_sizing_keys_fill_config_can_actually_use(key):
    '''monomer_ratios + total_atoms is the only route fill_config computes counts from.

    Without this check the other routes fail 150 lines later on `n_molecules`, a key the user never
    wrote, in a branch they did not know they had selected.
    '''
    inputs = _valid_engine_config()
    del inputs['system_parameters'][0][key]

    with pytest.raises(ValueError, match=f"system_parameters\\[0\\] is missing '{key}'"):
        init_pi.validate_config(inputs)


@pytest.mark.parametrize('key', ['products', 'prod_idx'])
def test_validate_config_still_requires_the_product_keys(key):
    '''The engine-agnostic check dropped these, but react_molecules_to_product still reads them.'''
    inputs = _valid_engine_config()
    inputs['reactions'] = {'polyamide': {'products': ['DIM', 'HCL'], 'prod_idx': [0, 1]}}
    del inputs['reactions']['polyamide'][key]

    with pytest.raises(ValueError, match=f"reactions.polyamide is missing '{key}', which PolymerizeIt! still needs"):
        init_pi.validate_config(inputs)


def test_validate_config_reports_every_engine_problem_at_once():
    '''One run surfaces the whole list rather than one error per attempt.'''
    inputs = _valid_engine_config()
    del inputs['reaction_engine']['inputs']['force_field']
    del inputs['system_parameters'][0]['total_atoms']

    with pytest.raises(ValueError) as excinfo:
        init_pi.validate_config(inputs)

    message = str(excinfo.value)
    assert "reaction_engine.inputs is missing 'force_field'" in message
    assert "system_parameters[0] is missing 'total_atoms'" in message
