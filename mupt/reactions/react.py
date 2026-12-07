'''Engine-agnostic entry point for reaction workflows described by a MuPT reactions config'''

__author__ = 'Salman Bin Kashif'
__email__ = 'salmanbinkashif@gmail.com'

import yaml


# All supported reaction engines are listed here, so that prepare_reactions can dispatch to the right one.
# SUPPORTED_ENGINES = MuPT can generate run-ready project directories for the chosen engine that users will run on their own.
# PLANNED_ENGINES = Work is underway to support these engines, but MuPT does not yet generate run-ready project directories for them.
SUPPORTED_ENGINES = ('polymerizeit',)
PLANNED_ENGINES = {
    'reacter': 'REACTER input generation goes through AutoREACTER, which will be integrated soon.',
}


def prepare_reactions(inputs):
    '''Prepare run-ready project directories for the reaction engine a MuPT reactions config names.

    The config is common to every reaction engine; `reaction_engine['name']` selects which one runs.

    Parameters
    ----------
    inputs : dict or str or Path
        The reactions config as a dict, or a path to the YAML file holding it.

    Returns
    -------
    dict
        The config dict, enriched in place by the engine's workflow.

    Raises
    ------
    ValueError
        If the config is malformed, names no engine, or names an unrecognized one.
    NotImplementedError
        If the config selects a known engine that MuPT does not yet drive.
    '''
    if not isinstance(inputs, dict):
        with open(inputs, 'r') as f:
            inputs = yaml.safe_load(f)

    validate_config(inputs)

    engine = inputs['reaction_engine']['name']

    # Engine names are compared case-insensitively so that the shared schema accepts both the
    # lower-case form used by MuPT's examples and the upper-case form used in REACTER's.
    engine = str(engine).strip().lower()

    if engine == 'polymerizeit':
        # Imported here rather than at module scope so that dispatching to another engine, or
        # rejecting an unknown one, does not pay for PolymerizeIt!'s import chain.
        from mupt.reactions.polymerizeit.make_pi import make_pi

        return make_pi(inputs)

    if engine in PLANNED_ENGINES:
        raise NotImplementedError(f'Reaction engine {engine!r} is not implemented. {PLANNED_ENGINES[engine]}')

    known = sorted(SUPPORTED_ENGINES + tuple(PLANNED_ENGINES))
    raise ValueError(f'Unrecognized reaction engine {engine!r}. Expected one of {known}.')


# Keys every reactions config carries, whichever engine runs it. The per-reaction keys are the reaction
# template: which molecules react, the SMARTS patterns matching their reactive groups, and which atom of
# each pattern reacts. The *molecule* atom indices are derived from these, not supplied.
REQUIRED_REACTION_KEYS = ('reactants', 'react_template', 'react_idx',
                          'products', 'prod_template', 'prod_idx')
REQUIRED_MONOMER_KEYS = ('name', 'smiles')
# Entry i of each of these lists describes reactant i.
PAIRED_REACTION_KEYS = ('reactants', 'react_template', 'react_idx')


def _monomer_names(monomers):
    '''List the names in the config's `monomers` entry, or nothing if it is malformed.

    Parameters
    ----------
    monomers : object
        The config's `monomers` entry.

    Returns
    -------
    list
        The `name` of each entry that is a mapping and has one.
    '''
    if not isinstance(monomers, list):
        return []
    return [monomer['name'] for monomer in monomers if isinstance(monomer, dict) and 'name' in monomer]


def _monomer_representation_problems(monomer, label):
    '''Check that a monomer's SMILES can be parsed, whether or not a reaction uses it.

    Parameters
    ----------
    monomer : dict
        One entry of `monomers`.
    label : str
        How to refer to this monomer in the messages.

    Returns
    -------
    list of str
        One message per problem; empty if the monomer can be built.
    '''
    if 'smiles' not in monomer:
        return []  # validate_config reports the missing key itself

    # imported here so that importing this module, which only dispatches, stays light
    from rdkit import Chem

    smiles = monomer['smiles']
    if not isinstance(smiles, str) or not smiles or Chem.MolFromSmiles(smiles) is None:
        return [f'{label} has a SMILES that cannot be parsed: {smiles!r}']
    return []


def _reaction_list_problems(name, reaction, monomers):
    '''Cross-check one reaction's per-reactant lists against each other and against the monomers.

    Parameters
    ----------
    name : str
        The reaction's name.
    reaction : dict
        The reaction template. Keys it lacks are skipped, since validate_config reports those itself.
    monomers : object
        The config's `monomers` entry. Reactants are only checked if it is a non-empty list.

    Returns
    -------
    list of str
        One message per problem found.
    '''
    problems = []

    paired = {}
    for key in PAIRED_REACTION_KEYS:
        if key not in reaction:
            continue
        if isinstance(reaction[key], list):
            paired[key] = reaction[key]
        else:
            problems.append(f'reactions.{name}.{key} must be a list')

    lengths = {key: len(value) for key, value in paired.items()}
    if len(set(lengths.values())) > 1:
        problems.append(f'reactions.{name} lists must have one entry per reactant, but have lengths {lengths}')

    if isinstance(monomers, list) and monomers:
        for reactant in paired.get('reactants', []):
            if reactant not in _monomer_names(monomers):
                problems.append(f"reactions.{name} reactant {reactant!r} is not a monomer. Every reactant must be "
                                "listed under 'monomers', so check the spelling. If it is the product of another "
                                "reaction: PolymerizeIt! supports reactions on another reaction's product, but "
                                "mupt does not yet. That gap is on the mupt side and is being worked on.")

    return problems


def validate_config(inputs):
    '''Check the engine-agnostic structure of a reactions config.

    Reports every problem at once rather than the first, and runs before dispatch so a malformed config
    fails immediately instead of part-way through a reaction workflow. Engine-specific requirements are
    checked by the engine itself.

    Parameters
    ----------
    inputs : dict
        The reactions config.

    Raises
    ------
    ValueError
        If any required key is missing or malformed, or a reaction's lists disagree with each other or
        with the monomers, listing all of them.
    '''
    problems = []

    monomers = inputs.get('monomers')
    if not isinstance(monomers, list) or not monomers:
        problems.append("'monomers' must be a non-empty list of the species the reaction starts from")
    else:
        for i, monomer in enumerate(monomers):
            if not isinstance(monomer, dict):
                problems.append(f'monomers[{i}] must be a mapping')
                continue
            for key in REQUIRED_MONOMER_KEYS:
                if key not in monomer:
                    problems.append(f"monomers[{i}] is missing '{key}'")
            problems.extend(_monomer_representation_problems(monomer, f'monomers[{i}]'))

    reactions = inputs.get('reactions')
    if not isinstance(reactions, dict) or not reactions:
        problems.append("'reactions' must be a non-empty mapping of reaction name to reaction template")
    else:
        for name, reaction in reactions.items():
            if not isinstance(reaction, dict):
                problems.append(f'reactions.{name} must be a mapping')
                continue
            for key in REQUIRED_REACTION_KEYS:
                if key not in reaction:
                    problems.append(f"reactions.{name} is missing '{key}'")
            problems.extend(_reaction_list_problems(name, reaction, monomers))

    engine = inputs.get('reaction_engine')
    if not isinstance(engine, dict):
        problems.append("'reaction_engine' must be a mapping naming the engine and its inputs")
    else:
        if 'name' not in engine:
            problems.append("reaction_engine is missing 'name'")
        if not isinstance(engine.get('inputs'), dict):
            problems.append("reaction_engine is missing an 'inputs' mapping")

    systems = inputs.get('system_parameters')
    if isinstance(systems, list):
        for i, system in enumerate(systems):
            if isinstance(system, dict):
                problems.extend(system_size_problems(system, f'system_parameters[{i}]', monomers))

    if problems:
        raise ValueError('Invalid reactions config:\n  - ' + '\n  - '.join(problems))


def system_size_problems(system, label, monomers=None):
    '''Check that a system states its size in exactly one way, naming only monomers of the config.

    A system gives either `monomer_counts`, or `monomer_ratios` together with `total_atoms`.
    A single monomer may be 0, but at least one must be above 0.

    Parameters
    ----------
    system : dict
        One entry of `system_parameters`.
    label : str
        How to refer to this system in the messages.
    monomers : object, optional
        The config's `monomers` entry. Names in the system are only checked if it holds any.

    Returns
    -------
    list of str
        One message per problem; empty if the system is well formed.
    '''
    problems = []

    ratio_keys = ('monomer_ratios', 'total_atoms')
    given = [key for key in ratio_keys if key in system]
    if 'monomer_counts' in system:
        if given:
            problems.append(f"{label} must give 'monomer_counts' or 'monomer_ratios' with 'total_atoms', not both")
    elif not given:
        problems.append(f"{label} must give 'monomer_counts' or 'monomer_ratios' with 'total_atoms'")
    else:
        problems.extend(f"{label} is missing '{key}'" for key in ratio_keys if key not in system)

    monomer_names = _monomer_names(monomers)
    if monomer_names:
        for key in ('monomer_counts', 'monomer_ratios'):
            listed = system.get(key)
            if isinstance(listed, dict):
                problems.extend(f'{label}.{key} names {name!r}, which is not a monomer'
                                for name in listed if name not in monomer_names)

    for key in ('monomer_counts', 'monomer_ratios'):
        listed = system.get(key)
        if isinstance(listed, dict) and all(isinstance(size, (int, float)) and size <= 0 for size in listed.values()):
            problems.append(f"{label} has no molecules: at least one monomer needs a value above 0 in '{key}'")

    return problems
