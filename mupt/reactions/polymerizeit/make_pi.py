from mupt.reactions.polymerizeit import react_pi
from mupt.reactions.polymerizeit import init_pi

import yaml
import copy

def make_pi(inputs):

    # `inputs` is the reactions config as a dict, or a path to the YAML file holding it. A caller that
    # already has the dict (e.g. mupt.reactions.react, which must read the file to pick the engine)
    # hands it straight over, so the file is never read twice.
    if not isinstance(inputs, dict):
        with open(inputs, 'r') as f:
            inputs = yaml.safe_load(f)

    # checked up front so a config missing something init_pi needs fails now, not after the chemistry
    init_pi.validate_config(inputs)

    inputs['molecules'] = copy.deepcopy(inputs['monomers'])
    inputs['repeat_units'] = []
    inputs['byproducts'] = []

    react_pi.build_monomers(inputs)

    for reaction in inputs['reactions']:

        # react the monomers to form the dimer and create primitives and RDKit molecules
        react_pi.react_molecules_to_product(inputs, reaction)

        # find atom indices corresponding to reactive sites in monomers and dimer
        react_pi.identify_reactive_sites(inputs, reaction)

        # match the atom indices with monomer A or B
        react_pi.map_product_atoms_to_reactants(inputs, reaction)

    for system in inputs['system_parameters']:

        init_pi.generate_config_file(inputs, system)

        init_pi.fill_config(inputs, system)


    return inputs
    

