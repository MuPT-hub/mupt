from mupt.interfaces.rdkit import primitive_to_rdkit
from mupt.interfaces.smiles import primitive_from_smiles

from rdkit import Chem
from rdkit.Chem import rdChemReactions

import networkx as nx
import numpy as np

def _repeat_unit_index(product_mols, reacting_map_numbers):
    '''Pick which molecule of one reaction outcome is the repeat unit; every other one is a condensate.

    The reacting atoms bond to each other, so they all land in the same product, and a condensate never
    contains them. Decided from the molecules rather than from their position in `prod_template`, so
    listing the products in a different order cannot turn the condensate into the repeat unit.

    Parameters
    ----------
    product_mols : sequence of rdkit.Chem.Mol
        The product molecules of a single RunReactants outcome, in `prod_template` order.
    reacting_map_numbers : set of int
        Template map numbers of the reacting atoms, one per reactant (e.g. {1, 2} for the N and the C).

    Returns
    -------
    int
        Index into `product_mols` of the repeat unit.
    '''
    for k, mol in enumerate(product_mols):
        # RunReactants records on each product atom the map number it had in the reaction template
        carried = {atom.GetIntProp('old_mapno') for atom in mol.GetAtoms() if atom.HasProp('old_mapno')}
        if reacting_map_numbers <= carried:
            return k
    raise ValueError(f'No product carries all reacting atoms (map numbers {sorted(reacting_map_numbers)})')

def react_molecules_to_product(inputs, reaction, ex_h_template=False):

    react_mols = []
    reaction_info = inputs['reactions'][reaction]
    for reactant in reaction_info['reactants']:
        # verify that reactant molecules have SMILES strings defined
        for j, molecule in enumerate(inputs['molecules']):
            if molecule['name'] == reactant:
                if 'smiles' not in molecule:
                    print(f"Error: Reactant {reactant} does not have a SMILES string defined. Please add a 'smiles' entry for this reactant in the input file.")
                    return
                # generate the primitive and RDKit molecule for the reactant if not already done
                if 'prim' in molecule:
                    print(f"Primitive already exists for reactant {reactant}. Skipping primitive generation.")
                else:
                    primitive = primitive_from_smiles(molecule['smiles'], ensure_explicit_Hs=True, embed_positions=True)
                    inputs['molecules'][j]['prim'] = primitive
                if 'mol' in molecule:
                    print(f"RDKit molecule already exists for reactant {reactant}. Skipping RDKit molecule generation.")
                else:
                    mol = primitive_to_rdkit(molecule['prim'])
                    inputs['molecules'][j]['mol'] = mol
                if not ex_h_template:
                    react_mols.append(Chem.MolFromSmiles(Chem.MolToSmiles(molecule['mol'])))
                else:
                    react_mols.append(molecule['mol'])
        # add info to inputs['monomers'] also
        for j, monomer in enumerate(inputs['monomers']):
            if monomer['name'] == reactant:
                # generate the primitive and RDKit molecule for the reactant if not already done
                if 'prim' in monomer:
                    print(f"Primitive already exists for reactant {reactant}. Skipping primitive generation.")
                else:
                    primitive = primitive_from_smiles(monomer['smiles'], ensure_explicit_Hs=True, embed_positions=True)
                    inputs['monomers'][j]['prim'] = primitive
                if 'mol' in monomer:
                    print(f"RDKit molecule already exists for reactant {reactant}. Skipping RDKit molecule generation.")
                else:
                    mol = primitive_to_rdkit(monomer['prim'])
                    inputs['monomers'][j]['mol'] = mol

        
    if len(react_mols) != len(reaction_info['reactants']):
        print(f"Error: Number of reactant molecules generated ({len(react_mols)}) does not match number of reactants specified in reaction template ({len(reaction_info['reactants'])}). Please ensure that all reactants have valid SMILES strings defined and that the input file is correctly formatted.")
        return
    
    # create the reaction SMARTS string from the templates in the input file
    reactants_template = ".".join(reaction_info['react_template'])
    products_template = ".".join(reaction_info['prod_template'])

    # react to form products
    rxn = rdChemReactions.ReactionFromSmarts(f'{reactants_template}>>{products_template}')
    products = rxn.RunReactants(tuple(react_mols))

    # note: currently assumes all products are identical and takes the first product only
    # map number of each reactant's reacting atom: react_idx points into that reactant's template,
    # e.g. the N of '[N:1]' and the C of '[C:2](=[O:3])[Cl:4]' give {1, 2}
    reacting_map_numbers = {rxn.GetReactantTemplate(k).GetAtomWithIdx(idx).GetAtomMapNum()
                            for k, idx in enumerate(reaction_info['react_idx'])}
    repeat_unit_idx = _repeat_unit_index(products[0], reacting_map_numbers)
    for i, product in enumerate(reaction_info['products']):
        mol_index = -1
        for j, molecule in enumerate(inputs['molecules']):
            if molecule['name'] == product:
                print(f"Product {product} already known. Skipping product generation.")
                mol_index = j
                break
        
        if mol_index == -1:
            inputs['molecules'].append({'name': product})
        else:
            print(f"Warning: Product {product} already in molecules. Overwriting with new product information.")
        prod_smi = Chem.MolToSmiles(products[0][i])
        prod_prim = primitive_from_smiles(prod_smi, ensure_explicit_Hs=True, embed_positions=True)
        prod_mol = primitive_to_rdkit(prod_prim)
        inputs['molecules'][mol_index]['smiles'] = prod_smi
        inputs['molecules'][mol_index]['prim'] = prod_prim
        inputs['molecules'][mol_index]['mol'] = prod_mol

        if i == repeat_unit_idx:
            inputs['repeat_units'].append({'name': product, 'smiles': prod_smi, 'prim': prod_prim, 'mol': prod_mol})
        else:
            inputs['byproducts'].append({'name': product, 'smiles': prod_smi, 'prim': prod_prim, 'mol': prod_mol})
    return

def identify_reactive_sites(inputs, reaction): #mon_A, mon_B, dim, react_template_A, react_idx_A, react_template_B, react_idx_B, prod_template, prod_idx_A, prod_idx_B, mon_names=['Monomer A', 'Monomer B']):
    
    react_idxs = []
    reaction_info = inputs['reactions'][reaction]
    for i, reactant in enumerate(reaction_info['reactants']):
        for j, molecule in enumerate(inputs['molecules']):
            if molecule['name'] == reactant:
                if 'mol' not in molecule:
                    print(f"Error: Reactant {reactant} does not have an RDKit molecule defined. Please ensure that the reactant has been processed to generate the RDKit molecule before identifying reactive sites.")
                    return

                matches = inputs['molecules'][j]['mol'].GetSubstructMatches(Chem.MolFromSmarts(reaction_info['react_template'][i]))
                all_matches = []

                for match in matches:
                    all_matches.append(match[reaction_info['react_idx'][i]])

                print("Reacting groups in " + reactant + ":", all_matches)
                react_idxs.append(all_matches[0]+1)
                break

    if len(react_idxs) != len(reaction_info['reactants']):
        print(f"Error: Number of reactive sites identified ({len(react_idxs)}) does not match number of reactants specified in reaction template ({len(reaction_info['reactants'])}). Please ensure that the reaction templates are correctly defined and that the input file is correctly formatted.")
        return

    # note: assumes that the first product is the "main" product and identifies reactive sites in that product only
    product = reaction_info['products'][0]

    for j, molecule in enumerate(inputs['molecules']):
        if molecule['name'] == product:
            if 'mol' not in molecule:
                print(f"Error: Product {product} does not have an RDKit molecule defined. Please ensure that the product has been processed to generate the RDKit molecule before identifying reactive sites.")
                return

            matches = inputs['molecules'][j]['mol'].GetSubstructMatches(Chem.MolFromSmarts(reaction_info['prod_template'][0]))
            all_matches = [[] for _ in range(len(reaction_info['prod_idx']))]

            for match in matches:
                for k, idx in enumerate(reaction_info['prod_idx']):
                    all_matches[k].append(match[idx])

            print("Product groups in " + product + ":", all_matches)
            prod_idxs = [all_matches[k][0]+1 for k in range(len(all_matches))]
            break

    inputs['reactions'][reaction]['reactant_indices'] = react_idxs
    inputs['reactions'][reaction]['product_indices'] = prod_idxs
    
    return

def map_product_atoms_to_reactants(inputs, reaction):

    reaction_info = inputs['reactions'][reaction]
    mapped_indices = [[] for _ in range(len(reaction_info['reactants']))]

    # note: assumes that the first product is the "main" product
    for j, molecule in enumerate(inputs['molecules']):
        if molecule['name'] == reaction_info['products'][0]:
            if 'prim' not in molecule:
                print(f"Error: Product {reaction_info['products'][0]} does not have a primitive defined. Please ensure that the product has been processed to generate the primitive before mapping product atoms to reactants.")
                return
            topology = molecule['prim'].topology
            nodelist = list(topology.nodes)
            for atom in nodelist:
                paths = []
                for i, reactant in enumerate(reaction_info['reactants']):
                    path = nx.shortest_path(topology, source=atom, target=nodelist[reaction_info['product_indices'][i]-1])
                    paths.append(path)
                
                mapped_indices[np.argmin([len(path) for path in paths])].append(atom[1]+1)

    for i, reactant in enumerate(reaction_info['reactants']):
        print(f"Reactant {reactant} atom indices in product:", mapped_indices[i])
    
    inputs['reactions'][reaction]['mapped_indices'] = mapped_indices
    
    return
