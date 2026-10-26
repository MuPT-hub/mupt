# Reactions

Reactions in MuPT are set up from a single `config`, and carried out by
an external *reaction engine* — a tool that builds a polymer network through iterative
reaction–relaxation cycles. The config is common to every engine; one entry selects which one runs.

## Scope

The `mupt.reactions` subpackage provides a unified interface for setting up polymerization reactions in
MuPT. It confines engine-specific settings to a single block of the config, so the chemistry and the
target system are expressed the same way whichever engine runs them. What it produces is input for the
chosen engine; running that engine is the user's own workflow.

## Entry point

The `run_reactions` function takes the reactions `config`, checks that it carries what every engine
needs, reads the engine selection, and hands the config to that engine's workflow — which checks its own
requirements in turn. The config can be a path to the YAML file:

```python
from mupt.reactions.react import run_reactions

inputs = run_reactions('inputs.yaml')
```

or as a plain dict with the same keys — written out in a notebook, built
programmatically, or read from somewhere other than a YAML file:

```python
config = {
    'dirname': 'polyamide_mpd-tmc',
    'monomers': [
        {'name': 'MPD', 'smiles': 'c1ccc(N)cc1N'},
        {'name': 'TMC', 'smiles': 'c1c(C(=O)Cl)cc(C(=O)Cl)cc1C(=O)Cl'},
    ],
    # 'reactions', 'reaction_engine' and 'system_parameters' etc.
}

inputs = run_reactions(config)
```

MuPT has no command-line interface yet, so a workflow is run from a notebook or a script that calls
`run_reactions` directly.

Either way, MuPT processes the inputs and passes them to the initializers of the selected engine, which
writes a project directory holding the input files that engine needs to build the polymer. The net
deliverable of `mupt.reactions` is that project directory — one per entry in `system_parameters`, ready
for the engine to run and open to further customization. Driving the engine from there is the user's own
workflow and is not handled by this subpackage.

Alongside those files, `run_reactions` returns the config, added to in place. Everything supplied —
`dirname`, `monomers`, `reactions`, `reaction_engine`, `system_parameters` — comes back untouched, and
what MuPT derived from it is added alongside:

| Added entry | What MuPT worked out |
|---|---|
| `molecules` | every species now known: the supplied monomers plus each reaction product |
| `repeat_units` | the first product of each reaction |
| `byproducts` | the remaining products |
| `reactions.<name>.reactant_indices` | which atom of each reactant reacted |
| `reactions.<name>.product_indices` | where those atoms ended up in the product |
| `reactions.<name>.mapped_indices` | which reactant each product atom came from |
| `system_parameters[i].directory` | the project directory built for that system |

Each entry of `molecules`, `repeat_units` and `byproducts` carries a `name` and `smiles` alongside a `prim`
— a MuPT `Primitive` built from that SMILES, with a topology graph and embedded 3D positions — and a
`mol`, its RDKit equivalent. Of all this, only the SMILES and the indices reach the project directory;
the primitives and RDKit molecules are working objects that last for the session only, so a notebook
that wants them takes them from here.

In a notebook that makes the returned config the thing you inspect to see what the reaction produced:

```python
inputs = run_reactions('polyamide_mpd-tmc.yaml')

[m['name'] for m in inputs['molecules']]     # ['MPD', 'TMC', 'DIM', 'HCL'] — monomers plus products
inputs['repeat_units'][0]['name']            # 'DIM'  — what the polymer is built from
inputs['byproducts'][0]['name']              # 'HCL'  — what the reaction gives off

dim = inputs['repeat_units'][0]
len(dim['prim'].topology.nodes())            # 32 atoms
Chem.Draw.MolToImage(dim['mol'])             # draw the dimer that was built

inputs['reactions']['polyamide']['reactant_indices']   # [5, 3] — the atoms that reacted
```

Because the config is added to in place, passing a dict in means that same dict is what comes back.

## Config structure

```yaml
dirname: polyamide_mpd-tmc      # names the project directory the engine builds

monomers:                       # the species the reaction starts from
    - name: MPD
      smiles: 'c1ccc(N)cc1N'
    - name: TMC
      smiles: 'c1c(C(=O)Cl)cc(C(=O)Cl)cc1C(=O)Cl'

reactions:                      # one entry per reaction, keyed by name
    polyamide:
        reactants:      [MPD, TMC]
        react_template: ['[N:1]', '[C:2](=[O:3])[Cl:4]']    # SMARTS, per reactant
        react_idx:      [0, 0]                              # reacting atom within each template
        products:       [DIM, HCL]                          # first product is the repeat unit
        prod_template:  ['[N:1][C:2]=[O:3]', '[Cl:4]']
        prod_idx:       [0, 1]

reaction_engine:
    name: polymerizeit          # selects the engine
    inputs:                     # the variables that engine needs to run
        num_iterations: 10
        protocol: default
        simulation_engine: gromacs
        ff_tool: ambertools
        force_field: gaff
        distance_cutoff: 0.5

system_parameters:              # one target system per entry; each gets its own project directory
    - name: 10k_base
      temperature: 300
      density: 0.8
      total_atoms: 10000
      monomer_ratios:
          MPD: 3.0
          TMC: 2.0
```

Two conventions are worth calling out:

- **`reactions` is a template, not an atom list.** Naming the reacting groups as SMARTS lets MuPT derive
  which atoms are eligible to react and which atoms of the product they map to, rather than requiring
  those indices to be worked out and written down by hand.
- **`reaction_engine.inputs` is the engine's own namespace.** Everything an engine needs beyond the
  chemistry goes here — including force-field selection, since the engine is what executes
  parameterization. Different engines support different keys.

### Reaction indices

Two kinds of index appear in a reaction and they count different things. The polyamide example above
makes the difference concrete.

**Supplied — a position inside the SMARTS pattern.** `react_idx` and `prod_idx` say which slot of the
pattern beside them is the reacting atom, counting from zero:

| Pattern | | Index | Picks out |
|---|---|---|---|
| `react_template[0]` | `[N:1]` | `react_idx[0] = 0` | the `N` |
| `react_template[1]` | `[C:2](=[O:3])[Cl:4]` | `react_idx[1] = 0` | the `C` — not the `O` or the `Cl` |
| `prod_template[0]` | `[N:1][C:2]=[O:3]` | `prod_idx = [0, 1]` | slot 0 came from MPD, slot 1 from TMC |

These are never larger than the pattern itself, and they do not change with the molecules you feed in.

**Derived — an atom number inside the actual molecule.** MuPT matches each pattern against the real
structures and records where the atoms landed, counting from one:

| Entry | Value here | Which atom that is |
|---|---|---|
| `reactant_indices` | `[5, 3]` | MPD atom 5 is the amine `N`; TMC atom 3 is the acyl chloride `C` |
| `product_indices` | `[7, 8]` | the same two atoms in the dimer, now joined as the amide bond |
| `mapped_indices` | two lists | which reactant each of the dimer's 32 atoms came from — 15 traced to MPD, 17 to TMC — decided by graph distance to the nearest reactive site |

The derived numbers are what the engine needs. Working them out by hand is what supplying a template
instead avoids.

### Required keys

Configs are validated before any chemistry runs, so a malformed one fails immediately rather than
part-way through a reaction. Every problem is reported at once, not one per attempt.

Required of any reactions config:

| Key | Must carry |
|---|---|
| `monomers` | a non-empty list, each entry with `name` and `smiles` |
| `reactions` | a non-empty mapping, each reaction with `reactants`, `react_template`, `react_idx`, `products`, `prod_template`, `prod_idx` |
| `reaction_engine` | `name`, and an `inputs` mapping |

Required additionally by the `polymerizeit` engine:

| Key | Must carry |
|---|---|
| `reaction_engine.inputs` | `ff_tool` and `force_field` |
| `system_parameters` | a non-empty list, each system with `name`, `monomer_ratios` and `total_atoms` |

Everything else is optional and falls back to a default: `dirname` (`polymer`), `density` (`1.0`),
`temperature`, `protocol` (`default`), `distance_cutoff`, `reaction_criteria` (`[DistanceCutoff]`),
`num_iterations` and `simulation_engine` — the last two keep whatever the generated engine config
already specifies.

## Engine selection

The engine is named by `reaction_engine.name`, matched case-insensitively:

| `reaction_engine.name` | Status | Handled by |
|---|---|---|
| `polymerizeit` | Supported | [`polymerizeit/`](polymerizeit/README.md) |
| `reacter` | Not implemented | Planned — routes through AutoREACTER |

Selecting a planned engine raises `NotImplementedError`, and an unrecognized name raises `ValueError`
naming the engines that are in the schema. Neither falls back to a default, so a misspelled engine
fails immediately rather than silently running the wrong tool.


## Contents

- `react.py`: Engine-agnostic entry point
    - `run_reactions()`: Loads and validates the reactions config, then dispatches on
      `reaction_engine.name`
    - `validate_config()`: Checks the keys every engine needs, reporting all problems at once
- `polymerizeit/`: Generates input files for the PolymerizeIt! reaction engine — see its
  [README](polymerizeit/README.md)

## Examples

Worked examples live in the separate `MuPT-hub/mupt-examples` repository, under
`examples_reactions/`.
