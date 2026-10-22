# PolymerizeIt! reactions from a MuPT representation

This subpackage generates input files for the [PolymerizeIt!](https://github.com/sbkashif/polymerizeit)
reaction engine from a MuPT representation.

PolymerizeIt! is an optional MuPT dependency, needed only when a workflow selects it as the reaction
engine. It is a separate project with its own installation instructions and dependencies, and the
modules here stay importable without it.

## The reactions config

MuPT drives reactions from a single YAML config intended to be common to every supported reaction
engine. The engine is selected by `reaction_engine.name`:

| `reaction_engine.name` | Status |
|---|---|
| `polymerizeit` | Supported — handled by this subpackage |
| `reacter` | Not implemented — planned to route through AutoREACTER |

Chossing an unsupported engine will raise a `NotImplementedError`.

Beyond selecting the engine, the config carries the reaction template in MuPT representation together
with the system parameters needed to build the target morphology. Expressing the reaction as a template
is what this subpackage buys you: PolymerizeIt!'s own input files require complete specifications of
monomers and repeat units, including manual input on which atoms in each monomer are eligible to react
and which atoms in the product they map to. Here those indices are derived from the reaction template
and the molecular graph.

## What it produces

A PolymerizeIt! project directory holding the required inputs and configuration files — one per entry in
`system_parameters`. From that directory the usual workflow is force field parameterization of the
monomers and repeat units with the tool of your choice, polymer building to the target morphology via
reaction–relaxation cycles, and analysis of the build.

PolymerizeIt! carries out the relaxation and sampling steps through external simulation engines,
currently GROMACS, Cassandra, and OpenMM. Because each engine is handed an updated topology and
coordinates, whatever that engine supports is available — molecular dynamics in a chosen ensemble under
GROMACS or OpenMM, or Monte Carlo moves under Cassandra.

The config that comes back carries what was derived on the way there: `molecules` (the monomers plus
every reaction product), `repeat_units` and `byproducts`, each with a MuPT primitive and an RDKit
molecule attached, and per reaction the resolved `reactant_indices`, `product_indices` and
`mapped_indices`. Each entry of `system_parameters` also gains a `directory` naming the project built
for it, `<dirname>_<system name>` — which is how a notebook knows where to run the engine.

## What `reaction_engine.inputs` controls

The entries in that block are forwarded into the config PolymerizeIt! generates:

| Key | Where it lands | When omitted |
|---|---|---|
| `ff_tool` | names the parameterization section to write into | **required** |
| `force_field` | that section's `forcefield`, and each molecule's template variables | **required** |
| `num_iterations` | top-level, where the protocol flowchart reads it | protocol default |
| `simulation_engine` | `md_engine` | generated default |
| `distance_cutoff` | `reactions.distance_cutoff` | generated default |
| `reaction_criteria` | `reactions.detection_criteria` | `[DistanceCutoff]` |
| `protocol` | selects the project template; only `default` is supported | `default` |

## Contents

- `make_pi.py`: Orchestrates the whole pipeline from a YAML input file
    - `make_pi()`: Takes the reactions config as a dict or a path, runs each reaction through
      `react_pi`, then generates and fills a PolymerizeIt! config for each entry in `system_parameters`
- `react_pi.py`: Reacts monomers into the repeat unit from input SMILES strings and reaction template
  SMARTS strings
    - `react_molecules_to_product()`: Reacts the monomers into the product(s), attaching an RDKit
      molecule and a MuPT primitive to each. The first product becomes the repeat unit; any others
      become byproducts
    - `identify_reactive_sites()`: Identifies the reacting-atom indices in the monomers and the
      corresponding indices in the product
    - `map_product_atoms_to_reactants()`: Partitions the product's atoms among the reactants they came
      from, by graph distance to each reactive site
- `init_pi.py`: Creates and populates the PolymerizeIt! project directory
    - `generate_config_file()`: Scaffolds the project directory through PolymerizeIt!'s project builder
    - `fill_config()`: Writes system parameters and reaction information into the generated `inputs.yaml`
    - `rename_no_overwrite()`: Archives an existing directory rather than overwriting it

## How to use

Go through the engine-agnostic entry point, which selects this subpackage from the config:

```python
from mupt.reactions.react import run_reactions

inputs = run_reactions('inputs.yaml')
```

This subpackage can also be driven directly, skipping engine selection:

```python
from mupt.reactions.polymerizeit.make_pi import make_pi

inputs = make_pi('inputs.yaml')
```

Both accept the config either as a dict or as a path to the YAML file holding it, and both return it
enriched with the primitives, RDKit molecules, and reactive-site indices derived along the way.

A worked example for the MPD-TMC polyamide reaction lives in the separate `MuPT-hub/mupt-examples`
repository, under `examples_reactions/polymerizeit/`.
