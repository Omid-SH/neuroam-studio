# NeuroAM Studio

> **License:** NeuroAM Studio is publicly available at no cost for
> non-commercial research and education. Commercial use, sale,
> redistribution, and republication of the package or any part of it are
> prohibited. Predefined models require their reference publications to be
> cited. See [License](LICENSE.md) and [Model citations](MODEL_CITATIONS.md).

**A reproducible, multiscale workflow for voxel bioelectric-field modelling
and compartment-level neural simulation.**

![NeuroAM Studio workflow: configure voxel anatomy and electrodes, solve the field, target a neuron, and predict membrane response.](_static/neuroam_workflow_hero.png)

*One versioned configuration connects anatomy, electrode placement, direct
sparse field solution, reusable basis fields, neuronal coupling, and recorded
outputs.*

NeuroAM Studio implements the Admittance Method (AM) on voxel anatomy and
couples extracellular potentials to multicompartment models in
[NEURON](https://neuron.yale.edu/neuron/). It supports both new,
configuration-driven studies and established AM datasets through compatible
readers and writers for the existing model, mesh, field, and coupling formats.

## What you can do

- Assemble uniform or multiresolution AM systems directly as SciPy sparse
  matrices, without generating a multi-gigabyte text netlist.
- Define electrodes in millimetres and register them in anatomical coordinate
  frames, with connectivity and contact-quality checks before solving.
- Solve unit-current basis fields once and reuse them across waveforms and
  current-steering patterns.
- Sample extracellular potential at neuronal compartments, generate legacy
  coupling files, or drive NEURON directly from Python.
- Record reproducible runs with versioned JSON configurations, content hashes,
  solver diagnostics, regional field metrics, and output manifests.
- Create static figures, interactive anatomy views, and self-contained 3D
  field-and-neuron visualizations.

## Start here

Install the core package and run the small analytic example:

```bash
pip install -e .
python examples/01_point_source_validation.py
```

Then follow [Getting started](GETTING_STARTED.md) for installation options,
the configuration workflow, and a first end-to-end run. See
[Architecture](ARCHITECTURE.md) for the system model and
[Validation](VALIDATION.md) for the evidence supporting numerical and
software correctness.

## Workflow and software organization

![NeuroAM Studio architecture, showing the configuration-driven pipeline, reusable basis fields, and scales from a whole head to one neuronal compartment.](_static/neuroam_architecture_overview.png)

The architecture diagram complements the workflow illustration above with the
software boundaries and reuse model. Field solution is the expensive stage;
sparse electrode overlays, unit-current basis fields, and content-addressed
caching allow downstream analyses to reuse validated results.

```{toctree}
:maxdepth: 2
:caption: User guide

GETTING_STARTED
ARCHITECTURE
DESIGN
ELECTRODES
```

```{toctree}
:maxdepth: 1
:caption: Reference

FORMATS
LIMITATIONS
VALIDATION
LICENSE
MODEL_CITATIONS
```

```{toctree}
:maxdepth: 2
:caption: API reference

api/index
```

## Affiliation and funding

NeuroAM Studio is developed within the
[USC Institute for Technology and Medical Systems (ITEMS)](https://itemsusc.org/),
a joint Keck–Viterbi initiative advancing engineering and medicine for
neurotechnology and neuroprosthetics.

This material is based upon work supported by the U.S. National Science
Foundation under Award No.
[2121164](https://www.nsf.gov/awardsearch/showAward?AWD_ID=2121164). Any
opinions, findings, conclusions, or recommendations expressed in this material
are those of the authors and do not necessarily reflect the views of the
National Science Foundation.

## Documentation status

These pages describe NeuroAM Studio 0.4.1 (release tag `v0.4.01`). Quantitative results are reported
with their model, numerical convention, and validation scope. Exploratory
research notes, publication plans, and superseded reports are intentionally
not included in the public documentation build.
