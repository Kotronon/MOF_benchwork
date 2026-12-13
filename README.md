# MOF Simulation Benchmark

This repository benchmarks adsorption, gas-mixture selectivity, interatomic
potentials, and framework flexibility in metal-organic frameworks. `benchmark.py`
is the command-line entry point. Run commands from the repository root.

## Scientific Motivation

Metal-organic frameworks (MOFs) are promising materials for gas adsorption and separation due to their structural diversity and tunable pore environments. However, the predictive accuracy and computational efficiency of adsorption simulations depend strongly on the underlying physical models, sampling strategies, and treatment of framework flexibility.

This project provides a modular computational benchmarking framework to investigate these aspects systematically. It combines classical molecular simulations, Gaussian process-based active learning, and machine-learned interatomic potentials within a reproducible software environment.

The framework is designed to assess physical accuracy, computational efficiency, transferability, and methodological limitations while distinguishing technical verification from scientific validation.

## Start here

```bash
python -m pip install -r requirements.txt
python benchmark.py input_json_files/benchmark.json --dry-run --skip-registry-update
```

The dry run resolves and checks the example configuration without starting a
simulation. Running a LAMMPS calculation also requires the configured assets
and an `lmp` executable. See [Getting started](docs/getting_started.md) and
[Installation](docs/installation.md).

## Documentation


The documentation combines technical software guidance with scientific methodology, experimental design, validation procedures, and documented results. Each module describes its theoretical foundations, implementation, assumptions, experimental protocols, and limitations.

The scientific sections are intended to support reproducibility and provide a methodological basis for future scientific publications. Detailed execution protocols are documented separately from the scientific narrative.

Technical verification, statistical precision, and physical validation are treated as distinct levels of evidence throughout the project.

<div style="page-break-after: always; visibility: hidden"> 
\pagebreak 
</div>

| Topic | Guide |
| --- | --- |
| Code layout and execution flow | [Architecture](docs/architecture.md) and [module architecture](docs/architecture_modules.md) |
| Scientific workflow and rationale for decisions | [Scientific workflow](docs/scientific_workflow.md) |
| Inputs and generated files | [Configuration](docs/configuration.md) and [outputs](docs/outputs.md) |
| Scientific checks and automated tests | [Validation](docs/validation.md) and [testing](docs/testing.md) |
| Problems and diagnostics | [Troubleshooting](docs/troubleshooting.md) |
| Papers, datasets, and software citations | [References](docs/references.md) |

## Benchmark Modules

This benchmark contains 4 different modules. 

| Module | Scope | Scientific objective | Guide | 
| --- | --- | --- | --- |
| A | Single-component rigid-framework adsorption | Assess classical adsorption predictions against compatible reference data. | [Module A](docs/modules/module_a.md) |
| B | Mixtures and GCMC active learning | Investigate whether adaptive sampling reduces computational effort while maintaining predictive accuracy. | [Module B](docs/modules/module_b.md) |
| C | Potential benchmarks, MLIP adsorption, and fine-tuning | Assess the accuracy, transferability, and adsorption performance of pretrained and fine-tuned potentials. | [Module C](docs/modules/module_c.md) |
| D | Framework flexibility | 	Investigate the influence of framework motion and cell deformation on adsorption predictions. | [Module D](docs/modules/module_d.md) |

## Development and Validation Status

The four benchmark modules represent different stages of scientific development and validation. Implemented functionality, technically verified workflows, completed scientific experiments, and unresolved validation questions are distinguished throughout the documentation.

Module D remains under active development. Its current documentation describes the implemented functionality, preliminary investigations, and existing limitations rather than a finalized scientific benchmark.

<div style="page-break-after: always; visibility: hidden"> 
\pagebreak 
</div>

## Repository layout

```text
benchmark.py                  CLI entry point
docs/                         Versioned user and workflow guides
modules/                      Module A file and Module B, C, D packages
pipeline/                     Shared planning, preparation, and execution
engines/                      Simulation engine adapters
resolvers/                    Material, gas, force-field, and reference lookup
analysis/                     Result analysis and diagnostic scripts
tests/                        Automated tests
data/ and input_json_files/   Reference assets and example configurations
outputs/ and reports/         Generated run artifacts
```

Personal research reviews are kept in the local, git-ignored `private/` folder;
they are not part of the paper or documentation deliverable.

The [module architecture guide](docs/architecture_modules.md) maps each package
to its entry points and dependencies. Scientific conclusions require matching
reference conditions and independent sampling checks; see [Validation](docs/validation.md).
