# Scientific Workflow and Decision Rationale

This guide describes how to follow a benchmark from its scientific question to
the claim supported by its results. It complements the software-oriented
architecture guide: the software pipeline explains what the
program executes, while this page explains what scientific evidence each step
is intended to produce. A workflow may omit stages that do not apply to its
question. (Module A, Module B, Module C, Module D)

## Evidence pipeline

| Stage | What happens | Why it matters | Record in the campaign | Project examples |
|---|---|---|---|---|
| 1. Define the question | State the material, property, model or method being assessed, and the intended comparison. | Keeps the calculation tied to a testable claim rather than to available outputs. | Target quantity, system, conditions, and scope of the claim. | Module A, Module B, Module C, Module D |
| 2. Design the comparison | Select structures, models, reference data, thermodynamic conditions, adsorption basis, data splits, seeds, and controls. | These choices define what can fairly be compared and what uncertainty can be assessed [15, 24]. | Configuration, source and version for each choice; alternatives considered where known. | Validation, Module B, Module C |
| 3. Check applicability and provenance | Resolve assets and verify that the structure, model coverage, parameters, and reference are suitable for the chosen workflow. | Prevents a technically executable run from being mistaken for a scientifically applicable one. | Resolved plan, asset identities or hashes, exclusions, assumptions, and unresolved checks. | Module C applicability, Module D structure evidence |
| 4. Verify execution technically | Run dry-run or smoke checks before production calculations. | Detects setup and integration failures cheaply; it does not establish physical accuracy or convergence. | Exact check performed and its pass/fail status, kept separate from production results. | Testing, Module A |
| 5. Produce evidence | Run the selected simulation, model evaluation, or training workflow with its archived inputs and settings. | Reproducible outputs require the model, settings, seeds, and conditions to remain identifiable. | Run IDs, software/environment, model/checkpoint, inputs, logs, seeds, and completion state. | Outputs, Module D |
| 6. Analyze with matched quantities | Compute metrics and compare only compatible materials, conditions, units, and adsorption definitions. | A mismatch in reference or observable can change the apparent ranking or error [15, 16, 17, 24]. | Metric definition, sign convention, unit, reference matching rule, and exclusions. | Validation, Module A, Module B |
| 7. Validate uncertainty and limits | Check independent seeds, sampling diagnostics, held-out data, reference provenance, and sensitivity controls as applicable. | A completed calculation or small error alone does not establish convergence, generalization, or physical validity [13, 18, 31, 32, 33]. | Which criteria passed, which failed, and what the check cannot establish. | Validation, Module C, Module D |
| 8. State the bounded conclusion | Summarize the result at the same scope as the evidence. | Keeps conclusions from extending beyond the materials, conditions, or tests actually run. | Claim, supporting artifacts, limitations, and next evidence needed. | Module A, Module B, Module C, Module D |

## Explain decisions without inventing intent

For each consequential protocol choice, distinguish its source and status. This is the project's reporting convention; the module chapters illustrate it with paper-derived settings, project choices, implementation limits, and open checks. 

| Decision record | Question to answer |
|---|---|
| Choice | What was selected, including the exact configuration value or artifact? |
| Basis | Does it follow a cited paper, a published dataset, a software constraint, a controlled comparison, or a project-specific choice? |
| Rationale | What question does this choice help answer, and why is it appropriate for that question? |
| Evidence | Which paper, input file, test, result, or code path supports the description? |
| Consequence | Which comparisons or claims does the choice permit, and which remain unsupported? |

If the repository records a choice but not its original motivation, say that the
rationale is undocumented. A later scientific explanation may justify a new
protocol, but should not be presented as the historical reason for an old run.
Keep paper-derived settings separate from project choices and implementation
constraints, especially when reproducing a published method. 


## How the pipeline differs by module

| Module | Scientific path | Why the stages are distinct | Module source |
|---|---|---|
| A | Single-component adsorption in a rigid framework → loading/isotherm analysis → compatible reference and sampling checks. | A single gas isolates the configured adsorption question from mixture competition; it still does not validate every material or force field. | Module A |
| B | Mixture conditions → component-resolved GCMC → uptake and selectivity → optional surrogate/active-learning loop → held-out evaluation. | Component loadings and selectivity are separate observables. Active learning tests whether selected simulations improve a defined prediction task within a budget. | Module B |
| C | Potential test or training → static energy/force assessment →, where applicable, Widom or GCMC adsorption → separate sampling and reference validation. | Static errors, low-loading properties, and isotherms test different parts of the workflow; success at one stage does not imply success at another. | Module C |
| D | Define rigid/flexible or paper-profile question → prepare the corresponding MD/GCMC or imported-data path → validate structure evolution and adsorption separately. | Planning, technical completion, stationarity, and scientific validation are different statuses. Paper-profile parameters and project diagnostics must remain distinguishable. | Module D |

Use the module pages for the current workflow boundary and the specific
validation rules: Module A, Module B,
Module C, and Module D. Personal
research reviews and audit notes are maintained separately and are not part of
the manuscript or documentation package.

## Turning evidence into a paper

The scientific sequence maps naturally to a manuscript: question and scope to
the Introduction; design, rationale, and execution to Methods; analyzed outputs
to Results; validation limits and bounded interpretation to Discussion. Cite
the source for each reference dataset and software choice. Keep installation,
cluster-transfer, and command recipes in the project documentation rather than
copying them into the scientific narrative. 

For project-wide implementation flow, see Architecture.
For comparison requirements and validation procedures, see
Validation workflows and References.
