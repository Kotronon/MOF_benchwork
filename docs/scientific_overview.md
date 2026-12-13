# Scientific Overview: MOF Benchmark Modules A–D


This overview summarizes the scientific question, approach, current evidence, and remaining work for each module. Results apply only to the material, model, conditions, and sampling described; technical completion is not equivalent to scientific validation. Modules A–D address different questions and should not be combined into one general claim about MOF adsorption accuracy. ([Scientific workflow](scientific_workflow.md); [project validation framework](validation.md))

For the evidence logic used throughout the project, see [Scientific Workflow](scientific_workflow.md). Detailed methods, limitations, and reproducibility information are in the [module chapters](modules/module_a.md), [references](references.md).

## Module A — Single-component adsorption

**Question and approach.** How well does classical rigid-framework GCMC describe pressure-dependent uptake of one gas? The primary example is CO₂ in MOF-5 at 298 K, compared with compatible classical and literature records. ([Module A methods and campaign](modules/module_a.md))

**Evidence so far.** The current MOF-5/CO₂ run covers eight pressures with two independent seeds. Across six pressure points matched to the CRAFTED UFF/DDEC classical reference, the reported mean relative deviation is 13.34%. The curve has a broadly similar trend to the selected references, but the pressure points do not meet the project's three-seed convergence rule. Several NIST records also have unspecified adsorption basis, so they are context rather than a pooled quantitative target. ([Literature sources: 14, 22, 23, 26–29](references.md#ref-crafted); [run results and convergence record](../outputs/module_A_co2_isotherm/runs/mof5_co2_conventional_2seeds/evaluation_report.md))

**What this supports.** A working single-component rigid GCMC baseline and a preliminary comparison with a classical simulation reference. ([Run evaluation](../outputs/module_A_co2_isotherm/runs/mof5_co2_conventional_2seeds/evaluation_report.md))

**What remains.** Add independent sampling and assess convergence; distinguish absolute from excess uptake; use references with compatible conditions and definitions before claiming quantitative validation. ([Convergence report](../outputs/module_A_co2_isotherm/runs/mof5_co2_conventional_2seeds/convergence_report.csv); [reference comparison limits](modules/module_a.md))

![MOF-5/CO₂ two-seed isotherm compared with CRAFTED and NIST records.](figures/module_a/mof5_co2_crafted_nist_reference_context.png) ([Source report](../outputs/module_A_co2_isotherm/runs/mof5_co2_conventional_2seeds/evaluation_report.md))

Evidence: [Module A chapter](modules/module_a.md) · [evaluation report](../outputs/module_A_co2_isotherm/runs/mof5_co2_conventional_2seeds/evaluation_report.md) · [convergence report](../outputs/module_A_co2_isotherm/runs/mof5_co2_conventional_2seeds/convergence_report.csv)

## Module B — Mixture adsorption and active learning

**Question and approach.** How do gas mixtures affect component uptake and selectivity, and can uncertainty-guided active learning reduce the simulations needed to map a defined prediction task? The module combines multicomponent GCMC with a surrogate model and compares active learning with random selection. ([Module B method and campaign design](modules/module_b.md))

**Evidence so far.** In a MOF-5 pilot with 24 selected states and 20 shared holdouts, random selection produced lower component-loading RMSEs, while active learning produced lower CO₂/N₂ selectivity MAE. Each strategy has one trajectory, so this is a trade-off in that pilot, not evidence that either strategy is generally superior. A separate three-seed MOF-5 10/90 CO₂/N₂ run broadly follows the matched-composition NIST simulation trend: after converting absolute loadings to excess using an assumed pore volume, deviations are approximately −6% to +4% for CO₂ and +4% to +17% for N₂ from about 3–20 bar. Near 1 bar, deviations are larger. ([Literature sources: 17, 26](references.md#ref-mixture-al); [Module B project results](modules/module_b.md))

**What this supports.** A functioning mixture GCMC and active-learning comparison, plus a qualified reference comparison for one mixture and composition. ([Comparison report](../outputs/module_B_mof5_al_comparison/report/report.md); [mixture evaluation](../outputs/module_B_mixture_selectivity/runs/mof5_co2_n2_validation_10_90_nist_matched_3seeds/evaluation_corrected/evaluation_report.md))

**What remains.** Replicate the strategy comparison across trajectories and candidates; establish sampling precision; and strengthen reference matching and uncertainty treatment. The NIST comparison depends on an excess-volume conversion and has no reference uncertainty bounds, so it is not strict quantitative validation. ([Strategy comparison limits](../outputs/module_B_mof5_al_comparison/report/report.md); [reference assessment](../outputs/module_B_mixture_selectivity/runs/mof5_co2_n2_validation_10_90_nist_matched_3seeds/evaluation_corrected/reference_assessments.json))

![Three-seed MOF-5 10/90 CO₂/N₂ uptake and selectivity compared with the matched-composition NIST simulation record.](figures/module_b/mof5_co2_n2_nist_matched_10_90.png) ([Source evaluation](../outputs/module_B_mixture_selectivity/runs/mof5_co2_n2_validation_10_90_nist_matched_3seeds/evaluation_corrected/evaluation_report.md))

Evidence: [Module B chapter](modules/module_b.md) · [active-learning report](../outputs/module_B_mof5_al_comparison/report/report.md) · [matched mixture evaluation](../outputs/module_B_mixture_selectivity/runs/mof5_co2_n2_validation_10_90_nist_matched_3seeds/evaluation_corrected/evaluation_report.md)

## Module C — Interatomic potentials and MLIP adsorption

**Question and approach.** How do pretrained and fine-tuned machine-learned interatomic potentials perform on static energies and forces, low-loading properties, and finite-loading adsorption? Separate tests are used because success on one observable does not establish accuracy on another. ([Module C scope and validation design](modules/module_c.md))

**Evidence so far.** Static benchmarks, Widom calculations, and finite-loading pilots have been run for selected systems including MOF-5 and ZIF-8. In the three-model MOF-5/CO₂ pilot at 1 bar, pretrained uMOF-MH is closest to the CRAFTED classical reference: 0.536 ± 0.209 mmol/g versus 0.830 mmol/g (−35.5% descriptively). All three independent MH chains pass their individual chain screens, but the between-seed precision target is not met. The two POLAR predictions are much higher and their chains do not pass all sampling screens. Other follow-up studies also show that fine-tuning does not consistently improve adsorption agreement. ([Literature sources: 5–14, 18](references.md#ref-mace); [project results and limitations](modules/module_c.md))

**What this supports.** The models and workflows can be compared on selected potential and adsorption tasks; pretrained uMOF-MH is a reasonable candidate for further MOF-5 validation under the tested protocol. ([MOF-5 review](../reports/umof_mof5_review_2026-11-13/REPORT.md))

**What remains.** Resolve sampling and protocol sensitivity, add matched and well-defined reference data, and evaluate static energy/force accuracy separately from adsorption accuracy. Current pilots do not establish a generally best MLIP or a universally beneficial fine-tuning strategy; transfer to mixtures and flexible frameworks remains unvalidated. ([Sampling review](../reports/module_c_cluster_return_2026-11-10/REPORT.md); [validation assessment](../reports/module_c_closure/VALIDATION.md))

![MOF-5/CO₂ uMOF-MH foundation and fine-tuned pilot against the CRAFTED simulation reference. Sampling remains unresolved.](figures/module_c/mof5_umof_mh_foundation_vs_finetuned_pilot.png) ([Source model review](../reports/umof_mof5_review_2026-11-13/REPORT.md))

Evidence: [Module C chapter](modules/module_c.md) · [MOF-5 model review](../reports/umof_mof5_review_2026-11-13/REPORT.md) · [42-run cluster return review](../reports/module_c_cluster_return_2026-11-10/REPORT.md)

## Module D — Flexible-framework adsorption

**Question and approach.** How do framework motion and cell deformation affect adsorption, and can simulations capture breathing transitions? The work compares rigid, flexible NVT, and flexible NPT calculations and separate YAFF rigid-host and coupled GCMC/NPT screens for MIL-53(Al)/CO₂. ([Module D scope and methods](modules/module_d.md))

**Evidence so far.** The classical 300 K, six-pressure campaign completed 54 cases, but only 12 passed the short-window stationarity diagnostic. A 46-hour YAFF pressure-step screen found no confirmed jump; the coupled 5/7-bar pilot showed no narrow-to-open transition in two seeds. Public loaded snapshots are useful starting structures but do not validate a stable NP phase; CCDC 1004911 is a pressure-induced closed-pore structure. An initial MOF-5/FLAMES control at 1 bar exists, while its 5-bar case is missing. ([Literature sources: 30–32](references.md#ref-boutin); [project results and structure audit](modules/module_d.md))

**What this supports.** The screening and documentation are complete, and several technical paths can run for specified inputs. The general workflow is only partly implemented; native MLIP execution and the NbOFFIVE-1-Ni/water coupled profile remain gated. ([Module D implementation status](modules/module_d.md); [protocol status](modules/module_d_protocols.md#current-outcome-screening-completed))

**What remains.** Validate CO₂-loaded NP/LP structures, establish flexible sampling that captures transitions and phase populations, extend sampling around the transition with independent starts and hysteresis checks, and compare with a reference of known adsorption basis and branch. Complete the MOF-5 5-bar control before interpreting cross-model differences. ([Structure and phase evidence](../reports/module_d_stracke_reference_2026-12-03/README.md); [coupled-run findings](../outputs/module_D_mil53_co2/yaff_coupled_2026-12-07/REPORT.md); [MOF-5 control](../input_json_files/module_d_mof5_control/README.md))

![Coupled MIL-53(Al)/CO₂ GCMC/NPT pilot trajectories at 5 and 7 bar. No opening was observed.](../outputs/module_D_mil53_co2/yaff_coupled_2026-12-07/coupled_trajectories.png) ([Source report](../outputs/module_D_mil53_co2/yaff_coupled_2026-12-07/REPORT.md))

Evidence: [Module D chapter](modules/module_d.md) · [coupled YAFF report](../outputs/module_D_mil53_co2/yaff_coupled_2026-12-07/REPORT.md) · [public-structure audit](../reports/module_d_stracke_reference_2026-12-03/README.md) · [MOF-5 control protocol](../input_json_files/module_d_mof5_control/README.md)

## Cross-module interpretation

- The benchmark now documents distinct scientific capabilities: single-component adsorption (A), mixtures and candidate selection (B), potential assessment and adsorption (C), and framework flexibility (D). ([Module chapters A-D](modules/module_a.md); [scientific workflow](scientific_workflow.md))
- The strongest reference comparison in the current record is the Module B 10/90 mixture trend, with explicit limitations from excess-uptake conversion and absent reference uncertainties. Module A provides a preliminary classical baseline; Modules C and D remain primarily qualified screening evidence. ([Matched-mixture report](../outputs/module_B_mixture_selectivity/runs/mof5_co2_n2_validation_10_90_nist_matched_3seeds/evaluation_corrected/evaluation_report.md); [A convergence report](../outputs/module_A_co2_isotherm/runs/mof5_co2_conventional_2seeds/convergence_report.csv); [C review](../reports/module_c_cluster_return_2026-11-10/REPORT.md); [D report](../outputs/module_D_mil53_co2/yaff_coupled_2026-12-07/REPORT.md))
- No module result should be generalized beyond its tested system and conditions. In particular, completed runs, passing technical checks, or a plausible-looking curve do not alone demonstrate equilibrium, model accuracy, or transfer to another material. ([Project validation framework](validation.md); [module limitations A-D](modules/module_a.md))
- For manuscript writing, use only the relevant module's method and results, cite the underlying papers and run records, and retain the stated limitations. This overview is a research map, not a substitute for manuscript Methods, Results, or supporting data. ([Scientific workflow](scientific_workflow.md); [project references](references.md))

<div style="page-break-after: always; visibility: hidden"> 
\pagebreak 
</div>

## Primary project references

- [Scientific workflow and evidence criteria](scientific_workflow.md)
- [Module A](modules/module_a.md) · [Module B](modules/module_b.md) · [Module C](modules/module_c.md) · [Module D](modules/module_d.md)
- [Project references](references.md) · [Validation workflows](validation.md)
