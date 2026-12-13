# References

This page lists the primary papers, datasets, and software used by the
benchmark workflows. Cite the source that matches the method or model actually
used in a run. A software citation documents the implementation; it does not
validate a force field or establish experimental accuracy.
Numbered citations in the module chapters point to the matching item below.
Links to run reports document project-generated data and are separate from
these literature citations.

## Simulation software

1. <a id="ref-lammps"></a> **LAMMPS** — A. P. Thompson et al., “LAMMPS - a flexible simulation tool for
   particle-based materials modeling at the atomic, meso, and continuum scales,”
   *Computer Physics Communications* 271 (2022), 108171.
   [DOI: 10.1016/j.cpc.2021.108171](https://doi.org/10.1016/j.cpc.2021.108171).
2. <a id="ref-cp2k"></a> **CP2K** — T. D. Kühne et al., “CP2K: An electronic structure and molecular
   dynamics software package - Quickstep: Efficient and accurate electronic
   structure calculations,” *The Journal of Chemical Physics* 152 (2020),
   194103. [DOI: 10.1063/5.0007045](https://doi.org/10.1063/5.0007045).
3. <a id="ref-raspa"></a> **RASPA** — D. Dubbeldam, S. Calero, D. E. Ellis, and R. Q. Snurr,
   “RASPA: Molecular simulation software for adsorption and diffusion in
   flexible nanoporous materials,” *Molecular Simulation* 42 (2016), 81–101.
   [DOI: 10.1080/08927022.2015.1010082](https://doi.org/10.1080/08927022.2015.1010082).
4. <a id="ref-flames"></a> **FLAMES** — L. P. Oliveira et al., FLAMES (Flexible Lattice Adsorption by
   Monte Carlo Engine Simulation), software release 0.4.8
   [Pinned source commit](https://github.com/lipelopesoliveira/flames/tree/c7eaae1).
   The project uses FLAMES as an optional cross-check engine. 
5. <a id="ref-yaff"></a> **YAFF (Yet Another Force Field)** — T. Verstraelen, L. Vanduyfhuys, S. Vandenbrande, and S. M. J. Rogge, “Yaff, yet another force field,” software. 

## Machine-learned interatomic potentials

6. <a id="ref-mace"></a> **MACE architecture** — I. Batatia, D. P. Kovács, G. N. C. Simm, C. Ortner,
   and G. Csányi, “MACE: Higher Order Equivariant Message Passing Neural
   Networks for Fast and Accurate Force Fields,” *Advances in Neural
   Information Processing Systems* 35 (2022).
   [NeurIPS paper](https://papers.neurips.cc/paper_files/paper/2022/hash/4a36c3c51af11ed9f34615b81edb5bbc-Abstract-Conference.html).
7. <a id="ref-mace-mp0"></a> **MACE-MP-0 foundation model** — I. Batatia et al., “A foundation model for
   atomistic materials chemistry,” *The Journal of Chemical Physics* 163
   (2025), 184110. [DOI: 10.1063/5.0297006](https://doi.org/10.1063/5.0297006).
8. <a id="ref-nequip"></a> **NequIP** — S. Batzner et al., “E(3)-equivariant graph neural networks
   for data-efficient and accurate interatomic potentials,” *Nature
   Communications* 13 (2022), 2453.
   [DOI: 10.1038/s41467-022-29939-5](https://doi.org/10.1038/s41467-022-29939-5).
9. <a id="ref-mace-dac"></a> **MACE-DAC-1**
    [DOI: 10.1016/j.matt.2025.102203](https://doi.org/10.1016/j.matt.2025.102203).
10. <a id="ref-umof"></a> **uMOF** — T. J. Inizan, P. D. Kamath, A. M. Elena, and K. A. Persson,
   “uMOF: A Universal Database, Benchmark, and Machine Learning Interatomic
   Potentials for Metal-Organic Frameworks,” preprint (2026).
   [arXiv:2608.28100](https://arxiv.org/abs/2608.28100).
11. <a id="ref-mlip-mc"></a> **MLIP-MC** — J. Edwards et al., “MLIP-MC: A Framework for Adsorption
    Simulations using Machine-Learned Interatomic Potentials,” preprint (2026).
    [arXiv:2602.13725](https://arxiv.org/abs/2602.13725).
12. <a id="ref-mace-finetuning-guide"></a> **Mace Fine-tuning Guide** - Tompa et al. (2026). Fine-tuning MLIP foundation models: strategies for accuracy and transferability. arXiv:2606.12704

## Datasets and adsorption references

13. <a id="ref-golddac"></a> **GoldDAC v3** 
    [Dataset DOI: 10.6084/m9.figshare.27978474.v3](https://doi.org/10.6084/m9.figshare.27978474.v3).
    The benchmark protocol is described in [MOFSimBench](https://doi.org/10.1038/s41524-025-01872-3).
14. <a id="ref-goeminne"></a> **Goeminne et al. ZIF-8/CO₂ NequIP** — R. Goeminne et al., “DFT-Quality
    Adsorption Simulations in Metal-Organic Frameworks Enabled by Machine
    Learning Potentials,” *Journal of Chemical Theory and Computation* 19
    (2023), 6313–6325. [DOI: 10.1021/acs.jctc.3c00495](https://doi.org/10.1021/acs.jctc.3c00495).
    [Model dataset DOI: 10.5281/zenodo.7904959](https://doi.org/10.5281/zenodo.7904959).
15. <a id="ref-crafted"></a> **CRAFTED** — F. L. Oliveira, C. Cleeton, R. Neumann Barros Ferreira,
    B. Luan, A. H. Farmahini, L. Sarkisov, and M. Steiner, “CRAFTED: An
    exploratory database of simulated adsorption isotherms of metal-organic
    frameworks,” *Scientific Data* 10 (2023).
    [DOI: 10.1038/s41597-023-02116-z](https://doi.org/10.1038/s41597-023-02116-z).
16. <a id="ref-zif8-experiment"></a> **Experimental ZIF-8/CO₂ isotherms** — J. Hwang et al., “H₂, N₂, CO₂, and
    CH₄ Unary Adsorption Isotherm Measurements at Low and High Pressures on
    Zeolitic Imidazolate Framework ZIF-8,” *Journal of Chemical & Engineering
    Data* 67 (2022), 1674–1686.
    [DOI: 10.1021/acs.jced.1c00900](https://doi.org/10.1021/acs.jced.1c00900).
17. <a id="ref-mof5-experiment"></a> **Experimental MOF-5 adsorption** — D. Saha et al., “Adsorption of CO₂,
    CH₄, N₂O, and N₂ on MOF-5, MOF-177, and Zeolite 5A,” *Environmental
    Science & Technology* 44 (2010), 1820–1826.
    [DOI: 10.1021/es9032309](https://doi.org/10.1021/es9032309).
18. <a id="ref-mixture-al"></a> **Active learning for mixture adsorption** — K. Mukherjee, E. Osaro, and
    Y. J. Colon, “Active learning for efficient navigation of multi-component
    gas adsorption landscapes in a MOF,” *Digital Discovery* 2 (2023),
    1506–1521. [DOI: 10.1039/D3DD00106G](https://doi.org/10.1039/D3DD00106G).
19. <a id="ref-finetuning"></a> **Fine-tuning foundation potentials** — H. Kaur et al., “Data-efficient
    fine-tuning of foundational models for first-principles quality sublimation
    enthalpies,” *Faraday Discussions* 256 (2025), 120–138.
    [DOI: 10.1039/D4FD00107A](https://doi.org/10.1039/D4FD00107A).
20. <a id="ref-mof-al"></a> **Active learning for MOF potentials** — S. Hajinazar, C. J. Bartel, and
    A. van de Walle, “Quantum-accurate machine learning potentials for
    metal-organic frameworks using temperature driven active learning,” *npj
    Computational Materials* 10 (2024).
    [DOI: 10.1038/s41524-024-01427-y](https://doi.org/10.1038/s41524-024-01427-y).
21. <a id="ref-flexible-mof-potential"></a> **Flexible MOF potential** — X. Wang et al., “Machine Learning
    Interatomic Potentials for Modeling Framework Flexibility and Water Uptake
    in NbOFFIVE-1-Ni Metal-Organic Framework,” *The Journal of Physical
    Chemistry C* 130 (2026), 2833–2846.
    [DOI: 10.1021/acs.jpcc.6c00023](https://doi.org/10.1021/acs.jpcc.6c00023).
22. <a id="ref-zif8-experiment-2025"></a> **Experimental ZIF-8/CO₂ adsorption** — S. Klomkliang et al.,
    “Experimental and molecular simulation study of CO₂ adsorption in ZIF-8:
    Atomic heat contributions and mechanism,” *Journal of Industrial and
    Engineering Chemistry* (2025).
    [DOI: 10.1016/j.jiec.2024.11.004](https://doi.org/10.1016/j.jiec.2024.11.004).
23. <a id="ref-crafted-data"></a> **CRAFTED data release** — F. L. Oliveira et al., CRAFTED dataset,
    version 2.0.0 (2023). [Dataset DOI: 10.5281/zenodo.8190237](https://doi.org/10.5281/zenodo.8190237).
    Cite this separately from the CRAFTED paper when referring to the data files.
24. <a id="ref-nist"></a> **NIST adsorption database** — National Institute of Standards and
    Technology, [NIST Data Resources for Adsorption Science and Technology](https://adsorption.nist.gov/).
25. <a id="ref-dft-methods"></a> **DFT methods used for labels** — J. P. Perdew, K. Burke, and
    M. Ernzerhof, “Generalized Gradient Approximation Made Simple,” *Physical
    Review Letters* 77 (1996), 3865–3868,
    [DOI: 10.1103/PhysRevLett.77.3865](https://doi.org/10.1103/PhysRevLett.77.3865);
    S. Grimme et al., “A consistent and accurate ab initio parametrization of
    density functional dispersion correction (DFT-D) for the 94 elements
    H–Pu,” *The Journal of Chemical Physics* 132 (2010), 154104,
    [DOI: 10.1063/1.3382344](https://doi.org/10.1063/1.3382344).
26. <a id="ref-cp2k-cutoff"></a> **CP2K cutoff guidance** — CP2K Developers, [Cutoff and relative cutoff
    in CP2K/Quickstep](https://github.com/cp2k/cp2k/blob/master/docs/methods/dft/cutoff.md).
27. <a id="ref-martin-calvo"></a> **IRMOF-1/CO₂-N₂ mixture simulation** — A. Martín-Calvo, E. García-Pérez, J. M. Castillo, and S. Calero, “Molecular simulations for adsorption and separation of natural gas in IRMOF-1 and Cu-BTC metal-organic frameworks,” *Physical Chemistry Chemical Physics* 10 (2008), 7085–7091. [DOI: 10.1039/b807470d](https://doi.org/10.1039/b807470d). 
28. <a id="ref-phast-co2"></a> **PHAST CO₂ potential** — A. L. Mullen et al., “A Polarizable and Transferable PHAST CO₂ Potential for Materials Simulation,” *Journal of Chemical Theory and Computation* 9 (2013), 5421–5429. [DOI: 10.1021/ct400549q](https://doi.org/10.1021/ct400549q).
29. <a id="ref-babarao-jiang"></a> **MOF-5/CO₂ simulation** — R. Babarao and J. Jiang, “Molecular Screening of Metal–Organic Frameworks for CO₂ Storage,” *Langmuir* 24 (2008), 6270–6278. [DOI: 10.1021/la800369s](https://doi.org/10.1021/la800369s).
30. <a id="ref-wells-chaffee"></a> **MOF-5 Ewald simulation** — B. A. Wells and A. L. Chaffee, “Ewald Summation for Molecular Simulations,” *Journal of Chemical Theory and Computation* 11 (2015), 3684–3695. [DOI: 10.1021/acs.jctc.5b00093](https://doi.org/10.1021/acs.jctc.5b00093).
31. <a id="ref-boutin"></a> **MIL-53(Al)/CO₂ breathing and adsorption** — A. Boutin et al., “The Behavior of Flexible MIL-53(Al) upon CH₄ and CO₂ Adsorption,” *The Journal of Physical Chemistry C* 114 (2010), 22237–22244. [DOI: 10.1021/jp108710h](https://doi.org/10.1021/jp108710h).
32. <a id="ref-stracke-evans"></a> **MIL-53 simulations under gas environments** — K. Stracke and J. D. Evans, “Investigating the Temperature-Induced Expansion of MIL-53 under Different Gas Environments Using Molecular Simulations,” *The Journal of Physical Chemistry C* 129 (2025), 3226–3233. [DOI: 10.1021/acs.jpcc.4c06893](https://doi.org/10.1021/acs.jpcc.4c06893). 
33. <a id="ref-mil53-pressure-cp"></a> **Pressure-induced MIL-53(Al) closed-pore structure** — P. G. Yot, Z. Boudene, J. Macia, D. Granier, L. Vanduyfhuys, T. Verstraelen, V. Van Speybroeck, T. Devic, C. Serre, G. Férey, N. Stock, and G. Maurin, “Metal–organic frameworks as potential shock absorbers: the case of the highly flexible MIL-53(Al),” *Chemical Communications* 50 (2014), 9462–9464. [DOI: 10.1039/C4CC03853C](https://doi.org/10.1039/C4CC03853C). 
34. <a id="ref-neirynck"></a> **Anisotropic stress in flexible frameworks** — J. Neirynck, S. Geerinckx, and S. Rogge, “Challenges and best practices in modeling anisotropic stresses in soft polymorphic materials,” *ACS Physical Chemistry Au* 6 (2026), 356–366. [DOI: 10.1021/acsphyschemau.5c00141](https://doi.org/10.1021/acsphyschemau.5c00141).
35. <a id="ref-trappe"></a> **TraPPE CO₂ and mixture parameters** — J. J. Potoff and J. I. Siepmann, “Vapor–liquid equilibria of mixtures containing alkanes, carbon dioxide, and nitrogen,” *AIChE Journal* 47 (2001), 1676–1682. [DOI: 10.1002/aic.690470719](https://doi.org/10.1002/aic.690470719).
36. <a id="ref-mil53-water"></a> **MIL-53(Al)/water flexibility model** — A. Lamaire, J. Wieme, A. E. J. Hoffman, and V. Van Speybroeck, “Atomistic insight in the flexibility and heat transport properties of the stimuli-responsive metal–organic framework MIL-53(Al) for water-adsorption applications using molecular simulations,” *Faraday Discussions* 225 (2021), 301–323. [DOI: 10.1039/D0FD00025F](https://doi.org/10.1039/D0FD00025F). 
37. <a id="ref-peng-robinson"></a> **Peng–Robinson equation of state** — D.-Y. Peng and D. B. Robinson, “A New Two-Constant Equation of State,” *Industrial & Engineering Chemistry Fundamentals* 15 (1976), 59–64. [DOI: 10.1021/i160057a011](https://doi.org/10.1021/i160057a011).

´


