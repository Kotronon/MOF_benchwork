import sys
import numpy as np
import h5py as h5
from yaff import log
log.set_level(0)
from osmotic_mcmd.mcmd import MCMD
from molmod.units import kelvin, bar, kjmol, angstrom, femtosecond
from yaff import *
from mpi4py import MPI
from glob import glob

# Setup MPI
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
np.random.seed(666)
# Turn off logging for all processes, it can be turned on for one selected process later on
log.set_level(log.silent)
if rank==0: log.set_level(log.medium)

#Read input files #1 init_30.chk #2 CO2.chk #3 pars_mil_CO2.txt
system_file = sys.argv[1]
adsorbate_file= sys.argv[2]
ff_file = sys.argv[3]

#Setup parameters
T = 300* kelvin
P = 1* bar
MD_trial_fraction = 0.001
rcut = 15 * angstrom

#Calculate fugacity and chemical potential
from yaff.pes.eos import PREOS
eos = PREOS.from_name('carbondioxide')
fugacity = eos.calculate_fugacity(T,P)
mu = eos.calculate_mu(T,P)

mcmd = MCMD(system_file, adsorbate_file, ff_file, T, P, fugacity, MD_trial_fraction, rcut, write_h5s = True, write_traj = True, barostat = True, vol_constraint = True, MDsteps = 400, contact_distance = 3.6)#contact distance in Bohr
mcmd.run_GCMC(100000, 1000)
