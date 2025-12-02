#~~~ Imports ~~~#
import os
import sys
import pickle

from openmm.app import *
from openmm import *
import openmm.unit as u
from openmm import *


#~~~ Arguments ~~~# 
prod_steps = 250000000 # 1000 ns
save_every = 50000     # Save every 0.2 ns
log_every = 5000       # Log every 0.01 ns
#prod_steps = 2500000
#save_every = 50000
#log_every  = 5000

input_path = os.path.realpath(sys.argv[1])
output_path = os.path.realpath(sys.argv[1])
toppar_path = os.path.realpath(sys.argv[2])
replicate_number = str(sys.argv[3])
# "start" if we start from equilibration output
# "continue" if we continue a production
if sys.argv[4].lower() == "start":
    is_start = True
else:
    is_start = False
gpu_num = sys.argv[5]

#~~~ Paths settings ~~~#
# Inputs
psf_path           = os.path.join(input_path, "structure.psf")
equil_boxsize_path = os.path.join(input_path, "equil_boxsize.csv")
equil_coord_path   = os.path.join(input_path, "equil_coord.pickle")

# Outputs
if not os.path.isdir(output_path):
    os.mkdir(output_path)
prod_dcd_path      = os.path.join(output_path, f'prod_traj_x{replicate_number}.dcd')
prod_log_path      = os.path.join(output_path, f'production_fragment_x{replicate_number}.log')
prod_pdb_path      = os.path.join(output_path, f'continue_prod_x{replicate_number}.pdb')
prod_vel_path      = os.path.join(output_path, f'continue_prod_x{replicate_number}_vel.pickle')
prod_coord_path    = os.path.join(output_path, f'continue_prod_x{replicate_number}_coor.pickle')


#~~~ Functions ~~~#
def extract_boxsize(equil_boxsize_path : str) -> list:
    """
    Extract x,y,z size for the system box equilibration's output: equil_boxsize.csv
    """
    with open(equil_boxsize_path, "r") as fh:
        for line in fh:
            line = line.strip()
            columns = line.split(",")
            return [ u.Quantity(float(columns[0]), u.angstrom),
                     u.Quantity(float(columns[1]), u.angstrom),
                     u.Quantity(float(columns[2]), u.angstrom) ]


def read_velocities(prod_vel_path : str) -> list:
    """
    Reads the velocities from a pickle file.
    """
    with open(prod_vel_path, 'rb') as prod_vel_fh:
        vel_vector = pickle.load(prod_vel_fh)
    return vel_vector


def read_coordinates(prod_coord_path : str) -> list:
    """
    Reads the coordinates from a pickle file.
    """
    with open(prod_coord_path, 'rb') as prod_coord_fh:
        coords = pickle.load(prod_coord_fh)
    return coords


def write_velocities(simulation : Simulation, prod_vel_path : str) -> None:
    """
    Writes the velocities to a pickle file.
    """
    vel_vector = simulation.context.getState(getVelocities=True).getVelocities();
    with open(prod_vel_path, 'wb') as prod_vel_fh:
        pickle.dump(vel_vector, prod_vel_fh)


def write_coordinates(simulation : Simulation, prod_coord_path : str) -> None:
    """
    Writes the coordinates to a pickle file.
    """
    coords = simulation.context.getState(getPositions=True).getPositions();
    with open(prod_coord_path, 'wb') as prod_coord_fh:
        pickle.dump(coords, prod_coord_fh)


#~~~ Main ~~~#
# Loading files
psf = CharmmPsfFile(psf_path)

toppar_list = []
for file in os.listdir(toppar_path):
    toppar_list.append(os.path.join(toppar_path, file))
params = CharmmParameterSet(*toppar_list)


# Setup
psf.setBox(*extract_boxsize(equil_boxsize_path))

system = psf.createSystem(params, nonbondedMethod=PME,
                          nonbondedCutoff=9*u.angstroms,
                          switchDistance=7.5*u.angstroms,
                          constraints=AllBonds,  #   v
                          hydrogenMass=4*u.amu,  # Ref[1]
                          rigidWater=True)       #   ^

integrator = LangevinIntegrator(310*u.kelvin,
                                0.1/u.picoseconds,
                                4*u.femtoseconds)


# GPU selection
platform = Platform.getPlatform('CUDA')
properties = {'DeviceIndex': gpu_num, 'Precision': 'mixed'}

# Building the simulation
simulation = Simulation(psf.topology, system, integrator, platform, properties)

if is_start:
    simulation.context.setPositions(read_coordinates(equil_coord_path))
    simulation.context.setVelocitiesToTemperature(310*u.kelvin)
else:
    simulation.context.setPositions(read_coordinates(prod_coord_path))
    simulation.context.setVelocities(read_velocities(prod_vel_path))

simulation.reporters.append(DCDReporter(prod_dcd_path, save_every,
                                        enforcePeriodicBox=False,
                                        append= not is_start))

simulation.reporters.append(StateDataReporter(
    prod_log_path, log_every, step=True, time=True, potentialEnergy=True,
    kineticEnergy=True, totalEnergy=True, temperature=True, volume=True,
    density=True, progress=True, remainingTime=True, speed=True,
    elapsedTime=True, separator=';', totalSteps=prod_steps))

# Running the simulation
simulation.step(prod_steps)

# Save state for continuation
write_velocities(simulation, prod_vel_path)
write_coordinates(simulation, prod_coord_path)

# Save final PDB (just for quick checks)
PDBFile.writeFile(simulation.topology,
                  simulation.context.getState(getPositions=True).getPositions(),
                  open(prod_pdb_path, 'w'))

#~~~ References ~~~#
'''
[1] https://github.com/giorginolab/miniomm/blob/master/miniomm/miniomm.py
'''
