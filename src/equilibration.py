#~~~ Imports ~~~#
import os
import sys
import pickle

import mdtraj as md
from openmm.app import *
from openmm import *
import openmm.unit as u
from openmm import *


#~~~ Arguments ~~~# 
input_path = os.path.realpath(sys.argv[1])
output_path = os.path.realpath(sys.argv[1])
toppar_path = os.path.realpath(sys.argv[2]) # Parameter files directory.
gpu_num = sys.argv[3]

equil_steps = 20000000 # 40 ns
save_every = 25000     # Save every 0.05 ns
log_every = 5000       # Log every 0.01 ns

restraint_force = 1.0 # kcal / mol / A^2
restraint_selection = "backbone or (water and chainid 1)" # chainid 1 is internal waters


#~~~ Paths settings ~~~#
# Inputs
psf_path = os.path.join(input_path, "structure.psf")
pdb_path = os.path.join(input_path, "structure.pdb")
acemd3_input_path = os.path.join(input_path, "input")

# Outputs
if not os.path.isdir(output_path):
    os.mkdir(output_path)
equil_boxsize_path = os.path.join(output_path, "equil_boxsize.csv")
equil_dcd_path = os.path.join(output_path, "equil.dcd")
equil_coord_path = os.path.join(output_path, "equil_coord.pickle")
equil_log_path = os.path.join(output_path, "equilibration.log")


#~~~ Functions ~~~#
def extract_boxsize(acemd3_input_path : str) -> list:
    """
    Extract x,y,z size for the system box from the building pipeline's input file
    """
    with open(acemd3_input_path, "r") as fh:
        for line in fh:
            if line.startswith("boxsize"):
                line = line.strip()
                columns = line.split()
                return [ u.Quantity(float(columns[1]), u.angstrom),
                         u.Quantity(float(columns[2]), u.angstrom),
                         u.Quantity(float(columns[3]), u.angstrom) ]


def add_atom_restraints(system : System, pdb : PDBFile, pdb_path : str) -> None:
    """
    Adds atom harmonic restraints to the protein backbone atoms. 
    """
    restraint = CustomExternalForce('k*periodicdistance(x, y, z, x0, y0, z0)^2')
    system.addForce(restraint)
    restraint.addGlobalParameter('k', restraint_force*u.kilocalories_per_mole/(u.angstrom**2))
    restraint.addPerParticleParameter('x0')
    restraint.addPerParticleParameter('y0')
    restraint.addPerParticleParameter('z0')

    mdtraj_pdb = md.load(pdb_path)
    selection_list = mdtraj_pdb.topology.select(restraint_selection)

    for atom in pdb.topology.atoms():
        if atom.index in selection_list:
#        if atom.name == "CA":
            restraint.addParticle(atom.index, pdb.positions[atom.index])


def write_boxsize(simulation : Simulation, equil_boxsize_path : str) -> None:
    """
    Writes the box size x,y,z to a file.
    """
    periodic_box_vector = simulation.context.getState(getParameters=True).getPeriodicBoxVectors()
    x_size = periodic_box_vector[0][0].value_in_unit(u.angstrom)
    y_size = periodic_box_vector[1][1].value_in_unit(u.angstrom)
    z_size = periodic_box_vector[2][2].value_in_unit(u.angstrom)
    
    with open(equil_boxsize_path, "w") as fh:
        print(f'{x_size},{y_size},{z_size}', file=fh)


def write_coordinates(simulation : Simulation, equil_coord_path : str) -> None:
    """
    Writes the coordinates of the system to a file.
    """
    coords = simulation.context.getState(getPositions=True).getPositions();
    with open(equil_coord_path, 'wb') as equil_coord_fh:
        pickle.dump(coords, equil_coord_fh)


#~~~ Main ~~~#
# Loading files
psf = CharmmPsfFile(psf_path)
pdb = PDBFile(pdb_path)

toppar_list = []
for file in os.listdir(toppar_path):
    toppar_list.append(os.path.join(toppar_path, file))
params = CharmmParameterSet(*toppar_list)


# Setup
psf.setBox(*extract_boxsize(acemd3_input_path))

system = psf.createSystem(params, nonbondedMethod=PME,
                          nonbondedCutoff=9*u.angstroms,
                          switchDistance=7.5*u.angstroms,
                          constraints = HBonds,
                          rigidWater = True)

add_atom_restraints(system, pdb, pdb_path)

system.addForce(MonteCarloMembraneBarostat(1.01325*u.bar, 0, 310*u.kelvin, # Ref[1]
                                           MonteCarloMembraneBarostat.XYIsotropic,
                                           MonteCarloMembraneBarostat.ZFree ))
integrator = LangevinIntegrator(310*u.kelvin,
                                0.1/u.picoseconds,
                                2*u.femtoseconds)


# GPU selection
platform = Platform.getPlatform('CUDA')
properties = {'DeviceIndex': gpu_num, 'Precision': 'mixed'}

# Building the simulation
simulation = Simulation(psf.topology, system, integrator, platform, properties)
simulation.context.setPositions(pdb.positions)
simulation.minimizeEnergy(maxIterations=5000)
simulation.reporters.append(DCDReporter(equil_dcd_path, save_every, enforcePeriodicBox=False))

simulation.reporters.append(StateDataReporter(
    equil_log_path, log_every, step=True, time=True, potentialEnergy=True,
    kineticEnergy=True, totalEnergy=True, temperature=True, volume=True,
    density=True, progress=True, remainingTime=True, speed=True,
    elapsedTime=True, separator=';', totalSteps=equil_steps))


# Running the simulation
for percentage_sim in range(0, 100):
    if percentage_sim >= 50 and percentage_sim <= 75:
        restraint_updated = ((100-percentage_sim) - 25)/(75-50) * restraint_force
        simulation.context.setParameter('k', restraint_updated)
    elif percentage_sim > 75:
        simulation.context.setParameter('k', 0)
        
    simulation.step(int(equil_steps/100))

write_boxsize(simulation, equil_boxsize_path)
write_coordinates(simulation, equil_coord_path)

#~~~ References ~~~#
"""
[1] surfaceTension from http://docs.openmm.org/latest/userguide/application/02_running_sims.html?highlight=surface
"""

