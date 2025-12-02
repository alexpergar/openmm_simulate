# openmm_simulate — Simulation workflow (local)

This repository contains scripts to run equilibration, production, wrapping and alignment of a GPCR protein system using OpenMM. The scripts are intended for local execution (no scheduler). To run on a cluster with Slurm, wrap the commands in Slurm job scripts.

## Prerequisites

- Python, OpenMM, MDAnalysis and MDtraj.
- Topology/parameter files (toppar), PSF/PDB inputs for the system and box size for the system.

Activate the conda environment:

```bash
eval "$(/opt/miniconda3/bin/conda shell.bash hook)"
conda activate openmm
```

## Directory layout (example)

Assumes a project layout like:

- proteins/P46089_inactive/
  - equilibration/
    - structure.psf
    - structure.pdb
    - box_coordinates.txt (input)
  - production/
    - empty

## Equilibration

Run equilibration from the system folder (example):

```bash
nohup python equilibration.py proteins/P46089_inactive/equilibration/ common/toppar/ 1 > p46089.log &
```

Expected outputs in the equilibration folder:

- equil_boxsize.csv — box dimensions after equilibration
- equil.dcd — equilibration trajectory
- equil_coord.pickle — atom coordinates (pickle for precision)
- equilibration.log — equilibration log

## Prepare production

Create a production directory and copy required files from equilibration:

```bash
mkdir -p proteins/P46089_inactive/production
cp proteins/P46089_inactive/equilibration/structure.psf \
     proteins/P46089_inactive/equilibration/equil_boxsize.csv \
     proteins/P46089_inactive/equilibration/equil_coord.pickle \
     proteins/P46089_inactive/production/
```

Run production (parallel runs with different replica IDs):

```bash
nohup python production.py proteins/P46089_inactive/production/ common/toppar/ 1 "start" 0 >> p46089.log &
nohup python production.py proteins/P46089_inactive/production/ common/toppar/ 2 "start" 1 >> p46089.log &
nohup python production.py proteins/P46089_inactive/production/ common/toppar/ 3 "start" 2 >> p46089.log &
```

Adjust replica IDs and offsets as needed.

## Wrapping trajectories

Wrap trajectories to restore periodic images:

```bash
nohup python wrap.py proteins/P46089_inactive/production/structure.psf \
        proteins/P46089_inactive/production/prod_traj_x1.dcd &
nohup python wrap.py proteins/P46089_inactive/production/structure.psf \
        proteins/P46089_inactive/production/prod_traj_x2.dcd &
nohup python wrap.py proteins/P46089_inactive/production/structure.psf \
        proteins/P46089_inactive/production/prod_traj_x3.dcd &
```

Wrapped outputs are typically written next to the input trajectories (e.g., prod_traj_x1_wrapped.xtc).

## Alignment

Align wrapped trajectories to a reference structure:

```bash
nohup python src/align.py \
        proteins/P46089_inactive/equilibration/structure.pdb \
        proteins/P46089_inactive/production/structure.psf \
        proteins/P46089_inactive/production/prod_traj_x1_wrapped.xtc A gpr3_human &
nohup python src/align.py \
        proteins/P46089_inactive/equilibration/structure.pdb \
        proteins/P46089_inactive/production/structure.psf \
        proteins/P46089_inactive/production/prod_traj_x2_wrapped.xtc A gpr3_human &
nohup python src/align.py \
        proteins/P46089_inactive/equilibration/structure.pdb \
        proteins/P46089_inactive/production/structure.psf \
        proteins/P46089_inactive/production/prod_traj_x3_wrapped.xtc A gpr3_human &
```

## Notes

- Redirect logs (nohup/out) to monitor long runs.
- Use unique output prefixes for parallel runs to avoid collisions.
- To run under Slurm, place the same commands in a job script and submit with sbatch.

For additional details, inspect individual scripts (equilibration.py, production.py, wrap.py, src/align.py) and the example directories.
