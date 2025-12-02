"""
Script to wrap a trajectory around a selected group of atoms using MDAnalysis.
"""


import sys
import os

import MDAnalysis as mda
import MDAnalysis.transformations as trans


def wrap_trajectory(top, traj, center_selection_str):
    """
    Wrap a trajectory around the atoms selected.

    Args:
        top (str): Path to the topology file.
        traj (str): Path to the trajectory file.
        center_selection_str (str): Atom selection string for centering.
    """
    # Build the output file path.
    traj = os.path.realpath(traj)
    output_path = traj.replace('.dcd', '_wrapped.xtc')

    # Load files.
    u = mda.Universe(top, traj)

    # Selections.
    all_atoms = u.select_atoms('all')
    center_selection = u.select_atoms(center_selection_str)

    # Applying centering and wrapping to the system.
    transforms = [trans.unwrap(all_atoms),
                  trans.center_in_box(center_selection),
                  trans.wrap(all_atoms,compound='fragments')]
    u.trajectory.add_transformations(*transforms)

    # Writing the trajectory.
    with mda.Writer(output_path, all_atoms.n_atoms) as W:
        for ts in u.trajectory:
            W.write(all_atoms)
    print(f"[*] Wrapped trajectory saved to: {output_path}")


if __name__ == "__main__":
    topology = sys.argv[1]
    trajectory = sys.argv[2]

    wrap_trajectory(topology, trajectory, "protein")
