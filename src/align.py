"""
Module to align MD simulations of GPCRs to their TM residues.
It performs checks to ensure the BW annotation is correct and that
the protein is centered in the box.

Output is saved in the same folder as the input trajectory, with
the suffix '_tm_aligned.xtc'.

Example run:

python align.py structure.pdb structure.psf wrapped_aligned_x1.xtc P gpr32_human
"""


import os
import sys
import requests

import numpy as np
import MDAnalysis as mda
import MDAnalysis.analysis.align as align


def request_residues_list(name: str) -> dict:
    """
    Request residue list information from GPCRdb for a given receptor or PDB.
    Args:
        name (str): Receptor name or PDB ID.
    Returns:
        dict: Dictionary with residue information.
    """
    name = name.lower()
    url = f"https://gpcrdb.org/services/residues/extended/{name}/"
    response = requests.get(url)
    if response.status_code != 200:
        return None

    residues = response.json()
    return residues


def get_segments(gpcrdb_json: dict) -> dict:
    """
    Extract segment information from GPCRdb JSON response.
    Args:
        gpcrdb_json (dict): JSON response from GPCRdb.
    Returns:
        dict: Dictionary with residue segments.
    """
    segments = {}

    for residue in gpcrdb_json:
        protein_segment = residue["protein_segment"].lower()

        # Put residue in specific segment.
        segments.setdefault(protein_segment, [])
        segments[protein_segment].append(residue["sequence_number"])

        # Also put residue in combined segment.
        combined_segment = None
        if protein_segment.startswith("tm"):
            combined_segment = "all_tm"
        elif protein_segment.startswith("ecl"):
            combined_segment = "all_ecl"
        elif protein_segment.startswith("icl"):
            combined_segment = "all_icl"

        if combined_segment:
            segments.setdefault(combined_segment, [])
            segments[combined_segment].append(residue["sequence_number"])

    return segments


def get_numbering(gpcrdb_json: dict) -> dict:
    """
    Extract residues numbering from GPCRdb JSON response.
    Args:
        gpcrdb_json (dict): JSON response from GPCRdb.
    Returns:
        dict: Dictionary with residue numbering for each segment.
    """
    numbering = {}

    for residue in gpcrdb_json:
        sequence_number = residue["sequence_number"]
        amino_acid = residue["amino_acid"].lower()
        generic_number = residue.get("display_generic_number", None)
        # Skip residues without BW notation
        if not generic_number:
            continue 
        bw = generic_number.split("x")[0]
        numbering[bw] = (sequence_number, amino_acid)

    return numbering


def is_bw_annotation_correct(u_pdb: mda.Universe, chain: str, numbering: dict) -> bool:
    """
    Verify Ballesteros-Weinstein (BW) annotations by comparing annotated
    amino acids with residue names in the PDB for key positions.
    Args:
        u_pdb (mda.Universe): MDAnalysis universe of the PDB structure.
        chain (str): Chain identifier.
        numbering (dict): Dictionary with residue numbering from GPCRdb.
    Returns:
        bool: True if the annotation is correct, False otherwise.
    """
    AA_1_TO_3 = {
        'C': 'CYS', 'D': 'ASP', 'S': 'SER', 'Q': 'GLN', 'K': 'LYS',
        'I': 'ILE', 'P': 'PRO', 'T': 'THR', 'F': 'PHE', 'N': 'ASN',
        'G': 'GLY', 'H': 'HIS', 'L': 'LEU', 'R': 'ARG', 'W': 'TRP',
        'A': 'ALA', 'V': 'VAL', 'E': 'GLU', 'Y': 'TYR', 'M': 'MET'
    }

    chain = chain.upper()

    # Build the list of BW positions to check: x.49, x.50, x.51 for helices 1-7
    bws = [f"{h}.{pos}" for h in range(1, 8) for pos in (49, 50, 51)]

    missing = 0
    for bw in bws:
        entry = numbering.get(bw)
        if not entry:
            missing += 1
            print(f"Missing annotation for {bw}")
            continue

        resid, resname = entry
        annotated_resname = AA_1_TO_3.get(resname.upper())

        sel = f"protein and chainID {chain} and name CA and resid {resid}"
        ca = u_pdb.select_atoms(sel)
        if len(ca) == 0:
            missing += 1
            print(f"Missing CA for {bw}")
            continue

        structure_resname = ca[0].resname
        if structure_resname in ("HSD", "HSP", "HSE"):
            structure_resname = "HIS"

        if annotated_resname.lower() != structure_resname.lower():
            print(f"Mismatch at {bw}: {annotated_resname} != {structure_resname}")
            return False

    # If too many positions are missing, consider annotation incorrect
    if missing > 2:
        print(f"Too many missing positions: {missing}")
        return False

    return True


def is_protein_centered(u_sim: mda.Universe) -> bool:
    """
    Use MDAnalysis to take the center of coordinates of the protein and also
    of the whole system and compare them. If they are similar enough, then the
    protein is centered Check per frame.
    Args:
        u_sim (mda.Universe): MDAnalysis universe of the simulation.
    Returns:
        bool: True if the protein is centered, False otherwise.
    """
    protein = u_sim.select_atoms('protein')
    all_atoms = u_sim.select_atoms('all')

    protein_centers = []
    all_centers = []

    for ts in u_sim.trajectory: 
        protein_centers.append(protein.center_of_mass())
        all_centers.append(all_atoms.center_of_mass())

    protein_centers = np.array(protein_centers)
    all_centers = np.array(all_centers)

    # Compute the distance between protein and all atom centers
    distances = np.linalg.norm(protein_centers - all_centers, axis=1)

    # If the distance between centers is less than a threshold, consider it centered
    threshold = 5.0  # Angstroms
    return np.all(distances < threshold)


def align_sim_to_tm(u_sim: mda.Universe, u_pdb: mda.Universe, chain: str, segments: dict):
    """
    Align the simulation to the TM residues of the PDB.
    Args:
        u_sim (mda.Universe): MDAnalysis universe of the simulation.
        u_pdb (mda.Universe): MDAnalysis universe of the PDB structure.
        chain (str): Chain identifier.
        segments (dict): Dictionary with residue segments from GPCRdb.
    """
    # 1. Open the PDB, select the TM CA atoms and get their indices.
    tm_resids = segments["all_tm"]
    sel_str = f"chainID {chain} and name CA and resid " + " ".join(map(str, tm_resids))
    pdb_tm_atoms = u_pdb.select_atoms(sel_str)
    pdb_tm_indices = list(map(str, pdb_tm_atoms.indices))

    results_alignment = align.AlignTraj(
        u_sim,    # This is a trajectory
        u_pdb,    # This is not a trajectory, is a pdb or frame
        select="index " + " ".join(pdb_tm_indices),
        match_atoms=False, # If true, fails because of atom weights missmatch.
        in_memory=True
    ).run()


def save_trajectory(u_sim: mda.Universe, traj_path: str):
    """
    Save the aligned trajectory to a new file.
    Args:
        u_sim (mda.Universe): MDAnalysis universe of the simulation.
        traj_path (str): Original trajectory path.
    """
    traj_path = os.path.realpath(traj_path)
    output_path = traj_path.replace('.xtc', '_tmaligned.xtc')
    with mda.Writer(output_path, u_sim.atoms.n_atoms) as W:
        for ts in u_sim.trajectory:
            W.write(u_sim.atoms)


if __name__ == "__main__":
    pdb_path = sys.argv[1]
    psf_path = sys.argv[2]
    traj_path = sys.argv[3]
    chain = sys.argv[4]
    protein_name = sys.argv[5]

    # Request residue list.
    residue_list = request_residues_list(protein_name)
    numbering = get_numbering(residue_list)
    segments = get_segments(residue_list)

    # Load simulation universe and PDB.
    u_sim = mda.Universe(psf_path, traj_path)
    u_pdb = mda.Universe(pdb_path)

    # Perform checks.
    if not is_bw_annotation_correct(u_pdb, chain, numbering):
        print(f'[ERROR] BW annotation seems incorrect for {protein_name}.')
        sys.exit(1)

    if not is_protein_centered(u_sim):
        print(f'[ERROR] Protein is not centered.')
        sys.exit(1)

    # Align simulation to TM residues.
    align_sim_to_tm(u_sim, u_pdb, chain, segments)

    # Save aligned trajectory
    save_trajectory(u_sim, traj_path)
