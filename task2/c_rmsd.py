import numpy as np
import math

def parse_ca_atoms(filepath, start_res=50, end_res=99, chain='A'):
    """
    Manually parse a PDB file to extract Alpha Carbon (CA) coordinates 
    without using external libraries.
    """
    coords = []
    with open(filepath, 'r') as f:
        for line in f:
            # Look only at ATOM records
            if line.startswith('ATOM'):
                atom_name = line[12:16].strip()
                res_seq = int(line[22:26].strip())
                chain_id = line[21].strip()
                alt_loc = line[16].strip()
                
                # Filter for CA atoms, specific chain, and residue range
                # Ignore alternate locations (alt_loc) other than empty or 'A'
                if (atom_name == 'CA' and 
                    chain_id == chain and 
                    start_res <= res_seq <= end_res and 
                    alt_loc in ['', 'A']):
                    
                    # PDB standard columns for X, Y, Z
                    x = float(line[30:38].strip())
                    y = float(line[38:46].strip())
                    z = float(line[46:54].strip())
                    coords.append([x, y, z])
                    
    return np.array(coords)

def compute_kabsch_rmsd(P, Q):
    """
    Computes the optimal translation and rotation to align P onto Q,
    then returns the c-RMSD.
    """
    assert len(P) == len(Q), "Sequences must have the same number of atoms"
    N = len(P)
    
    # 1. Compute optimal translation (Centroids)
    centroid_P = np.mean(P, axis=0)
    centroid_Q = np.mean(Q, axis=0)
    
    P_centered = P - centroid_P
    Q_centered = Q - centroid_Q
    
    # 2. Compute covariance matrix H
    H = np.dot(P_centered.T, Q_centered)
    
    # 3. Singular Value Decomposition (SVD)
    U, S, Vt = np.linalg.svd(H)
    
    # 4. Compute optimal rotation matrix R
    # Validate determinant to prevent reflection
    d = np.sign(np.linalg.det(np.dot(Vt.T, U.T)))
    
    I = np.eye(3)
    if d < 0:
        I[2, 2] = -1
        
    R = np.dot(np.dot(Vt.T, I), U.T)
    
    # 5. Apply rotation to P_centered
    P_aligned = np.dot(P_centered, R)
    
    # 6. Compute c-RMSD
    diff = P_aligned - Q_centered
    rmsd = np.sqrt(np.sum(diff**2) / N)
    
    return rmsd

if __name__ == "__main__":
    file_6lu7 = "6LU7.pdb"
    file_2amd = "2AMD.pdb"
    
    # Extract coordinates for Residues 50 to 99
    coords_6lu7 = parse_ca_atoms(file_6lu7, start_res=50, end_res=99, chain='A')
    coords_2amd = parse_ca_atoms(file_2amd, start_res=50, end_res=99, chain='A')
    
    output_lines = []
    output_lines.append(f"Extracted {len(coords_6lu7)} CA atoms from 6LU7.")
    output_lines.append(f"Extracted {len(coords_2amd)} CA atoms from 2AMD.")
    
    # Use the 50 corresponding Ca atoms to compute the optimal alignment
    if len(coords_6lu7) == 50 and len(coords_2amd) == 50:
        c_rmsd = compute_kabsch_rmsd(coords_6lu7, coords_2amd)
        output_lines.append(f"\nOptimal c-RMSD for residues 50-99: {c_rmsd:.4f} Angstroms")
    else:
        output_lines.append("Error: Did not extract exactly 50 atoms. Check PDB files or chain IDs.")
        
    # Print to console
    for line in output_lines:
        print(line)
        
    # Write to text file
    with open("task2a_results.txt", "w") as f:
        f.write("\n".join(output_lines) + "\n")
        
    print("\n[SUCCESS] Results successfully saved to task2a_results.txt")