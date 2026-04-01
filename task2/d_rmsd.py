import numpy as np
import math

def parse_ca_atoms(filepath, start_res=50, end_res=99, chain='A'):
    """Parses a PDB file to extract CA coordinates."""
    coords = []
    with open(filepath, 'r') as f:
        for line in f:
            if line.startswith('ATOM'):
                atom_name = line[12:16].strip()
                res_seq = int(line[22:26].strip())
                chain_id = line[21].strip()
                alt_loc = line[16].strip()
                
                if (atom_name == 'CA' and chain_id == chain and 
                    start_res <= res_seq <= end_res and alt_loc in ['', 'A']):
                    x = float(line[30:38].strip())
                    y = float(line[38:46].strip())
                    z = float(line[46:54].strip())
                    coords.append([x, y, z])
    return np.array(coords)

def compute_pairwise_distances(coords):
    """
    Computes all unique pairwise distances for a set of coordinates.
    Only calculates the upper triangle of the distance matrix to avoid duplicates.
    """
    N = len(coords)
    distances = []
    
    for i in range(N):
        for j in range(i + 1, N):
            # Euclidean distance between atom i and atom j
            dist = np.linalg.norm(coords[i] - coords[j])
            distances.append(dist)
            
    return np.array(distances)

def compute_exact_d_rmsd(coords1, coords2):
    """Computes the d-RMSD between two sets of coordinates."""
    dist1 = compute_pairwise_distances(coords1)
    dist2 = compute_pairwise_distances(coords2)
    
    # The number of pairwise distances (M)
    M = len(dist1)
    
    # d-RMSD formula
    diff = dist1 - dist2
    d_rmsd = np.sqrt(np.sum(diff**2) / M)
    
    return d_rmsd, M

if __name__ == "__main__":
    file_6lu7 = "6LU7.pdb"
    file_2amd = "2AMD.pdb"
    
    coords_6lu7 = parse_ca_atoms(file_6lu7, start_res=50, end_res=99, chain='A')
    coords_2amd = parse_ca_atoms(file_2amd, start_res=50, end_res=99, chain='A')
    
    output_lines = []
    
    if len(coords_6lu7) == 50 and len(coords_2amd) == 50:
        d_rmsd, num_distances = compute_exact_d_rmsd(coords_6lu7, coords_2amd)
        output_lines.append(f"Number of all pairwise Ca distances: {num_distances}")
        output_lines.append(f"Exact d-RMSD for residues 50-99: {d_rmsd:.4f} Angstroms")
    else:
        output_lines.append("Error: Did not extract exactly 50 atoms. Check PDB files.")
        
    # Print to console
    for line in output_lines:
        print(line)
        
    # Write to text file
    with open("task2b_results.txt", "w") as f:
        f.write("\n".join(output_lines) + "\n")
        
    print("\n[SUCCESS] Results successfully saved to task2b_results.txt")