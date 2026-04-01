import numpy as np

def parse_ca_atoms(filepath, start_res=50, end_res=99, chain='A'):
    """Parses PDB file to extract CA coordinates."""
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

def compute_aligned_pairwise_distances(coords1, coords2):
    """
    Computes pairwise distances for both sets of coordinates.
    Returns two aligned 1D arrays so the exact same atom pairs can be compared.
    """
    N = len(coords1)
    dist1 = []
    dist2 = []
    
    for i in range(N):
        for j in range(i + 1, N):
            dist1.append(np.linalg.norm(coords1[i] - coords1[j]))
            dist2.append(np.linalg.norm(coords2[i] - coords2[j]))
            
    return np.array(dist1), np.array(dist2)

def compute_approx_d_rmsd(dist1, dist2, indices):
    """Computes d-RMSD for a specific subset of distance indices."""
    subset_diff = dist1[indices] - dist2[indices]
    return np.sqrt(np.sum(subset_diff**2) / len(indices))

if __name__ == "__main__":
    file_6lu7 = "6LU7.pdb"
    file_2amd = "2AMD.pdb"
    
    # 1. Parse coordinates
    coords_6lu7 = parse_ca_atoms(file_6lu7, start_res=50, end_res=99, chain='A')
    coords_2amd = parse_ca_atoms(file_2amd, start_res=50, end_res=99, chain='A')
    
    output_lines = []
    
    if len(coords_6lu7) == 50 and len(coords_2amd) == 50:
        # 2. Get the full aligned distance arrays (1225 distances each)
        dist1, dist2 = compute_aligned_pairwise_distances(coords_6lu7, coords_2amd)
        
        # Calculate Exact for comparison
        exact_d_rmsd = compute_approx_d_rmsd(dist1, dist2, np.arange(len(dist1)))
        output_lines.append(f"--- EXACT d-RMSD ---")
        output_lines.append(f"Exact d-RMSD (1225 pairs): {exact_d_rmsd:.4f} Angstroms\n")
        
        subsets = [500, 200, 100]
        
        # 3. Approximate using the SHORTEST distances
        # We find the shortest distances relative to the first protein (6LU7)
        sorted_indices = np.argsort(dist1)
        
        output_lines.append(f"--- APPROXIMATION: SHORTEST DISTANCES ---")
        for k in subsets:
            idx_shortest = sorted_indices[:k]
            approx_rmsd = compute_approx_d_rmsd(dist1, dist2, idx_shortest)
            output_lines.append(f"Shortest {k} distances d-RMSD: {approx_rmsd:.4f} Angstroms")
            
        output_lines.append("")
            
        # 4. Approximate using RANDOMLY SELECTED distances
        # Set a random seed for reproducibility the report
        np.random.seed(42)
        
        output_lines.append(f"--- APPROXIMATION: RANDOM DISTANCES ---")
        for k in subsets:
            idx_random = np.random.choice(len(dist1), k, replace=False)
            approx_rmsd = compute_approx_d_rmsd(dist1, dist2, idx_random)
            output_lines.append(f"Random {k} distances d-RMSD:   {approx_rmsd:.4f} Angstroms")

    else:
        output_lines.append("Error: Did not extract exactly 50 atoms. Check PDB files.")
        
    # Print to console
    for line in output_lines:
        print(line)
        
    # Write to text file
    with open("task2c_results.txt", "w") as f:
        f.write("\n".join(output_lines) + "\n")
        
    print("\n[SUCCESS] Results successfully saved to task2c_results.txt")