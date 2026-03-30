import sys
import math
import pandas as pd
from itertools import combinations
from qiskit.circuit import QuantumCircuit
from qiskit.converters import circuit_to_dag
from collections import defaultdict

# --- NAPS Syntax Constants ---
NAPS_PREFIX = "#pragma NAPS"

def analyze_circuit(circuit: QuantumCircuit):
    """
    Performs Step 1: Pre-computation and Analysis.
    Generates Time-Series table with 'C' and 'A', then the Right-Filled table.
    """
    num_qubits = circuit.num_qubits
    qubit_pairs = sorted(list(combinations(range(num_qubits), 2)))
    
    dag = circuit_to_dag(circuit)
    layers = list(dag.layers())
    depth = len(layers)

    # 1. Generate Time-Series Table with 'C' and 'A'
    columns = [f"T{i+1}" for i in range(depth)]
    time_series_df = pd.DataFrame('0', index=pd.MultiIndex.from_tuples(qubit_pairs), columns=columns)

    for i, layer in enumerate(layers):
        time_col = f"T{i+1}"
        op_nodes = layer['graph'].op_nodes()
        gates_in_layer = []
        for op_node in op_nodes:
            if op_node.op.name == 'cz':
                q_indices = sorted([circuit.qubits.index(q) for q in op_node.qargs])
                pair = tuple(q_indices)
                time_series_df.loc[pair, time_col] = 'C'
                gates_in_layer.append(q_indices)
        
        # Update for "Apart" (A) interactions
        for g_idx1 in range(len(gates_in_layer)):
            for g_idx2 in range(g_idx1 + 1, len(gates_in_layer)):
                for q1 in gates_in_layer[g_idx1]:
                    for q2 in gates_in_layer[g_idx2]:
                        pair = tuple(sorted((q1, q2)))
                        if time_series_df.loc[pair, time_col] == '0':
                            time_series_df.loc[pair, time_col] = 'A'

    # 2. Generate Right-Filled Time-Series Table with Distance
    filled_df = time_series_df.copy()
    for idx in filled_df.index:
        last_sym, last_pos = None, None
        for i, col in enumerate(reversed(filled_df.columns)):
            pos = depth - i
            val = filled_df.at[idx, col]
            if val != '0':
                last_sym, last_pos = val, pos
                filled_df.at[idx, col] = f"{val}0"
            else:
                if last_sym is not None:
                    dist = last_pos - pos
                    filled_df.at[idx, col] = f"{last_sym}{dist}"

    # 3. Calculate Centrality Scores
    qubit_degree = defaultdict(int)
    for q_idx in range(num_qubits): qubit_degree[q_idx] = 0
    for pair in qubit_pairs:
        interactions = (time_series_df.loc[pair] == 'C').sum()
        if interactions > 0:
            qubit_degree[pair[0]] += interactions
            qubit_degree[pair[1]] += interactions

    print("Analysis Complete: Time-Series and Right-Filled tables generated.")
    print(f"Qubit Centrality Scores: {qubit_degree}")
    print(filled_df)
    print("Right-Filled Time-Series Table:")
    print(filled_df)
    print("depth:", depth)
    return {"right_filled_df": filled_df, "qubit_degree": qubit_degree, "depth": depth}

def get_initial_placement(num_qubits: int, qubit_degree: dict):
    # (This function remains the same as before)
    grid_size = math.ceil(math.sqrt(num_qubits))
    sorted_qubits = sorted(qubit_degree.keys(), key=lambda q: qubit_degree.get(q, 0), reverse=True)
    coords, x, y, dx, dy, center = [], 0, 0, 0, -1, (grid_size - 1) // 2
    for _ in range(grid_size**2):
        if (-grid_size/2 < x <= grid_size/2) and (-grid_size/2 < y <= grid_size/2): coords.append((center + x, center + y))
        if x == y or (x < 0 and x == -y) or (x > 0 and x == 1-y): dx, dy = -dy, dx
        x, y = x + dx, y + dy
    placement = {}
    for i, q_idx in enumerate(sorted_qubits):
        if i < len(coords): placement[q_idx] = coords[i]
    return placement, grid_size

def is_adjacent(pos1, pos2):
    return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1]) == 1

def find_best_empty_neighbor(q_to_move, q_stationary, physical_map, a0_constraints, grid_size):
    """
    Finds an empty spot next to q_stationary that does not violate A0 constraints for q_to_move.
    """
    occupied = set(physical_map.values())
    r_stat, c_stat = physical_map[q_stationary]
    
    # Get all qubits that q_to_move must be APART from
    apart_partners = {p[0] if p[1] == q_to_move else p[1] for p in a0_constraints}

    for r_cand, c_cand in [(r_stat-1, c_stat), (r_stat+1, c_stat), (r_stat, c_stat-1), (r_stat, c_stat+1)]:
        if not (0 <= r_cand < grid_size and 0 <= c_cand < grid_size): continue
        candidate_pos = (r_cand, c_cand)
        if candidate_pos in occupied: continue

        # Check if this new position violates any A0 constraints
        is_valid = True
        for partner in apart_partners:
            if partner in physical_map and is_adjacent(candidate_pos, physical_map[partner]):
                is_valid = False
                break
        if is_valid:
            return candidate_pos
            
    return None # No "safe" spot found

def generate_schedule(analysis: dict, initial_placement: dict, grid_size: int):
    depth = analysis['depth']
    right_filled_df = analysis['right_filled_df']
    physical_map = initial_placement.copy()
    naps_schedule = []

    for t in range(1, depth + 1):
        naps_schedule.append(f"\n// ========== LOGICAL TIMESTAMP {t} ==========")
        naps_schedule.append(f"{NAPS_PREFIX} BEGIN_TIMESTAMP {t}")

        # Get all C0 and A0 constraints for this timestamp
        c0_constraints = {pair for pair, status in right_filled_df[f'T{t}'].items() if status == 'C0'}
        a0_constraints = {pair for pair, status in right_filled_df[f'T{t}'].items() if status == 'A0'}

        unexecuted_c0 = c0_constraints.copy()

        while unexecuted_c0:
            # --- Gate Sub-Phase ---
            executable_gates = set()
            for gate_pair in unexecuted_c0:
                q1, q2 = gate_pair
                if not is_adjacent(physical_map[q1], physical_map[q2]): continue
                
                # Check for A0 violations caused by this gate's placement
                is_valid = True
                for neighbor_q, neighbor_pos in physical_map.items():
                    if neighbor_q in [q1, q2]: continue
                    if is_adjacent(physical_map[q1], neighbor_pos) and tuple(sorted((q1, neighbor_q))) in a0_constraints:
                        is_valid = False; break
                    if is_adjacent(physical_map[q2], neighbor_pos) and tuple(sorted((q2, neighbor_q))) in a0_constraints:
                        is_valid = False; break
                if is_valid:
                    executable_gates.add(gate_pair)
            
            if executable_gates:
                # Simple parallelization (disjoint qubits)
                executed_this_step, parallel_block = set(), []
                for q1, q2 in executable_gates:
                    if q1 not in executed_this_step and q2 not in executed_this_step:
                        parallel_block.append((q1, q2))
                        executed_this_step.update([q1, q2])
                
                if parallel_block:
                    naps_schedule.append(f"    // Gate Sub-Phase: Executing valid C0 gates")
                    naps_schedule.append(f"    {NAPS_PREFIX} PARALLEL_GATES_START")
                    for q1, q2 in parallel_block: naps_schedule.append(f"        cz q[{q1}], q[{q2}];")
                    naps_schedule.append(f"    {NAPS_PREFIX} PARALLEL_GATES_END")
                    unexecuted_c0 -= set(parallel_block)

            if not unexecuted_c0: break

            # --- Shuttle Sub-Phase ---
            shuttles, temp_map = [], physical_map.copy()
            for q1, q2 in unexecuted_c0:
                if not is_adjacent(temp_map[q1], temp_map[q2]):
                    target_pos = find_best_empty_neighbor(q2, q1, temp_map, a0_constraints, grid_size)
                    if target_pos:
                        shuttles.append({'q': q2, 'from': temp_map[q2], 'to': target_pos})
                        temp_map[q2] = target_pos
                    else:
                        # Fallback: try moving q1 instead
                        target_pos = find_best_empty_neighbor(q1, q2, temp_map, a0_constraints, grid_size)
                        if target_pos:
                            shuttles.append({'q': q1, 'from': temp_map[q1], 'to': target_pos})
                            temp_map[q1] = target_pos
                        else:
                            naps_schedule.append(f"    // WARNING: Could not find valid shuttle for ({q1},{q2})")
            
            if shuttles:
                naps_schedule.append(f"    // Shuttle Sub-Phase: Preparing for remaining C0 gates, respecting A0")
                naps_schedule.append(f"    {NAPS_PREFIX} PARALLEL_SHUTTLES_START")
                for s in shuttles:
                    q, f, to = s['q'], s['from'], s['to']
                    naps_schedule.append(f"        {NAPS_PREFIX} SHUTTLE q[{q}] FROM ({f[0]}, {f[1]}) TO ({to[0]}, {to[1]})")
                    physical_map[q] = to
                naps_schedule.append(f"    {NAPS_PREFIX} PARALLEL_SHUTTLES_END")
            else:
                if unexecuted_c0: naps_schedule.append(f"    // WARNING: Stuck on gates {unexecuted_c0}. No shuttles possible.")
                break

        naps_schedule.append(f"{NAPS_PREFIX} END_TIMESTAMP")
    return naps_schedule

def main():
    # Main function remains largely the same
    # ...
    pass # Re-use the main function from the previous answer

# (Re-use the __main__ block from the previous answer to run the demo)
if __name__ == "__main__":
    sample_qasm = """
        OPENQASM 2.0;
        include "qelib1.inc";
        qreg q[5];
        cz q[0],q[1];
        cz q[3],q[4];
        cz q[1],q[2];
        cz q[2],q[3];
        cz q[1],q[4];
        cz q[0],q[2];
        cz q[3],q[4];
    """
    with open("sample.qasm", "w") as f: f.write(sample_qasm)
    print("Created sample.qasm for demonstration.")
    sys.argv = [sys.argv[0], "sample.qasm", "schedule.naps"]
    
    # Manually re-implementing the main logic here for clarity
    input_qasm_file, output_naps_file = sys.argv[1], sys.argv[2]
    circuit = QuantumCircuit.from_qasm_file(input_qasm_file)
    print("Step 1: Analyzing circuit (with Apart constraints)...")
    analysis = analyze_circuit(circuit)
    print("Step 2: Calculating initial placement...")
    placement, grid_size = get_initial_placement(circuit.num_qubits, analysis['qubit_degree'])
    print("Step 3: Generating NAPS schedule (with Apart constraints)...")
    schedule_lines = generate_schedule(analysis, placement, grid_size)
    
    output_content = [
        "// --- Neutral Atom Physical Schedule (NAPS) ---", "// Generated by the Heuristic-Driven Divide-and-Shuttle Algorithm", "",
        "OPENQASM 2.0;", "include \"qelib1.inc\";", "",
        f"// --- 1. Hardware and Qubit Definition ---", f"{NAPS_PREFIX} DEFINE_GRID {grid_size} {grid_size}", f"qreg q[{circuit.num_qubits}];", "",
        f"// --- 2. Initial Physical Placement ---", f"{NAPS_PREFIX} BEGIN_INITIAL_MAP"
    ]
    for q_idx, pos in sorted(placement.items()):
        output_content.append(f"    {NAPS_PREFIX} MAP q[{q_idx}] TO ({pos[0]}, {pos[1]})")
    output_content.append(f"{NAPS_PREFIX} END_INITIAL_MAP")
    output_content.append("\n// --- 3. Main Execution Schedule ---")
    output_content.extend(schedule_lines)
    with open(output_naps_file, 'w') as f: f.write('\n'.join(output_content))
    print(f"\nSuccessfully compiled and wrote schedule to '{output_naps_file}'")