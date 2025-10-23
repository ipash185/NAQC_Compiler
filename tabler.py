import pandas as pd
from qiskit.circuit import QuantumCircuit
from qiskit.converters import circuit_to_dag
from itertools import combinations
import os

def analyze_qasm_file(qasm_file_path: str):
    """
    Analyzes a quantum circuit from a QASM file to determine qubit proximity 
    and generate a time-series table.

    Args:
        qasm_file_path: The file path to the .qasm file.

    Returns:
        A tuple containing:
            - A pandas DataFrame representing the proximity table.
            - A pandas DataFrame representing the time-series table.
    """
    try:
        circuit = QuantumCircuit.from_qasm_file(qasm_file_path)
    except Exception as e:
        print(f"Error loading QASM file: {e}")
        return None, None
        
    num_qubits = circuit.num_qubits
    if num_qubits < 2:
        print("Circuit must have at least 2 qubits for pair analysis.")
        return pd.DataFrame(), pd.DataFrame()

    qubit_indices = list(range(num_qubits))
    qubit_pairs = list(combinations(qubit_indices, 2))
    pair_strings = [f"({min(i, j)}, {max(i, j)})" for i, j in qubit_pairs]

    # Initialize Proximity Table
    proximity_df = pd.DataFrame(
        {'C': 0, 'A': 0},
        index=pd.Index(pair_strings, name='Qubit Pair')
    )

    # *** FIX STARTS HERE ***
    # Dynamically build the time-series table column by column
    # instead of pre-allocating based on circuit.depth()
    time_series_columns = []

    dag = circuit_to_dag(circuit)
    layers = list(dag.layers())

    for time_step, layer in enumerate(layers):
        op_nodes = layer['graph'].op_nodes()
        if not op_nodes:
            continue

        # Initialize the column for the current time step with a default value
        current_time_step_data = pd.Series('0', index=pair_strings, name=f"Time {time_step + 1}")
        
        gates_in_layer = []
        for op_node in op_nodes:
            gate_qubits = [circuit.qubits.index(q) for q in op_node.qargs]
            gates_in_layer.append(gate_qubits)

        # Update for "Close" interactions
        for gate in gates_in_layer:
            if len(gate) > 1:
                for q1, q2 in combinations(gate, 2):
                    pair_str = f"({min(q1, q2)}, {max(q1, q2)})"
                    proximity_df.loc[pair_str, 'C'] += 1
                    current_time_step_data.loc[pair_str] = 'C'

        # Update for "Apart" (A) interactions
        for i in range(len(gates_in_layer)):
            for j in range(i + 1, len(gates_in_layer)):
                for q1 in gates_in_layer[i]:
                    for q2 in gates_in_layer[j]:
                        pair_str = f"({min(q1, q2)}, {max(q1, q2)})"
                        if current_time_step_data.loc[pair_str] == '0':
                            current_time_step_data.loc[pair_str] = 'A'
        
        time_series_columns.append(current_time_step_data)

    # Assemble the final time-series DataFrame from the collected columns
    if time_series_columns:
        time_series_df = pd.concat(time_series_columns, axis=1)
    else:
        time_series_df = pd.DataFrame(index=pd.Index(pair_strings, name='Qubit Pair'))
    # *** FIX ENDS HERE ***


    # Update the "Apart" count in the proximity table from the time-series table
    for pair_str in proximity_df.index:
        if not time_series_df.empty:
            apart_count = (time_series_df.loc[pair_str] == 'A').sum()
            proximity_df.loc[pair_str, 'A'] = apart_count

    return proximity_df, time_series_df

if __name__ == '__main__':
    # --- Example Usage ---
    
    # 1. Define the QASM content that might cause the error
    qasm_content = """
        OPENQASM 2.0;
        include "qelib1.inc";

        // Declare a quantum register with 5 qubits
        qreg q[5];

        // Apply a series of CZ gates
        // Layer 1
        cz q[0],q[1];
        cz q[3],q[4];

        // Layer 2
        cz q[1],q[2];

        // Layer 3
        cz q[2],q[3];
        cz q[1],q[4];

        // Layer 4
        cz q[0],q[2];
        cz q[3],q[4];
    """
    
    # 2. Write the content to a file
    file_name = "circuit.qasm"
    with open(file_name, "w") as file:
        file.write(qasm_content)
    
    print(f"Created a sample QASM file: '{file_name}'")
    
    # 3. Analyze the circuit from the QASM file
    proximity_table, time_series_table = analyze_qasm_file(file_name)
    
    # 4. Print the results
    if proximity_table is not None and time_series_table is not None:
        print("\n--- Analysis Results ---")
        
        circuit = QuantumCircuit.from_qasm_file(file_name)
        print(f"\nCircuit Depth from circuit.depth(): {circuit.depth()}")
        print(f"Number of Layers from DAG: {len(list(circuit_to_dag(circuit).layers()))}\n")
        
        print("\nQuantum Circuit loaded from QASM:")
        print(circuit)

        print("\nProximity Table:")
        print(proximity_table)

        print("\nTime-Series Table:")
        print(time_series_table)

        # # --- Right-fill zeros into a new table ---
        # def fill_zeros_from_right(df: pd.DataFrame) -> pd.DataFrame:
        #     """
        #     For each row, iterate from the rightmost column to the left and
        #     replace '0' with the nearest non-'0' value to its right, if any.

        #     Example: A 0 0 C 0 A 0  ->  A C C C A A 0

        #     Notes:
        #     - Only exact string '0' is considered empty.
        #     - The rightmost column is never modified (no values to its right).
        #     """
        #     if df is None or df.empty:
        #         return df.copy() if df is not None else df

        #     filled = df.copy()
        #     # Work on rows independently
        #     for idx in filled.index:
        #         last = None
        #         # iterate from right to left across columns
        #         for col in reversed(filled.columns):
        #             val = filled.at[idx, col]
        #             # track the last seen non-'0' value to the right
        #             if isinstance(val, str) and val != '0' and val != '':
        #                 last = val
        #             elif val == '0' or (isinstance(val, str) and val.strip() == '0'):
        #                 if last is not None:
        #                     filled.at[idx, col] = last
        #             else:
        #                 # Non-string or NaN/None handling: treat as '0'
        #                 if pd.isna(val) and last is not None:
        #                     filled.at[idx, col] = last
        #     return filled

        # filled_time_series_table = fill_zeros_from_right(time_series_table)

        # print("\nRight-Filled Time-Series Table (propagate from right to left):")
        # print(filled_time_series_table)

        # # Also create a right-filled table that tags values with the origin timestamp
        # def fill_zeros_from_right_with_origin(df: pd.DataFrame) -> pd.DataFrame:
        #     """
        #     Like fill_zeros_from_right, but annotate any propagated value with the
        #     timestamp (column number) it originated from. Original non-'0' cells
        #     remain unchanged.

        #     Column names are expected in the format 'Time N' where N is 1-based.
        #     Example row: A 0 0 C 0 A 0  ->  A C4 C4 C A6 A 0
        #     """
        #     if df is None or df.empty:
        #         return df.copy() if df is not None else df

        #     def _parse_time_index(col_name: str):
        #         try:
        #             # Expecting 'Time N'
        #             return int(str(col_name).split()[-1])
        #         except Exception:
        #             return None

        #     tagged = df.copy()
        #     for idx in tagged.index:
        #         last_symbol = None
        #         last_origin = None
        #         for col in reversed(tagged.columns):
        #             val = tagged.at[idx, col]
        #             sym = None if pd.isna(val) else str(val)
        #             if sym and sym != '0':
        #                 # Update the last seen non-zero symbol and its origin time index
        #                 last_symbol = sym
        #                 last_origin = _parse_time_index(col)
        #                 # Do not tag original placements
        #             else:
        #                 if last_symbol is not None and last_origin is not None:
        #                     tagged.at[idx, col] = f"{last_symbol}{last_origin}"
        #                 # else leave as '0' or NaN
        #     return tagged

        # filled_time_series_table_tagged = fill_zeros_from_right_with_origin(time_series_table)

        # print("\nRight-Filled Time-Series Table with origin (e.g., C4 means from Time 4):")
        # print(filled_time_series_table_tagged)

        # # Optionally store CSVs next to the input base name
        # base = os.path.splitext(file_name)[0]
        # try:
        #     filled_time_series_table.to_csv(f"{base}_time_series_right_filled.csv")
        #     filled_time_series_table_tagged.to_csv(f"{base}_time_series_right_filled_with_origin.csv")
        #     print(f"\nSaved CSVs: '{base}_time_series_right_filled.csv' and '{base}_time_series_right_filled_with_origin.csv'")
        # except Exception as e:
        #     print(f"\nWarning: Could not save CSVs due to: {e}")

        # --- Right-fill with distance from first occurrence to the right ---
    #     def fill_zeros_from_right_with_distance(df: pd.DataFrame) -> pd.DataFrame:
    #         """
    #         For each row, scan from right to left. When a non-'0' symbol is found,
    #         mark it as symbol0 (distance 0). For any '0' to its left (until another
    #         non-zero is encountered), fill with symbol{d}, where d is the distance
    #         to that nearest symbol on the right.

    #         Example: C 0 0 C 0 0 A 0 0 C 0 -> C0 C2 C1 C0 A2 A1 A0 C2 C1 C0 0
    #         """
    #         if df is None or df.empty:
    #             return df.copy() if df is not None else df

    #         # Use column order as the time position (1-based), regardless of the name
    #         col_pos = {col: i for i, col in enumerate(df.columns, start=1)}
    #         out = df.copy()
    #         for idx in out.index:
    #             last_sym = None
    #             last_pos = None
    #             for col in reversed(out.columns):
    #                 val = out.at[idx, col]
    #                 sym = None if pd.isna(val) else str(val)
    #                 pos = col_pos[col]
    #                 if sym and sym != '0':
    #                     last_sym = sym
    #                     last_pos = pos
    #                     out.at[idx, col] = f"{sym}0"
    #                 else:
    #                     if last_sym is not None and last_pos is not None:
    #                         dist = last_pos - pos
    #                         out.at[idx, col] = f"{last_sym}{dist}"
    #                     else:
    #                         # keep as '0' if nothing to the right
    #                         out.at[idx, col] = '0'
    #         return out

    #     filled_time_series_table_distance = fill_zeros_from_right_with_distance(time_series_table)
    #     print("\nRight-Filled Time-Series Table with distance (e.g., C2 means 2 steps from the C to the right):")
    #     print(filled_time_series_table_distance)

    #     try:
    #         filled_time_series_table_distance.to_csv(f"{base}_time_series_right_filled_with_distance.csv")
    #         print(f"Saved CSV: '{base}_time_series_right_filled_with_distance.csv'")
    #     except Exception as e:
    #         print(f"Warning: Could not save distance CSV due to: {e}")

    # # 5. Clean up the created file
    # os.remove(file_name)
    # print(f"\nCleaned up sample file: '{file_name}'")