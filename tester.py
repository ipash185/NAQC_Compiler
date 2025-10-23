"""
mapping_metrics_neutral_atom.py

Compute mapping metrics (ΔCZ, ΔT [µs], δℱ = -log(P_success), RT [s]) for Neutral-Atom (NA) hardware.

How to use:
    - Implement or pass your mapping function: mapped = mapping_fn(logical_circuit, hardware)
    - logical_circuit: list of gates, each gate is a dict:
         { "op": "U3"|"CZ"|"CCZ"|"SHUTTLE"|"MEASURE"|..., "qubits": [ints], "duration_us": optional, ... }
    - hardware: one of the presets ("shuttle", "gate", "mixed") already filled from Table (c)
    - Call compute_metrics(mapping_fn, logical_circuit, hw_preset)
Notes:
    - This uses a serial execution model (no parallel gates). If you require parallel scheduling,
      replace `total_time_us` with a scheduler that tracks per-qubit availability.
    - Fidelity model: multiplicative per-gate fidelities * decoherence factor exp(-total_time / T2).
      This is a simple approximation; replace with Kraus/density-matrix sim for accuracy.
"""

from typing import List, Dict, Callable, Any
from copy import deepcopy
import math, time, pprint

Gate = Dict[str, Any]
Circuit = List[Gate]

# -----------------------------
# Hardware presets (from Table 1(c) in your figure)
# Values are in microseconds (µs) except distances (µm) and speeds (µm/µs).
# -----------------------------
hardware_presets = {
    "shuttle": {
        # distances
        "r_int_um": 2.0,
        "r_rest_um": 2.0,
        # gate times (µs)
        "tU3_us": 0.5,     # Table: 0.5 µs [14]
        "tCZ_us": 0.2,     # Table: 0.2 µs [9]
        # CCZ not listed in table -> we assume CCZ ~= 3*Cz + small overhead (documented below)
        # fidelities (unitless)
        "F_U3": 0.995,
        "F_CZ": 0.994,
        "F_Shuttling": 1.0,   # Table lists 1 [5] (ideal)
        # shuttling params
        "v_um_per_us": 0.55,
        "t_act_deact_us": 20,
        # coherence times (µs)
        "T1_us": 1e7,        # Table: 10,000,000 µs
        "T2_us": 1.5e6,      # Table: 1,500,000 µs
        # modelling flags
        "include_decoherence": True,
        "assume_ccz_decomposition": True
    },
    "gate": {
        "r_int_um": 4.5,
        "r_rest_um": 4.5,
        "tU3_us": 0.2,      # Table: 0.2 µs [9]
        "tCZ_us": 0.4,      # Table: 0.4 µs
        "F_U3": 0.9999,
        "F_CZ": 0.9995,
        "F_Shuttling": 0.999,
        "v_um_per_us": 0.2,
        "t_act_deact_us": 50,
        "T1_us": 1e7,
        "T2_us": 1.5e6,
        "include_decoherence": True,
        "assume_ccz_decomposition": True
    },
    "mixed": {
        "r_int_um": 2.5,
        "r_rest_um": 2.5,
        "tU3_us": 0.3,      # Table: 0.3 µs (mixed guessed from text)
        "tCZ_us": 0.6,      # Table: 0.6 µs (mixed)
        "F_U3": 0.999,
        "F_CZ": 0.995,
        "F_Shuttling": 0.9999,
        "v_um_per_us": 0.3,
        "t_act_deact_us": 40,
        "T1_us": 1e7,
        "T2_us": 1.5e6,
        "include_decoherence": True,
        "assume_ccz_decomposition": True
    }
}

# -----------------------------
# Assumptions (explicit)
# -----------------------------
# 1) CCZ gates: Table (c) did not list t_CCZ. By default we assume CCZ is decomposed
#    into 3 CZs plus some single-qubit gates. So:
#        t_CCZ ≈ 3 * tCZ + 2 * tU3  (this is a conservative estimate)
#    Set hardware["assume_ccz_decomposition"] = False and provide 'tCCZ_us' in the preset
#    if you have a direct CCZ calibration.
#
# 2) Fidelity model: per-gate fidelity multiplied across the circuit, then multiplied by
#    decoherence factor exp(-total_time / T2). This yields a success probability P_success.
#    δℱ = -log(P_success). This is a simple model — replace with full noise sim if needed.
#
# 3) Execution model: serial schedule. If you need parallel gates or per-qubit scheduling,
#    replace total_time_us with a scheduler that can overlap gates on different qubits.
#
# 4) SHUTTLE gate: duration computed as distance / v + t_act_deact_us (unless duration_us is provided).
# -----------------------------

def gate_duration_us(g: Gate, hw: Dict) -> float:
    op = g.get("op", "").upper()
    if op == "U3":
        return g.get("duration_us", hw["tU3_us"])
    if op == "CZ":
        return g.get("duration_us", hw["tCZ_us"])
    if op == "CCZ":
        if "duration_us" in g:
            return g["duration_us"]
        if not hw.get("assume_ccz_decomposition", True) and "tCCZ_us" in hw:
            return hw["tCCZ_us"]
        # assume CCZ ≈ 3*CZ + 2*U3 (conservative)
        return 3.0 * hw["tCZ_us"] + 2.0 * hw["tU3_us"]
    if op == "SHUTTLE":
        if "duration_us" in g:
            return g["duration_us"]
        dist = g.get("distance_um", 0.0)
        v = hw.get("v_um_per_us", 0.0)
        travel = dist / v if v > 0 else 0.0
        return travel + hw.get("t_act_deact_us", 0.0)
    if op == "MEASURE":
        # measurement times are hardware dependent — not given in table; assume 5 µs if absent
        return g.get("duration_us", 5.0)
    # default: use single-qubit time
    return g.get("duration_us", hw["tU3_us"])

def gate_fidelity(g: Gate, hw: Dict) -> float:
    op = g.get("op", "").upper()
    if op == "U3":
        return hw.get("F_U3", 1.0)
    if op == "CZ":
        return hw.get("F_CZ", 1.0)
    if op == "CCZ":
        # if fidelity explicitly provided in gate dict, use it
        if "fidelity" in g:
            return g["fidelity"]
        # approximate: CCZ fidelity = (F_CZ ** 3) * (F_U3 ** 2) as decomposition approx
        return (hw.get("F_CZ", 1.0) ** 3) * (hw.get("F_U3", 1.0) ** 2)
    if op == "SHUTTLE":
        return hw.get("F_Shuttling", 1.0)
    if op == "MEASURE":
        # if explicit measurement fidelity given, use it; otherwise assume 0.99
        return g.get("fidelity", 0.99)
    # default: perfect (or single-qubit fidelity)
    return hw.get("F_U3", 1.0)


def count_CZs(circ: Circuit) -> int:
    return sum(1 for g in circ if g.get("op", "").upper() == "CZ")


def total_time_us(circ: Circuit, hw: Dict) -> float:
    # serial execution model
    return sum(gate_duration_us(g, hw) for g in circ)


def approximate_success_probability(circ: Circuit, hw: Dict) -> float:
    # multiplicative per-gate fidelity
    p = 1.0
    total_t = 0.0
    for g in circ:
        f = gate_fidelity(g, hw)
        p *= f
        total_t += gate_duration_us(g, hw)
    if hw.get("include_decoherence", False):
        T2 = hw.get("T2_us", None)
        if T2 and T2 > 0:
            p *= math.exp(- total_t / float(T2))
    # avoid zero
    return max(p, 1e-300)


def compute_metrics(mapping_fn: Callable[[Circuit, Dict], Circuit],
                    logical_circuit: Circuit,
                    hw_preset: str) -> Dict[str, Any]:
    """
    mapping_fn: callable(logical_circuit: Circuit, hw: Dict) -> mapped_circuit: Circuit
    logical_circuit: list of gate dicts
    hw_preset: "shuttle" | "gate" | "mixed"
    Returns a dict with keys: orig_cz, mapped_cz, ΔCZ, orig_time_us, mapped_time_us, ΔT_us,
                              orig_δF, mapped_δF, δF_diff, RT_s, orig_p, mapped_p
    """
    hw = hardware_presets[hw_preset]
    logical = deepcopy(logical_circuit)

    # baseline
    orig_cz = count_CZs(logical)
    orig_time = total_time_us(logical, hw)
    orig_p = approximate_success_probability(logical, hw)
    orig_deltaF = -math.log(orig_p)

    # run mapping and measure runtime (classical, seconds)
    t0 = time.perf_counter()
    mapped = mapping_fn(deepcopy(logical), hw)
    t1 = time.perf_counter()

    RT_s = t1 - t0

    mapped_cz = count_CZs(mapped)
    mapped_time = total_time_us(mapped, hw)
    mapped_p = approximate_success_probability(mapped, hw)
    mapped_deltaF = -math.log(mapped_p)

    return {
        "orig_cz": orig_cz,
        "mapped_cz": mapped_cz,
        "ΔCZ": mapped_cz - orig_cz,
        "orig_time_us": orig_time,
        "mapped_time_us": mapped_time,
        "ΔT_us": mapped_time - orig_time,
        "orig_δF": orig_deltaF,
        "mapped_δF": mapped_deltaF,
        # δF_diff: how much extra negative-log-fidelity was introduced by mapping
        "δF_diff": mapped_deltaF - orig_deltaF,
        "RT_s": RT_s,
        "orig_success_prob": orig_p,
        "mapped_success_prob": mapped_p
    }


# -----------------------------
# Tiny example mapping functions (keep/replace with your mapper)
# -----------------------------
def identity_mapping(logical: Circuit, hw: Dict) -> Circuit:
    # no change
    return logical

def naive_swap_mapping(logical: Circuit, hw: Dict) -> Circuit:
    # Example: for every CZ, insert one extra CZ (naive routing) and one SHUTTLE event (distance 10um)
    mapped = []
    for g in logical:
        if g.get("op", "").upper() == "CZ":
            mapped.append(g)
            # extra CZ introduced by routing (toy)
            mapped.append({"op": "CZ", "qubits": g["qubits"]})
            mapped.append({"op": "SHUTTLE", "qubits": [g["qubits"][0]], "distance_um": 10.0})
        else:
            mapped.append(g)
    return mapped


# -----------------------------
# Example toy benchmarks
# -----------------------------
toy_benchmarks = {
    "small_graph": [
        {"op": "U3", "qubits": [0]},
        {"op": "U3", "qubits": [1]},
        {"op": "CZ", "qubits": [0, 1]},
        {"op": "CZ", "qubits": [1, 2]},
        {"op": "U3", "qubits": [2]},
    ],
    "qft_toy": [
        {"op": "U3", "qubits": [0]},
        {"op": "CZ", "qubits": [0,1]},
        {"op": "CZ", "qubits": [0,2]},
        {"op": "U3", "qubits": [1]},
        {"op": "CCZ", "qubits": [0,1,2]},
    ]
}

# -----------------------------
# Batch-run helper
# -----------------------------
def run_on_benchmarks(mapping_fn: Callable[[Circuit, Dict], Circuit],
                      benchmarks: Dict[str, Circuit],
                      hw_preset_name: str):
    hw = hardware_presets[hw_preset_name]
    rows = []
    for name, circ in benchmarks.items():
        metrics = compute_metrics(mapping_fn, circ, hw_preset_name)
        row = {
            "name": name,
            "ΔCZ": metrics["ΔCZ"],
            "ΔT [µs]": round(metrics["ΔT_us"], 6),
            "δℱ (mapped)": round(metrics["mapped_δF"], 6),
            "δℱ diff": round(metrics["δF_diff"], 6),
            "RT [s]": round(metrics["RT_s"], 6)
        }
        rows.append(row)
    pprint.pprint(rows)
    return rows


# -----------------------------
# Quick demo if file run as script
# -----------------------------
if __name__ == "__main__":
    print("=== Identity mapping on 'shuttle' hardware ===")
    run_on_benchmarks(identity_mapping, toy_benchmarks, "shuttle")

    print("\n=== Naive mapping on 'shuttle' hardware ===")
    run_on_benchmarks(naive_swap_mapping, toy_benchmarks, "shuttle")
