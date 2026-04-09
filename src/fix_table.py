import re
import os

with open(r'D:\Quantum\Qiskit\.venv\src\qtetris_comparison_table.py', 'r', encoding='utf-8') as f:
    text = f.read()

text = re.sub(
    r'load_method_b_data\(os\.path\.join\(base_dir,\s*\"qtetris_ladder_rint2\",\s*\"qtetris_ladder_8_optimized_eviction\.csv\"\),\s*\"11x11\"\)',
    r'load_method_b_data(os.path.join(base_dir, variant_name, "qtetris_ladder_rint2", f"qtetris_ladder_{variant_name}.csv"), "11x11")',
    text,
    flags=re.MULTILINE
)

text = re.sub(
    r'load_method_b_data\(os\.path\.join\(base_dir,\s*\"qtetris_35x35_ladder_rint2\",\s*\"qtetris_35x35_ladder_8_optimized_eviction\.csv\"\),\s*\"35x35\"\)',
    r'load_method_b_data(os.path.join(base_dir, variant_name, "qtetris_35x35_ladder_rint2", f"qtetris_35x35_ladder_{variant_name}.csv"), "35x35")',
    text,
    flags=re.MULTILINE
)

text = text.replace('def create_comparison_table():', 'def create_comparison_table(variant_name):')
text = text.replace('output_path = r"D:\Quantum\Qiskit\\results\qtetris_comparison_full.csv"', 'output_path = rf"D:\Quantum\Qiskit\\results\\{variant_name}\\qtetris_comparison_full.csv"')
text = text.replace('if __name__ == "__main__":\n    create_comparison_table()', 'if __name__ == "__main__":\n    for v in ["9_perimeter_staging", "10_asap_packager", "11_auto_tuning"]:\n        create_comparison_table(v)')

with open(r'D:\Quantum\Qiskit\.venv\src\qtetris_comparison_table.py', 'w', encoding='utf-8') as f:
    f.write(text)

print("Done modification!")
