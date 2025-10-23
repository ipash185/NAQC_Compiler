import unittest
import os
from naive import analyze_qasm_file, find_busiest_timestamp # Assuming your main code is in naive.py

class TestCompilerLogic(unittest.TestCase):

    def setUp(self):
        """This method is called before each test."""
        self.qasm_content = """
            OPENQASM 2.0; include "qelib1.inc"; qreg q[3];
            cz q[0],q[1];
            cz q[1],q[2];
        """
        self.file_name = "test_circuit.qasm"
        with open(self.file_name, "w") as f:
            f.write(self.qasm_content)

    def tearDown(self):
        """This method is called after each test."""
        os.remove(self.file_name)

    def test_qasm_analysis(self):
        """Test if the QASM file is parsed into the correct number of timestamps."""
        _, time_series, _ = analyze_qasm_file(self.file_name)
        # Our circuit has two sequential CZ gates, so it should have 2 timestamps.
        self.assertEqual(len(time_series.columns), 2)

    def test_busiest_timestamp(self):
        """Test if the busiest timestamp is identified correctly (it's a tie, so it should be the first)."""
        _, time_series, _ = analyze_qasm_file(self.file_name)
        busiest_name, busiest_pairs = find_busiest_timestamp(time_series)
        self.assertEqual(busiest_name, "Time 1")
        self.assertEqual(len(busiest_pairs), 1)

# This allows you to run the tests from the command line
if __name__ == '__main__':
    unittest.main()