import re
import math
import sys

def check_log(filepath, r_int=2.0):
    print(f"Scanning {filepath} for invalid gates (r_int={r_int})...")
    with open(filepath, 'r') as f:
        lines = f.readlines()
        
    pattern = re.compile(r"CZ q\[(\d+)\], q\[(\d+)\] \(at locations \(([\d\.]+), ([\d\.]+)\), \(([\d\.]+), ([\d\.]+)\)\)")
    
    count = 0
    invalid_count = 0
    max_dist = 0
    
    for i, line in enumerate(lines):
        m = pattern.search(line)
        if m:
            q1, q2 = m.group(1), m.group(2)
            r1, c1 = float(m.group(3)), float(m.group(4))
            r2, c2 = float(m.group(5)), float(m.group(6))
            
            dist = math.sqrt((r1-r2)**2 + (c1-c2)**2)
            if dist > max_dist: max_dist = dist
            
            if dist > r_int + 0.01:
                invalid_count += 1
                if invalid_count <= 5:
                    print(f"  Line {i+1}: INVALID DIST {dist:.4f} between q{q1}({r1},{c1}) and q{q2}({r2},{c2})")
            
            count += 1
            
    print(f"Total Gates: {count}")
    print(f"Invalid Gates: {invalid_count}")
    print(f"Max Distance Found: {max_dist:.4f}")

if __name__ == "__main__":
    check_log(sys.argv[1])
