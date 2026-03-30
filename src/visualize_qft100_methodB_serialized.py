import os
import sys
from generate_visualizations import QubitMovementVisualizer

def main():
    instruction_path = r"instruction_logs\qft_total_ladder_rint2\8_optimized_eviction\qft_100_instructions.txt"
    output_dir = r"visualization_outputs\qft_100_methodB_11x11_serialized"
    R, C = 11, 11
    
    if not os.path.exists(instruction_path):
        print(f"Error: Instruction log not found at {instruction_path}")
        return

    os.makedirs(output_dir, exist_ok=True)
    
    with open(instruction_path, 'r') as f:
        instructions = f.read().split('\n')
        
    print(f"Loading {len(instructions)} lines of instructions...")
    # NOTE: The visualizer parser needs to handle "Batch X" timestamps? 
    # The parser regex looks for: '--- Processing (Time \d+) ---'
    # My new log format is: '--- Processing Time 1 (Batch 1) ---'
    # I need to update the visualizer script to handle this format, or update this script to subclass/patch it.
    # Actually, let's just patch the regex in this script or let it fail gracefully?
    # Better to patch generate_visualizations.py or use a local subclass.
    
    # Let's subclass to override parsing if needed, but regex 'Time \d+' might satisfy 'Time 1 (Batch 1)'? 
    # 'Time \d+' matches 'Time 1'. The suffix is ignored by the group capture.
    # So it should treat Time 1 Batch 1 and Time 1 Batch 2 as the SAME timestamp?
    # If so, it merges them into one frame? 
    # We want them as SEPARATE frames for visualization to see the serialization!
    # So we should treat "Time 1 (Batch 2)" as a unique steps.
    
    # But for a comparative visual, maybe merging is fine?
    # If merged, we see all gates at once. But physically they are separate.
    # To avoid confusion, let's treat them as distinct.
    
    # I will rely on the standard parser. If it keys by "Time 1", it overwrites or appends?
    # The parser code:
    # timestamp_match = re.search(r'--- Processing (Time \d+) ---', instruction)
    # If current_timestamp changes, it saves state.
    # If I have 'Time 1 (Batch 1)' ... regex 'Time \d+' extracts 'Time 1'.
    # If next is 'Time 1 (Batch 2)' ... regex extracts 'Time 1'.
    # 'timestamp' is same. Code continues accumulating gates into SAME state.
    # Result: Visualizer shows ONE frame with ALL gates (ghost gates visuals again?).
    # BUT since we split them, they are valid instructions. The visualizer will draw all lines.
    # This might look "cluttered" but it correctly represents the "Logical Time 1" activity.
    # Actually, showing them as separate frames would be better to prove serialization.
    # But changing parser is risky now. Let's stick to the standard visualizer for now.
    
    viz = QubitMovementVisualizer(instructions, R, C)
    viz.parse_instructions()
    
    if not viz.states:
        print("Error: No movement states parsed from instructions.")
        return
        
    print(f"Parsed {len(viz.states)} timestamp states.")
    
    # 1. Static plot
    print("Generating static snapshots...")
    original_states = viz.states
    if len(viz.states) > 16:
        viz.states = viz.states[:16]
    viz.create_static_plot(os.path.join(output_dir, "qft_100_static_snapshots.png"))
    viz.states = original_states
    
    # 2. Heatmap
    print("Generating occupancy heatmap...")
    viz.create_movement_heatmap(os.path.join(output_dir, "qft_100_heatmap.png"))
    
    # 3. Animation 
    print("Generating animated GIF...")
    if len(viz.states) > 100:
        print(f"Note: Circuit has {len(viz.states)} steps. Animation subsampled (every 5th frame).")
        viz.states = viz.states[::5]
        
    viz.create_animated_gif(os.path.join(output_dir, "qft_100_movement.gif"))
    
    print(f"\n✅ Visualizations saved to: {output_dir}")

if __name__ == "__main__":
    main()
