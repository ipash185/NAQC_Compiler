import os
import sys
from generate_visualizations import QubitMovementVisualizer

def main():
    instruction_path = r"instruction_logs\qft_total_ladder_rint2\8_optimized_eviction\qft_100_instructions.txt"
    output_dir = r"visualization_outputs\qft_100_methodB_11x11"
    R, C = 11, 11
    
    if not os.path.exists(instruction_path):
        print(f"Error: Instruction log not found at {instruction_path}")
        return

    os.makedirs(output_dir, exist_ok=True)
    
    with open(instruction_path, 'r') as f:
        instructions = f.read().split('\n')
        
    print(f"Loading {len(instructions)} lines of instructions...")
    viz = QubitMovementVisualizer(instructions, R, C)
    viz.parse_instructions()
    
    if not viz.states:
        print("Error: No movement states parsed from instructions.")
        return
        
    print(f"Parsed {len(viz.states)} timestamp states.")
    
    # 1. Static plot (first 16 timestamps)
    print("Generating static snapshots...")
    # Temporarily limit states for static plot if there are too many (static plot can be huge)
    original_states = viz.states
    if len(viz.states) > 16:
        viz.states = viz.states[:16]
    viz.create_static_plot(os.path.join(output_dir, "qft_100_static_snapshots.png"))
    viz.states = original_states
    
    # 2. Heatmap
    print("Generating occupancy heatmap...")
    viz.create_movement_heatmap(os.path.join(output_dir, "qft_100_heatmap.png"))
    
    # 3. Animation 
    print("Generating animated GIF (this may take a minute)...")
    # For 100 qubits, the animation might be long. Let's take every 5th state if it's too slow, 
    # but for now we'll try the full thing or a subset.
    if len(viz.states) > 100:
        print(f"Note: Circuit has {len(viz.states)} steps. Animation will be limited to every 5th step for speed.")
        viz.states = viz.states[::5]
        
    viz.create_animated_gif(os.path.join(output_dir, "qft_100_movement.gif"))
    
    print(f"\n✅ Visualizations saved to: {output_dir}")

if __name__ == "__main__":
    main()
