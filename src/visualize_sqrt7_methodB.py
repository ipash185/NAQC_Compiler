import os
import sys
from generate_visualizations import QubitMovementVisualizer

def main():
    # square_root_7 is a large circuit
    instruction_path = r"instruction_logs\tetris_ladder_ladder_rint2\8_optimized_eviction\square_root_7_instructions.txt"
    output_dir = r"visualization_outputs\square_root_7_methodB_11x11_serialized"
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
    
    # 1. Static plot
    print("Generating static snapshots...")
    original_states = viz.states
    if len(viz.states) > 16:
        viz.states = viz.states[:16]
    viz.create_static_plot(os.path.join(output_dir, "sqrt7_static_snapshots.png"))
    viz.states = original_states
    
    # 2. Heatmap
    print("Generating occupancy heatmap...")
    viz.create_movement_heatmap(os.path.join(output_dir, "sqrt7_heatmap.png"))
    
    # 3. Animation 
    print("Generating animated GIF...")
    if len(viz.states) > 100:
        print(f"Note: Circuit has {len(viz.states)} steps. Animation subsampled (every 5th frame).")
        viz.states = viz.states[::5] # Subsample for speed
        
    viz.create_animated_gif(os.path.join(output_dir, "sqrt7_movement.gif"))
    
    print(f"\n✅ Visualizations saved to: {output_dir}")

if __name__ == "__main__":
    main()
