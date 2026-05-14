"""
Qubit Movement Visualizer
Parses hardware instructions and generates animated visualizations of qubit shuttling.
"""

import re
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
from pathlib import Path

class QubitMovementVisualizer:
    def __init__(self, hardware_instructions):
        """
        Args:
            hardware_instructions: List of instruction strings from compiler_core.py
        """
        self.instructions = hardware_instructions
        self.states = []  # List of (timestamp, qubit_positions, active_pairs)
        self.R = 15  # Grid rows
        self.C = 15  # Grid cols
        
    def parse_instructions(self):
        """Extract qubit positions and actions at each timestamp."""
        current_positions = {}
        current_timestamp = None
        
        for instruction in self.instructions:
            # Detect timestamp
            timestamp_match = re.search(r'--- Processing (Time \d+) ---', instruction)
            if timestamp_match:
                current_timestamp = timestamp_match.group(1)
                continue
            
            # Detect initial placements (active or idle)
            initial_match = re.search(r'PLACE (?:active|idle) qubit (\d+) at position \(([\d.]+), ([\d.]+)\)', instruction)
            if initial_match:
                qubit = int(initial_match.group(1))
                r, c = float(initial_match.group(2)), float(initial_match.group(3))
                current_positions[qubit] = (r, c)
                continue
            
            # Detect shuttling moves
            shuttle_match = re.search(r'SHUTTLE qubit (\d+) from \(([\d.]+), ([\d.]+)\) to \(([\d.]+), ([\d.]+)\)', instruction)
            if shuttle_match:
                qubit = int(shuttle_match.group(1))
                r_new, c_new = float(shuttle_match.group(4)), float(shuttle_match.group(5))
                current_positions[qubit] = (r_new, c_new)
                continue
            
            # Detect gate executions
            exec_match = re.search(r'\[EXECUTE Time \d+\]', instruction)
            if exec_match:
                # Next lines will have CZ gates - collect them
                continue
            
            # Detect CZ gates (format: CZ q[8], q[9] (at locations (6, 8), (5, 8)))
            cz_match = re.search(r'CZ q\[(\d+)\], q\[(\d+)\] \(at locations \(([\d.]+), ([\d.]+)\), \(([\d.]+), ([\d.]+)\)\)', instruction)
            if cz_match and current_timestamp:
                q1, q2 = int(cz_match.group(1)), int(cz_match.group(2))
                
                # Check if we already have a state for this timestamp
                if not self.states or self.states[-1]['timestamp'] != current_timestamp:
                    # Create new state
                    self.states.append({
                        'timestamp': current_timestamp,
                        'positions': dict(current_positions),
                        'active_pairs': []
                    })
                
                # Add this pair to the current state's active pairs
                self.states[-1]['active_pairs'].append((q1, q2))
        
        return self.states
    
    def create_static_plot(self, output_path='qubit_movement_static.png'):
        """Generate a grid of snapshots showing qubit positions at each timestamp."""
        if not self.states:
            self.parse_instructions()
        
        num_states = len(self.states)
        if num_states == 0:
            print("[WARN] No states found to visualize. Check if hardware_instructions.txt is properly formatted.")
            return
        
        cols = 4
        rows = (num_states + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(16, 4*rows))
        axes = axes.flatten() if num_states > 1 else [axes]
        
        for idx, state in enumerate(self.states):
            ax = axes[idx]
            ax.set_xlim(-0.5, self.C - 0.5)
            ax.set_ylim(-0.5, self.R - 0.5)
            ax.set_aspect('equal')
            ax.set_title(f"{state['timestamp']}", fontsize=10, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.set_xticks(range(self.C))
            ax.set_yticks(range(self.R))
            
            # Plot all qubits
            positions = state['positions']
            for qubit, (r, c) in positions.items():
                ax.scatter(c, r, s=100, c='lightblue', edgecolors='black', linewidths=1, zorder=2)
                ax.text(c, r, str(qubit), ha='center', va='center', fontsize=8, zorder=3)
            
            # Highlight active pairs
            for q1, q2 in state['active_pairs']:
                if q1 in positions and q2 in positions:
                    r1, c1 = positions[q1]
                    r2, c2 = positions[q2]
                    ax.plot([c1, c2], [r1, r2], 'r-', linewidth=2, alpha=0.6, zorder=1)
                    
                    # Highlight active qubits in red
                    ax.scatter(c1, r1, s=150, c='red', edgecolors='darkred', linewidths=2, zorder=4)
                    ax.scatter(c2, r2, s=150, c='red', edgecolors='darkred', linewidths=2, zorder=4)
        
        # Hide unused subplots
        for idx in range(num_states, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"[OK] Static plot saved to {output_path}")
        plt.close()
    
    def create_animated_gif(self, output_path='qubit_movement.gif', duration_per_frame=1000):
        """Generate an animated GIF showing qubit movement over time."""
        if not self.states:
            self.parse_instructions()
        
        if len(self.states) == 0:
            print("[WARN] No states found to animate.")
            return
        
        fig, ax = plt.subplots(figsize=(10, 10))
        
        def update(frame):
            ax.clear()
            state = self.states[frame]
            
            ax.set_xlim(-0.5, self.C - 0.5)
            ax.set_ylim(-0.5, self.R - 0.5)
            ax.set_aspect('equal')
            ax.set_title(f"Timestamp: {state['timestamp']}", fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.set_xticks(range(self.C))
            ax.set_yticks(range(self.R))
            ax.set_xlabel('Column', fontsize=12)
            ax.set_ylabel('Row', fontsize=12)
            
            # Plot all qubits
            positions = state['positions']
            for qubit, (r, c) in positions.items():
                ax.scatter(c, r, s=200, c='lightblue', edgecolors='black', linewidths=1.5, zorder=2)
                ax.text(c, r, str(qubit), ha='center', va='center', fontsize=10, fontweight='bold', zorder=3)
            
            # Highlight active pairs
            for q1, q2 in state['active_pairs']:
                if q1 in positions and q2 in positions:
                    r1, c1 = positions[q1]
                    r2, c2 = positions[q2]
                    ax.plot([c1, c2], [r1, r2], 'r-', linewidth=3, alpha=0.7, zorder=1)
                    
                    # Highlight active qubits in red
                    ax.scatter(c1, r1, s=250, c='red', edgecolors='darkred', linewidths=2.5, zorder=4)
                    ax.scatter(c2, r2, s=250, c='red', edgecolors='darkred', linewidths=2.5, zorder=4)
            
            # Add legend
            idle_patch = mpatches.Patch(color='lightblue', label='Idle Qubits')
            active_patch = mpatches.Patch(color='red', label='Active Gates')
            ax.legend(handles=[idle_patch, active_patch], loc='upper right')
        
        anim = FuncAnimation(fig, update, frames=len(self.states), interval=duration_per_frame, repeat=True)
        
        writer = PillowWriter(fps=1)
        anim.save(output_path, writer=writer)
        print(f"[OK] Animated GIF saved to {output_path}")
        plt.close()
    
    def create_movement_heatmap(self, output_path='qubit_heatmap.png'):
        """Generate a heatmap showing which grid positions are most frequently used."""
        if not self.states:
            self.parse_instructions()
        
        occupancy = np.zeros((self.R, self.C))
        
        for state in self.states:
            for qubit, (r, c) in state['positions'].items():
                occupancy[int(r), int(c)] += 1
        
        fig, ax = plt.subplots(figsize=(10, 10))
        im = ax.imshow(occupancy, cmap='hot', interpolation='nearest', origin='lower')
        ax.set_title('Qubit Occupancy Heatmap', fontsize=14, fontweight='bold')
        ax.set_xlabel('Column', fontsize=12)
        ax.set_ylabel('Row', fontsize=12)
        ax.set_xticks(range(self.C))
        ax.set_yticks(range(self.R))
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Number of Times Position Used', rotation=270, labelpad=20)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"[OK] Heatmap saved to {output_path}")
        plt.close()
    
    def print_movement_statistics(self):
        """Print statistics about qubit movement."""
        if not self.states:
            self.parse_instructions()
        
        total_moves = 0
        max_distance = 0
        qubit_distances = {}
        
        for i in range(1, len(self.states)):
            prev_state = self.states[i-1]['positions']
            curr_state = self.states[i]['positions']
            
            for qubit in curr_state:
                if qubit in prev_state:
                    r1, c1 = prev_state[qubit]
                    r2, c2 = curr_state[qubit]
                    dist = np.sqrt((r2 - r1)**2 + (c2 - c1)**2)
                    
                    if dist > 0.01:  # Movement threshold
                        total_moves += 1
                        max_distance = max(max_distance, dist)
                        
                        if qubit not in qubit_distances:
                            qubit_distances[qubit] = []
                        qubit_distances[qubit].append(dist)
        
        print("\n" + "="*60)
        print("QUBIT MOVEMENT STATISTICS")
        print("="*60)
        print(f"Total Timestamps: {len(self.states)}")
        print(f"Total Qubit Moves: {total_moves}")
        print(f"Max Single Move Distance: {max_distance:.2f} grid units")
        print(f"\nMost Active Qubits (by number of moves):")
        
        move_counts = {q: len(dists) for q, dists in qubit_distances.items()}
        sorted_qubits = sorted(move_counts.items(), key=lambda x: x[1], reverse=True)[:5]
        
        for qubit, count in sorted_qubits:
            avg_dist = np.mean(qubit_distances[qubit])
            print(f"  Qubit {qubit}: {count} moves, avg distance = {avg_dist:.2f}")
        
        print("="*60 + "\n")


def visualize_from_file(instruction_file='hardware_instructions.txt'):
    """Load instructions from a text file and generate all visualizations."""
    with open(instruction_file, 'r') as f:
        instructions = f.read().split('\n')
    
    viz = QubitMovementVisualizer(instructions)
    viz.parse_instructions()
    viz.print_movement_statistics()
    viz.create_static_plot()
    viz.create_movement_heatmap()
    viz.create_animated_gif()
    print("\n[DONE] All visualizations generated successfully!")


if __name__ == "__main__":
    # Example: Load from a saved instruction file
    # You can modify benchmark_runner.py to save final_instructions to a file
    
    print("Qubit Movement Visualizer")
    print("="*60)
    print("\nTo use this tool:")
    print("1. Save hardware instructions to 'hardware_instructions.txt'")
    print("2. Run: python visualize_movement.py")
    print("\nOr use programmatically:")
    print("  from visualize_movement import QubitMovementVisualizer")
    print("  viz = QubitMovementVisualizer(instructions_list)")
    print("  viz.create_static_plot()")
    print("="*60 + "\n")
    
    # Try to load from default file if it exists
    if Path('hardware_instructions.txt').exists():
        visualize_from_file()
    else:
        print("[WARN] No 'hardware_instructions.txt' found.")
        print("Please modify benchmark_runner.py to save instructions.")
