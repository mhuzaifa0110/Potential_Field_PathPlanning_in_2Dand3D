"""
GUI application for Task 3: 2D APF with Local Minima Handling.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.utils.csv_reader import load_task3_environment
from src.potential_fields.apf_2d_local_minima import APF2DWithLocalMinimaHandling
from src.utils.animation import PathPlanningAnimator


def main():
    """Run Task 3 GUI application."""
    parser = argparse.ArgumentParser(description='Task 3: 2D APF with Local Minima Handling')
    parser.add_argument('--env-id', type=str, default='301',
                       help='Environment ID to test (e.g., "301")')
    parser.add_argument('--csv', type=str, default='Tasks/Task 3 Test Cases.csv',
                       help='Path to CSV file')
    parser.add_argument('--zeta', type=float, default=1.0,
                       help='Attractive potential gain')
    parser.add_argument('--eta', type=float, default=2.0,
                       help='Repulsive potential gain')
    parser.add_argument('--d-star', type=float, default=2.0,
                       help='Attractive potential threshold')
    parser.add_argument('--q-star', type=float, default=1.0,
                       help='Repulsive influence distance')
    parser.add_argument('--step-size', type=float, default=0.1,
                       help='Step size for path planning')
    parser.add_argument('--escape-strategy', type=str, 
                       choices=['random_perturbation', 'state_memory', 'gradient_alteration', 'combined'],
                       default='random_perturbation',
                       help='Escape strategy for local minima')
    parser.add_argument('--stuck-threshold', type=float, default=0.01,
                       help='Distance threshold to detect stuck')
    parser.add_argument('--stuck-steps', type=int, default=10,
                       help='Number of steps with no progress to detect stuck')
    parser.add_argument('--perturbation-magnitude', type=float, default=0.5,
                       help='Magnitude of random perturbation')
    parser.add_argument('--no-potential', action='store_true',
                       help='Hide potential field')
    parser.add_argument('--no-forces', action='store_true',
                       help='Hide force vectors')
    parser.add_argument('--precompute', action='store_true',
                       help='Pre-compute full path before showing GUI')
    
    args = parser.parse_args()
    
    print(f"\n{'='*60}")
    print("Task 3: 2D APF with Local Minima Handling - Interactive GUI")
    print(f"{'='*60}")
    
    # Load environment
    print(f"\nLoading environment {args.env_id}...")
    obstacles, start, goal, env_id = load_task3_environment(args.csv, args.env_id)
    
    if not obstacles or start is None or goal is None:
        print(f"Error: Could not load environment {args.env_id}")
        return
    
    print(f"✓ Environment loaded:")
    print(f"  - Obstacles: {len(obstacles)}")
    print(f"  - Start: {start}")
    print(f"  - Goal: {goal}")
    
    # Initialize planner with local minima handling
    planner = APF2DWithLocalMinimaHandling(
        zeta=args.zeta,
        eta=args.eta,
        d_star_goal=args.d_star,
        Q_star=args.q_star,
        step_size=args.step_size,
        max_iterations=2000,
        goal_threshold=0.1,
        escape_strategy=args.escape_strategy,
        stuck_threshold=args.stuck_threshold,
        stuck_steps=args.stuck_steps,
        perturbation_magnitude=args.perturbation_magnitude
    )
    
    print(f"\n✓ Planner initialized:")
    print(f"  - Escape Strategy: {args.escape_strategy}")
    print(f"  - Stuck Detection: {args.stuck_threshold} threshold, {args.stuck_steps} steps")
    print(f"  - Perturbation Magnitude: {args.perturbation_magnitude}")
    
    # Create animator
    print(f"\n✓ Creating interactive GUI...")
    print(f"\n{'='*60}")
    print("GUI Controls:")
    print("  - Play: Start automatic path planning")
    print("  - Pause: Stop animation")
    print("  - Step: Perform one planning step manually")
    print("  - Reset: Reset to start position")
    print("  - Speed: Adjust animation speed")
    print(f"\nWatch for local minima detection messages!")
    print(f"{'='*60}\n")
    
    animator = PathPlanningAnimator(
        obstacles=obstacles,
        start=start,
        goal=goal,
        planner=planner,
        bounds=None,
        show_potential=not args.no_potential,
        show_forces=not args.no_forces
    )
    
    # If precompute mode, compute full path first
    if args.precompute:
        print("Pre-computing full path...")
        path, success, info = planner.plan_path(start, goal, obstacles)
        print(f"Path computed: {len(path)} points, Success: {success}")
        if 'local_minima' in info:
            print(f"Local minima detected: {info['num_local_minima']} locations")
            for i, lm in enumerate(info['local_minima']):
                print(f"  {i+1}. Local minimum at: {lm}")
        animator.path = path
        animator.current_pos = path[-1] if path else start
        animator.iteration = len(path) - 1
        animator._update_display()
    
    # Show interactive GUI
    print("Opening interactive GUI window...")
    print("Close the window to exit.\n")
    animator.show()


if __name__ == '__main__':
    main()

