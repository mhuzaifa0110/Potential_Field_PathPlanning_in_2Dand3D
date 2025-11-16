"""
GUI application for Task 1: 2D APF with interactive animation.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.utils.csv_reader import load_task1_environment
from src.potential_fields.apf_2d import APF2D
from src.utils.animation import PathPlanningAnimator, animate_path_planning_real_time


def main():
    """Run Task 1 GUI application."""
    parser = argparse.ArgumentParser(description='Task 1: 2D APF GUI with Animation')
    parser.add_argument('--env-id', type=str, default='101',
                       help='Environment ID to test (e.g., "101")')
    parser.add_argument('--csv', type=str, default='Tasks/Task 1 Test Cases.csv',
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
    parser.add_argument('--no-potential', action='store_true',
                       help='Hide potential field')
    parser.add_argument('--no-forces', action='store_true',
                       help='Hide force vectors')
    parser.add_argument('--precompute', action='store_true',
                       help='Pre-compute full path before animation')
    parser.add_argument('--save-gif', type=str, default=None,
                       help='Save animation as GIF (filename)')
    
    args = parser.parse_args()
    
    print(f"\n{'='*60}")
    print("Task 1: 2D APF - Interactive GUI with Animation")
    print(f"{'='*60}")
    
    # Load environment
    print(f"\nLoading environment {args.env_id}...")
    obstacles, start, goal, env_id = load_task1_environment(args.csv, args.env_id)
    
    if not obstacles or start is None or goal is None:
        print(f"Error: Could not load environment {args.env_id}")
        return
    
    print(f"✓ Environment loaded:")
    print(f"  - Obstacles: {len(obstacles)}")
    print(f"  - Start: {start}")
    print(f"  - Goal: {goal}")
    
    # Initialize planner
    planner = APF2D(
        zeta=args.zeta,
        eta=args.eta,
        d_star_goal=args.d_star,
        Q_star=args.q_star,
        step_size=args.step_size,
        max_iterations=2000,
        goal_threshold=0.1
    )
    
    print(f"\n✓ Planner initialized with parameters:")
    print(f"  - Zeta (attractive): {args.zeta}")
    print(f"  - Eta (repulsive): {args.eta}")
    print(f"  - d* (attractive threshold): {args.d_star}")
    print(f"  - Q* (repulsive influence): {args.q_star}")
    print(f"  - Step size: {args.step_size}")
    
    # Create animator
    print(f"\n✓ Creating interactive GUI...")
    print(f"\n{'='*60}")
    print("GUI Controls:")
    print("  - Play: Start automatic path planning")
    print("  - Pause: Stop animation (click Play again)")
    print("  - Step: Perform one planning step manually")
    print("  - Reset: Reset to start position")
    print("  - Speed: Adjust animation speed")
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
        animator.path = path
        animator.current_pos = path[-1] if path else start
        animator.iteration = len(path) - 1
        animator._update_display()
    
    # Save animation if requested
    if args.save_gif:
        print(f"\nSaving animation to {args.save_gif}...")
        animate_path_planning_real_time(
            obstacles, start, goal, planner,
            show_potential=not args.no_potential,
            show_forces=not args.no_forces,
            save_animation=True,
            filename=args.save_gif
        )
        return
    
    # Show interactive GUI
    print("Opening interactive GUI window...")
    print("Close the window to exit.\n")
    animator.show()


if __name__ == '__main__':
    main()



