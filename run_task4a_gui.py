"""
GUI application for Task 4a: 2D Navigation Function with circular obstacles.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.utils.csv_reader import load_task4a_environment
from src.potential_fields.navigation_function_2d import NavigationFunction2D
from src.utils.animation import PathPlanningAnimator


class NavigationFunctionPlannerWrapper:
    """Wrapper to make NavigationFunction2D compatible with animation system."""
    
    def __init__(self, planner, goal, obstacles, boundary):
        self.planner = planner
        self.goal = goal
        # Store obstacles and boundary separately for navigation function
        self.obstacles = obstacles  # Non-boundary obstacles
        self.boundary = boundary
        # Store all obstacles combined for visualization
        self.all_obstacles = obstacles + ([boundary] if boundary else [])
    
    def total_potential(self, q, q_goal, obstacles):
        """
        Compute navigation function φ(q).
        
        Note: q_goal and obstacles parameters are ignored since they're stored in the wrapper.
        This matches the interface expected by the animation system.
        """
        return self.planner.phi(q, self.goal, self.obstacles, self.boundary)
    
    def total_gradient(self, q, q_goal, obstacles):
        """
        Compute gradient of navigation function.
        
        Note: q_goal and obstacles parameters are ignored since they're stored in the wrapper.
        This matches the interface expected by the animation system.
        """
        return self.planner.phi_gradient(q, self.goal, self.obstacles, self.boundary)
    
    def plan_path(self, start, goal, obstacles):
        """Plan path using navigation function."""
        return self.planner.plan_path(start, goal, self.obstacles, self.boundary)
    
    @property
    def goal_threshold(self):
        return self.planner.goal_threshold
    
    @property
    def max_iterations(self):
        return self.planner.max_iterations
    
    @property
    def step_size(self):
        return self.planner.step_size


def main():
    """Run Task 4a GUI application."""
    parser = argparse.ArgumentParser(description='Task 4a: 2D Navigation Function - Interactive GUI')
    parser.add_argument('--env-id', type=str, default='1',
                       help='Environment ID to test (e.g., "1")')
    parser.add_argument('--csv', type=str, default='Tasks/Task 4a Test Cases.csv',
                       help='Path to CSV file')
    parser.add_argument('--K', type=float, default=2.0,
                       help='Navigation function parameter K (default: 2.0)')
    parser.add_argument('--step-size', type=float, default=0.1,
                       help='Step size for path planning')
    parser.add_argument('--no-potential', action='store_true',
                       help='Hide navigation function visualization')
    parser.add_argument('--no-forces', action='store_true',
                       help='Hide force vectors')
    parser.add_argument('--precompute', action='store_true',
                       help='Pre-compute full path before showing GUI')
    
    args = parser.parse_args()
    
    print(f"\n{'='*60}")
    print("Task 4a: 2D Navigation Function (Rimon-Koditschek) - Interactive GUI")
    print(f"{'='*60}")
    
    # Load environment
    print(f"\nLoading environment {args.env_id}...")
    obstacles, boundary, start, goal, env_id = load_task4a_environment(args.csv, args.env_id)
    
    if not obstacles or start is None or goal is None:
        print(f"Error: Could not load environment {args.env_id}")
        return
    
    print(f"✓ Environment loaded:")
    print(f"  - Obstacles: {len(obstacles)}")
    print(f"  - Boundary: {'Yes' if boundary else 'No'}")
    if boundary:
        print(f"    Boundary center: {boundary.center}, radius: {boundary.radius}")
    print(f"  - Start: {start}")
    print(f"  - Goal: {goal}")
    
    # Initialize navigation function planner
    planner = NavigationFunction2D(
        K=args.K,
        step_size=args.step_size,
        max_iterations=2000,
        goal_threshold=0.1
    )
    
    # Create wrapper for animation compatibility
    planner_wrapper = NavigationFunctionPlannerWrapper(
        planner, goal, obstacles, boundary
    )
    
    print(f"\n✓ Navigation Function initialized:")
    print(f"  - K parameter: {args.K}")
    print(f"  - Step size: {args.step_size}")
    print(f"\nNote: Navigation functions guarantee no local minima!")
    
    # Create animator
    print(f"\n✓ Creating interactive GUI...")
    print(f"\n{'='*60}")
    print("GUI Controls:")
    print("  - Play: Start automatic path planning")
    print("  - Pause: Stop animation")
    print("  - Step: Perform one planning step manually")
    print("  - Reset: Reset to start position")
    print("  - Speed: Adjust animation speed")
    print(f"{'='*60}\n")
    
    animator = PathPlanningAnimator(
        obstacles=obstacles + ([boundary] if boundary else []),
        start=start,
        goal=goal,
        planner=planner_wrapper,
        bounds=None,
        show_potential=not args.no_potential,
        show_forces=not args.no_forces
    )
    
    # If precompute mode, compute full path first
    if args.precompute:
        print("Pre-computing full path...")
        path, success, info = planner.plan_path(start, goal, obstacles, boundary)
        print(f"Path computed: {len(path)} points, Success: {success}")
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

