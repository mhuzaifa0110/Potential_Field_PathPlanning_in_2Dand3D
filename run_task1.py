"""
Main script to run Task 1: 2D APF with polygonal obstacles.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.utils.csv_reader import load_task1_environment
from src.potential_fields.apf_2d import APF2D
from src.utils.visualization import plot_2d_environment, save_plot


def run_task1(csv_path, env_id, output_dir='results'):
    """
    Run Task 1 APF on a specific environment.
    
    Args:
        csv_path: path to CSV file with test cases
        env_id: str - environment ID to test
        output_dir: str - directory to save results
    """
    print(f"\n{'='*60}")
    print(f"Task 1: 2D APF - Environment {env_id}")
    print(f"{'='*60}")
    
    # Load environment
    obstacles, start, goal, loaded_env_id = load_task1_environment(csv_path, env_id)
    
    if loaded_env_id != env_id:
        print(f"Warning: Requested env_id {env_id} but loaded {loaded_env_id}")
    
    print(f"\nEnvironment loaded:")
    print(f"  - Obstacles: {len(obstacles)}")
    print(f"  - Start: {start}")
    print(f"  - Goal: {goal}")
    
    # Initialize APF planner
    # Default parameters - can be tuned
    planner = APF2D(
        zeta=1.0,           # Attractive gain
        eta=2.0,            # Repulsive gain
        d_star_goal=2.0,    # Attractive potential threshold
        Q_star=1.0,         # Repulsive influence distance
        step_size=0.1,      # Step size
        max_iterations=2000,
        goal_threshold=0.1
    )
    
    # Plan path
    print(f"\nPlanning path...")
    path, success, info = planner.plan_path(start, goal, obstacles)
    
    print(f"\nPath planning results:")
    print(f"  - Success: {success}")
    print(f"  - Iterations: {info['iterations']}")
    print(f"  - Final distance to goal: {info['final_distance']:.3f}")
    print(f"  - Path length: {info['path_length']} points")
    if 'reason' in info:
        print(f"  - Reason: {info['reason']}")
    
    # Create visualization
    print(f"\nGenerating visualization...")
    
    # Create potential field function for visualization
    def potential_func(q):
        return planner.total_potential(q, goal, obstacles)
    
    fig, ax = plot_2d_environment(
        obstacles, start, goal, path,
        title=f"Task 1 - Environment {env_id} - {'SUCCESS' if success else 'FAILED'}",
        show_potential=True,
        potential_func=potential_func
    )
    
    # Save plot
    output_path = Path(output_dir) / f"task1_env_{env_id}.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_plot(fig, str(output_path))
    print(f"  - Saved to: {output_path}")
    
    return path, success, info


def main():
    """Run Task 1 on all test cases or a specific one."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run Task 1: 2D APF')
    parser.add_argument('--env-id', type=str, default=None,
                       help='Specific environment ID to test (e.g., "101")')
    parser.add_argument('--csv', type=str, default='Tasks/Task 1 Test Cases.csv',
                       help='Path to CSV file')
    parser.add_argument('--output-dir', type=str, default='results',
                       help='Output directory for results')
    
    args = parser.parse_args()
    
    csv_path = args.csv
    
    if args.env_id:
        # Run single environment
        run_task1(csv_path, args.env_id, args.output_dir)
    else:
        # Run all environments in CSV
        # First, find all unique environment IDs
        import csv as csv_module
        env_ids = set()
        with open(csv_path, 'r') as f:
            reader = csv_module.DictReader(f)
            for row in reader:
                env_id = row.get('Environment_ID', '').strip()
                if env_id and env_id != 'Environment_ID':
                    env_ids.add(env_id)
        
        env_ids = sorted(env_ids)
        print(f"Found {len(env_ids)} environments: {env_ids}")
        
        results = {}
        for env_id in env_ids:
            try:
                path, success, info = run_task1(csv_path, env_id, args.output_dir)
                results[env_id] = {'success': success, 'info': info}
            except Exception as e:
                print(f"Error processing environment {env_id}: {e}")
                results[env_id] = {'success': False, 'error': str(e)}
        
        # Summary
        print(f"\n{'='*60}")
        print("Summary")
        print(f"{'='*60}")
        successful = sum(1 for r in results.values() if r.get('success', False))
        print(f"Successful: {successful}/{len(results)}")
        for env_id, result in results.items():
            status = "✓" if result.get('success') else "✗"
            print(f"  {status} Environment {env_id}")


if __name__ == '__main__':
    main()



