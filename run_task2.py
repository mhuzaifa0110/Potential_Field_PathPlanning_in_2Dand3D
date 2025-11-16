"""
Main script to run Task 2: 3D APF with spherical obstacles.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import csv

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.utils.csv_reader import load_task2_environment
from src.potential_fields.apf_3d import APF3D
from src.utils.visualization import plot_3d_environment, save_plot


def run_task2(csv_path, env_id, output_dir='results'):
    """
    Run Task 2 APF on a specific environment.
    
    Args:
        csv_path: path to CSV file with test cases
        env_id: str - environment ID to test
        output_dir: str - directory to save results
    
    Returns:
        path, success, info
    """
    print(f"\n{'='*60}")
    print(f"Task 2: 3D APF - Environment {env_id}")
    print(f"{'='*60}")
    
    # Load environment
    obstacles, start, goal, loaded_env_id = load_task2_environment(csv_path, env_id)
    
    if loaded_env_id != env_id:
        print(f"Warning: Requested env_id {env_id} but loaded {loaded_env_id}")
    
    print(f"\nEnvironment loaded:")
    print(f"  - Obstacles: {len(obstacles)}")
    print(f"  - Start: {start}")
    print(f"  - Goal: {goal}")
    
    # Initialize APF planner
    # Default parameters - can be tuned
    planner = APF3D(
        zeta=1.0,           # Attractive gain
        eta=2.0,            # Repulsive gain
        Q_star=1.0,         # Repulsive influence distance
        step_size=0.1,       # Step size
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
    print(f"\nGenerating 3D visualization...")
    
    fig, ax = plot_3d_environment(
        obstacles, start, goal, path,
        title=f"Task 2 - Environment {env_id} - {'SUCCESS' if success else 'FAILED'}"
    )
    
    # Save plot
    output_path = Path(output_dir) / f"task2_env_{env_id}.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_plot(fig, str(output_path))
    print(f"  - Saved to: {output_path}")
    
    return path, success, info


def main():
    """Run Task 2 on all test cases or a specific one."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run Task 2: 3D APF')
    parser.add_argument('--env-id', type=str, default=None,
                       help='Specific environment ID to test (e.g., "201")')
    parser.add_argument('--csv', type=str, default='Tasks/Task 2 Test Cases.csv',
                       help='Path to CSV file')
    parser.add_argument('--output-dir', type=str, default='results',
                       help='Output directory for results')
    parser.add_argument('--zeta', type=float, default=1.0,
                       help='Attractive potential gain')
    parser.add_argument('--eta', type=float, default=2.0,
                       help='Repulsive potential gain')
    parser.add_argument('--q-star', type=float, default=1.0,
                       help='Repulsive influence distance')
    parser.add_argument('--step-size', type=float, default=0.1,
                       help='Step size for path planning')
    
    args = parser.parse_args()
    
    csv_path = args.csv
    
    if args.env_id:
        # Run single environment
        run_task2(csv_path, args.env_id, args.output_dir)
    else:
        # Run all environments in CSV
        env_ids = set()
        with open(csv_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                env_id = row.get('Environment_ID', '').strip()
                if env_id and env_id != 'Environment_ID':
                    env_ids.add(env_id)
        
        env_ids = sorted(env_ids)
        print(f"Found {len(env_ids)} environments: {env_ids}")
        
        results = {}
        for env_id in env_ids:
            try:
                path, success, info = run_task2(csv_path, env_id, args.output_dir)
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


