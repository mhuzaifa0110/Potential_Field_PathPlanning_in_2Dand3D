"""
Main script to run Task 4a: 2D Navigation Function with circular obstacles.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import csv

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.utils.csv_reader import load_task4a_environment
from src.potential_fields.navigation_function_2d import NavigationFunction2D
from src.utils.visualization import plot_2d_environment, save_plot


def run_task4a(csv_path, env_id, K=2.0, output_dir='results', show_phi=True):
    """
    Run Task 4a Navigation Function on a specific environment.
    
    Args:
        csv_path: path to CSV file with test cases
        env_id: str - environment ID to test
        K: float - navigation function parameter
        output_dir: str - directory to save results
        show_phi: bool - show navigation function φ in plot
    
    Returns:
        path, success, info
    """
    print(f"\n{'='*60}")
    print(f"Task 4a: 2D Navigation Function - Environment {env_id}")
    print(f"K parameter: {K}")
    print(f"{'='*60}")
    
    # Load environment
    obstacles, boundary, start, goal, loaded_env_id = load_task4a_environment(csv_path, env_id)
    
    if loaded_env_id != env_id:
        print(f"Warning: Requested env_id {env_id} but loaded {loaded_env_id}")
    
    print(f"\nEnvironment loaded:")
    print(f"  - Obstacles: {len(obstacles)}")
    print(f"  - Boundary: {'Yes' if boundary else 'No'}")
    if boundary:
        print(f"    Boundary center: {boundary.center}, radius: {boundary.radius}")
    print(f"  - Start: {start}")
    print(f"  - Goal: {goal}")
    
    # Initialize navigation function planner
    planner = NavigationFunction2D(
        K=K,
        step_size=0.1,
        max_iterations=2000,
        goal_threshold=0.1
    )
    
    # Plan path
    print(f"\nPlanning path using navigation function...")
    path, success, info = planner.plan_path(start, goal, obstacles, boundary)
    
    print(f"\nPath planning results:")
    print(f"  - Success: {success}")
    print(f"  - Iterations: {info['iterations']}")
    print(f"  - Final distance to goal: {info['final_distance']:.3f}")
    print(f"  - Path length: {info['path_length']} points")
    if 'reason' in info:
        print(f"  - Reason: {info['reason']}")
    
    # Create visualization
    print(f"\nGenerating visualization...")
    
    # Create navigation function for visualization
    def phi_func(q):
        return planner.phi(q, goal, obstacles, boundary)
    
    # Combine obstacles and boundary for plotting
    all_obstacles = obstacles + ([boundary] if boundary else [])
    
    title = f"Task 4a - Env {env_id} - K={K} - {'SUCCESS' if success else 'FAILED'}"
    
    fig, ax = plot_2d_environment(
        all_obstacles, start, goal, path,
        title=title,
        show_potential=show_phi,
        potential_func=phi_func
    )
    
    # Save plot
    output_path = Path(output_dir) / f"task4a_env_{env_id}_K{K}.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_plot(fig, str(output_path))
    print(f"  - Saved to: {output_path}")
    
    return path, success, info


def compare_K_values(csv_path, env_id, K_values=[2, 10, 50], output_dir='results'):
    """Compare different K values on the same environment."""
    print(f"\n{'='*60}")
    print(f"Comparing K Values for Environment {env_id}")
    print(f"{'='*60}")
    
    results = {}
    for K in K_values:
        print(f"\n--- Testing K={K} ---")
        try:
            path, success, info = run_task4a(
                csv_path, env_id, K=K,
                output_dir=output_dir, show_phi=False
            )
            results[K] = {
                'success': success,
                'iterations': info['iterations'],
                'path_length': info['path_length'],
                'final_distance': info['final_distance']
            }
        except Exception as e:
            print(f"Error with K={K}: {e}")
            results[K] = {'error': str(e)}
    
    # Summary
    print(f"\n{'='*60}")
    print("Comparison Summary")
    print(f"{'='*60}")
    print(f"{'K':<10} {'Success':<10} {'Iterations':<12} {'Path Length':<12} {'Final Distance':<15}")
    print("-" * 70)
    for K, result in results.items():
        if 'error' in result:
            print(f"{K:<10} {'ERROR':<10}")
        else:
            print(f"{K:<10} {str(result['success']):<10} {result['iterations']:<12} "
                  f"{result['path_length']:<12} {result['final_distance']:<15.3f}")
    
    return results


def main():
    """Run Task 4a on all test cases or a specific one."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run Task 4a: 2D Navigation Function')
    parser.add_argument('--env-id', type=str, default=None,
                       help='Specific environment ID to test (e.g., "1")')
    parser.add_argument('--csv', type=str, default='Tasks/Task 4a Test Cases.csv',
                       help='Path to CSV file')
    parser.add_argument('--output-dir', type=str, default='results',
                       help='Output directory for results')
    parser.add_argument('--K', type=float, default=2.0,
                       help='Navigation function parameter K')
    parser.add_argument('--compare-K', action='store_true',
                       help='Compare different K values (2, 10, 50)')
    parser.add_argument('--no-phi', action='store_true',
                       help='Hide navigation function φ in plots')
    
    args = parser.parse_args()
    
    csv_path = args.csv
    
    if args.compare_K and args.env_id:
        # Compare K values for one environment
        compare_K_values(csv_path, args.env_id, output_dir=args.output_dir)
    elif args.env_id:
        # Run single environment
        run_task4a(csv_path, args.env_id, args.K, 
                  args.output_dir, show_phi=not args.no_phi)
    else:
        # Run all environments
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
                path, success, info = run_task4a(
                    csv_path, env_id, args.K, 
                    args.output_dir, show_phi=not args.no_phi
                )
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

