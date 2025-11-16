"""
Main script to run Task 3: 2D APF with Local Minima Handling.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import csv

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.utils.csv_reader import load_task3_environment
from src.potential_fields.apf_2d_local_minima import APF2DWithLocalMinimaHandling
from src.utils.visualization import plot_2d_environment, save_plot


def run_task3(csv_path, env_id, escape_strategy='random_perturbation', 
              output_dir='results', show_potential=True):
    """
    Run Task 3 APF with local minima handling on a specific environment.
    
    Args:
        csv_path: path to CSV file with test cases
        env_id: str - environment ID to test
        escape_strategy: str - escape strategy to use
        output_dir: str - directory to save results
        show_potential: bool - show potential field in plot
    
    Returns:
        path, success, info
    """
    print(f"\n{'='*60}")
    print(f"Task 3: 2D APF with Local Minima Handling - Environment {env_id}")
    print(f"Escape Strategy: {escape_strategy}")
    print(f"{'='*60}")
    
    # Load environment
    obstacles, start, goal, loaded_env_id = load_task3_environment(csv_path, env_id)
    
    if loaded_env_id != env_id:
        print(f"Warning: Requested env_id {env_id} but loaded {loaded_env_id}")
    
    print(f"\nEnvironment loaded:")
    print(f"  - Obstacles: {len(obstacles)}")
    print(f"  - Start: {start}")
    print(f"  - Goal: {goal}")
    
    # Initialize APF planner with local minima handling
    planner = APF2DWithLocalMinimaHandling(
        zeta=1.0,
        eta=2.0,
        d_star_goal=2.0,
        Q_star=1.0,
        step_size=0.1,
        max_iterations=2000,
        goal_threshold=0.1,
        escape_strategy=escape_strategy,
        stuck_threshold=0.01,
        stuck_steps=10,
        perturbation_magnitude=0.5
    )
    
    # Plan path
    print(f"\nPlanning path with {escape_strategy} escape strategy...")
    path, success, info = planner.plan_path(start, goal, obstacles)
    
    print(f"\nPath planning results:")
    print(f"  - Success: {success}")
    print(f"  - Iterations: {info['iterations']}")
    print(f"  - Final distance to goal: {info['final_distance']:.3f}")
    print(f"  - Path length: {info['path_length']} points")
    print(f"  - Local minima detected: {info.get('num_local_minima', 0)}")
    
    if 'local_minima' in info and len(info['local_minima']) > 0:
        print(f"  - Local minimum locations:")
        for i, lm in enumerate(info['local_minima']):
            print(f"      {i+1}. {lm}")
    
    if 'reason' in info:
        print(f"  - Reason: {info['reason']}")
    
    # Create visualization
    print(f"\nGenerating visualization...")
    
    # Create potential field function
    def potential_func(q):
        return planner.total_potential(q, goal, obstacles)
    
    # Create title
    title = f"Task 3 - Env {env_id} - {escape_strategy} - {'SUCCESS' if success else 'FAILED'}"
    if info.get('num_local_minima', 0) > 0:
        title += f" ({info['num_local_minima']} local minima)"
    
    fig, ax = plot_2d_environment(
        obstacles, start, goal, path,
        title=title,
        show_potential=show_potential,
        potential_func=potential_func
    )
    
    # Mark local minima locations
    if 'local_minima' in info and len(info['local_minima']) > 0:
        for i, lm in enumerate(info['local_minima']):
            ax.plot(lm[0], lm[1], 'rx', markersize=15, markeredgewidth=3,
                   label='Local Minima' if i == 0 else '', zorder=6)
        ax.legend()
    
    # Save plot
    output_path = Path(output_dir) / f"task3_env_{env_id}_{escape_strategy}.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_plot(fig, str(output_path))
    print(f"  - Saved to: {output_path}")
    
    return path, success, info


def compare_escape_strategies(csv_path, env_id, output_dir='results'):
    """Compare different escape strategies on the same environment."""
    strategies = ['random_perturbation', 'state_memory', 'gradient_alteration', 'combined']
    
    print(f"\n{'='*60}")
    print(f"Comparing Escape Strategies for Environment {env_id}")
    print(f"{'='*60}")
    
    results = {}
    for strategy in strategies:
        print(f"\n--- Testing {strategy} ---")
        try:
            path, success, info = run_task3(
                csv_path, env_id, escape_strategy=strategy,
                output_dir=output_dir, show_potential=False
            )
            results[strategy] = {
                'success': success,
                'iterations': info['iterations'],
                'path_length': info['path_length'],
                'final_distance': info['final_distance'],
                'num_local_minima': info.get('num_local_minima', 0)
            }
        except Exception as e:
            print(f"Error with {strategy}: {e}")
            results[strategy] = {'error': str(e)}
    
    # Summary
    print(f"\n{'='*60}")
    print("Comparison Summary")
    print(f"{'='*60}")
    print(f"{'Strategy':<25} {'Success':<10} {'Iterations':<12} {'Path Length':<12} {'Local Minima':<12}")
    print("-" * 80)
    for strategy, result in results.items():
        if 'error' in result:
            print(f"{strategy:<25} {'ERROR':<10}")
        else:
            print(f"{strategy:<25} {str(result['success']):<10} {result['iterations']:<12} "
                  f"{result['path_length']:<12} {result['num_local_minima']:<12}")
    
    return results


def main():
    """Run Task 3 on all test cases or a specific one."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run Task 3: 2D APF with Local Minima Handling')
    parser.add_argument('--env-id', type=str, default=None,
                       help='Specific environment ID to test (e.g., "301")')
    parser.add_argument('--csv', type=str, default='Tasks/Task 3 Test Cases.csv',
                       help='Path to CSV file')
    parser.add_argument('--output-dir', type=str, default='results',
                       help='Output directory for results')
    parser.add_argument('--escape-strategy', type=str,
                       choices=['random_perturbation', 'state_memory', 'gradient_alteration', 'combined'],
                       default='random_perturbation',
                       help='Escape strategy to use')
    parser.add_argument('--compare', action='store_true',
                       help='Compare all escape strategies')
    parser.add_argument('--no-potential', action='store_true',
                       help='Hide potential field in plots')
    
    args = parser.parse_args()
    
    csv_path = args.csv
    
    if args.compare and args.env_id:
        # Compare strategies for one environment
        compare_escape_strategies(csv_path, args.env_id, args.output_dir)
    elif args.env_id:
        # Run single environment
        run_task3(csv_path, args.env_id, args.escape_strategy, 
                 args.output_dir, show_potential=not args.no_potential)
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
                path, success, info = run_task3(
                    csv_path, env_id, args.escape_strategy, 
                    args.output_dir, show_potential=not args.no_potential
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
            num_lm = result.get('info', {}).get('num_local_minima', 0)
            print(f"  {status} Environment {env_id} - Local minima: {num_lm}")


if __name__ == '__main__':
    main()

