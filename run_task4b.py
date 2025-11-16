"""
Main script to run Task 4b: 3D Navigation Function with spherical obstacles.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path
import csv

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.utils.csv_reader import load_task4b_environment
from src.potential_fields.navigation_function_3d import NavigationFunction3D
from src.utils.visualization import plot_3d_environment, save_plot


def plot_3d_navigation_function(obstacles, boundary, start, goal, path, planner, 
                               title="3D Navigation Function", save_path=None):
    """
    Plot 3D environment with navigation function visualization.
    
    For 3D, we'll show:
    - Obstacles and boundary as spheres
    - Path trajectory
    - Optionally: isosurfaces or slices of φ
    """
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Compute bounds
    x_coords = [start[0], goal[0]]
    y_coords = [start[1], goal[1]]
    z_coords = [start[2], goal[2]]
    
    for obs in obstacles:
        bounds = obs.get_bounds()
        x_coords.extend([bounds[0], bounds[1]])
        y_coords.extend([bounds[2], bounds[3]])
        z_coords.extend([bounds[4], bounds[5]])
    
    if boundary:
        bounds = boundary.get_bounds()
        x_coords.extend([bounds[0], bounds[1]])
        y_coords.extend([bounds[2], bounds[3]])
        z_coords.extend([bounds[4], bounds[5]])
    
    margin = 1.0
    x_min, x_max = min(x_coords) - margin, max(x_coords) + margin
    y_min, y_max = min(y_coords) - margin, max(y_coords) + margin
    z_min, z_max = min(z_coords) - margin, max(z_coords) + margin
    
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_zlim(z_min, z_max)
    
    # Plot obstacles as wireframe spheres
    for obs in obstacles:
        u = np.linspace(0, 2 * np.pi, 20)
        v = np.linspace(0, np.pi, 20)
        x = obs.radius * np.outer(np.cos(u), np.sin(v)) + obs.center[0]
        y = obs.radius * np.outer(np.sin(u), np.sin(v)) + obs.center[1]
        z = obs.radius * np.outer(np.ones(np.size(u)), np.cos(v)) + obs.center[2]
        ax.plot_surface(x, y, z, alpha=0.4, color='red', 
                       edgecolor='black', linewidth=0.5)
    
    # Plot boundary if present
    if boundary:
        u = np.linspace(0, 2 * np.pi, 30)
        v = np.linspace(0, np.pi, 30)
        x = boundary.radius * np.outer(np.cos(u), np.sin(v)) + boundary.center[0]
        y = boundary.radius * np.outer(np.sin(u), np.sin(v)) + boundary.center[1]
        z = boundary.radius * np.outer(np.ones(np.size(u)), np.cos(v)) + boundary.center[2]
        ax.plot_wireframe(x, y, z, alpha=0.3, color='gray', linewidth=1)
    
    # Plot start and goal
    ax.scatter(*start, color='green', s=100, marker='o', 
              label='Start', edgecolors='darkgreen', linewidths=2)
    ax.scatter(*goal, color='green', s=150, marker='*', 
              label='Goal', edgecolors='darkgreen', linewidths=2)
    
    # Plot path
    if path is not None and len(path) > 0:
        path_array = np.array(path)
        ax.plot(path_array[:, 0], path_array[:, 1], path_array[:, 2], 
               'b-', linewidth=2, label='Path', alpha=0.8)
        ax.scatter(path_array[:, 0], path_array[:, 1], path_array[:, 2], 
                  c='blue', s=20, alpha=0.6)
    
    # Optional: Plot navigation function on slices (showing φ on coordinate planes)
    # This shows φ as 2D heatmaps on planes through the workspace
    try:
        # Slice 1: z = goal_z (horizontal slice through goal)
        slice_z = goal[2]
        resolution = 25
        x_slice = np.linspace(x_min, x_max, resolution)
        y_slice = np.linspace(y_min, y_max, resolution)
        X_slice, Y_slice = np.meshgrid(x_slice, y_slice)
        Z_slice = np.ones_like(X_slice) * slice_z
        Phi_slice = np.zeros_like(X_slice)
        
        for i in range(len(x_slice)):
            for j in range(len(y_slice)):
                q_slice = np.array([X_slice[j, i], Y_slice[j, i], slice_z])
                Phi_slice[j, i] = planner.phi(q_slice, goal, obstacles, boundary)
        
        # Normalize for colormap
        if Phi_slice.max() > 0:
            Phi_normalized = Phi_slice / Phi_slice.max()
        else:
            Phi_normalized = Phi_slice
        
        # Plot as a surface with color mapping
        ax.plot_surface(X_slice, Y_slice, Z_slice, 
                       facecolors=plt.cm.viridis(Phi_normalized),
                       alpha=0.4, linewidth=0, antialiased=False, shade=False)
    except Exception as e:
        print(f"Note: Could not plot navigation function slice: {e}")
        pass  # Skip if visualization fails
    
    ax.set_xlabel('X', fontsize=12)
    ax.set_ylabel('Y', fontsize=12)
    ax.set_zlabel('Z', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', fontsize=10)
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        return None, None
    
    return fig, ax


def run_task4b(csv_path, env_id, K=2.0, output_dir='results'):
    """
    Run Task 4b Navigation Function on a specific environment.
    
    Args:
        csv_path: path to CSV file with test cases
        env_id: str - environment ID to test
        K: float - navigation function parameter
        output_dir: str - directory to save results
    
    Returns:
        path, success, info
    """
    print(f"\n{'='*60}")
    print(f"Task 4b: 3D Navigation Function - Environment {env_id}")
    print(f"K parameter: {K}")
    print(f"{'='*60}")
    
    # Load environment
    obstacles, boundary, start, goal, loaded_env_id = load_task4b_environment(csv_path, env_id)
    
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
    planner = NavigationFunction3D(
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
    print(f"\nGenerating 3D visualization...")
    
    title = f"Task 4b - Env {env_id} - K={K} - {'SUCCESS' if success else 'FAILED'}"
    
    output_path = Path(output_dir) / f"task4b_env_{env_id}_K{K}.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    plot_3d_navigation_function(
        obstacles, boundary, start, goal, path, planner,
        title=title, save_path=str(output_path)
    )
    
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
            path, success, info = run_task4b(
                csv_path, env_id, K=K,
                output_dir=output_dir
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
    """Run Task 4b on all test cases or a specific one."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run Task 4b: 3D Navigation Function')
    parser.add_argument('--env-id', type=str, default=None,
                       help='Specific environment ID to test (e.g., "5")')
    parser.add_argument('--csv', type=str, default='Tasks/Task 4b Test Cases.csv',
                       help='Path to CSV file')
    parser.add_argument('--output-dir', type=str, default='results',
                       help='Output directory for results')
    parser.add_argument('--K', type=float, default=2.0,
                       help='Navigation function parameter K')
    parser.add_argument('--compare-K', action='store_true',
                       help='Compare different K values (2, 10, 50)')
    
    args = parser.parse_args()
    
    csv_path = args.csv
    
    if args.compare_K and args.env_id:
        # Compare K values for one environment
        compare_K_values(csv_path, args.env_id, output_dir=args.output_dir)
    elif args.env_id:
        # Run single environment
        run_task4b(csv_path, args.env_id, args.K, args.output_dir)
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
                path, success, info = run_task4b(
                    csv_path, env_id, args.K, args.output_dir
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

