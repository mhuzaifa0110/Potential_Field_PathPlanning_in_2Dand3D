"""
Visualization utilities for plotting paths, obstacles, and potential fields.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def plot_2d_environment(obstacles, start, goal, path=None, title="2D Environment", 
                       show_potential=False, potential_func=None, bounds=None):
    """
    Plot 2D environment with obstacles, start, goal, and path.
    
    Args:
        obstacles: list of Polygon2D or Circle2D
        start: np.array([x, y])
        goal: np.array([x, y])
        path: list of np.array([x, y]) - robot path
        title: str
        show_potential: bool - show potential field heatmap
        potential_func: function(q) -> float
        bounds: (x_min, x_max, y_min, y_max) or None for auto
    """
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Set bounds
    if bounds is None:
        x_min, x_max, y_min, y_max = _compute_bounds_2d(obstacles, start, goal, path)
    else:
        x_min, x_max, y_min, y_max = bounds
    
    margin = 0.5
    ax.set_xlim(x_min - margin, x_max + margin)
    ax.set_ylim(y_min - margin, y_max + margin)
    
    # Plot potential field if requested
    if show_potential and potential_func is not None:
        _plot_potential_field_2d(ax, potential_func, x_min, x_max, y_min, y_max)
    
    # Plot obstacles
    for obs in obstacles:
        if hasattr(obs, 'vertices'):  # Polygon
            polygon = Polygon(obs.vertices, closed=True, 
                            facecolor='red', edgecolor='black', alpha=0.6)
            ax.add_patch(polygon)
        elif hasattr(obs, 'center') and hasattr(obs, 'radius'):  # Circle
            circle = Circle(obs.center, obs.radius, 
                          facecolor='red', edgecolor='black', alpha=0.6)
            ax.add_patch(circle)
    
    # Plot start and goal
    ax.plot(start[0], start[1], 'go', markersize=12, label='Start', zorder=5)
    ax.plot(goal[0], goal[1], 'g*', markersize=15, label='Goal', zorder=5)
    
    # Plot path
    if path is not None and len(path) > 0:
        path_array = np.array(path)
        ax.plot(path_array[:, 0], path_array[:, 1], 'b-', linewidth=2, 
               label='Path', zorder=4)
        ax.plot(path_array[:, 0], path_array[:, 1], 'bo', markersize=3, zorder=4)
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_aspect('equal', adjustable='box')
    
    return fig, ax


def plot_3d_environment(obstacles, start, goal, path=None, title="3D Environment"):
    """
    Plot 3D environment with obstacles, start, goal, and path.
    
    Args:
        obstacles: list of Sphere3D
        start: np.array([x, y, z])
        goal: np.array([x, y, z])
        path: list of np.array([x, y, z])
        title: str
    """
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot obstacles as wireframe spheres
    for obs in obstacles:
        u = np.linspace(0, 2 * np.pi, 20)
        v = np.linspace(0, np.pi, 20)
        x = obs.radius * np.outer(np.cos(u), np.sin(v)) + obs.center[0]
        y = obs.radius * np.outer(np.sin(u), np.sin(v)) + obs.center[1]
        z = obs.radius * np.outer(np.ones(np.size(u)), np.cos(v)) + obs.center[2]
        ax.plot_surface(x, y, z, alpha=0.3, color='red', edgecolor='black')
    
    # Plot start and goal
    ax.scatter(*start, color='green', s=100, marker='o', label='Start')
    ax.scatter(*goal, color='green', s=100, marker='*', label='Goal')
    
    # Plot path
    if path is not None and len(path) > 0:
        path_array = np.array(path)
        ax.plot(path_array[:, 0], path_array[:, 1], path_array[:, 2], 
               'b-', linewidth=2, label='Path')
        ax.scatter(path_array[:, 0], path_array[:, 1], path_array[:, 2], 
                  c='blue', s=20)
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(title)
    ax.legend()
    
    return fig, ax


def _plot_potential_field_2d(ax, potential_func, x_min, x_max, y_min, y_max, 
                             resolution=50):
    """Plot potential field as heatmap."""
    x = np.linspace(x_min, x_max, resolution)
    y = np.linspace(y_min, y_max, resolution)
    X, Y = np.meshgrid(x, y)
    
    Z = np.zeros_like(X)
    for i in range(len(x)):
        for j in range(len(y)):
            q = np.array([X[j, i], Y[j, i]])
            Z[j, i] = potential_func(q)
    
    im = ax.contourf(X, Y, Z, levels=20, alpha=0.3, cmap='viridis')
    plt.colorbar(im, ax=ax, label='Potential')


def _compute_bounds_2d(obstacles, start, goal, path):
    """Compute bounding box for 2D plot."""
    x_coords = [start[0], goal[0]]
    y_coords = [start[1], goal[1]]
    
    if path is not None:
        path_array = np.array(path)
        x_coords.extend(path_array[:, 0])
        y_coords.extend(path_array[:, 1])
    
    for obs in obstacles:
        if hasattr(obs, 'get_bounds'):
            bounds = obs.get_bounds()
            x_coords.extend([bounds[0], bounds[1]])
            y_coords.extend([bounds[2], bounds[3]])
    
    return min(x_coords), max(x_coords), min(y_coords), max(y_coords)


def save_plot(fig, filepath):
    """Save plot to file."""
    fig.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close(fig)


