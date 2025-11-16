"""
GUI application for Task 4b: 3D Navigation Function with spherical obstacles.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, Slider
from pathlib import Path
import argparse

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.utils.csv_reader import load_task4b_environment
from src.potential_fields.navigation_function_3d import NavigationFunction3D


class NavigationFunction3DPlannerWrapper:
    """Wrapper to make NavigationFunction3D compatible with animation system."""
    
    def __init__(self, planner, goal, obstacles, boundary):
        self.planner = planner
        self.goal = goal
        self.obstacles = obstacles
        self.boundary = boundary
    
    def total_potential(self, q, q_goal, obstacles):
        """
        Compute navigation function φ(q).
        
        Note: q_goal and obstacles parameters are ignored since they're stored in the wrapper.
        """
        return self.planner.phi(q, self.goal, self.obstacles, self.boundary)
    
    def total_gradient(self, q, q_goal, obstacles):
        """
        Compute gradient of navigation function.
        
        Note: q_goal and obstacles parameters are ignored since they're stored in the wrapper.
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


class Task4bAnimator3D:
    """
    Animated 3D visualization of navigation function path planning.
    """
    
    def __init__(self, obstacles, boundary, start, goal, planner, bounds=None):
        """
        Initialize 3D animator.
        
        Args:
            obstacles: list of Sphere3D
            boundary: Sphere3D or None
            start: np.array([x, y, z])
            goal: np.array([x, y, z])
            planner: NavigationFunction3D planner
            bounds: (x_min, x_max, y_min, y_max, z_min, z_max) or None
        """
        self.obstacles = obstacles
        self.boundary = boundary
        self.start = np.array(start)
        self.goal = np.array(goal)
        self.planner = planner
        
        # Compute bounds
        if bounds is None:
            self.bounds = self._compute_bounds()
        else:
            self.bounds = bounds
        
        x_min, x_max, y_min, y_max, z_min, z_max = self.bounds
        margin = 1.0
        
        # Animation state
        self.path = []
        self.current_pos = start.copy()
        self.iteration = 0
        self.is_playing = False
        self.animation_speed = 50
        
        # Setup figure and axes
        self.fig = plt.figure(figsize=(14, 10))
        self.ax = self.fig.add_subplot(111, projection='3d')
        
        # Setup static elements
        self._setup_static_elements()
        
        # Setup animation elements
        self._setup_animation_elements()
        
        # Setup controls
        self._setup_controls()
        
        self.anim = None
    
    def _compute_bounds(self):
        """Compute bounding box."""
        x_coords = [self.start[0], self.goal[0]]
        y_coords = [self.start[1], self.goal[1]]
        z_coords = [self.start[2], self.goal[2]]
        
        for obs in self.obstacles:
            bounds = obs.get_bounds()
            x_coords.extend([bounds[0], bounds[1]])
            y_coords.extend([bounds[2], bounds[3]])
            z_coords.extend([bounds[4], bounds[5]])
        
        if self.boundary:
            bounds = self.boundary.get_bounds()
            x_coords.extend([bounds[0], bounds[1]])
            y_coords.extend([bounds[2], bounds[3]])
            z_coords.extend([bounds[4], bounds[5]])
        
        return (min(x_coords), max(x_coords), min(y_coords), max(y_coords),
                min(z_coords), max(z_coords))
    
    def _setup_static_elements(self):
        """Setup static elements (obstacles, boundary, start, goal)."""
        x_min, x_max, y_min, y_max, z_min, z_max = self.bounds
        margin = 1.0
        
        self.ax.set_xlim(x_min - margin, x_max + margin)
        self.ax.set_ylim(y_min - margin, y_max + margin)
        self.ax.set_zlim(z_min - margin, z_max + margin)
        
        self.ax.set_xlabel('X', fontsize=12)
        self.ax.set_ylabel('Y', fontsize=12)
        self.ax.set_zlabel('Z', fontsize=12)
        self.ax.set_title('3D Navigation Function - Press Play to Start', 
                         fontsize=14, fontweight='bold')
        
        # Plot obstacles as wireframe spheres
        for obs in self.obstacles:
            u = np.linspace(0, 2 * np.pi, 20)
            v = np.linspace(0, np.pi, 20)
            x = obs.radius * np.outer(np.cos(u), np.sin(v)) + obs.center[0]
            y = obs.radius * np.outer(np.sin(u), np.sin(v)) + obs.center[1]
            z = obs.radius * np.outer(np.ones(np.size(u)), np.cos(v)) + obs.center[2]
            self.ax.plot_surface(x, y, z, alpha=0.4, color='red', 
                               edgecolor='black', linewidth=0.5)
        
        # Plot boundary if present
        if self.boundary:
            u = np.linspace(0, 2 * np.pi, 30)
            v = np.linspace(0, np.pi, 30)
            x = self.boundary.radius * np.outer(np.cos(u), np.sin(v)) + self.boundary.center[0]
            y = self.boundary.radius * np.outer(np.sin(u), np.sin(v)) + self.boundary.center[1]
            z = self.boundary.radius * np.outer(np.ones(np.size(u)), np.cos(v)) + self.boundary.center[2]
            self.ax.plot_wireframe(x, y, z, alpha=0.3, color='gray', linewidth=1)
        
        # Plot start and goal
        self.ax.scatter(*self.start, color='green', s=100, marker='o', 
                       label='Start', edgecolors='darkgreen', linewidths=2)
        self.ax.scatter(*self.goal, color='green', s=150, marker='*', 
                       label='Goal', edgecolors='darkgreen', linewidths=2)
        
        self.ax.legend(loc='upper left', fontsize=10)
    
    def _setup_animation_elements(self):
        """Setup animated elements (robot, path)."""
        # Robot marker
        self.robot_marker = self.ax.scatter([], [], [], c='blue', s=100, 
                                           marker='o', zorder=10)
        
        # Path line
        self.path_line, = self.ax.plot([], [], [], 'b-', linewidth=2, 
                                       alpha=0.6, label='Path', zorder=5)
        self.path_points = self.ax.scatter([], [], [], c='blue', s=20, zorder=5)
        
        # Status text
        self.status_text = self.ax.text2D(
            0.02, 0.98, '', transform=self.ax.transAxes,
            fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        )
    
    def _setup_controls(self):
        """Setup interactive controls."""
        ax_play = plt.axes([0.02, 0.02, 0.08, 0.04])
        ax_reset = plt.axes([0.12, 0.02, 0.08, 0.04])
        ax_step = plt.axes([0.22, 0.02, 0.08, 0.04])
        ax_speed = plt.axes([0.35, 0.02, 0.15, 0.03])
        
        self.btn_play = Button(ax_play, 'Play', color='lightgreen', hovercolor='green')
        self.btn_reset = Button(ax_reset, 'Reset', color='lightcoral', hovercolor='red')
        self.btn_step = Button(ax_step, 'Step', color='lightblue', hovercolor='blue')
        self.slider_speed = Slider(ax_speed, 'Speed', 10, 200, valinit=50, valstep=10)
        
        self.btn_play.on_clicked(self._toggle_play)
        self.btn_reset.on_clicked(self._reset)
        self.btn_step.on_clicked(self._step)
        self.slider_speed.on_changed(self._update_speed)
    
    def _toggle_play(self, event):
        """Toggle play/pause."""
        if not self.is_playing:
            self.start_animation()
        else:
            self.stop_animation()
    
    def _reset(self, event):
        """Reset animation."""
        self.stop_animation()
        self.path = []
        self.current_pos = self.start.copy()
        self.iteration = 0
        self._update_display()
        self.btn_play.label.set_text('Play')
    
    def _step(self, event):
        """Perform one step of path planning."""
        if self.is_playing:
            return
        
        # Check if goal reached
        dist_to_goal = np.linalg.norm(self.current_pos - self.goal)
        if dist_to_goal < self.planner.goal_threshold:
            self.status_text.set_text('Goal Reached!')
            return
        
        # Compute gradient
        gradient = self.planner.phi_gradient(self.current_pos, self.goal, 
                                            self.obstacles, self.boundary)
        grad_norm = np.linalg.norm(gradient)
        
        if grad_norm < 1e-6:
            self.status_text.set_text('Zero Gradient')
            return
        
        # Update position
        direction = gradient / grad_norm
        step = self.planner.step_size * direction
        q_new = self.current_pos - step
        
        # Check collision
        collision = False
        for obs in self.obstacles:
            if obs.is_collision(q_new, margin=0.0):
                collision = True
                break
        
        if self.boundary and self.boundary.is_collision(q_new, margin=0.0):
            collision = True
        
        if not collision:
            self.current_pos = q_new
            self.path.append(self.current_pos.copy())
            self.iteration += 1
        
        self._update_display()
    
    def _update_speed(self, val):
        """Update animation speed."""
        self.animation_speed = int(val)
        if self.anim:
            self.anim.event_source.interval = self.animation_speed
    
    def _update_display(self):
        """Update display elements."""
        # Update robot position
        self.robot_marker._offsets3d = ([self.current_pos[0]], 
                                       [self.current_pos[1]], 
                                       [self.current_pos[2]])
        
        # Update path
        if len(self.path) > 0:
            path_array = np.array(self.path)
            self.path_line.set_data(path_array[:, 0], path_array[:, 1])
            self.path_line.set_3d_properties(path_array[:, 2])
            self.path_points._offsets3d = (path_array[:, 0], 
                                          path_array[:, 1], 
                                          path_array[:, 2])
        
        # Update status
        dist_to_goal = np.linalg.norm(self.current_pos - self.goal)
        phi_val = self.planner.phi(self.current_pos, self.goal, 
                                  self.obstacles, self.boundary)
        status = f'Iteration: {self.iteration}\n'
        status += f'Distance to Goal: {dist_to_goal:.3f}\n'
        status += f'φ(q): {phi_val:.4f}\n'
        status += f'Path Length: {len(self.path)}'
        
        if dist_to_goal < self.planner.goal_threshold:
            status += '\n✓ GOAL REACHED!'
        
        self.status_text.set_text(status)
        
        self.fig.canvas.draw_idle()
    
    def start_animation(self):
        """Start automatic animation."""
        if self.is_playing:
            return
        
        self.is_playing = True
        self.btn_play.label.set_text('Pause')
        
        def animate(frame):
            if not self.is_playing:
                return
            
            # Check if goal reached
            dist_to_goal = np.linalg.norm(self.current_pos - self.goal)
            if dist_to_goal < self.planner.goal_threshold:
                self.is_playing = False
                self.btn_play.label.set_text('Play')
                self.status_text.set_text('Goal Reached!')
                return
            
            # Check max iterations
            if self.iteration >= self.planner.max_iterations:
                self.is_playing = False
                self.btn_play.label.set_text('Play')
                self.status_text.set_text('Max Iterations Reached')
                return
            
            # Perform one step
            gradient = self.planner.phi_gradient(self.current_pos, self.goal, 
                                                self.obstacles, self.boundary)
            grad_norm = np.linalg.norm(gradient)
            
            if grad_norm < 1e-6:
                self.is_playing = False
                self.btn_play.label.set_text('Play')
                self.status_text.set_text('Zero Gradient')
                return
            
            # Update position
            direction = gradient / grad_norm
            step = self.planner.step_size * direction
            q_new = self.current_pos - step
            
            # Check collision
            collision = False
            for obs in self.obstacles:
                if obs.is_collision(q_new, margin=0.0):
                    collision = True
                    break
            
            if self.boundary and self.boundary.is_collision(q_new, margin=0.0):
                collision = True
            
            if not collision:
                self.current_pos = q_new
                self.path.append(self.current_pos.copy())
                self.iteration += 1
            
            self._update_display()
        
        self.anim = FuncAnimation(
            self.fig, animate, interval=self.animation_speed, 
            blit=False, repeat=False
        )
        plt.show()
    
    def stop_animation(self):
        """Stop animation."""
        self.is_playing = False
        if self.anim:
            self.anim.event_source.stop()
        self.btn_play.label.set_text('Play')
    
    def show(self):
        """Show the interactive plot."""
        plt.show()


def main():
    """Run Task 4b GUI application."""
    parser = argparse.ArgumentParser(description='Task 4b: 3D Navigation Function - Interactive GUI')
    parser.add_argument('--env-id', type=str, default='5',
                       help='Environment ID to test (e.g., "5")')
    parser.add_argument('--csv', type=str, default='Tasks/Task 4b Test Cases.csv',
                       help='Path to CSV file')
    parser.add_argument('--K', type=float, default=2.0,
                       help='Navigation function parameter K (default: 2.0)')
    parser.add_argument('--step-size', type=float, default=0.1,
                       help='Step size for path planning')
    parser.add_argument('--precompute', action='store_true',
                       help='Pre-compute full path before showing GUI')
    
    args = parser.parse_args()
    
    print(f"\n{'='*60}")
    print("Task 4b: 3D Navigation Function (Rimon-Koditschek) - Interactive GUI")
    print(f"{'='*60}")
    
    # Load environment
    print(f"\nLoading environment {args.env_id}...")
    obstacles, boundary, start, goal, env_id = load_task4b_environment(args.csv, args.env_id)
    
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
    planner = NavigationFunction3D(
        K=args.K,
        step_size=args.step_size,
        max_iterations=2000,
        goal_threshold=0.1
    )
    
    print(f"\n✓ Navigation Function initialized:")
    print(f"  - K parameter: {args.K}")
    print(f"  - Step size: {args.step_size}")
    print(f"\nNote: Navigation functions guarantee no local minima!")
    
    # Create animator
    print(f"\n✓ Creating interactive 3D GUI...")
    print(f"\n{'='*60}")
    print("GUI Controls:")
    print("  - Play: Start automatic path planning")
    print("  - Pause: Stop animation")
    print("  - Step: Perform one planning step manually")
    print("  - Reset: Reset to start position")
    print("  - Speed: Adjust animation speed")
    print("  - Rotate: Click and drag to rotate 3D view")
    print("  - Zoom: Use mouse wheel to zoom")
    print(f"{'='*60}\n")
    
    animator = Task4bAnimator3D(
        obstacles=obstacles,
        boundary=boundary,
        start=start,
        goal=goal,
        planner=planner,
        bounds=None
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
    print("Opening interactive 3D GUI window...")
    print("Close the window to exit.\n")
    animator.show()


if __name__ == '__main__':
    main()

