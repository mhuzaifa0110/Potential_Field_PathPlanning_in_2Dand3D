"""
Animation utilities for path planning visualization.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Polygon, Circle, FancyBboxPatch
from matplotlib.widgets import Button, Slider
import matplotlib.patches as mpatches


class PathPlanningAnimator:
    """
    Animated visualization of path planning with interactive controls.
    """
    
    def __init__(self, obstacles, start, goal, planner, bounds=None, 
                 show_potential=True, show_forces=True):
        """
        Initialize animator.
        
        Args:
            obstacles: list of obstacle objects
            start: np.array([x, y]) - start position
            goal: np.array([x, y]) - goal position
            planner: APF planner instance
            bounds: (x_min, x_max, y_min, y_max) or None
            show_potential: bool - show potential field heatmap
            show_forces: bool - show force vectors
        """
        self.obstacles = obstacles
        self.start = np.array(start)
        self.goal = np.array(goal)
        self.planner = planner
        self.show_potential = show_potential
        self.show_forces = show_forces
        
        # Compute bounds
        if bounds is None:
            self.bounds = self._compute_bounds()
        else:
            self.bounds = bounds
        
        x_min, x_max, y_min, y_max = self.bounds
        margin = 0.5
        self.x_min = x_min - margin
        self.x_max = x_max + margin
        self.y_min = y_min - margin
        self.y_max = y_max + margin
        
        # Animation state
        self.path = []
        self.current_pos = start.copy()
        self.iteration = 0
        self.is_playing = False
        self.animation_speed = 50  # milliseconds per frame
        
        # Setup figure and axes
        self.fig = plt.figure(figsize=(14, 10))
        self.ax = self.fig.add_subplot(111)
        
        # Setup potential field
        if self.show_potential:
            self._setup_potential_field()
        
        # Setup static elements
        self._setup_static_elements()
        
        # Setup animation elements
        self._setup_animation_elements()
        
        # Setup controls
        self._setup_controls()
        
        # Create animation
        self.anim = None
        
    def _compute_bounds(self):
        """Compute bounding box."""
        x_coords = [self.start[0], self.goal[0]]
        y_coords = [self.start[1], self.goal[1]]
        
        for obs in self.obstacles:
            if hasattr(obs, 'get_bounds'):
                bounds = obs.get_bounds()
                x_coords.extend([bounds[0], bounds[1]])
                y_coords.extend([bounds[2], bounds[3]])
        
        return (min(x_coords), max(x_coords), min(y_coords), max(y_coords))
    
    def _setup_potential_field(self):
        """Setup potential field visualization."""
        resolution = 40
        x = np.linspace(self.x_min, self.x_max, resolution)
        y = np.linspace(self.y_min, self.y_max, resolution)
        X, Y = np.meshgrid(x, y)
        
        Z = np.zeros_like(X)
        for i in range(len(x)):
            for j in range(len(y)):
                q = np.array([X[j, i], Y[j, i]])
                Z[j, i] = self.planner.total_potential(q, self.goal, self.obstacles)
        
        self.potential_contour = self.ax.contourf(
            X, Y, Z, levels=20, alpha=0.3, cmap='viridis', zorder=0
        )
        self.fig.colorbar(self.potential_contour, ax=self.ax, label='Potential')
    
    def _setup_static_elements(self):
        """Setup static elements (obstacles, start, goal)."""
        self.ax.set_xlim(self.x_min, self.x_max)
        self.ax.set_ylim(self.y_min, self.y_max)
        self.ax.set_aspect('equal', adjustable='box')
        self.ax.grid(True, alpha=0.3)
        self.ax.set_xlabel('X', fontsize=12)
        self.ax.set_ylabel('Y', fontsize=12)
        self.ax.set_title('Path Planning Animation - Press Play to Start', fontsize=14, fontweight='bold')
        
        # Plot obstacles
        for obs in self.obstacles:
            if hasattr(obs, 'vertices'):  # Polygon
                polygon = Polygon(obs.vertices, closed=True, 
                                facecolor='red', edgecolor='black', 
                                alpha=0.7, linewidth=2, zorder=2)
                self.ax.add_patch(polygon)
            elif hasattr(obs, 'center') and hasattr(obs, 'radius'):  # Circle
                circle = Circle(obs.center, obs.radius, 
                              facecolor='red', edgecolor='black', 
                              alpha=0.7, linewidth=2, zorder=2)
                self.ax.add_patch(circle)
        
        # Plot start and goal
        self.start_marker, = self.ax.plot(
            self.start[0], self.start[1], 'go', 
            markersize=15, label='Start', zorder=5, markeredgecolor='darkgreen', 
            markeredgewidth=2
        )
        self.goal_marker, = self.ax.plot(
            self.goal[0], self.goal[1], 'g*', 
            markersize=20, label='Goal', zorder=5, markeredgecolor='darkgreen', 
            markeredgewidth=2
        )
        
        self.ax.legend(loc='upper right', fontsize=10)
    
    def _setup_animation_elements(self):
        """Setup animated elements (robot, path, forces)."""
        # Robot marker (will be updated)
        self.robot_marker, = self.ax.plot(
            [], [], 'bo', markersize=12, zorder=6, 
            markeredgecolor='darkblue', markeredgewidth=2, label='Robot'
        )
        
        # Path line (will be updated)
        self.path_line, = self.ax.plot(
            [], [], 'b-', linewidth=2, alpha=0.6, zorder=3, label='Path'
        )
        self.path_points, = self.ax.plot(
            [], [], 'b.', markersize=2, zorder=3
        )
        
        # Force vectors (will be updated)
        if self.show_forces:
            self.force_quiver = None
        
        # Status text
        self.status_text = self.ax.text(
            0.02, 0.98, '', transform=self.ax.transAxes,
            fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
            zorder=10
        )
    
    def _setup_controls(self):
        """Setup interactive controls."""
        # Create control panel area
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
        
        # Store references
        self.control_axes = {
            'play': ax_play, 'reset': ax_reset, 'step': ax_step, 'speed': ax_speed
        }
    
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
        gradient = self.planner.total_gradient(self.current_pos, self.goal, self.obstacles)
        grad_norm = np.linalg.norm(gradient)
        
        if grad_norm < 1e-6:
            self.status_text.set_text('Stuck in Local Minimum')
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
        self.robot_marker.set_data([self.current_pos[0]], [self.current_pos[1]])
        
        # Update path
        if len(self.path) > 0:
            path_array = np.array(self.path)
            self.path_line.set_data(path_array[:, 0], path_array[:, 1])
            self.path_points.set_data(path_array[:, 0], path_array[:, 1])
        
        # Update force vectors
        if self.show_forces and len(self.path) > 0:
            gradient = self.planner.total_gradient(self.current_pos, self.goal, self.obstacles)
            grad_norm = np.linalg.norm(gradient)
            
            if grad_norm > 1e-6:
                # Remove old quiver
                if self.force_quiver is not None:
                    self.force_quiver.remove()
                
                # Create new quiver
                scale = 0.5
                self.force_quiver = self.ax.quiver(
                    self.current_pos[0], self.current_pos[1],
                    -gradient[0] * scale, -gradient[1] * scale,
                    angles='xy', scale_units='xy', scale=1,
                    color='orange', width=0.005, zorder=7
                )
        
        # Update status
        dist_to_goal = np.linalg.norm(self.current_pos - self.goal)
        status = f'Iteration: {self.iteration}\n'
        status += f'Distance to Goal: {dist_to_goal:.3f}\n'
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
            gradient = self.planner.total_gradient(self.current_pos, self.goal, self.obstacles)
            grad_norm = np.linalg.norm(gradient)
            
            if grad_norm < 1e-6:
                self.is_playing = False
                self.btn_play.label.set_text('Play')
                self.status_text.set_text('Stuck in Local Minimum')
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


def animate_precomputed_path(obstacles, start, goal, path, planner,
                             bounds=None, show_potential=True, 
                             show_forces=False, save_animation=False,
                             filename=None, interval=50):
    """
    Animate a pre-computed path.
    
    Args:
        obstacles: list of obstacles
        start: np.array([x, y])
        goal: np.array([x, y])
        path: list of np.array([x, y]) - pre-computed path
        planner: APF planner (for potential field visualization)
        bounds: tuple or None
        show_potential: bool
        show_forces: bool
        save_animation: bool
        filename: str
        interval: int - animation interval in ms
    
    Returns:
        anim: FuncAnimation instance
    """
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Compute bounds
    if bounds is None:
        x_coords = [start[0], goal[0]]
        y_coords = [start[1], goal[1]]
        for p in path:
            x_coords.append(p[0])
            y_coords.append(p[1])
        for obs in obstacles:
            if hasattr(obs, 'get_bounds'):
                b = obs.get_bounds()
                x_coords.extend([b[0], b[1]])
                y_coords.extend([b[2], b[3]])
        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)
        margin = 0.5
        bounds = (x_min - margin, x_max + margin, y_min - margin, y_max + margin)
    
    x_min, x_max, y_min, y_max = bounds
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, alpha=0.3)
    ax.set_xlabel('X', fontsize=12)
    ax.set_ylabel('Y', fontsize=12)
    ax.set_title('Path Planning Animation', fontsize=14, fontweight='bold')
    
    # Plot potential field
    if show_potential:
        resolution = 40
        x = np.linspace(x_min, x_max, resolution)
        y = np.linspace(y_min, y_max, resolution)
        X, Y = np.meshgrid(x, y)
        Z = np.zeros_like(X)
        for i in range(len(x)):
            for j in range(len(y)):
                q = np.array([X[j, i], Y[j, i]])
                Z[j, i] = planner.total_potential(q, goal, obstacles)
        ax.contourf(X, Y, Z, levels=20, alpha=0.3, cmap='viridis', zorder=0)
    
    # Plot obstacles
    for obs in obstacles:
        if hasattr(obs, 'vertices'):
            polygon = Polygon(obs.vertices, closed=True, 
                            facecolor='red', edgecolor='black', 
                            alpha=0.7, linewidth=2, zorder=2)
            ax.add_patch(polygon)
        elif hasattr(obs, 'center') and hasattr(obs, 'radius'):
            circle = Circle(obs.center, obs.radius, 
                          facecolor='red', edgecolor='black', 
                          alpha=0.7, linewidth=2, zorder=2)
            ax.add_patch(circle)
    
    # Plot start and goal
    ax.plot(start[0], start[1], 'go', markersize=15, 
           label='Start', zorder=5, markeredgecolor='darkgreen', markeredgewidth=2)
    ax.plot(goal[0], goal[1], 'g*', markersize=20, 
           label='Goal', zorder=5, markeredgecolor='darkgreen', markeredgewidth=2)
    
    # Animation elements
    path_line, = ax.plot([], [], 'b-', linewidth=2, alpha=0.6, zorder=3, label='Path')
    path_points, = ax.plot([], [], 'b.', markersize=2, zorder=3)
    robot_marker, = ax.plot([], [], 'bo', markersize=12, zorder=6, 
                            markeredgecolor='darkblue', markeredgewidth=2, label='Robot')
    
    ax.legend(loc='upper right', fontsize=10)
    
    # Status text
    status_text = ax.text(0.02, 0.98, '', transform=ax.transAxes,
                         fontsize=10, verticalalignment='top',
                         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                         zorder=10)
    
    def animate(frame):
        if frame < len(path):
            current_path = path[:frame+1]
            current_pos = path[frame]
            
            # Update path
            if len(current_path) > 0:
                path_array = np.array(current_path)
                path_line.set_data(path_array[:, 0], path_array[:, 1])
                path_points.set_data(path_array[:, 0], path_array[:, 1])
            
            # Update robot
            robot_marker.set_data([current_pos[0]], [current_pos[1]])
            
            # Update status
            dist_to_goal = np.linalg.norm(current_pos - goal)
            status = f'Frame: {frame+1}/{len(path)}\n'
            status += f'Distance to Goal: {dist_to_goal:.3f}'
            if dist_to_goal < planner.goal_threshold:
                status += '\n✓ GOAL REACHED!'
            status_text.set_text(status)
        
        return path_line, path_points, robot_marker, status_text
    
    anim = FuncAnimation(fig, animate, frames=len(path), 
                        interval=interval, repeat=True, blit=False)
    
    if save_animation and filename:
        try:
            anim.save(filename, writer='pillow', fps=1000//interval)
            print(f"Animation saved to {filename}")
        except Exception as e:
            print(f"Error saving animation: {e}")
            print("Note: GIF saving requires 'pillow' package")
    
    return anim, fig


def animate_path_planning_real_time(obstacles, start, goal, planner, 
                                   bounds=None, show_potential=True, 
                                   show_forces=True, save_animation=False, 
                                   filename=None):
    """
    Create a real-time animation showing path planning as it happens.
    
    Args:
        obstacles: list of obstacles
        start: np.array([x, y])
        goal: np.array([x, y])
        planner: APF planner
        bounds: tuple or None
        show_potential: bool
        show_forces: bool
        save_animation: bool - save as GIF/movie
        filename: str - output filename
    
    Returns:
        animator: PathPlanningAnimator instance
    """
    animator = PathPlanningAnimator(
        obstacles, start, goal, planner, bounds, 
        show_potential, show_forces
    )
    
    if save_animation and filename:
        # Pre-compute full path first
        path, success, info = planner.plan_path(start, goal, obstacles)
        
        # Use the pre-computed path animation function
        anim, fig = animate_precomputed_path(
            obstacles, start, goal, path, planner,
            bounds=bounds, show_potential=show_potential,
            show_forces=False, save_animation=True,
            filename=filename, interval=50
        )
        plt.close(fig)
        return animator
    
    return animator

