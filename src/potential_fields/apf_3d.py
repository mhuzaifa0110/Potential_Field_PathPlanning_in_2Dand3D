"""
3D Artificial Potential Field (APF) path planning algorithm.

Implements attractive and repulsive potentials for navigation around spherical obstacles in 3D space.
"""
import numpy as np
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from obstacles.sphere_3d import Sphere3D


class APF3D:
    """
    3D Artificial Potential Field path planner.
    
    Uses attractive potential to goal and repulsive potential from obstacles.
    For 3D, attractive potential is quadratic: U_attr = 0.5 * k_att * ||q - q_goal||²
    """
    
    def __init__(self, zeta=1.0, eta=1.0, Q_star=0.5, 
                 step_size=0.1, max_iterations=1000, goal_threshold=0.1):
        """
        Initialize 3D APF planner.
        
        Args:
            zeta: float - attractive potential gain (k_att)
            eta: float - repulsive potential gain (k_rep)
            Q_star: float - influence distance for repulsive potential
            step_size: float - step size for gradient descent
            max_iterations: int - maximum path planning iterations
            goal_threshold: float - distance threshold to consider goal reached
        """
        self.zeta = zeta
        self.eta = eta
        self.Q_star = Q_star
        self.step_size = step_size
        self.max_iterations = max_iterations
        self.goal_threshold = goal_threshold
    
    def attractive_potential(self, q, q_goal):
        """
        Compute attractive potential at position q.
        
        For 3D: U_attr = 0.5 * k_att * ||q - q_goal||² (always quadratic)
        
        Args:
            q: np.array([x, y, z]) - current position
            q_goal: np.array([x, y, z]) - goal position
        
        Returns:
            potential: float
        """
        d = np.linalg.norm(q - q_goal)
        return 0.5 * self.zeta * d**2
    
    def attractive_gradient(self, q, q_goal):
        """
        Compute gradient of attractive potential.
        
        ∇U_attr = k_att * (q - q_goal)
        
        Args:
            q: np.array([x, y, z]) - current position
            q_goal: np.array([x, y, z]) - goal position
        
        Returns:
            gradient: np.array([dx, dy, dz])
        """
        if np.linalg.norm(q - q_goal) < 1e-10:
            return np.zeros_like(q)
        return self.zeta * (q - q_goal)
    
    def repulsive_potential(self, q, obstacle):
        """
        Compute repulsive potential from obstacle at position q.
        
        Args:
            q: np.array([x, y, z]) - current position
            obstacle: Sphere3D - obstacle
        
        Returns:
            potential: float
        """
        d = obstacle.distance_to_point(q)
        
        # Only repulsive if within influence distance
        if d <= self.Q_star:
            # Handle negative distances (inside obstacle)
            if d < 0:
                # Large penalty for being inside obstacle
                return 0.5 * self.eta * (1.0 / (abs(d) + 1e-6) - 1.0 / self.Q_star)**2
            else:
                return 0.5 * self.eta * (1.0 / d - 1.0 / self.Q_star)**2
        
        return 0.0
    
    def repulsive_gradient(self, q, obstacle):
        """
        Compute gradient of repulsive potential.
        
        Args:
            q: np.array([x, y, z]) - current position
            obstacle: Sphere3D - obstacle
        
        Returns:
            gradient: np.array([dx, dy, dz])
        """
        d = obstacle.distance_to_point(q)
        
        # Only repulsive if within influence distance
        if d <= self.Q_star:
            if d < 0:
                # Inside obstacle - strong repulsion
                d_abs = abs(d)
                grad_d = obstacle.distance_gradient(q)
                # Gradient: -η * (1/d - 1/Q*) * (1/d²) * ∇d
                return -self.eta * (1.0 / (d_abs + 1e-6) - 1.0 / self.Q_star) * (1.0 / (d_abs + 1e-6)**2) * grad_d
            else:
                # Outside obstacle
                grad_d = obstacle.distance_gradient(q)
                return -self.eta * (1.0 / d - 1.0 / self.Q_star) * (1.0 / d**2) * grad_d
        
        return np.zeros_like(q)
    
    def total_potential(self, q, q_goal, obstacles):
        """
        Compute total potential at position q.
        
        Args:
            q: np.array([x, y, z]) - current position
            q_goal: np.array([x, y, z]) - goal position
            obstacles: list of Sphere3D - obstacles
        
        Returns:
            potential: float
        """
        U_attr = self.attractive_potential(q, q_goal)
        U_rep = sum(self.repulsive_potential(q, obs) for obs in obstacles)
        return U_attr + U_rep
    
    def total_gradient(self, q, q_goal, obstacles):
        """
        Compute total gradient (force) at position q.
        
        Args:
            q: np.array([x, y, z]) - current position
            q_goal: np.array([x, y, z]) - goal position
            obstacles: list of Sphere3D - obstacles
        
        Returns:
            gradient: np.array([dx, dy, dz]) - negative gradient (force direction)
        """
        grad_attr = self.attractive_gradient(q, q_goal)
        grad_rep = sum(self.repulsive_gradient(q, obs) for obs in obstacles)
        return grad_attr + grad_rep
    
    def plan_path(self, start, goal, obstacles):
        """
        Plan path from start to goal avoiding obstacles.
        
        Args:
            start: np.array([x, y, z]) - start position
            goal: np.array([x, y, z]) - goal position
            obstacles: list of Sphere3D - obstacles
        
        Returns:
            path: list of np.array([x, y, z]) - planned path
            success: bool - True if goal reached
            info: dict - additional information (iterations, final_distance, etc.)
        """
        path = [start.copy()]
        q = start.copy()
        
        for iteration in range(self.max_iterations):
            # Check if goal reached
            dist_to_goal = np.linalg.norm(q - goal)
            if dist_to_goal < self.goal_threshold:
                path.append(goal.copy())
                return path, True, {
                    'iterations': iteration + 1,
                    'final_distance': dist_to_goal,
                    'path_length': len(path)
                }
            
            # Compute gradient (force)
            gradient = self.total_gradient(q, goal, obstacles)
            grad_norm = np.linalg.norm(gradient)
            
            # Check for local minimum (very small gradient)
            if grad_norm < 1e-6:
                # Stuck in local minimum
                return path, False, {
                    'iterations': iteration + 1,
                    'final_distance': dist_to_goal,
                    'path_length': len(path),
                    'reason': 'local_minimum'
                }
            
            # Normalize gradient and apply step size
            direction = gradient / grad_norm
            step = self.step_size * direction
            
            # Update position
            q_new = q - step  # Negative gradient (descend potential)
            
            # Check collision
            collision = False
            for obs in obstacles:
                if obs.is_collision(q_new, margin=0.0):
                    collision = True
                    break
            
            if collision:
                # Collision detected, try smaller step
                step = step * 0.5
                q_new = q - step
                
                # Check again
                collision = False
                for obs in obstacles:
                    if obs.is_collision(q_new, margin=0.0):
                        collision = True
                        break
                
                if collision:
                    # Still colliding, stuck
                    return path, False, {
                        'iterations': iteration + 1,
                        'final_distance': dist_to_goal,
                        'path_length': len(path),
                        'reason': 'collision'
                    }
            
            # Update position
            q = q_new
            path.append(q.copy())
        
        # Max iterations reached
        dist_to_goal = np.linalg.norm(q - goal)
        return path, False, {
            'iterations': self.max_iterations,
            'final_distance': dist_to_goal,
            'path_length': len(path),
            'reason': 'max_iterations'
        }


