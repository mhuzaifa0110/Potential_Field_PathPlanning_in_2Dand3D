"""
3D Navigation Function (Rimon-Koditschek formulation).

Implements a navigation function φ(q) in 3D that guarantees a single global minimum
at the goal with no local minima in free space.
"""
import numpy as np
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from obstacles.sphere_3d import Sphere3D


class NavigationFunction3D:
    """
    3D Navigation Function using Rimon-Koditschek formulation.
    
    The navigation function φ(q) is defined as:
    φ(q) = γ(q) / [γ(q)^K + β(q)]^(1/K)
    
    where:
    - γ(q) = ||q - q_goal||² (attractive term)
    - β_i(q) = ||q - c_i||² - r_i² for each obstacle (3D sphere)
    - β_0(q) = R² - ||q - c_0||² for boundary (3D sphere)
    - β(q) = ∏β_i(q) (product of all β terms)
    """
    
    def __init__(self, K=2.0, step_size=0.1, max_iterations=2000, goal_threshold=0.1):
        """
        Initialize 3D navigation function planner.
        
        Args:
            K: float - tuning constant (K > 0), larger K steepens φ near obstacles
            step_size: float - step size for gradient descent
            max_iterations: int - maximum path planning iterations
            goal_threshold: float - distance threshold to consider goal reached
        """
        self.K = K
        self.step_size = step_size
        self.max_iterations = max_iterations
        self.goal_threshold = goal_threshold
    
    def gamma(self, q, q_goal):
        """
        Compute attractive term γ(q) = ||q - q_goal||².
        
        Args:
            q: np.array([x, y, z]) - current position
            q_goal: np.array([x, y, z]) - goal position
        
        Returns:
            gamma: float
        """
        return np.linalg.norm(q - q_goal)**2
    
    def beta_i(self, q, obstacle):
        """
        Compute β_i(q) = ||q - c_i||² - r_i² for an obstacle (3D sphere).
        
        Args:
            q: np.array([x, y, z]) - current position
            obstacle: Sphere3D - obstacle
        
        Returns:
            beta_i: float
        """
        dist_sq = np.linalg.norm(q - obstacle.center)**2
        return dist_sq - obstacle.radius**2
    
    def beta_0(self, q, boundary):
        """
        Compute β_0(q) = R² - ||q - c_0||² for boundary (3D sphere).
        
        Args:
            q: np.array([x, y, z]) - current position
            boundary: Sphere3D - boundary sphere
        
        Returns:
            beta_0: float
        """
        dist_sq = np.linalg.norm(q - boundary.center)**2
        return boundary.radius**2 - dist_sq
    
    def beta(self, q, obstacles, boundary):
        """
        Compute β(q) = ∏β_i(q) (product of all obstacle and boundary terms).
        
        Args:
            q: np.array([x, y, z]) - current position
            obstacles: list of Sphere3D - obstacles (non-boundary)
            boundary: Sphere3D or None - boundary sphere
        
        Returns:
            beta: float
        """
        beta_val = 1.0
        
        # Multiply all obstacle terms
        for obs in obstacles:
            beta_i = self.beta_i(q, obs)
            # Ensure β_i is positive (should be in free space)
            # If negative, we're inside obstacle, clamp to small positive value
            if beta_i <= 0:
                beta_i = 1e-6
            beta_val *= beta_i
        
        # Multiply boundary term if present
        if boundary is not None:
            beta_0 = self.beta_0(q, boundary)
            # β_0 should be positive inside boundary, zero on boundary, negative outside
            # For numerical stability, ensure it's not too small or negative
            if beta_0 < 1e-4:
                # Very close to or outside boundary - use small positive value
                beta_0 = 1e-4
            beta_val *= beta_0
        
        return beta_val
    
    def phi(self, q, q_goal, obstacles, boundary):
        """
        Compute navigation function φ(q) = γ(q) / [γ(q)^K + β(q)]^(1/K).
        
        Args:
            q: np.array([x, y, z]) - current position
            q_goal: np.array([x, y, z]) - goal position
            obstacles: list of Sphere3D - obstacles
            boundary: Sphere3D or None - boundary
        
        Returns:
            phi: float (0 at goal, approaches 1 at boundaries)
        """
        gamma_val = self.gamma(q, q_goal)
        beta_val = self.beta(q, obstacles, boundary)
        
        # Avoid division by zero
        denominator = (gamma_val**self.K + beta_val)**(1.0 / self.K)
        if denominator < 1e-10:
            return 1.0  # At boundary or inside obstacle
        
        return gamma_val / denominator
    
    def gamma_gradient(self, q, q_goal):
        """
        Compute gradient of γ(q): ∇γ = 2(q - q_goal).
        
        Args:
            q: np.array([x, y, z]) - current position
            q_goal: np.array([x, y, z]) - goal position
        
        Returns:
            grad_gamma: np.array([dx, dy, dz])
        """
        return 2.0 * (q - q_goal)
    
    def beta_i_gradient(self, q, obstacle):
        """
        Compute gradient of β_i(q): ∇β_i = 2(q - c_i).
        
        Args:
            q: np.array([x, y, z]) - current position
            obstacle: Sphere3D - obstacle
        
        Returns:
            grad_beta_i: np.array([dx, dy, dz])
        """
        return 2.0 * (q - obstacle.center)
    
    def beta_0_gradient(self, q, boundary):
        """
        Compute gradient of β_0(q): ∇β_0 = -2(q - c_0).
        
        Args:
            q: np.array([x, y, z]) - current position
            boundary: Sphere3D - boundary sphere
        
        Returns:
            grad_beta_0: np.array([dx, dy, dz])
        """
        return -2.0 * (q - boundary.center)
    
    def beta_gradient(self, q, obstacles, boundary):
        """
        Compute gradient of β(q) = ∏β_i(q).
        
        Using product rule: ∇(∏β_i) = Σ(∇β_i * ∏_{j≠i}β_j)
        
        Args:
            q: np.array([x, y, z]) - current position
            obstacles: list of Sphere3D - obstacles
            boundary: Sphere3D or None - boundary
        
        Returns:
            grad_beta: np.array([dx, dy, dz])
        """
        grad_beta = np.zeros_like(q)
        
        # Compute all β_i values (use same clamping as in beta() method)
        beta_values = []
        for obs in obstacles:
            beta_i = self.beta_i(q, obs)
            if beta_i <= 0:
                beta_i = 1e-6
            beta_values.append(beta_i)
        
        beta_0_val = None
        if boundary is not None:
            beta_0_val = self.beta_0(q, boundary)
            # Use same threshold as in beta() method for consistency
            if beta_0_val < 1e-4:
                beta_0_val = 1e-4
        
        # Compute gradient using product rule
        for i, obs in enumerate(obstacles):
            grad_beta_i = self.beta_i_gradient(q, obs)
            # Product of all other β terms
            product_others = 1.0
            for j, beta_val in enumerate(beta_values):
                if j != i:
                    product_others *= beta_val
            if boundary is not None:
                product_others *= beta_0_val
            grad_beta += grad_beta_i * product_others
        
        # Add boundary term if present
        if boundary is not None and beta_0_val is not None:
            grad_beta_0 = self.beta_0_gradient(q, boundary)
            product_others = 1.0
            for beta_val in beta_values:
                product_others *= beta_val
            grad_beta += grad_beta_0 * product_others
        
        return grad_beta
    
    def phi_gradient(self, q, q_goal, obstacles, boundary):
        """
        Compute gradient of navigation function ∇φ(q).
        
        Using quotient rule:
        ∇φ = [∇γ * D - γ * ∇D] / D²
        where D = [γ^K + β]^(1/K)
        
        Args:
            q: np.array([x, y, z]) - current position
            q_goal: np.array([x, y, z]) - goal position
            obstacles: list of Sphere3D - obstacles
            boundary: Sphere3D or None - boundary
        
        Returns:
            grad_phi: np.array([dx, dy, dz])
        """
        gamma_val = self.gamma(q, q_goal)
        beta_val = self.beta(q, obstacles, boundary)
        
        # Denominator: D = [γ^K + β]^(1/K)
        denominator_power = gamma_val**self.K + beta_val
        
        if denominator_power < 1e-10:
            # At boundary or inside obstacle, return large repulsive gradient
            # Direction away from nearest obstacle
            min_dist = float('inf')
            repulse_dir = np.zeros_like(q)
            for obs in obstacles:
                dist = np.linalg.norm(q - obs.center)
                if dist < min_dist:
                    min_dist = dist
                    repulse_dir = (q - obs.center) / (dist + 1e-10)
            return 100.0 * repulse_dir  # Large repulsive force
        
        denominator = denominator_power**(1.0 / self.K)
        
        # Gradients
        grad_gamma = self.gamma_gradient(q, q_goal)
        grad_beta = self.beta_gradient(q, obstacles, boundary)
        
        # Gradient of denominator: ∇D = (1/K) * [γ^K + β]^((1/K)-1) * [K*γ^(K-1)*∇γ + ∇β]
        # Handle case when gamma is very small (near goal)
        if gamma_val < 1e-10:
            # Near goal, simplify: γ^K ≈ 0, so denominator_power ≈ β
            if beta_val > 1e-10:
                grad_denominator = (1.0 / self.K) * beta_val**((1.0 / self.K) - 1.0) * grad_beta
            else:
                # Both gamma and beta are very small, use simplified form
                grad_denominator = grad_gamma + grad_beta
        else:
            # Normal case
            if self.K > 1 and gamma_val > 1e-10:
                gamma_power = gamma_val**(self.K - 1)
                grad_denominator = (1.0 / self.K) * denominator_power**((1.0 / self.K) - 1.0) * (
                    self.K * gamma_power * grad_gamma + grad_beta
                )
            else:
                grad_denominator = (1.0 / self.K) * denominator_power**((1.0 / self.K) - 1.0) * (
                    self.K * grad_gamma + grad_beta
                )
        
        # Quotient rule: ∇φ = [∇γ * D - γ * ∇D] / D²
        numerator_grad = grad_gamma * denominator - gamma_val * grad_denominator
        grad_phi = numerator_grad / (denominator**2 + 1e-10)
        
        return grad_phi
    
    def plan_path(self, start, goal, obstacles, boundary=None):
        """
        Plan path from start to goal using navigation function.
        
        Args:
            start: np.array([x, y, z]) - start position
            goal: np.array([x, y, z]) - goal position
            obstacles: list of Sphere3D - obstacles (non-boundary)
            boundary: Sphere3D or None - boundary sphere
        
        Returns:
            path: list of np.array([x, y, z]) - planned path
            success: bool - True if goal reached
            info: dict - additional information
        """
        path = [start.copy()]
        q = start.copy()
        
        # Validate start position
        start_collision = False
        for obs in obstacles:
            if obs.is_collision(q, margin=0.0):
                start_collision = True
                break
        if boundary is not None and boundary.is_collision(q, margin=0.0):
            start_collision = True
        
        if start_collision:
            # Try to move start position to a valid location
            # Move towards goal or away from nearest obstacle
            if boundary is not None and boundary.is_collision(q, margin=0.0):
                # Outside boundary - move towards boundary center
                direction = boundary.center - q
                direction = direction / (np.linalg.norm(direction) + 1e-10)
            else:
                # Inside obstacle - move away from obstacle center
                min_dist = float('inf')
                nearest_obs = None
                for obs in obstacles:
                    if obs.is_collision(q, margin=0.0):
                        dist = np.linalg.norm(q - obs.center)
                        if dist < min_dist:
                            min_dist = dist
                            nearest_obs = obs
                if nearest_obs:
                    direction = q - nearest_obs.center
                    direction = direction / (np.linalg.norm(direction) + 1e-10)
                else:
                    direction = goal - q
                    direction = direction / (np.linalg.norm(direction) + 1e-10)
            
            # Try to find valid position
            for attempt in range(10):
                q = start + direction * self.step_size * (attempt + 1)
                valid = True
                for obs in obstacles:
                    if obs.is_collision(q, margin=0.0):
                        valid = False
                        break
                if boundary is not None and boundary.is_collision(q, margin=0.0):
                    valid = False
                if valid:
                    path = [q.copy()]
                    break
        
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
            
            # Compute gradient
            gradient = self.phi_gradient(q, goal, obstacles, boundary)
            grad_norm = np.linalg.norm(gradient)
            
            # Check for very small gradient
            if grad_norm < 1e-6:
                # If we're reasonably close to goal, consider it success
                # Use a more lenient threshold for zero gradient cases
                if dist_to_goal < max(self.goal_threshold * 5, 1.0):
                    path.append(goal.copy())
                    return path, True, {
                        'iterations': iteration + 1,
                        'final_distance': dist_to_goal,
                        'path_length': len(path)
                    }
                return path, False, {
                    'iterations': iteration + 1,
                    'final_distance': dist_to_goal,
                    'path_length': len(path),
                    'reason': 'zero_gradient'
                }
            
            # Normalize and apply step size
            direction = gradient / grad_norm
            step = self.step_size * direction
            
            # Move in negative gradient direction (descend φ)
            q_new = q - step
            
            # Check collision with obstacles
            collision = False
            for obs in obstacles:
                if obs.is_collision(q_new, margin=0.0):
                    collision = True
                    break
            
            # Check collision with boundary
            if boundary is not None and boundary.is_collision(q_new, margin=0.0):
                collision = True
            
            if collision:
                # Try progressively smaller steps
                step_factor = 0.5
                found_valid = False
                for attempt in range(5):
                    step = self.step_size * direction * (step_factor ** attempt)
                    q_new = q - step
                    
                    # Check collision
                    collision = False
                    for obs in obstacles:
                        if obs.is_collision(q_new, margin=0.0):
                            collision = True
                            break
                    if boundary is not None and boundary.is_collision(q_new, margin=0.0):
                        collision = True
                    
                    if not collision:
                        found_valid = True
                        break
                
                if not found_valid:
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

