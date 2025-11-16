"""
2D Artificial Potential Field with Local Minima Handling.

Extends the basic APF with escape strategies for local minima.
"""
import numpy as np
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from potential_fields.apf_2d import APF2D


class APF2DWithLocalMinimaHandling(APF2D):
    """
    2D APF with local minima detection and escape strategies.
    
    Escape strategies:
    1. Random perturbation: Add random kick when stuck
    2. State memory: Add repulsive bias to visited regions
    3. Gradient alteration: Temporarily modify gains
    """
    
    def __init__(self, zeta=1.0, eta=1.0, d_star_goal=1.0, Q_star=0.5, 
                 step_size=0.1, max_iterations=1000, goal_threshold=0.1,
                 escape_strategy='random_perturbation',
                 stuck_threshold=0.01, stuck_steps=10,
                 perturbation_magnitude=0.5, perturbation_steps=5,
                 memory_decay=0.95, memory_weight=0.3,
                 gradient_boost_factor=2.0, gradient_boost_steps=10):
        """
        Initialize APF with local minima handling.
        
        Args:
            zeta: float - attractive potential gain
            eta: float - repulsive potential gain
            d_star_goal: float - distance threshold for attractive potential
            Q_star: float - influence distance for repulsive potential
            step_size: float - step size for gradient descent
            max_iterations: int - maximum path planning iterations
            goal_threshold: float - distance threshold to consider goal reached
            escape_strategy: str - 'random_perturbation', 'state_memory', 'gradient_alteration', or 'combined'
            stuck_threshold: float - distance threshold to consider stuck
            stuck_steps: int - number of steps with no progress to detect stuck
            perturbation_magnitude: float - magnitude of random perturbation
            perturbation_steps: int - number of steps to apply perturbation
            memory_decay: float - decay factor for visited region memory
            memory_weight: float - weight of memory-based repulsion
            gradient_boost_factor: float - factor to boost attractive gradient when stuck
            gradient_boost_steps: int - number of steps to apply gradient boost
        """
        super().__init__(zeta, eta, d_star_goal, Q_star, step_size, 
                        max_iterations, goal_threshold)
        
        self.escape_strategy = escape_strategy
        self.stuck_threshold = stuck_threshold
        self.stuck_steps = stuck_steps
        
        # Random perturbation parameters
        self.perturbation_magnitude = perturbation_magnitude
        self.perturbation_steps = perturbation_steps
        
        # State memory parameters
        self.memory_decay = memory_decay
        self.memory_weight = memory_weight
        self.visited_regions = []  # List of (position, weight) tuples
        
        # Gradient alteration parameters
        self.gradient_boost_factor = gradient_boost_factor
        self.gradient_boost_steps = gradient_boost_steps
        
        # State tracking
        self.stuck_counter = 0
        self.last_position = None
        self.escape_active = False
        self.escape_counter = 0
        self.local_minima_detected = []
    
    def _detect_stuck(self, current_pos):
        """
        Detect if robot is stuck in local minimum.
        
        Args:
            current_pos: np.array([x, y]) - current position
        
        Returns:
            bool: True if stuck
        """
        if self.last_position is None:
            self.last_position = current_pos.copy()
            return False
        
        # Check if position changed significantly
        movement = np.linalg.norm(current_pos - self.last_position)
        
        if movement < self.stuck_threshold:
            self.stuck_counter += 1
        else:
            self.stuck_counter = 0
        
        self.last_position = current_pos.copy()
        
        return self.stuck_counter >= self.stuck_steps
    
    def _add_random_perturbation(self, gradient):
        """
        Add random perturbation to gradient.
        
        Args:
            gradient: np.array([dx, dy]) - current gradient
        
        Returns:
            gradient: np.array([dx, dy]) - modified gradient
        """
        # Add random kick
        random_kick = np.random.randn(2) * self.perturbation_magnitude
        return gradient + random_kick
    
    def _add_memory_repulsion(self, q, gradient):
        """
        Add repulsion from visited regions.
        
        Args:
            q: np.array([x, y]) - current position
            gradient: np.array([dx, dy]) - current gradient
        
        Returns:
            gradient: np.array([dx, dy]) - modified gradient
        """
        memory_force = np.zeros_like(q)
        
        for visited_pos, weight in self.visited_regions:
            # Distance to visited region
            dist = np.linalg.norm(q - visited_pos)
            if dist < 1e-10:
                dist = 1e-10
            
            # Repulsive force from visited region
            direction = (q - visited_pos) / dist
            force_magnitude = self.memory_weight * weight / (dist**2 + 0.1)
            memory_force += direction * force_magnitude
        
        return gradient + memory_force
    
    def _update_memory(self, q):
        """Update visited regions memory."""
        # Add current position to memory
        self.visited_regions.append((q.copy(), 1.0))
        
        # Decay old memories
        self.visited_regions = [
            (pos, weight * self.memory_decay) 
            for pos, weight in self.visited_regions
            if weight * self.memory_decay > 0.01
        ]
    
    def _apply_gradient_alteration(self, q, q_goal, obstacles):
        """
        Temporarily boost attractive gradient or reduce repulsive.
        
        Args:
            q: np.array([x, y]) - current position
            q_goal: np.array([x, y]) - goal position
            obstacles: list of obstacles
        
        Returns:
            gradient: np.array([dx, dy]) - modified gradient
        """
        # Boost attractive gradient
        grad_attr = self.attractive_gradient(q, q_goal)
        grad_attr *= self.gradient_boost_factor
        
        # Reduce repulsive gradient
        grad_rep = sum(self.repulsive_gradient(q, obs) for obs in obstacles)
        grad_rep *= 0.5  # Reduce repulsion
        
        return grad_attr + grad_rep
    
    def total_gradient(self, q, q_goal, obstacles):
        """
        Compute total gradient with escape strategy if stuck.
        
        Args:
            q: np.array([x, y]) - current position
            q_goal: np.array([x, y]) - goal position
            obstacles: list of Polygon2D - obstacles
        
        Returns:
            gradient: np.array([dx, dy])
        """
        # Check if stuck
        is_stuck = self._detect_stuck(q)
        
        if is_stuck and not self.escape_active:
            # Detected local minimum
            self.local_minima_detected.append(q.copy())
            self.escape_active = True
            self.escape_counter = 0
            print(f"Local minimum detected at {q}, applying escape strategy: {self.escape_strategy}")
        
        # Compute base gradient
        if self.escape_active and self.escape_strategy == 'gradient_alteration':
            gradient = self._apply_gradient_alteration(q, q_goal, obstacles)
        else:
            gradient = super().total_gradient(q, q_goal, obstacles)
        
        # Apply escape strategies
        if self.escape_active:
            self.escape_counter += 1
            
            if self.escape_strategy == 'random_perturbation':
                gradient = self._add_random_perturbation(gradient)
                if self.escape_counter >= self.perturbation_steps:
                    self.escape_active = False
                    self.escape_counter = 0
                    self.stuck_counter = 0
            
            elif self.escape_strategy == 'state_memory':
                gradient = self._add_memory_repulsion(q, gradient)
                if self.escape_counter >= self.perturbation_steps:
                    self.escape_active = False
                    self.escape_counter = 0
                    self.stuck_counter = 0
            
            elif self.escape_strategy == 'gradient_alteration':
                if self.escape_counter >= self.gradient_boost_steps:
                    self.escape_active = False
                    self.escape_counter = 0
                    self.stuck_counter = 0
            
            elif self.escape_strategy == 'combined':
                # Use all strategies
                if self.escape_counter < self.perturbation_steps:
                    gradient = self._add_random_perturbation(gradient)
                gradient = self._add_memory_repulsion(q, gradient)
                gradient = self._apply_gradient_alteration(q, q_goal, obstacles)
                if self.escape_counter >= max(self.perturbation_steps, self.gradient_boost_steps):
                    self.escape_active = False
                    self.escape_counter = 0
                    self.stuck_counter = 0
        
        # Update memory (always, for state_memory strategy)
        if self.escape_strategy in ['state_memory', 'combined']:
            self._update_memory(q)
        
        return gradient
    
    def plan_path(self, start, goal, obstacles):
        """
        Plan path with local minima handling.
        
        Args:
            start: np.array([x, y]) - start position
            goal: np.array([x, y]) - goal position
            obstacles: list of Polygon2D - obstacles
        
        Returns:
            path: list of np.array([x, y]) - planned path
            success: bool - True if goal reached
            info: dict - additional information including local minima locations
        """
        # Reset state
        self.stuck_counter = 0
        self.last_position = None
        self.escape_active = False
        self.escape_counter = 0
        self.local_minima_detected = []
        self.visited_regions = []
        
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
                    'path_length': len(path),
                    'local_minima': self.local_minima_detected,
                    'num_local_minima': len(self.local_minima_detected)
                }
            
            # Compute gradient (with escape strategies if needed)
            gradient = self.total_gradient(q, goal, obstacles)
            grad_norm = np.linalg.norm(gradient)
            
            # Check for very small gradient (even after escape attempts)
            if grad_norm < 1e-6 and not self.escape_active:
                # Stuck and escape not working
                return path, False, {
                    'iterations': iteration + 1,
                    'final_distance': dist_to_goal,
                    'path_length': len(path),
                    'reason': 'local_minimum_unresolved',
                    'local_minima': self.local_minima_detected,
                    'num_local_minima': len(self.local_minima_detected)
                }
            
            # Normalize gradient and apply step size
            if grad_norm > 1e-6:
                direction = gradient / grad_norm
            else:
                # Very small gradient, use random direction
                direction = np.random.randn(2)
                direction = direction / np.linalg.norm(direction)
            
            step = self.step_size * direction
            q_new = q - step
            
            # Check collision
            collision = False
            for obs in obstacles:
                if obs.is_collision(q_new, margin=0.0):
                    collision = True
                    break
            
            if collision:
                # Try smaller step
                step = step * 0.5
                q_new = q - step
                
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
                        'reason': 'collision',
                        'local_minima': self.local_minima_detected,
                        'num_local_minima': len(self.local_minima_detected)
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
            'reason': 'max_iterations',
            'local_minima': self.local_minima_detected,
            'num_local_minima': len(self.local_minima_detected)
        }

