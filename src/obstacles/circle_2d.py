"""
2D Circle obstacle class.
"""
import numpy as np


class Circle2D:
    """Represents a 2D circular obstacle."""
    
    def __init__(self, obstacle_id, center, radius, is_boundary=False):
        """
        Initialize circle obstacle.
        
        Args:
            obstacle_id: str - identifier for the obstacle
            center: np.array([x, y]) or [x, y]
            radius: float
            is_boundary: bool - True if this is a boundary circle
        """
        self.obstacle_id = obstacle_id
        self.center = np.array(center)
        self.radius = float(radius)
        self.is_boundary = is_boundary
    
    def distance_to_point(self, point):
        """
        Compute distance from point to circle boundary.
        
        Args:
            point: np.array([x, y])
        
        Returns:
            distance: float (negative if inside circle)
        """
        point = np.array(point)
        dist_to_center = np.linalg.norm(point - self.center)
        
        if self.is_boundary:
            # For boundary, distance is positive inside, negative outside
            return self.radius - dist_to_center
        else:
            # For obstacle, distance is positive outside, negative inside
            return dist_to_center - self.radius
    
    def distance_gradient(self, point):
        """
        Compute gradient of distance function.
        
        Args:
            point: np.array([x, y])
        
        Returns:
            gradient: np.array([dx, dy]) - normalized direction vector
        """
        point = np.array(point)
        direction = point - self.center
        norm = np.linalg.norm(direction)
        
        if norm < 1e-10:
            # Point is at center, return arbitrary direction
            return np.array([1.0, 0.0])
        
        if self.is_boundary:
            # For boundary, gradient points inward
            return -direction / norm
        else:
            # For obstacle, gradient points outward from center
            return direction / norm
    
    def is_collision(self, point, margin=0.0):
        """
        Check if point collides with circle.
        
        Args:
            point: np.array([x, y])
            margin: float - safety margin
        
        Returns:
            bool: True if collision
        """
        dist = self.distance_to_point(point)
        
        if self.is_boundary:
            # For boundary, collision if outside
            return dist < -margin
        else:
            # For obstacle, collision if inside
            return dist < margin
    
    def get_bounds(self):
        """Get bounding box of circle."""
        return (
            self.center[0] - self.radius,
            self.center[0] + self.radius,
            self.center[1] - self.radius,
            self.center[1] + self.radius
        )


