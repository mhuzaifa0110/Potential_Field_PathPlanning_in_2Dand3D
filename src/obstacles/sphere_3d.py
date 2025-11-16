"""
3D Sphere obstacle class.
"""
import numpy as np


class Sphere3D:
    """Represents a 3D spherical obstacle."""
    
    def __init__(self, obstacle_id, center, radius, is_boundary=False):
        """
        Initialize sphere obstacle.
        
        Args:
            obstacle_id: str - identifier for the obstacle
            center: np.array([x, y, z]) or [x, y, z]
            radius: float
            is_boundary: bool - True if this is a boundary sphere
        """
        self.obstacle_id = obstacle_id
        self.center = np.array(center)
        self.radius = float(radius)
        self.is_boundary = is_boundary
    
    def distance_to_point(self, point):
        """
        Compute distance from point to sphere surface.
        
        Args:
            point: np.array([x, y, z])
        
        Returns:
            distance: float
            - For obstacles: positive outside, negative inside
            - For boundary: positive inside, negative outside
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
            point: np.array([x, y, z])
        
        Returns:
            gradient: np.array([dx, dy, dz]) - normalized direction vector
        """
        point = np.array(point)
        direction = point - self.center
        norm = np.linalg.norm(direction)
        
        if norm < 1e-10:
            # Point is at center, return arbitrary direction
            return np.array([1.0, 0.0, 0.0])
        
        if self.is_boundary:
            # For boundary, gradient points inward
            return -direction / norm
        else:
            # For obstacle, gradient points outward from center
            return direction / norm
    
    def is_collision(self, point, margin=0.0):
        """
        Check if point collides with sphere.
        
        Args:
            point: np.array([x, y, z])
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
        """Get bounding box of sphere."""
        return (
            self.center[0] - self.radius,
            self.center[0] + self.radius,
            self.center[1] - self.radius,
            self.center[1] + self.radius,
            self.center[2] - self.radius,
            self.center[2] + self.radius
        )


