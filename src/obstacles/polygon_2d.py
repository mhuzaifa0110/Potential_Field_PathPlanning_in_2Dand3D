"""
2D Polygon obstacle class.
"""
import numpy as np
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from utils.geometry import distance_to_segment, point_in_polygon


class Polygon2D:
    """Represents a 2D polygonal obstacle."""
    
    def __init__(self, obstacle_id, vertices):
        """
        Initialize polygon obstacle.
        
        Args:
            obstacle_id: str - identifier for the obstacle
            vertices: list of [x, y] or np.array - vertices in order
        """
        self.obstacle_id = obstacle_id
        self.vertices = np.array(vertices)
        self.n_vertices = len(vertices)
    
    def distance_to_point(self, point):
        """
        Compute shortest distance from point to polygon boundary.
        
        Args:
            point: np.array([x, y])
        
        Returns:
            distance: float (negative if inside polygon)
        """
        point = np.array(point)
        
        # Check if point is inside polygon
        if point_in_polygon(point, self.vertices):
            # If inside, return negative distance (magnitude is distance to boundary)
            min_dist = float('inf')
            for i in range(self.n_vertices):
                v1 = self.vertices[i]
                v2 = self.vertices[(i + 1) % self.n_vertices]
                dist = distance_to_segment(point, v1, v2)
                min_dist = min(min_dist, dist)
            return -min_dist
        
        # Point is outside, compute distance to nearest edge
        min_dist = float('inf')
        for i in range(self.n_vertices):
            v1 = self.vertices[i]
            v2 = self.vertices[(i + 1) % self.n_vertices]
            dist = distance_to_segment(point, v1, v2)
            min_dist = min(min_dist, dist)
        
        return min_dist
    
    def distance_gradient(self, point):
        """
        Compute gradient of distance function (direction to nearest boundary point).
        
        Args:
            point: np.array([x, y])
        
        Returns:
            gradient: np.array([dx, dy]) - normalized direction vector
        """
        point = np.array(point)
        
        # Find nearest edge
        min_dist = float('inf')
        nearest_point = None
        
        for i in range(self.n_vertices):
            v1 = self.vertices[i]
            v2 = self.vertices[(i + 1) % self.n_vertices]
            
            seg_vec = v2 - v1
            point_vec = point - v1
            seg_len_sq = np.dot(seg_vec, seg_vec)
            
            if seg_len_sq < 1e-10:
                closest = v1
            else:
                t = np.dot(point_vec, seg_vec) / seg_len_sq
                t = np.clip(t, 0.0, 1.0)
                closest = v1 + t * seg_vec
            
            dist = np.linalg.norm(point - closest)
            if dist < min_dist:
                min_dist = dist
                nearest_point = closest
        
        # Gradient points from nearest boundary point to current point
        if nearest_point is not None:
            direction = point - nearest_point
            norm = np.linalg.norm(direction)
            if norm < 1e-10:
                # Point is on boundary, use perpendicular direction
                # Find the edge and use its normal
                for i in range(self.n_vertices):
                    v1 = self.vertices[i]
                    v2 = self.vertices[(i + 1) % self.n_vertices]
                    if np.linalg.norm(point - v1) < 1e-6 or np.linalg.norm(point - v2) < 1e-6:
                        edge = v2 - v1
                        direction = np.array([-edge[1], edge[0]])  # Perpendicular
                        break
            return direction / (norm + 1e-10)
        
        return np.array([0.0, 0.0])
    
    def is_collision(self, point, margin=0.0):
        """
        Check if point collides with obstacle.
        
        Args:
            point: np.array([x, y])
            margin: float - safety margin
        
        Returns:
            bool: True if collision
        """
        dist = self.distance_to_point(point)
        return dist <= margin
    
    def get_bounds(self):
        """Get bounding box of polygon."""
        x_min = np.min(self.vertices[:, 0])
        x_max = np.max(self.vertices[:, 0])
        y_min = np.min(self.vertices[:, 1])
        y_max = np.max(self.vertices[:, 1])
        return (x_min, x_max, y_min, y_max)

