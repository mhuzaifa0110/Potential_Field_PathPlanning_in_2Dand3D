"""
Geometry utilities for distance calculations and vector operations.
"""
import numpy as np


def distance_to_segment(point, seg_start, seg_end):
    """
    Compute the shortest distance from a point to a line segment.
    
    Args:
        point: np.array([x, y]) or [x, y, z]
        seg_start: np.array([x, y]) or [x, y, z] - start of segment
        seg_end: np.array([x, y]) or [x, y, z] - end of segment
    
    Returns:
        distance: float
    """
    point = np.array(point)
    seg_start = np.array(seg_start)
    seg_end = np.array(seg_end)
    
    # Vector from seg_start to seg_end
    seg_vec = seg_end - seg_start
    # Vector from seg_start to point
    point_vec = point - seg_start
    
    # Length of segment
    seg_len_sq = np.dot(seg_vec, seg_vec)
    
    # If segment is degenerate (zero length)
    if seg_len_sq < 1e-10:
        return np.linalg.norm(point - seg_start)
    
    # Project point onto line segment
    t = np.dot(point_vec, seg_vec) / seg_len_sq
    t = np.clip(t, 0.0, 1.0)  # Clamp to segment
    
    # Closest point on segment
    closest = seg_start + t * seg_vec
    
    return np.linalg.norm(point - closest)


def point_in_polygon(point, vertices):
    """
    Check if a point is inside a polygon using ray casting algorithm.
    
    Args:
        point: np.array([x, y])
        vertices: list of np.array([x, y]) - polygon vertices in order
    
    Returns:
        bool: True if point is inside polygon
    """
    x, y = point[0], point[1]
    n = len(vertices)
    inside = False
    
    p1x, p1y = vertices[0][0], vertices[0][1]
    for i in range(1, n + 1):
        p2x, p2y = vertices[i % n][0], vertices[i % n][1]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xinters:
                        inside = not inside
        p1x, p1y = p2x, p2y
    
    return inside


def normalize_vector(v):
    """Normalize a vector, handling zero vectors."""
    norm = np.linalg.norm(v)
    if norm < 1e-10:
        return np.zeros_like(v)
    return v / norm


