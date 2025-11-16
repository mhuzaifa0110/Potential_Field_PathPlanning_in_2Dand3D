"""
CSV reader utilities for loading test cases.
"""
import csv
import numpy as np
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from obstacles.polygon_2d import Polygon2D
from obstacles.sphere_3d import Sphere3D
from obstacles.circle_2d import Circle2D


def load_task1_environment(csv_path, env_id_filter=None):
    """
    Load Task 1 environment (2D polygons).
    
    Args:
        csv_path: path to CSV file
        env_id_filter: str or None - if specified, only load this environment
    
    Returns:
        obstacles: list of Polygon2D
        start: np.array([x, y])
        goal: np.array([x, y])
        env_id: str
    """
    obstacles = []
    start = None
    goal = None
    env_id = None
    
    # Group vertices by obstacle
    obstacle_vertices = {}
    current_env = None
    
    with open(csv_path, 'r') as f:
        lines = f.readlines()
    
    # First pass: read obstacle data
    reader = csv.DictReader(lines)
    for row in reader:
        row_env_id = row.get('Environment_ID', '').strip()
        if not row_env_id or row_env_id == 'Environment_ID':
            continue
        
        # If filtering by env_id, skip other environments
        if env_id_filter and row_env_id != str(env_id_filter):
            continue
        
        # Track current environment
        if row_env_id != current_env:
            current_env = row_env_id
            env_id = row_env_id
        
        # Check if this row has obstacle vertex data (has X and Y columns and Obstacle_ID)
        obs_id = row.get('Obstacle_ID', '').strip()
        if obs_id and 'X' in row and row.get('X') and row.get('X').strip():
            try:
                x = float(row['X'])
                y = float(row['Y'])
                if obs_id not in obstacle_vertices:
                    obstacle_vertices[obs_id] = []
                obstacle_vertices[obs_id].append([x, y])
            except (ValueError, KeyError):
                pass
    
    # Second pass: find start/goal section and read with different header
    in_start_goal_section = False
    for i, line in enumerate(lines):
        if 'StartX' in line and 'GoalX' in line:
            in_start_goal_section = True
            # Next line is header, skip it
            continue
        
        if in_start_goal_section:
            parts = line.strip().split(',')
            if len(parts) >= 6:
                try:
                    row_env_id = parts[0].strip()
                    if row_env_id and row_env_id != 'Environment_ID':
                        if not env_id_filter or row_env_id == str(env_id_filter):
                            sx = float(parts[2].strip())
                            sy = float(parts[3].strip())
                            gx = float(parts[4].strip())
                            gy = float(parts[5].strip())
                            start = np.array([sx, sy])
                            goal = np.array([gx, gy])
                            break  # Found our environment's start/goal
                except (ValueError, IndexError):
                    continue
    
    # Create polygon obstacles
    for obs_id, vertices in obstacle_vertices.items():
        if len(vertices) > 0:
            obstacles.append(Polygon2D(obs_id, vertices))
    
    return obstacles, start, goal, env_id


def load_task2_environment(csv_path, env_id_filter=None):
    """
    Load Task 2 environment (3D spheres).
    
    Args:
        csv_path: path to CSV file
        env_id_filter: str or None - if specified, only load this environment
    
    Returns:
        obstacles: list of Sphere3D
        start: np.array([x, y, z])
        goal: np.array([x, y, z])
        env_id: str
    """
    obstacles = []
    start = None
    goal = None
    env_id = None
    
    with open(csv_path, 'r') as f:
        lines = f.readlines()
    
    # First pass: read obstacle data
    reader = csv.DictReader(lines)
    for row in reader:
        row_env_id = row.get('Environment_ID', '').strip()
        if not row_env_id or row_env_id == 'Environment_ID':
            continue
        
        # If filtering by env_id, skip other environments
        if env_id_filter and row_env_id != str(env_id_filter):
            continue
        
        env_id = row_env_id
        obs_id = row.get('Obstacle_ID', '').strip()
        
        if obs_id:
            try:
                # Obstacle sphere
                center = np.array([
                    float(row['CenterX']),
                    float(row['CenterY']),
                    float(row['CenterZ'])
                ])
                radius = float(row['Radius'])
                obstacles.append(Sphere3D(obs_id, center, radius))
            except (ValueError, KeyError):
                pass
    
    # Second pass: find start/goal section
    in_start_goal_section = False
    for i, line in enumerate(lines):
        if 'StartX' in line and 'GoalX' in line:
            in_start_goal_section = True
            continue
        
        if in_start_goal_section:
            parts = line.strip().split(',')
            if len(parts) >= 7:
                try:
                    row_env_id = parts[0].strip()
                    if row_env_id and row_env_id != 'Environment_ID':
                        if not env_id_filter or row_env_id == str(env_id_filter):
                            sx = float(parts[2].strip())
                            sy = float(parts[3].strip())
                            sz = float(parts[4].strip())
                            gx = float(parts[5].strip())
                            gy = float(parts[6].strip())
                            gz = float(parts[7].strip())
                            start = np.array([sx, sy, sz])
                            goal = np.array([gx, gy, gz])
                            break
                except (ValueError, IndexError):
                    continue
    
    return obstacles, start, goal, env_id


def load_task3_environment(csv_path, env_id_filter=None):
    """
    Load Task 3 environment (same format as Task 1).
    
    Args:
        csv_path: path to CSV file
        env_id_filter: str or None - if specified, only load this environment
    
    Returns:
        obstacles: list of Polygon2D
        start: np.array([x, y])
        goal: np.array([x, y])
        env_id: str
    """
    return load_task1_environment(csv_path, env_id_filter)


def load_task4a_environment(csv_path, env_id_filter=None):
    """
    Load Task 4a environment (2D circles with boundary).
    
    Args:
        csv_path: path to CSV file
        env_id_filter: str or None - if specified, only load this environment
    
    Returns:
        obstacles: list of Circle2D (non-boundary)
        boundary: Circle2D or None
        start: np.array([x, y])
        goal: np.array([x, y])
        env_id: str
    """
    obstacles = []
    boundary = None
    start = None
    goal = None
    env_id = None
    
    with open(csv_path, 'r') as f:
        lines = f.readlines()
    
    # First pass: read obstacle data
    reader = csv.DictReader(lines)
    for row in reader:
        row_env_id = row.get('Environment_ID', '').strip()
        if not row_env_id or row_env_id == 'Environment_ID':
            continue
        
        # If filtering by env_id, skip other environments
        if env_id_filter and row_env_id != str(env_id_filter):
            continue
        
        env_id = row_env_id
        obs_id = row.get('Obstacle_ID', '').strip()
        
        if obs_id:
            try:
                center = np.array([float(row['CenterX']), float(row['CenterY'])])
                radius = float(row['Radius'])
                is_boundary = row.get('IsBoundary', '').upper() == 'TRUE'
                
                circle = Circle2D(obs_id, center, radius, is_boundary)
                
                if is_boundary:
                    boundary = circle
                else:
                    obstacles.append(circle)
            except (ValueError, KeyError):
                pass
    
    # Second pass: find start/goal section
    in_start_goal_section = False
    for i, line in enumerate(lines):
        if 'StartX' in line and 'GoalX' in line:
            in_start_goal_section = True
            continue
        
        if in_start_goal_section:
            parts = line.strip().split(',')
            if len(parts) >= 5:
                try:
                    row_env_id = parts[0].strip()
                    if row_env_id and row_env_id != 'Environment_ID':
                        if not env_id_filter or row_env_id == str(env_id_filter):
                            sx = float(parts[2].strip())
                            sy = float(parts[3].strip())
                            gx = float(parts[4].strip())
                            gy = float(parts[5].strip())
                            start = np.array([sx, sy])
                            goal = np.array([gx, gy])
                            break
                except (ValueError, IndexError):
                    continue
    
    return obstacles, boundary, start, goal, env_id


def load_task4b_environment(csv_path, env_id_filter=None):
    """
    Load Task 4b environment (3D spheres with boundary).
    
    Args:
        csv_path: path to CSV file
        env_id_filter: str or None - if specified, only load this environment
    
    Returns:
        obstacles: list of Sphere3D (non-boundary)
        boundary: Sphere3D or None
        start: np.array([x, y, z])
        goal: np.array([x, y, z])
        env_id: str
    """
    obstacles = []
    boundary = None
    start = None
    goal = None
    env_id = None
    
    with open(csv_path, 'r') as f:
        lines = f.readlines()
    
    # Find the line index where start/goal section begins
    start_goal_line_idx = None
    for i, line in enumerate(lines):
        if 'StartX' in line and 'GoalX' in line:
            start_goal_line_idx = i
            break
    
    # First pass: read obstacle data (only up to start/goal section)
    if start_goal_line_idx is not None:
        obstacle_lines = lines[:start_goal_line_idx]
    else:
        obstacle_lines = lines
    
    reader = csv.DictReader(obstacle_lines)
    for row in reader:
        row_env_id = row.get('Environment_ID', '').strip()
        if not row_env_id or row_env_id == 'Environment_ID':
            continue
        
        # If filtering by env_id, skip other environments
        if env_id_filter and row_env_id != str(env_id_filter):
            continue
        
        env_id = row_env_id
        obs_id = row.get('Obstacle_ID', '').strip()
        
        # Only process rows that have an Obstacle_ID
        if obs_id:
            try:
                center = np.array([
                    float(row['CenterX']),
                    float(row['CenterY']),
                    float(row['CenterZ'])
                ])
                radius = float(row['Radius'])
                is_boundary = row.get('IsBoundary', '').upper() == 'TRUE'
                
                sphere = Sphere3D(obs_id, center, radius, is_boundary=is_boundary)
                
                if is_boundary:
                    boundary = sphere
                else:
                    obstacles.append(sphere)
            except (ValueError, KeyError):
                pass
    
    # Second pass: find start/goal section
    in_start_goal_section = False
    for i, line in enumerate(lines):
        if 'StartX' in line and 'GoalX' in line:
            in_start_goal_section = True
            continue
        
        if in_start_goal_section:
            parts = line.strip().split(',')
            if len(parts) >= 7:
                try:
                    row_env_id = parts[0].strip()
                    if row_env_id and row_env_id != 'Environment_ID':
                        if not env_id_filter or row_env_id == str(env_id_filter):
                            sx = float(parts[2].strip())
                            sy = float(parts[3].strip())
                            sz = float(parts[4].strip())
                            gx = float(parts[5].strip())
                            gy = float(parts[6].strip())
                            gz = float(parts[7].strip())
                            start = np.array([sx, sy, sz])
                            goal = np.array([gx, gy, gz])
                            break
                except (ValueError, IndexError):
                    continue
    
    return obstacles, boundary, start, goal, env_id
