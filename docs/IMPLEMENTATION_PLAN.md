# Potential Field Algorithm Implementation Plan

## Overall Architecture

### 1. **Core Structure**
```
project/
├── src/
│   ├── obstacles/
│   │   ├── polygon_2d.py      # 2D polygon obstacle class
│   │   ├── sphere_3d.py        # 3D sphere obstacle class
│   │   └── circle_2d.py        # 2D circle obstacle class
│   ├── potential_fields/
│   │   ├── apf_2d.py          # Task 1: 2D APF
│   │   ├── apf_3d.py          # Task 2: 3D APF
│   │   ├── navigation_function.py  # Task 4: Navigation Functions
│   │   └── mypf.py            # Task 5: Creative variant
│   ├── utils/
│   │   ├── csv_reader.py      # Load test cases from CSV
│   │   ├── visualization.py  # Plotting and animation
│   │   └── geometry.py        # Distance calculations, gradients
│   └── main.py                # Main execution script
├── data/                      # Test case CSV files
└── results/                   # Generated plots and outputs
```

### 2. **Key Data Structures**

#### Obstacle Classes:
- **Polygon2D**: Store vertices, compute distance to point, check collision
- **Sphere3D**: Store center, radius, compute distance to point
- **Circle2D**: Store center, radius, compute distance to point

#### Potential Field Classes:
- **APF2D**: Implements attractive + repulsive potentials for 2D
- **APF3D**: Extends to 3D
- **NavigationFunction**: Implements Rimon-Koditschek formulation

### 3. **Algorithm Flow for Each Task**

#### Task 1: 2D APF
```
1. Load environment (polygons, start, goal)
2. Initialize robot at start position
3. While not at goal:
   a. Compute attractive potential U_attr(q)
   b. Compute repulsive potential U_rep(q) for each obstacle
   c. Compute total gradient: ∇U = ∇U_attr + Σ∇U_rep
   d. Move robot: q_new = q - α∇U
   e. Check collision
   f. Store path
4. Visualize path and potential field
```

#### Task 2: 3D APF
```
Similar to Task 1, but:
- q = (x, y, z)
- Obstacles are spheres
- Distance: d = ||q - c_i|| - r_i
- 3D visualization
```

#### Task 3: Local Minima Handling
```
1. Run standard APF
2. Detect if stuck (no progress for N steps)
3. Apply escape strategy:
   - Random perturbation
   - State memory
   - Gradient alteration
4. Analyze and visualize failure
```

#### Task 4: Navigation Functions
```
1. Load environment (circles/spheres with boundary)
2. Compute β_i(q) for each obstacle
3. Compute β(q) = product of all β_i
4. Compute φ(q) = γ(q) / [γ(q)^K + β(q)]^(1/K)
5. Compute ∇φ(q)
6. Move robot: q_new = q - α∇φ(q)
7. Visualize φ as heatmap/contour
```

## Implementation Details

### Mathematical Components

#### 1. Attractive Potential (Task 1)
```python
def attractive_potential(q, q_goal, zeta, d_star_goal):
    d = np.linalg.norm(q - q_goal)
    if d <= d_star_goal:
        return 0.5 * zeta * d**2
    else:
        return d_star_goal * zeta * d - 0.5 * zeta * d_star_goal**2

def attractive_gradient(q, q_goal, zeta, d_star_goal):
    d = np.linalg.norm(q - q_goal)
    if d <= d_star_goal:
        return zeta * (q - q_goal)
    else:
        return d_star_goal * zeta * (q - q_goal) / d
```

#### 2. Repulsive Potential (Task 1)
```python
def repulsive_potential(q, obstacle, eta, Q_star):
    d = obstacle.distance_to_point(q)
    if d <= Q_star:
        return 0.5 * eta * (1/d - 1/Q_star)**2
    return 0

def repulsive_gradient(q, obstacle, eta, Q_star):
    d = obstacle.distance_to_point(q)
    if d <= Q_star:
        grad_d = obstacle.distance_gradient(q)
        return -eta * (1/d - 1/Q_star) * (1/d**2) * grad_d
    return np.zeros_like(q)
```

#### 3. Distance to Polygon (Task 1)
```python
def distance_to_polygon(q, vertices):
    # For each edge, compute distance to line segment
    # Return minimum distance
    min_dist = float('inf')
    for i in range(len(vertices)):
        v1 = vertices[i]
        v2 = vertices[(i+1) % len(vertices)]
        dist = distance_to_segment(q, v1, v2)
        min_dist = min(min_dist, dist)
    return min_dist
```

#### 4. Navigation Function (Task 4)
```python
def navigation_function(q, q_goal, obstacles, boundary, K):
    # Attractive term
    gamma = np.linalg.norm(q - q_goal)**2
    
    # Obstacle terms
    beta = 1.0
    for obs in obstacles:
        beta_i = np.linalg.norm(q - obs.center)**2 - obs.radius**2
        beta *= beta_i
    
    # Boundary term
    if boundary:
        beta_0 = boundary.radius**2 - np.linalg.norm(q - boundary.center)**2
        beta *= beta_0
    
    # Navigation function
    phi = gamma / (gamma**K + beta)**(1/K)
    return phi

def navigation_gradient(q, q_goal, obstacles, boundary, K):
    # Analytical gradient of φ(q)
    # Use quotient rule and chain rule
    # ... (detailed implementation)
```

### Key Implementation Challenges

1. **Distance Calculation to Polygons**: 
   - Compute distance to each edge
   - Handle point inside polygon
   - Efficient computation

2. **Gradient Computation**:
   - Analytical gradients (preferred for accuracy)
   - Numerical gradients (backup for complex cases)

3. **Collision Detection**:
   - Check if robot position intersects obstacle
   - Handle boundary conditions

4. **Convergence Detection**:
   - Check if robot reached goal (within threshold)
   - Detect local minima (no progress)

5. **Parameter Tuning**:
   - k_att, k_rep, alpha, d*_goal, Q*
   - K for navigation functions
   - Step size adaptation

### Visualization Strategy

1. **2D Plots**:
   - Matplotlib: obstacles, start, goal, path
   - Contour/heatmap of potential field
   - Arrows showing force vectors

2. **3D Plots**:
   - Matplotlib 3D: scatter plot of path
   - Sphere obstacles as wireframes
   - Isosurfaces for navigation function

3. **Animations**:
   - Animate robot movement along path
   - Show potential field evolution

### Testing Strategy

1. **Load Test Cases**: Read CSV files for each task
2. **Run Algorithms**: Execute on all test cases
3. **Generate Plots**: Save visualizations for report
4. **Parameter Sweep**: Test different parameter values
5. **Compare Results**: Standard PF vs Navigation Function vs MyPF

## Technology Stack

- **Language**: Python 3.x
- **Libraries**:
  - NumPy: Numerical computations
  - Matplotlib: 2D/3D plotting and visualization
  - SciPy: Advanced numerical methods (if needed)
  - Pandas: CSV reading (optional, can use csv module)

## Next Steps

1. Create project structure
2. Implement obstacle classes
3. Implement geometry utilities (distance calculations)
4. Implement Task 1 (2D APF)
5. Test and visualize
6. Extend to other tasks


