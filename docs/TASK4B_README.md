# Task 4b: 3D Navigation Function (Rimon-Koditschek)

## Overview

Task 4b implements the Rimon-Koditschek Navigation Function for 3D spherical obstacles. This extends the 2D navigation function to 3D space, maintaining the same mathematical guarantees:
- **Exactly one global minimum** at the goal
- **No local minima** in free space
- **Smooth convergence** to the goal

## Mathematical Formulation

The navigation function φ(q) in 3D is defined as:

```
φ(q) = γ(q) / [γ(q)^K + β(q)]^(1/K)
```

where:
- **γ(q) = ||q - q_goal||²** - attractive term (distance to goal squared)
- **β_i(q) = ||q - c_i||² - r_i²** - for each obstacle (3D sphere)
- **β_0(q) = R² - ||q - c_0||²** - for boundary (3D sphere)
- **β(q) = ∏β_i(q)** - product of all obstacle and boundary terms
- **K > 0** - tuning parameter (larger K steepens φ near obstacles)
- **q = (x, y, z)** - 3D position vector

### Properties

- φ(q) → 0 at q = q_goal (unique minimum)
- φ(q) → 1 at obstacle boundaries (impassable peaks)
- Guaranteed no local minima in free space
- Smooth and differentiable everywhere in 3D

## Usage

### Interactive 3D GUI

```bash
python run_task4b_gui.py --env-id 5
```

With custom K parameter:
```bash
python run_task4b_gui.py --env-id 5 --K 10
```

### Command Line (Batch Processing)

Run single environment:
```bash
python run_task4b.py --env-id 5 --K 2.0
```

Run all environments:
```bash
python run_task4b.py
```

Compare different K values:
```bash
python run_task4b.py --env-id 5 --compare-K
```

## Command Line Options

### run_task4b_gui.py
- `--env-id`: Environment ID (default: '5')
- `--K`: Navigation function parameter K (default: 2.0)
- `--step-size`: Step size for path planning (default: 0.1)
- `--precompute`: Pre-compute path before showing GUI

### run_task4b.py
- `--env-id`: Environment ID (or omit to run all)
- `--K`: Navigation function parameter K (default: 2.0)
- `--compare-K`: Compare K values 2, 10, 50
- `--output-dir`: Output directory for plots

## K Parameter

The K parameter controls the shape of the navigation function in 3D:

- **Small K (e.g., K=2)**: 
  - Smoother function
  - More gradual changes near obstacles
  - Longer paths but more stable

- **Large K (e.g., K=50)**:
  - Steeper function near obstacles
  - More direct paths
  - Faster convergence but may be more sensitive

### Recommended Values
- **K=2**: Good balance, smooth paths
- **K=10**: More direct, still stable
- **K=50**: Very direct, may be sensitive near obstacles

## Features

### 3D Visualization
- **3D Spheres**: Obstacles and boundary shown as 3D spheres
- **Path Trajectory**: 3D path overlaid on the environment
- **Navigation Function Slice**: Shows φ(q) on a plane (z = goal_z) as a color-coded surface
- **Interactive View**: Rotate and zoom the 3D plot

### Guarantees
- **No Local Minima**: Unlike standard APF, navigation functions guarantee convergence
- **Smooth Paths**: Continuous gradient ensures smooth robot motion in 3D
- **Collision Avoidance**: Function approaches 1 at boundaries, pushing robot away

## Test Cases

Task 4b uses 3D spherical obstacles with boundaries:
- Environment 5: Four obstacles, boundary sphere
- Environment 6: Four obstacles, boundary sphere
- Environment 7: Five obstacles, boundary sphere

Each environment includes:
- Spherical obstacles (non-boundary)
- Boundary sphere (defines workspace)
- Start and goal positions in 3D

## Implementation Details

### Gradient Computation

The gradient ∇φ(q) in 3D is computed analytically using:
- Quotient rule for φ = γ/D
- Chain rule for D = [γ^K + β]^(1/K)
- Product rule for β = ∏β_i

The gradient is a 3D vector: ∇φ = [∂φ/∂x, ∂φ/∂y, ∂φ/∂z]

### Edge Cases Handled
- Near goal (γ ≈ 0): Simplified gradient computation
- Near boundaries (β ≈ 0): Large repulsive gradient
- Inside obstacles: Repulsive force away from obstacle

### 3D Visualization Techniques

As per requirements, the visualization includes:
- **Coordinate Slices**: Shows φ on a plane (e.g., z = goal_z) as a color-coded surface
- **3D Trajectory**: Robot path overlaid in 3D space
- **Isosurfaces**: Can be added to show constant-φ surfaces (optional enhancement)

## Comparison with 2D Navigation Function

| Feature | 2D (Task 4a) | 3D (Task 4b) |
|---------|--------------|--------------|
| Obstacle Type | Circles | Spheres |
| Position | q = (x, y) | q = (x, y, z) |
| Gradient | 2D vector | 3D vector |
| Visualization | Heatmap/Contour | Slices/Isosurfaces |
| Complexity | Lower | Higher |

## Differences from 3D APF (Task 2)

| Feature | Task 2 (3D APF) | Task 4b (3D Nav Function) |
|---------|-----------------|---------------------------|
| Local Minima | Possible | **Guaranteed None** |
| Convergence | Not guaranteed | **Guaranteed** |
| Parameters | Multiple (ζ, η, Q*) | Single (K) |
| Attractive | Quadratic/Conic hybrid | Always quadratic |

## Tips

1. **K Parameter Tuning**: Start with K=2, then try K=10 and K=50 to see differences
2. **Step Size**: Use smaller step size (0.05-0.1) for better accuracy in 3D
3. **Visualization**: Rotate the 3D plot to see the path from different angles
4. **Boundary**: Make sure the boundary sphere is properly defined in the CSV file
5. **3D Navigation**: 3D paths may be longer than 2D due to additional degree of freedom

## Example Output

When running Task 4b, you'll see:
- 3D visualization with obstacles, boundary, and path
- Navigation function φ visualized on a slice plane
- Convergence statistics (iterations, path length)
- Comparison tables when using `--compare-K`

The navigation function slice should show:
- Dark region at goal projection (minimum)
- Bright regions near obstacles (high values)
- Smooth gradient between regions
- No local minima traps

## Challenges in 3D

1. **Visualization**: More complex than 2D - requires 3D plotting and slices/isosurfaces
2. **Parameter Tuning**: May need different K values than 2D
3. **Path Length**: 3D paths can be longer due to additional dimension
4. **Computation**: Slightly more expensive due to 3D operations

