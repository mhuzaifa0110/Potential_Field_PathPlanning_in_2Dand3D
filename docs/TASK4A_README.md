# Task 4a: 2D Navigation Function (Rimon-Koditschek)

## Overview

Task 4a implements the Rimon-Koditschek Navigation Function for 2D circular obstacles. Unlike standard potential fields, navigation functions are mathematically guaranteed to have:
- **Exactly one global minimum** at the goal
- **No local minima** in free space
- **Smooth convergence** to the goal

## Mathematical Formulation

The navigation function φ(q) is defined as:

```
φ(q) = γ(q) / [γ(q)^K + β(q)]^(1/K)
```

where:
- **γ(q) = ||q - q_goal||²** - attractive term (distance to goal squared)
- **β_i(q) = ||q - c_i||² - r_i²** - for each obstacle
- **β_0(q) = R² - ||q - c_0||²** - for boundary
- **β(q) = ∏β_i(q)** - product of all obstacle and boundary terms
- **K > 0** - tuning parameter (larger K steepens φ near obstacles)

### Properties

- φ(q) → 0 at q = q_goal (unique minimum)
- φ(q) → 1 at obstacle boundaries (impassable peaks)
- Guaranteed no local minima in free space
- Smooth and differentiable everywhere

## Usage

### Interactive GUI

```bash
python run_task4a_gui.py --env-id 1
```

With custom K parameter:
```bash
python run_task4a_gui.py --env-id 1 --K 10
```

### Command Line (Batch Processing)

Run single environment:
```bash
python run_task4a.py --env-id 1 --K 2.0
```

Run all environments:
```bash
python run_task4a.py
```

Compare different K values:
```bash
python run_task4a.py --env-id 1 --compare-K
```

## Command Line Options

### run_task4a_gui.py
- `--env-id`: Environment ID (default: '1')
- `--K`: Navigation function parameter K (default: 2.0)
- `--step-size`: Step size for path planning (default: 0.1)
- `--no-potential`: Hide navigation function visualization
- `--no-forces`: Hide force vectors
- `--precompute`: Pre-compute path before showing GUI

### run_task4a.py
- `--env-id`: Environment ID (or omit to run all)
- `--K`: Navigation function parameter K (default: 2.0)
- `--compare-K`: Compare K values 2, 10, 50
- `--output-dir`: Output directory for plots
- `--no-phi`: Hide navigation function φ in plots

## K Parameter

The K parameter controls the shape of the navigation function:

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

### Visualization
- **Navigation Function Heatmap**: Shows φ(q) as a color-coded map
  - Dark blue/black = low potential (near goal)
  - Yellow/red = high potential (near obstacles)
- **Path Overlay**: Robot trajectory overlaid on the function
- **Obstacles**: Circular obstacles and boundary clearly marked

### Guarantees
- **No Local Minima**: Unlike standard APF, navigation functions guarantee convergence
- **Smooth Paths**: Continuous gradient ensures smooth robot motion
- **Collision Avoidance**: Function approaches 1 at boundaries, pushing robot away

## Test Cases

Task 4a uses 2D circular obstacles with boundaries:
- Environment 1: Two obstacles, narrow passage
- Environment 2: Three obstacles, complex arrangement
- Environment 3: Five obstacles, challenging scenario

Each environment includes:
- Circular obstacles (non-boundary)
- Boundary circle (defines workspace)
- Start and goal positions

## Implementation Details

### Gradient Computation

The gradient ∇φ(q) is computed analytically using:
- Quotient rule for φ = γ/D
- Chain rule for D = [γ^K + β]^(1/K)
- Product rule for β = ∏β_i

### Edge Cases Handled
- Near goal (γ ≈ 0): Simplified gradient computation
- Near boundaries (β ≈ 0): Large repulsive gradient
- Inside obstacles: Repulsive force away from obstacle

## Comparison with Standard APF

| Feature | Standard APF | Navigation Function |
|---------|--------------|-------------------|
| Local Minima | Possible | **Guaranteed None** |
| Convergence | Not guaranteed | **Guaranteed** |
| Complexity | Lower | Higher |
| Parameters | Multiple (ζ, η, Q*) | Single (K) |
| Obstacle Types | Any shape | Circles/Spheres |

## Tips

1. **K Parameter Tuning**: Start with K=2, then try K=10 and K=50 to see differences
2. **Step Size**: Use smaller step size (0.05-0.1) for better accuracy
3. **Visualization**: Always show the navigation function to understand the landscape
4. **Boundary**: Make sure the boundary is properly defined in the CSV file

## Example Output

When running Task 4a, you'll see:
- Navigation function φ visualized as a heatmap
- Robot path from start to goal
- Convergence statistics (iterations, path length)
- Comparison tables when using `--compare-K`

The navigation function should show:
- Dark region at goal (minimum)
- Bright regions near obstacles (high values)
- Smooth gradient between regions
- No local minima traps

