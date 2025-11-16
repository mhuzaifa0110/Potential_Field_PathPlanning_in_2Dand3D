# Task 3: Local Minima Handling

## Overview

Task 3 implements 2D APF with local minima detection and escape strategies. The goal is to:
1. Detect when the robot gets stuck in local minima
2. Apply escape strategies to get out of traps
3. Analyze and visualize failure scenarios

## Escape Strategies

The implementation includes four escape strategies:

### 1. Random Perturbation (`random_perturbation`)
- Adds a random "kick" to the robot's position when stuck
- Helps shake the robot out of local minima
- Parameters: `perturbation_magnitude`, `perturbation_steps`

### 2. State Memory (`state_memory`)
- Keeps track of visited regions
- Adds repulsive bias to previously visited areas
- Encourages exploration of new paths
- Parameters: `memory_decay`, `memory_weight`

### 3. Gradient Alteration (`gradient_alteration`)
- Temporarily boosts attractive gradient
- Reduces repulsive forces when stuck
- Helps push robot out of local well
- Parameters: `gradient_boost_factor`, `gradient_boost_steps`

### 4. Combined (`combined`)
- Uses all three strategies together
- Most robust but computationally more expensive

## Usage

### Interactive GUI

```bash
python run_task3_gui.py --env-id 301
```

With custom escape strategy:
```bash
python run_task3_gui.py --env-id 301 --escape-strategy state_memory
```

### Command Line (Batch Processing)

Run single environment:
```bash
python run_task3.py --env-id 301 --escape-strategy random_perturbation
```

Run all environments:
```bash
python run_task3.py
```

Compare all escape strategies:
```bash
python run_task3.py --env-id 301 --compare
```

## Command Line Options

### run_task3_gui.py
- `--env-id`: Environment ID (default: '301')
- `--escape-strategy`: Strategy to use (default: 'random_perturbation')
- `--stuck-threshold`: Distance threshold to detect stuck (default: 0.01)
- `--stuck-steps`: Steps with no progress to detect stuck (default: 10)
- `--perturbation-magnitude`: Magnitude of random perturbation (default: 0.5)
- `--zeta`, `--eta`, `--step-size`: APF parameters
- `--no-potential`: Hide potential field
- `--precompute`: Pre-compute path before showing GUI

### run_task3.py
- `--env-id`: Environment ID (or omit to run all)
- `--escape-strategy`: Strategy to use
- `--compare`: Compare all strategies
- `--output-dir`: Output directory for plots
- `--no-potential`: Hide potential field in plots

## Features

### Local Minima Detection
- Automatically detects when robot is stuck
- Tracks all local minima locations
- Visualizes local minima with red X markers in GUI

### Visualization
- Shows potential field heatmap
- Marks local minima locations
- Displays escape strategy status
- Shows force vectors (optional)

### Analysis
- Reports number of local minima detected
- Shows locations of local minima
- Compares effectiveness of different strategies

## Example Output

When running Task 3, you'll see:
- Console messages when local minima are detected
- Red X markers on the plot showing where robot got stuck
- Status display showing number of local minima
- Comparison table when using `--compare`

## Test Cases

Task 3 uses the same format as Task 1 (2D polygons):
- Environment 301: Narrow passage scenario
- Environment 302: Multiple obstacles
- Environment 303: Complex trap scenario

## Tips

1. **Parameter Tuning**: Adjust `stuck-threshold` and `stuck-steps` to fine-tune detection sensitivity
2. **Strategy Selection**: Try different strategies - some work better for different scenarios
3. **Visualization**: Use `--no-potential` for faster rendering if needed
4. **Comparison**: Use `--compare` to see which strategy works best for each environment

## Implementation Details

The `APF2DWithLocalMinimaHandling` class extends `APF2D` with:
- Stuck detection based on position change threshold
- Escape strategy application when stuck
- Memory tracking for visited regions
- Local minima location tracking

The planner automatically:
1. Monitors robot movement
2. Detects when stuck (no progress for N steps)
3. Applies selected escape strategy
4. Tracks all local minima encountered
5. Reports results with local minima information

