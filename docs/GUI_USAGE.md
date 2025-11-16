# GUI and Animation Usage Guide

## Overview

The project now includes an interactive GUI with animation capabilities for visualizing path planning in real-time!

## Quick Start

### Interactive GUI with Controls

Run the interactive GUI application:

```bash
python run_task1_gui.py --env-id 101
```

### Features

1. **Interactive Controls:**
   - **Play Button**: Start automatic path planning animation
   - **Pause Button**: Stop the animation (click Play again to resume)
   - **Step Button**: Perform one planning step manually
   - **Reset Button**: Reset to start position
   - **Speed Slider**: Adjust animation speed (10-200 ms per frame)

2. **Visualization:**
   - **Potential Field**: Heatmap showing the potential field (can be toggled)
   - **Force Vectors**: Orange arrows showing the direction of the gradient/force (can be toggled)
   - **Robot Marker**: Blue circle showing current robot position
   - **Path**: Blue line showing the planned path
   - **Status Display**: Shows iteration count, distance to goal, and path length

3. **Real-time Updates:**
   - Watch the robot navigate in real-time
   - See the path being built step by step
   - Monitor convergence to the goal

## Command Line Options

```bash
python run_task1_gui.py [OPTIONS]
```

### Options:

- `--env-id ENV_ID`: Environment ID to test (default: '101')
- `--csv PATH`: Path to CSV file (default: 'Tasks/Task 1 Test Cases.csv')
- `--zeta FLOAT`: Attractive potential gain (default: 1.0)
- `--eta FLOAT`: Repulsive potential gain (default: 2.0)
- `--d-star FLOAT`: Attractive potential threshold (default: 2.0)
- `--q-star FLOAT`: Repulsive influence distance (default: 1.0)
- `--step-size FLOAT`: Step size for path planning (default: 0.1)
- `--no-potential`: Hide potential field visualization
- `--no-forces`: Hide force vectors
- `--precompute`: Pre-compute full path before showing GUI
- `--save-gif FILENAME`: Save animation as GIF file

## Examples

### Basic Usage
```bash
python run_task1_gui.py --env-id 101
```

### Custom Parameters
```bash
python run_task1_gui.py --env-id 102 --zeta 1.5 --eta 3.0 --step-size 0.15
```

### Without Potential Field (faster)
```bash
python run_task1_gui.py --env-id 101 --no-potential
```

### Save Animation as GIF
```bash
python run_task1_gui.py --env-id 101 --save-gif results/animation.gif
```

### Pre-compute Path First
```bash
python run_task1_gui.py --env-id 101 --precompute
```

## Programmatic Usage

You can also use the animation utilities in your own code:

```python
from src.utils.csv_reader import load_task1_environment
from src.potential_fields.apf_2d import APF2D
from src.utils.animation import PathPlanningAnimator, animate_precomputed_path

# Load environment
obstacles, start, goal, env_id = load_task1_environment(
    'Tasks/Task 1 Test Cases.csv', '101'
)

# Create planner
planner = APF2D(zeta=1.0, eta=2.0, step_size=0.1)

# Option 1: Interactive GUI
animator = PathPlanningAnimator(
    obstacles, start, goal, planner,
    show_potential=True, show_forces=True
)
animator.show()

# Option 2: Pre-compute and animate
path, success, info = planner.plan_path(start, goal, obstacles)
anim, fig = animate_precomputed_path(
    obstacles, start, goal, path, planner,
    show_potential=True, save_animation=True,
    filename='my_animation.gif'
)
plt.show()
```

## Tips

1. **Performance**: If the GUI is slow, try `--no-potential` to hide the potential field
2. **Debugging**: Use the Step button to manually step through the planning process
3. **Parameter Tuning**: Adjust `--zeta`, `--eta`, and `--step-size` to see how they affect path planning
4. **Speed Control**: Use the speed slider to slow down fast animations or speed up slow ones

## Requirements

Make sure you have installed all dependencies:

```bash
pip install -r requirements.txt
```

Required packages:
- numpy
- matplotlib
- pillow (for GIF saving)

## Troubleshooting

- **GUI doesn't appear**: Make sure you're using a backend that supports interactive plots (TkAgg, Qt5Agg)
- **Animation is slow**: Try `--no-potential` or reduce the potential field resolution
- **GIF saving fails**: Make sure `pillow` is installed: `pip install pillow`



