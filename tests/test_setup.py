"""Test script to verify project setup."""
import sys
import numpy as np
sys.path.append('..')

from src.utils.csv_reader import load_task1_environment

# Test loading Task 1 environment
obstacles, start, goal, env_id = load_task1_environment('../Tasks/Task 1 Test Cases.csv', '101')

print("=" * 50)
print("Project Setup Verification")
print("=" * 50)
print(f"\n[OK] Environment {env_id} loaded successfully")
print(f"  - Obstacles: {len(obstacles)}")
for i, obs in enumerate(obstacles[:2]):  # Show first 2
    print(f"    {i+1}. {obs.obstacle_id}: {len(obs.vertices)} vertices")
print(f"  - Start: {start}")
print(f"  - Goal: {goal}")

# Test obstacle distance calculation
if obstacles:
    test_point = np.array([3.0, 3.0])
    dist = obstacles[0].distance_to_point(test_point)
    print(f"\n[OK] Distance calculation test:")
    print(f"  - Point {test_point} distance to obstacle {obstacles[0].obstacle_id}: {dist:.3f}")

print("\n" + "=" * 50)
print("Setup complete! Ready to implement Task 1.")
print("=" * 50)

