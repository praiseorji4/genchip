"""
Quick test to verify peg positioning is fixed
"""
import sys
import os
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from env import FMBPegInsertionEnv

print("Testing peg positioning fix...")
print("="*70)

xml_path = os.path.join(os.path.dirname(__file__), 'assets/fmb_scene.xml')
env = FMBPegInsertionEnv(xml_path)

print("\nResetting environment 5 times to check peg placement:")
for i in range(5):
    obs = env.reset()
    peg_pos = obs['peg_pos']
    hole_pos = obs['hole_pos']
    distance = np.linalg.norm(obs['peg_to_hole'])
    
    print(f"\nTrial {i+1}:")
    print(f"  Peg position:  [{peg_pos[0]:.4f}, {peg_pos[1]:.4f}, {peg_pos[2]:.4f}]")
    print(f"  Hole position: [{hole_pos[0]:.4f}, {hole_pos[1]:.4f}, {hole_pos[2]:.4f}]")
    print(f"  Distance: {distance*1000:.2f} mm")
    print(f"  Lateral error: {np.linalg.norm(obs['peg_to_hole'][:2])*1000:.2f} mm")
    print(f"  Height above hole: {(peg_pos[2] - hole_pos[2])*1000:.2f} mm")
    
    # Check if peg is approximately above hole
    lateral_error = np.linalg.norm(obs['peg_to_hole'][:2])
    if lateral_error < 0.005:  # < 5mm
        status = "✓ GOOD"
    else:
        status = "✗ BAD"
    print(f"  Status: {status}")

print("\n" + "="*70)
print("Expected: Peg should be ~30mm above hole with <2mm lateral error")
print("If you see ~420mm distance, the fix didn't work properly")