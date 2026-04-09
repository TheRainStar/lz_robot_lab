#!/usr/bin/env python3
"""Test script to verify bullet trajectory configuration."""

import sys
from robot_lab.tasks.manager_based.locomotion.velocity.config.quadruped.deeprobotics_q20a.target_range_env_cfg import (
    DeeproboticsQ20ATargetRangeEnvCfg,
)

# Load config
cfg = DeeproboticsQ20ATargetRangeEnvCfg()

print("=" * 80)
print("Scene Assets Configuration Check")
print("=" * 80)

# Check all scene attributes
for asset_name in dir(cfg.scene):
    if not asset_name.startswith("_"):
        asset = getattr(cfg.scene, asset_name)
        if hasattr(asset, "prim_path"):
            print(f"\n✓ Found asset: {asset_name}")
            print(f"  - prim_path: {asset.prim_path}")
            if hasattr(asset, "spawn") and hasattr(asset.spawn, "diffuse_color"):
                print(f"  - color: {asset.spawn.diffuse_color}")
            if hasattr(asset, "spawn") and hasattr(asset.spawn, "radius"):
                print(f"  - radius: {asset.spawn.radius}m (diameter: {asset.spawn.radius*2}m)")
            if hasattr(asset, "spawn") and hasattr(asset.spawn, "height"):
                print(f"  - height: {asset.spawn.height}m")
            if hasattr(asset, "init_state"):
                print(f"  - position: {asset.init_state.pos}")
                if hasattr(asset.init_state, "rot"):
                    print(f"  - rotation: {asset.init_state.rot}")

print("\n" + "=" * 80)
print("✓ Configuration check complete!")
print("=" * 80)
