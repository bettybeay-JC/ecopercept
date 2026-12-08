import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecopercept.envs.pick_place_gripper import PickPlaceGripperEnv

env = PickPlaceGripperEnv(gui=False, max_steps=10)
obs = env.reset(seed=0)
print('cube_pos:', obs['cube_pos'])
print('target:', obs['target'])
print('grasped:', obs['grasped'])
env.close()
print('OK: ambiente gripper funzionante')
