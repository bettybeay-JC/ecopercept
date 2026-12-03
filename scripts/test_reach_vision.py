import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecopercept.envs.reach_vision import ReachVisionEnv

env = ReachVisionEnv(gui=False, max_steps=10)
obs = env.reset(seed=0)
print('image shape:', obs['image'].shape)
print('image dtype:', obs['image'].dtype)
print('image min/max:', obs['image'].min(), obs['image'].max())
print('ee_pos:', obs['ee_pos'])
print('target:', obs['target'])
env.close()
print('OK: ambiente vision funzionante')
