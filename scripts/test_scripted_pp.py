import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecopercept.envs.pick_place import PickPlaceEnv
from ecopercept.policies.scripted_pick_place import act

env = PickPlaceEnv(gui=False, max_steps=500)
obs = env.reset(seed=0)
print('start: cube', obs['cube_pos'], 'target', obs['target'])
for i in range(500):
    a = act(env)
    obs, dist = env.step(a)
    if i % 100 == 0:
        print(f'step {i}: ee={obs["ee_pos"].round(2)} cube={obs["cube_pos"].round(2)} dist={dist:.3f}')
    if dist < 0.05:
        print(f'SUCCESS at step {i}, dist={dist:.3f}')
        break
else:
    print(f'FINE: dist finale {dist:.3f}')
env.close()
