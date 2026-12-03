import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecopercept.envs.pick_place import PickPlaceEnv

env = PickPlaceEnv(gui=False, max_steps=50)
obs = env.reset(seed=0)
print('ee_pos  :', obs['ee_pos'])
print('cube_pos:', obs['cube_pos'])
print('target  :', obs['target'])

# 10 step con azioni random (solo per test)
for i in range(10):
    a = np.random.uniform(-0.5, 0.5, size=env.num_joints)
    obs, dist = env.step(a)
print('dopo 10 step:')
print('  cube_pos:', obs['cube_pos'])
print('  dist_cube_target:', dist)
env.close()
print('OK: ambiente funzionante')
