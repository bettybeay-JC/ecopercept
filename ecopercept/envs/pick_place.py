import numpy as np
import pybullet as p
import pybullet_data


class PickPlaceEnv:
    '''Task: il braccio KUKA afferra un cubo e lo sposta nella zona target.
    Successo se il cubo e' entro 5 cm dal target dopo il rilascio.'''

    def __init__(self, gui=False, max_steps=500):
        self.gui = gui
        self.cid = p.connect(p.GUI if gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.loadURDF('plane.urdf')
        self.robot = p.loadURDF('kuka_iiwa/model.urdf', useFixedBase=True)
        self.num_joints = p.getNumJoints(self.robot)
        self.ee_link = self.num_joints - 1
        self.max_steps = max_steps
        self.cube = None
        self.target = None
        self.reset(seed=0)

    def reset(self, seed=None):
        if seed is not None:
            np.random.seed(seed)
        # reset giunti
        for j in range(self.num_joints):
            p.resetJointState(self.robot, j, 0.0)
        # rimuovi cubo precedente
        if self.cube is not None:
            p.removeBody(self.cube)
        # cubo in posizione casuale sul piano
        cube_pos = [np.random.uniform(0.35, 0.55),
                    np.random.uniform(-0.2, 0.2),
                    0.025]
        cube_orn = p.getQuaternionFromEuler([0, 0, 0])
        self.cube = p.loadURDF('cube_small.urdf', cube_pos, cube_orn)
        # target zone (dove portare il cubo)
        self.target = np.array([np.random.uniform(0.4, 0.6),
                                np.random.uniform(-0.3, 0.3),
                                0.025])
        return self._obs()

    def _obs(self):
        ee_state = p.getLinkState(self.robot, self.ee_link, computeForwardKinematics=True)
        cube_pos, _ = p.getBasePositionAndOrientation(self.cube)
        return {
            'ee_pos': np.array(ee_state[0]),
            'cube_pos': np.array(cube_pos),
            'target': self.target.copy(),
        }

    def step(self, joint_targets):
        for j in range(self.num_joints):
            p.setJointMotorControl2(
                self.robot, j, p.POSITION_CONTROL,
                targetPosition=float(joint_targets[j]), force=200.0)
        p.stepSimulation()
        obs = self._obs()
        dist_cube_target = float(np.linalg.norm(obs['cube_pos'] - obs['target']))
        return obs, dist_cube_target

    def close(self):
        if p.isConnected(self.cid):
            p.disconnect(self.cid)
