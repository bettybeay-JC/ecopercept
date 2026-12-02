import numpy as np
import pybullet as p
import pybullet_data


class ReachEnv:
    def __init__(self, gui=False, max_steps=300):
        self.gui = gui
        self.cid = p.connect(p.GUI if gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        self.robot = p.loadURDF('kuka_iiwa/model.urdf', useFixedBase=True)
        self.num_joints = p.getNumJoints(self.robot)
        self.ee_link = self.num_joints - 1
        self.max_steps = max_steps
        self.target = None
        self.reset(seed=0)

    def reset(self, seed=None):
        if seed is not None:
            np.random.seed(seed)
        for j in range(self.num_joints):
            p.resetJointState(self.robot, j, 0.0)
        self.target = np.array([
            np.random.uniform(0.3, 0.6),
            np.random.uniform(-0.3, 0.3),
            np.random.uniform(0.4, 0.8),
        ])
        return self._obs()

    def _obs(self):
        ee_state = p.getLinkState(self.robot, self.ee_link, computeForwardKinematics=True)
        return {'ee_pos': np.array(ee_state[0]), 'target': self.target.copy()}

    def step(self, joint_targets):
        for j in range(self.num_joints):
            p.setJointMotorControl2(
                self.robot, j, p.POSITION_CONTROL,
                targetPosition=float(joint_targets[j]), force=200.0)
        p.stepSimulation()
        obs = self._obs()
        dist = float(np.linalg.norm(obs['ee_pos'] - self.target))
        return obs, dist

    def close(self):
        if p.isConnected(self.cid):
            p.disconnect(self.cid)
