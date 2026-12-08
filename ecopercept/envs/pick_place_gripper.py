import numpy as np
import pybullet as p
import pybullet_data


class PickPlaceGripperEnv:
    '''Pick-and-place con gripper fisico (constraint).
    Grasp: quando l'EE e' vicino al cubo, crea un constraint fisso.
    Release: quando l'EE e' vicino al target, rimuove il constraint.'''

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
        self.grasp_constraint = None
        self.reset(seed=0)

    def reset(self, seed=None):
        if seed is not None:
            np.random.seed(seed)
        for j in range(self.num_joints):
            p.resetJointState(self.robot, j, 0.0)
        if self.cube is not None:
            p.removeBody(self.cube)
        if self.grasp_constraint is not None:
            try:
                p.removeConstraint(self.grasp_constraint)
            except Exception:
                pass
            self.grasp_constraint = None
        cube_pos = [np.random.uniform(0.35, 0.55),
                    np.random.uniform(-0.2, 0.2),
                    0.025]
        self.cube = p.loadURDF('cube_small.urdf', cube_pos, p.getQuaternionFromEuler([0, 0, 0]))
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
            'grasped': self.grasp_constraint is not None,
        }

    def _try_grasp(self, ee_pos, cube_pos):
        if self.grasp_constraint is None and np.linalg.norm(ee_pos - cube_pos) < 0.06:
            self.grasp_constraint = p.createConstraint(
                parentBodyUniqueId=self.robot, parentLinkIndex=self.ee_link,
                childBodyUniqueId=self.cube, childLinkIndex=-1,
                jointType=p.JOINT_FIXED,
                jointAxis=[0, 0, 0],
                parentFramePosition=[0, 0, 0],
                childFramePosition=[0, 0, 0])
            return True
        return False

    def _try_release(self, ee_pos):
        if self.grasp_constraint is not None and np.linalg.norm(ee_pos - self.target) < 0.08:
            try:
                p.removeConstraint(self.grasp_constraint)
            except Exception:
                pass
            self.grasp_constraint = None
            return True
        return False

    def step(self, joint_targets):
        for j in range(self.num_joints):
            p.setJointMotorControl2(
                self.robot, j, p.POSITION_CONTROL,
                targetPosition=float(joint_targets[j]), force=200.0)
        p.stepSimulation()
        obs = self._obs()
        self._try_grasp(obs['ee_pos'], obs['cube_pos'])
        self._try_release(obs['ee_pos'])
        obs = self._obs()
        dist = float(np.linalg.norm(obs['cube_pos'] - obs['target']))
        return obs, dist

    def close(self):
        if p.isConnected(self.cid):
            p.disconnect(self.cid)
