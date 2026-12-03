import numpy as np
import pybullet as p
import pybullet_data


class ReachVisionEnv:
    '''Reach task con rendering di un'immagine 64x64 dalla camera virtuale.'''

    def __init__(self, gui=False, max_steps=300, img_size=64):
        self.gui = gui
        self.cid = p.connect(p.GUI if gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        self.robot = p.loadURDF('kuka_iiwa/model.urdf', useFixedBase=True)
        self.num_joints = p.getNumJoints(self.robot)
        self.ee_link = self.num_joints - 1
        self.max_steps = max_steps
        self.img_size = img_size
        self.target = None

        # parametri camera (fissa, guarda la scena)
        self.view_matrix = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=[0.5, 0, 0.5],
            distance=1.5, yaw=45, pitch=-30, roll=0, upAxisIndex=2)
        self.proj_matrix = p.computeProjectionMatrixFOV(
            fov=60, aspect=1.0, nearVal=0.1, farVal=5.0)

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
        # sfera rossa come target visivo
        if hasattr(self, 'target_id') and self.target_id is not None:
            p.removeBody(self.target_id)
        vis = p.createVisualShape(p.GEOM_SPHERE, radius=0.04, rgbaColor=[1, 0, 0, 1])
        self.target_id = p.createMultiBody(baseMass=0, baseVisualShapeIndex=vis,
                                            basePosition=self.target.tolist())
        return self._obs()

    def _render(self):
        w, h = self.img_size, self.img_size
        _, _, rgb, _, _ = p.getCameraImage(
            width=w, height=h,
            viewMatrix=self.view_matrix,
            projectionMatrix=self.proj_matrix,
            renderer=p.ER_TINY_RENDERER)
        img = np.array(rgb, dtype=np.uint8).reshape(h, w, 4)[:, :, :3]  # RGB
        return img

    def _obs(self):
        ee_state = p.getLinkState(self.robot, self.ee_link, computeForwardKinematics=True)
        return {
            'image': self._render(),
            'ee_pos': np.array(ee_state[0]),
            'target': self.target.copy(),
        }

    def step(self, joint_targets):
        for j in range(self.num_joints):
            p.setJointMotorControl2(
                self.robot, j, p.POSITION_CONTROL,
                targetPosition=float(joint_targets[j]), force=200.0)
        p.stepSimulation()
        obs = self._obs()
        dist = float(np.linalg.norm(obs['ee_pos'] - obs['target']))
        return obs, dist

    def close(self):
        if p.isConnected(self.cid):
            p.disconnect(self.cid)
