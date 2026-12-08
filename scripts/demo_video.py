import argparse, time, shutil, subprocess
import numpy as np
from pathlib import Path
import sys
import torch
import pybullet as p

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ecopercept.envs.reach import ReachEnv
from ecopercept.policies.scripted import act as act_scripted
from scripts.train_mlp import MLPPolicy


def load_mlp():
    ckpt = torch.load(ROOT / 'results' / 'mlp_policy.pt', weights_only=False)
    m = MLPPolicy(in_dim=ckpt['in_dim'], out_dim=ckpt['out_dim'], hidden=ckpt['hidden'])
    m.load_state_dict(ckpt['state_dict'])
    m.eval()
    return m


def capture_frame(frame_dir, idx, width=640, height=480):
    view = p.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=[0.5, 0, 0.5],
        distance=1.5, yaw=45, pitch=-30, roll=0, upAxisIndex=2)
    proj = p.computeProjectionMatrixFOV(fov=60, aspect=width/height, nearVal=0.1, farVal=5.0)
    _, _, rgb, _, _ = p.getCameraImage(
        width=width, height=height, viewMatrix=view, projectionMatrix=proj,
        renderer=p.ER_TINY_RENDERER)
    img = np.array(rgb, dtype=np.uint8).reshape(height, width, 4)[:, :, :3]
    from PIL import Image
    Image.fromarray(img).save(frame_dir / f'frame_{idx:05d}.png')


def run_episode(env, policy_fn, label, frame_dir, frame_counter, max_steps=300):
    print(f'\n=== {label} ===')
    obs = env.reset(seed=0)
    dist = float('inf')
    for step in range(max_steps):
        a = policy_fn(obs)
        obs, dist = env.step(a)
        capture_frame(frame_dir, frame_counter[0])
        frame_counter[0] += 1
        if step % 20 == 0:
            print(f'  step {step:3d} | dist {dist:.3f}')
        if dist < 0.02:
            break
    print(f'  -> finale: dist {dist:.3f} | step {step}')


def main(gui=True, pause_s=2):
    env = ReachEnv(gui=gui, max_steps=300)
    mlp = load_mlp()

    frame_dir = ROOT / 'results' / '_frames'
    if frame_dir.exists():
        shutil.rmtree(frame_dir)
    frame_dir.mkdir(parents=True)
    frame_counter = [0]

    try:
        run_episode(env, lambda obs: act_scripted(env), '1/3 Scripted IK', frame_dir, frame_counter)
        time.sleep(pause_s)
        def mlp_policy(obs):
            state = np.concatenate([obs['ee_pos'], obs['target']]).astype(np.float32)
            with torch.no_grad():
                return mlp(torch.from_numpy(state).unsqueeze(0)).squeeze(0).numpy()
        run_episode(env, mlp_policy, '2/3 MLP behavior cloning', frame_dir, frame_counter)
        time.sleep(pause_s)
        run_episode(env, lambda obs: act_scripted(env), '3/3 Scripted IK (ripresa)', frame_dir, frame_counter)
    finally:
        env.close()

    print(f'\nFrame catturati: {frame_counter[0]}')
    video_path = ROOT / 'results' / 'demo_v1.mp4'
    cmd = ['ffmpeg', '-y', '-framerate', '30', '-i', str(frame_dir / 'frame_%05d.png'),
           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(video_path)]
    print(f'Eseguo: {" ".join(cmd)}')
    subprocess.run(cmd, check=True)
    print(f'\nVideo salvato in: {video_path}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-gui', action='store_true')
    ap.add_argument('--pause', type=float, default=2.0)
    args = ap.parse_args()
    main(gui=not args.no_gui, pause_s=args.pause)
