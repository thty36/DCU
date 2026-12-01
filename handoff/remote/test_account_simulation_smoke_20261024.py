"""Render and step the original task 9 scene, without loading a policy."""
import argparse
import json
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    root = parser.parse_args().workspace.resolve()
    import mujoco
    import numpy as np
    from OpenGL import GL
    from PIL import Image

    started = time.monotonic()
    context = mujoco.GLContext(256, 256)
    context.make_current()
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><light pos="0 0 3"/><geom type="sphere" size="0.1" rgba="1 0 0 1"/></worldbody></mujoco>')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=256, width=256)
    renderer.update_scene(data)
    pixels = renderer.render()
    assert pixels.shape == (256, 256, 3) and pixels.std() > 0
    gl_renderer = GL.glGetString(GL.GL_RENDERER).decode()
    renderer.close()
    context.free()

    from software_render_context import install_software_egl_context
    bridge = install_software_egl_context()
    from libero.libero import benchmark
    from lerobot.envs.libero import LiberoEnv
    suite = benchmark.get_benchmark_dict()['libero_10']()
    env = LiberoEnv(task_suite=suite, task_id=9, task_suite_name='libero_10',
                    episode_length=500, obs_type='pixels_agent_pos', init_states=True,
                    control_mode='relative')
    try:
        env.init_state_id = 0
        obs, _ = env.reset(seed=42)
        first = {key: value.copy() for key, value in obs['pixels'].items()}
        assert set(first) == {'image', 'image2'}
        assert all(value.shape == (256, 256, 3) and np.isfinite(value).all() and value.std() > 0
                   for value in first.values())
        for _ in range(10):
            env.step(np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32))
        for key, value in first.items():
            Image.fromarray(np.flip(value, axis=(0, 1))).save(root / 'results' / f'initial_{key}.png')
        report = {'status': 'simulation_reset_step_render_passed', 'task': env.task,
                  'description': env.task_description, 'initial_states': len(env._init_states),
                  'camera_shapes': {k: list(v.shape) for k, v in first.items()},
                  'steps_executed': 10, 'policy_loaded': False, 'gl_renderer': gl_renderer,
                  'render_context_bridge': bridge, 'seconds': time.monotonic() - started}
    finally:
        env.close()
    with (root / 'results' / 'simulation_smoke.json').open('x') as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
