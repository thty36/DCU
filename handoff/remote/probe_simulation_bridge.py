"""CPU renderer + real official LIBERO initial state; no policy loaded."""
from pathlib import Path
import json,os,time,traceback
root=Path('/public/home/thty36/dcu_validation_20261023')
os.environ.update(MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',LIBGL_ALWAYS_SOFTWARE='1',EGL_PLATFORM='surfaceless',
                  LIBERO_CONFIG_PATH=str(root/'libero_config'),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
report={'status':'starting','renderer_environment':{k:os.environ[k] for k in ('MUJOCO_GL','PYOPENGL_PLATFORM','LIBGL_ALWAYS_SOFTWARE','EGL_PLATFORM')}}
try:
    import mujoco,numpy as np
    context=mujoco.GLContext(256,256)
    context.make_current()
    model=mujoco.MjModel.from_xml_string('<mujoco><worldbody><light pos="0 0 3"/><geom type="sphere" size="0.1" rgba="1 0 0 1"/></worldbody></mujoco>')
    data=mujoco.MjData(model)
    mujoco.mj_forward(model,data)
    renderer=mujoco.Renderer(model,height=256,width=256)
    renderer.update_scene(data)
    pixels=renderer.render()
    assert pixels.shape==(256,256,3) and pixels.std()>0
    from OpenGL import GL
    report['gl_renderer']=GL.glGetString(GL.GL_RENDERER).decode()
    renderer.close()
    context.free()
    report['mujoco_renderer']='passed'
    print('MUJOCO_RENDERER_OK',report['gl_renderer'],flush=True)
    from software_render_context import install_software_egl_context
    report['render_context_bridge']=install_software_egl_context()
    from libero.libero import benchmark
    from lerobot.envs.libero import LiberoEnv
    suite=benchmark.get_benchmark_dict()['libero_10']()
    env=LiberoEnv(task_suite=suite,task_id=9,task_suite_name='libero_10',episode_length=500,obs_type='pixels_agent_pos',init_states=True,control_mode='relative')
    env.init_state_id=0
    started=time.monotonic()
    obs,info=env.reset(seed=42)
    first={k:v.copy() for k,v in obs['pixels'].items()}
    for _ in range(10):obs,*_=env.step(np.array([0,0,0,0,0,0,-1],dtype=np.float32))
    from PIL import Image
    for k,v in first.items():Image.fromarray(np.flip(v,axis=(0,1))).save(root/f'simulation_initial_{k}.png')
    report.update(status='simulation_reset_step_render_passed',task=env.task,description=env.task_description,
                  initial_states=len(env._init_states),camera_shapes={k:list(v.shape) for k,v in first.items()},seconds=time.monotonic()-started)
    env.close()
except BaseException as exc:
    report.update(status='failed',error=repr(exc),traceback=traceback.format_exc())
finally:
    (root/'simulation_bridge_probe.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
