"""Replay an existing action trace to audit simulator reset reproducibility.

No VLM is loaded, no training data is created, and this produces no task score.
Each reset uses the same official initial state and seed. Images and complete
simulator state are compared before replaying a previously recorded trajectory.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('HF_HOME',str(ROOT/'data/hf'))
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
os.environ.setdefault('MUJOCO_GL','glfw')
os.environ.setdefault('OMP_NUM_THREADS','2')
import numpy as np
import torch
from PIL import Image
from lerobot.envs.libero import LiberoEnv
from libero.libero import benchmark


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--detailed',action='store_true')
    parser.add_argument('--fresh-env',action='store_true',
                        help='Recreate the native environment each episode without modifying LIBERO')
    parser.add_argument('--software-egl',action='store_true',
                        help='Use the existing remote software EGL context bridge, without loading a VLM')
    args=parser.parse_args()
    if not 2<=args.repeats<=5:parser.error('repeats must be2..5')
    trace=json.loads(args.trace.read_text(encoding='utf-8'))
    assert trace and len(trace)<=500
    assert [r['step'] for r in trace]==list(range(len(trace)))
    actions=[np.asarray(r['action'],dtype=np.float32) for r in trace]
    assert all(a.shape==(7,) and np.isfinite(a).all() for a in actions)
    args.out.mkdir(parents=True,exist_ok=False)
    report={'status':'running','scope':'Same official init0, seed42; diagnostic only; no VLM or training',
            'fresh_env_per_episode':args.fresh_env,
            'trace':str(args.trace.resolve()),'trace_sha256':hashlib.sha256(args.trace.read_bytes()).hexdigest(),
            'resets':[]}
    def save():
        tmp=args.out/'report.json.tmp'
        tmp.write_text(json.dumps(report,indent=2),encoding='utf-8')
        tmp.replace(args.out/'report.json')
    save()
    env=None
    try:
        if args.software_egl:
            from software_render_context import install_software_egl_context
            report['render_bridge']=install_software_egl_context()
        suite=benchmark.get_benchmark_dict()['libero_10']()
        def make_env():
            return LiberoEnv(task_suite=suite,task_id=9,task_suite_name='libero_10',episode_length=500,
                             obs_type='pixels_agent_pos',init_states=True,control_mode='relative')
        initial=None
        for repeat in range(args.repeats):
            if args.fresh_env and env is not None:
                env.close()
                env=None
            np.random.seed(42)
            torch.manual_seed(42)
            if env is None:env=make_env()
            env.init_state_id=0
            started=time.monotonic()
            obs,_=env.reset(seed=42)
            arrays={f'camera_{k}':v.copy() for k,v in obs['pixels'].items()}
            arrays['sim_state']=env._env.get_sim_state().copy()
            arrays['qacc_warmstart']=env._env.sim.data.qacc_warmstart.copy()
            arrays['controller_ee_orientation']=env._env.robots[0].controller.ee_ori_mat.copy()
            if args.detailed:
                sim=env._env.sim
                for name in ('ctrl','act','qacc','qfrc_applied','xfrc_applied',
                             'body_xpos','body_xquat','geom_xpos','geom_xmat',
                             'cam_xpos','cam_xmat','site_xpos'):
                    if hasattr(sim.data,name):
                        arrays['data_'+name]=np.asarray(getattr(sim.data,name)).copy()
                for name in ('body_pos','body_quat','geom_pos','geom_quat','geom_rgba',
                             'geom_group','geom_size','geom_friction','site_rgba',
                             'cam_pos','cam_quat','mat_rgba','mat_texid'):
                    if hasattr(sim.model,name):
                        arrays['model_'+name]=np.asarray(getattr(sim.model,name)).copy()
                controller=env._env.robots[0].controller
                for name in ('goal_pos','goal_ori','initial_joint','ee_pos'):
                    value=getattr(controller,name,None)
                    if value is not None:arrays['controller_'+name]=np.asarray(value).copy()
                for name in ('geomgroup','sitegroup','flags'):
                    arrays['render_'+name]=np.asarray(getattr(sim._render_context_offscreen.vopt,name)).copy()
                for cam,key in (('agentview','image'),('robot0_eye_in_hand','image2')):
                    # Match robosuite's sensor convention, independently of the observable cache.
                    import robosuite.macros as macros
                    from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING
                    convention=IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]
                    arrays['direct_'+key]=sim.render(camera_name=cam,width=256,height=256)[::convention].copy()
                forced=env._format_raw_obs(env._env.env._get_observations(force_update=True))
                for key,pixels in forced['pixels'].items():arrays['forced_'+key]=pixels.copy()
            if initial is None:initial={k:v.copy() for k,v in arrays.items()}
            comparisons={k:{'shape':list(v.shape),'bit_exact':bool(np.array_equal(v,initial[k])),
                'max_abs_difference':float(np.max(np.abs(v.astype(float)-initial[k].astype(float)))) if v.size else 0.,
                'sha256':hashlib.sha256(v.tobytes()).hexdigest()} for k,v in arrays.items()}
            entry={'repeat':repeat,'reset_seconds':time.monotonic()-started,'comparisons':comparisons}
            entry['object_property_initializer_count']=len(env._env.env.object_property_initializers)
            if args.detailed:
                entry['camera_cache_checks']={key:{'direct_equals_observed':bool(np.array_equal(arrays['direct_'+key],pixels)),
                    'forced_equals_observed':bool(np.array_equal(arrays['forced_'+key],pixels))}
                    for key,pixels in obs['pixels'].items()}
                changed=np.flatnonzero(np.any(arrays['model_body_pos']!=initial['model_body_pos'],axis=1))
                entry['changed_model_bodies']=[{'id':int(i),'name':sim.model.body_id2name(int(i)),
                    'first':initial['model_body_pos'][i].tolist(),'now':arrays['model_body_pos'][i].tolist()}
                    for i in changed]
            report['resets'].append(entry)
            np.savez_compressed(args.out/f'initial_{repeat}.npz',**arrays)
            for key,pixels in obs['pixels'].items():
                Image.fromarray(np.flip(pixels,axis=(0,1))).save(args.out/f'initial_{repeat}_{key}.png')
            save()
            print('RESET',repeat,json.dumps({k:(v['bit_exact'],v['max_abs_difference']) for k,v in comparisons.items()}),flush=True)
            for step,action in enumerate(actions):
                _,_,terminated,truncated,info=env.step(action.copy())
                if terminated or truncated or info.get('is_success',False):break
            entry['replay_steps']=step+1
            entry['replay_success']=bool(info.get('is_success',False))
            save()
        report['status']='reset_replay_audit_complete'
    except BaseException as exc:
        report.update(status='failed',error=repr(exc))
        raise
    finally:
        if env is not None:env.close()
        save()


if __name__=='__main__':main()
