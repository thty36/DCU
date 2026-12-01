"""Official inference-only candidates starting from the immutable C01 72.17 seal."""
from collections import Counter
from contextlib import contextmanager, nullcontext
from decimal import Decimal, ROUND_HALF_UP
from math import ceil
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter_ns
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parent
CASE = ROOT.parent
SEALED = CASE/'protocol_c01_final_submission_20261120/C01_Double70_K10_NS10to5_GraspB4_72_17_Final'
SEALED_SHA = 'bbfb8c6f451c1620b894026b1fd42c066a21adee00041ef8b5290e9c9c83929d'
ACCEPTANCE = CASE/'protocol_c01_overnight_phase2_20261119'
PACKAGE = SEALED/'protocol_comparison_20261115/submission'
INDEX = ROOT/'comparison.json'
PLAN = {
    'fault_b8_time': {'kind':'fault_b8_time','condition':None,'first_stage':'full60'},
    'wrist_tri3100': {'kind':'wrist_merge','condition':'wrist_fault','first_stage':'screen20','third':'step3100'},
    'wrist_tri3200': {'kind':'wrist_merge','condition':'wrist_fault','first_stage':'screen20','third':'step3200'},
}
THRESHOLD = Decimal('74.00')
sys.path.insert(0,str(SEALED))
import evaluate as reference
import submission_entry

ENGINE = reference.ENGINE
WRITE = ENGINE.write_json
SAMPLER = reference.sampler
BASE_AGGREGATE = SAMPLER.aggregate
BASE_REPEAT = SAMPLER.repeat_observation
BASE_TRACE = reference.trace
BASE_POLICY = reference.FrozenPolicy
sys.path.insert(0,str(ACCEPTANCE))
import run_c01_overnight_search as previous


def time_weighted_aggregate(chunks, k):
    if chunks.ndim != 3 or chunks.shape[0] != 8 or chunks.shape[1] < 10 or chunks.shape[2] != 7 or k != 10:
        raise ValueError('Weighted medoid expects eight seven-dimensional K=10 candidates')
    if not torch.isfinite(chunks).all().item():
        raise ValueError('Non-finite action samples')
    motion = chunks[:,:k,:6].float()
    weights = torch.linspace(1,2,k,device=motion.device,dtype=motion.dtype).view(1,1,k,1)
    distances = ((motion[:,None]-motion[None,:]).square()*weights).mean(dim=(-1,-2)).sqrt()
    medoid = distances.sum(dim=1).argmin()
    keep = distances.index_select(0,medoid.reshape(1)).squeeze(0).argsort(stable=True)[:3]
    inliers = chunks.float().index_select(0,keep)
    return torch.cat((inliers[...,:6].mean(dim=0,keepdim=True),
                      inliers[...,6:].median(dim=0,keepdim=True).values),dim=-1).to(chunks.dtype)


class MeasuredPolicy(BASE_POLICY):
    def reset(self):
        super().reset()
        self.sampling = []
        self.started = None

    def predict_action_chunk(self,batch):
        predict = self.model.predict_action_chunk
        self.started = perf_counter_ns()

        def note_sampling(observation):
            self.sampling.append({'step':self.control_step,'adapter':self.active,'transport':self.transport,
                                  'after_grasp':self.ensemble_finished_approach,
                                  'batch':int(observation['observation.state'].shape[0]),
                                  'NS':int(self.model.config.num_steps)})
            return predict(observation)

        with patch.object(self.model,'predict_action_chunk',note_sampling):
            return super().predict_action_chunk(batch)

    def physical_output(self,post,action):
        if self.started is not None:
            self.sampling[-1]['decision_ready_ms'] = (perf_counter_ns()-self.started)/1e6
            self.started = None
        return super().physical_output(post,action)


class FaultB8Time(MeasuredPolicy):
    def predict_action_chunk(self,batch):
        # The canonical camera detector switches adapters on a single original observation.
        # The callbacks see the selected adapter on that same decision, including zero at step 0.
        def repeat(observation):
            if self.active == 'default':
                return BASE_REPEAT(observation)
            with patch.object(SAMPLER,'BATCH_SIZE',8):
                return BASE_REPEAT(observation)

        def aggregate(chunks,k):
            return BASE_AGGREGATE(chunks,k) if chunks.shape[0] == 4 else time_weighted_aggregate(chunks,k)

        with patch.multiple(SAMPLER,repeat_observation=repeat,aggregate=aggregate):
            return super().predict_action_chunk(batch)


@contextmanager
def trace(raw,episode,policy):
    with BASE_TRACE(raw,episode,policy):
        yield
    episode.summary['sampling'] = policy.sampling


def merge_wrist(branch,third):
    from safetensors.torch import load_file,save_file

    torch.set_num_threads(2)
    helper = previous.merge_module()
    root = branch/'assets/wrist'
    destination = root/'trained_head'
    destination.mkdir(parents=True)
    third_sources = {'step3100':(PACKAGE/'heads/step3100','d9466b4ef916d71d22114b14bdc4a7e89c28ebbc77b2daaed2e9f517920bb219'),
                     'step3200':(previous.STEP3200,previous.STEP3200_SHA)}
    extra,digest = third_sources[third]
    names = ('c01_wrist','prior300',third)
    folders = (PACKAGE/'heads/c01_wrist',helper.PRIOR,extra)
    digests = (helper.C01_SHA,helper.PRIOR_SHA,digest)
    ratios = (.65,.25,.10)
    source_weights = []
    configuration = helper.frozen_config(folders[0])
    for folder,expected in zip(folders,digests,strict=True):
        path = folder/'adapter_model.safetensors'
        if ENGINE.sha(path) != expected or helper.frozen_config(folder) != configuration:
            raise RuntimeError(f'Incompatible wrist adapter: {folder}')
        ENGINE.validate_adapter_pair(folders[0],folder)
        source_weights.append(load_file(path,device='cpu'))
    pairs = sorted(key for key in source_weights[0] if key.endswith('.lora_A.weight'))
    other = [key.replace('.lora_A.weight','.lora_B.weight') for key in pairs]
    if not pairs or any(set(weights) != set(pairs+other) for weights in source_weights):
        raise RuntimeError('All wrist merge inputs must have the same LoRA target layers')
    output = {}
    generator = torch.Generator().manual_seed(0)
    for a,b in zip(pairs,other,strict=True):
        xs,ys = [[weights[key] for weights in source_weights] for key in (a,b)]
        if (any(x.shape != xs[0].shape or x.shape[0] != 64 for x in xs)
                or any(y.shape != ys[0].shape or y.shape[1] != 64 for y in ys)
                or any(x.dtype != torch.float32 for x in xs+ys)):
            raise RuntimeError('Unexpected wrist LoRA factor dimensions')
        output[a] = torch.cat(xs,dim=0)
        output[b] = torch.cat([ratio*y for ratio,y in zip(ratios,ys,strict=True)],dim=1)
        probe = torch.randn(xs[0].shape[1],4,generator=generator,dtype=torch.float64)
        expected = sum(ratio*(y.double()@(x.double()@probe)) for ratio,x,y in zip(ratios,xs,ys,strict=True))
        torch.testing.assert_close(output[b].double()@(output[a].double()@probe),expected,atol=1e-7,rtol=1e-6)
    for file in folders[0].iterdir():
        if file.is_file() and (file.name == 'config.json' or file.name.startswith('policy_')):
            shutil.copyfile(file,destination/file.name)
    WRITE(destination/'adapter_config.json',{**configuration,'r':192,'lora_alpha':192})
    save_file(output,destination/'adapter_model.safetensors',metadata={'format':'pt'})
    files = {file.name:ENGINE.sha(file) for file in destination.iterdir()}
    override = {'role':'wrist','rank':192,'method':'weighted_delta_concatenation',
                'weights':dict(zip(names,ratios,strict=True)), 'source_sha256':dict(zip(names,digests,strict=True)),
                'files_sha256':files,'trained_sha256':files['adapter_model.safetensors']}
    WRITE(root/'head_override.json',override)
    return override


def run_worker(name,stage):
    state = previous.read(INDEX)
    record = state['trials'][name]
    trial = record['configuration']
    if ENGINE.sha(SEALED/'seal_manifest.json') != SEALED_SHA or ENGINE.sha(PACKAGE/'manifest.json') != record['package_sha256']:
        raise RuntimeError('The 72.17 release identity changed')
    branch = ROOT/name
    if stage == 'screen20':
        with patch.object(previous,'MAIN_PACKAGE',PACKAGE):
            ids = tuple(row['case_id'] for row in previous.load_cases() if row['condition'] == trial['condition'])
        if len(ids) != 20:
            raise RuntimeError('Expected the official 20 wrist cases')
    else:
        ids = ()
    different_wrist = patch.object(reference,'ROOT',branch/'assets') if trial['kind'] == 'wrist_merge' else nullcontext()
    policy = FaultB8Time if trial['kind'] == 'fault_b8_time' else MeasuredPolicy
    with different_wrist,patch.multiple(reference,FrozenPolicy=policy,trace=trace):
        reference.run(branch/stage,ids)


def audit(name,stage,state):
    trial = state['trials'][name]
    with patch.multiple(previous,ROOT=ROOT,MAIN_PACKAGE=PACKAGE,reference=reference):
        result = previous.audit(name,stage,trial,state)
    report = previous.read(Path(result['report']))
    funnel, durations, calls = Counter(), {}, Counter()
    reached_oven = Counter()
    for row in report['results']:
        case,d = row['case'],row['diagnostic']
        key = case['condition']+'/'+case['fault_type']
        contact,lift,close = (d[field] for field in ('first_mug_contact','first_mug_lift_2cm','first_close'))
        valid_lift = None not in (contact,lift,close) and max(contact,close) <= lift
        inserted = next((step for goal,step in d['first_goal_true'].items() if goal.startswith('in ')),None)
        reached_oven[key] += inserted is not None
        if case['condition'] == 'wrist_fault':
            funnel[(key,'first_contact')] += contact is not None
            funnel[(key,'lift_proxy')] += valid_lift
            funnel[(key,'in_oven_after_lift')] += valid_lift and inserted is not None and lift <= inserted
        sampling = d['sampling']
        if [sample['step'] for sample in sampling] != list(range(0,row['steps'],10)):
            raise RuntimeError('Inference instrumentation is not aligned to K=10')
        for sample in sampling:
            if sample['after_grasp']:
                expected_batch = 1
            elif name == 'fault_b8_time' and sample['adapter'] in ('fault','wrist'):
                expected_batch = 8
            else:
                expected_batch = 4
            if sample['batch'] != expected_batch or sample['NS'] != (5 if sample['transport'] else 10):
                raise RuntimeError('Unexpected inference schedule')
            batch = str(sample['batch'])
            calls[batch] += 1
            durations.setdefault(batch,[]).append(sample['decision_ready_ms'])
    telemetry = {batch:{'calls':calls[batch],'mean_ms':sum(times)/len(times),
                       'p95_ms':sorted(times)[ceil(.95*len(times))-1]} for batch,times in durations.items()}
    result.update(decision_ready=telemetry,oven_by_fault=dict(reached_oven),
                  wrist_funnel={f'{fault}/{stage}':count for (fault,stage),count in funnel.items()})
    return result


def stage(name,phase,state,lock):
    state['active'] = {'branch':name,'stage':phase,'started_at':previous.now().isoformat()}
    WRITE(INDEX,state)
    with (ROOT/name/f'{phase}.log').open('x') as log:
        job = subprocess.Popen([sys.executable,'-B','-u',__file__,'--worker',name,phase],
                               stdout=log,stderr=subprocess.STDOUT,pass_fds=(lock,))
        state['active']['pid'] = job.pid
        WRITE(INDEX,state)
        code = job.wait()
    if code:
        raise subprocess.CalledProcessError(code,job.args)
    result = audit(name,phase,state)
    state['trials'][name][phase] = result
    state['active'] = None
    WRITE(INDEX,state)
    return result


def main():
    checked = submission_entry.verify()
    if reference.verify() != SEALED_SHA or checked['status'] != 'pass':
        raise RuntimeError('Expected the final 72.17 seal')
    state = {'status':'running','active':None,'trials':{},'configuration':checked['configuration'],
             'champion_seal_sha256':SEALED_SHA,'promotion_mean':str(THRESHOLD),'eligible':[]}
    WRITE(INDEX,state)
    lock = int(os.environ['DCU_EVALUATION_LOCK_FD'])
    try:
        wrist_baseline = previous.read(SEALED/'wrist/head_override.json')
        full = []
        screened = []
        for name,configuration in PLAN.items():
            branch = ROOT/name
            branch.mkdir()
            try:
                wrist = merge_wrist(branch,configuration['third']) if configuration['kind'] == 'wrist_merge' else wrist_baseline
                state['trials'][name] = {'configuration':configuration,'wrist_sha256':wrist['trained_sha256'],
                                         'wrist_override':wrist,'package_sha256':checked['evaluated_package_sha256']}
                result = stage(name,configuration['first_stage'],state,lock)
                if configuration['first_stage'] == 'full60':
                    full.append((result['score'],name))
                elif result['counts']['wrist_fault'] >= 14 and result['by_fault']['wrist_fault/zero'] >= 6:
                    screened.append((result['counts']['wrist_fault'],result['by_fault']['wrist_fault/zero'],name))
            except (RuntimeError, OSError, ValueError, subprocess.CalledProcessError) as error:
                state['trials'].setdefault(name,{'configuration':configuration})['error'] = repr(error)
                state['active'] = None
                WRITE(INDEX,state)
        if screened:
            name = max(screened)[-1]
            result = stage(name,'full60',state,lock)
            full.append((result['score'],name))
        for score,name in sorted(full,reverse=True):
            if score < 73.5:
                continue
            first = state['trials'][name]['full60']
            rounds = [first,*[stage(name,f'round_{i}',state,lock) for i in (2,3)]]
            mean = sum(Decimal(str(r['score'])) for r in rounds)/3
            state['trials'][name]['formal_mean'] = str(mean.quantize(Decimal('.01'),rounding=ROUND_HALF_UP))
            if mean >= THRESHOLD:
                state['eligible'].append(name)
                break
        state['status'] = 'complete' if all('error' not in trial for trial in state['trials'].values()) else 'complete_with_errors'
    except BaseException as error:
        state.update(status='failed',error=repr(error))
        raise
    finally:
        state.update(active=None,finished_at=previous.now().isoformat())
        WRITE(INDEX,state)


if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == '--worker':
        run_worker(*sys.argv[2:])
    else:
        main()
