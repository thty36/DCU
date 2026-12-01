"""Conditionally validate a transport-only wrist residual after the inference screens."""
from decimal import Decimal, ROUND_HALF_UP
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent
PURE = ROOT.parent/'protocol_c01_sprint_20261120'
INDEX = ROOT/'comparison.json'
ADAPTER = 'wrist_transport'
sys.path.insert(0,str(PURE))
import run_c01_sprint as sprint


ENGINE = sprint.ENGINE
REFERENCE = sprint.reference
BASE = REFERENCE.ablation
READ = sprint.previous.read
WRITE = sprint.WRITE


class WristTransportResidual(sprint.MeasuredPolicy):
    def predict_action_chunk(self,batch):
        predict = self.model.predict_action_chunk

        def route(processed):
            use_residual = self.active == 'wrist' and self.transport
            desired = ADAPTER if use_residual else self.active
            self.sampling[-1]['transport_residual'] = use_residual
            if self.model.active_adapter != desired:
                self.model.set_adapter(desired)
                self.model.requires_grad_(False)
            return predict(processed)

        with patch.object(self.model,'predict_action_chunk',route):
            return super().predict_action_chunk(batch)


def worker(name,stage):
    state = READ(INDEX)
    trial = state['trials'][name]
    head = Path(trial['checkpoint']['path'])
    if ENGINE.sha(head/'adapter_model.safetensors') != trial['checkpoint']['sha256']:
        raise RuntimeError('The transport checkpoint digest changed')
    original_episode = BASE.ORIGINAL_EPISODE

    def episode(suite,case,config,model,roles,clean):
        if ADAPTER not in model.peft_config:
            ENGINE.validate_adapter_pair(clean,head)
            model.load_adapter(str(head),adapter_name=ADAPTER,is_trainable=False)
            ENGINE.verify_loaded_adapter(model,head,ADAPTER)
            model.set_adapter('default')
            model.requires_grad_(False)
        return original_episode(suite,case,config,model,roles,clean)

    with patch.object(sprint.previous,'MAIN_PACKAGE',sprint.PACKAGE):
        wrist = tuple(item['case_id'] for item in sprint.previous.load_cases() if item['condition']=='wrist_fault')
    with patch.object(BASE,'ORIGINAL_EPISODE',episode), patch.multiple(
            REFERENCE,FrozenPolicy=WristTransportResidual,trace=sprint.trace):
        REFERENCE.run(ROOT/name/stage,wrist if stage=='screen20' else ())


def run_stage(name,stage,state,lock):
    with patch.multiple(sprint,ROOT=ROOT,INDEX=INDEX,__file__=__file__):
        result = sprint.stage(name,stage,state,lock)
    report = READ(Path(result['report']))
    uses = 0
    for row in report['results']:
        for decision in row['diagnostic']['sampling']:
            active = decision['transport_residual']
            if active != (decision['adapter'] == 'wrist' and decision['transport']):
                raise RuntimeError('Residual activation outside the enrolled wrist transport phase')
            uses += active
    if not uses:
        raise RuntimeError('No wrist transport calls used the residual')
    result['residual_transport_calls'] = uses
    WRITE(INDEX,state)
    return result


def main():
    pure = READ(PURE/'comparison.json')
    if pure['status'] != 'complete' or pure['eligible']:
        raise RuntimeError('Conditional training requires completed, below-target pure-inference experiments')
    if REFERENCE.verify() != sprint.SEALED_SHA:
        raise RuntimeError('Unexpected starting release')
    wrist = READ(sprint.SEALED/'wrist/head_override.json')
    state = {'status':'training','trials':{},'active':None,'eligible':[],'promotion_mean':'74.00',
             'champion_seal_sha256':sprint.SEALED_SHA,'source_inference_comparison_sha256':ENGINE.sha(PURE/'comparison.json')}
    WRITE(INDEX,state)
    lock = int(os.environ['DCU_EVALUATION_LOCK_FD'])
    try:
        with (ROOT/'training.log').open('x') as log:
            subprocess.run([sys.executable,'-B','-u',str(ROOT/'train_c01_wrist_transport_rank4.py')],
                           stdout=log,stderr=subprocess.STDOUT,pass_fds=(lock,),check=True)
        training = READ(ROOT/'training.json')
        if training['status'] != 'complete' or training['updates'] != 60:
            raise RuntimeError('Short training did not complete')
        state.update(status='running',training=training)
        candidates = []
        for step in (40,60):
            name = f'wrist_transport_rank4_{step}'
            (ROOT/name).mkdir()
            state['trials'][name] = {'configuration':{'kind':'wrist_transport_residual','condition':'wrist_fault','step':step},
                                     'wrist_sha256':wrist['trained_sha256'],'checkpoint':training['checkpoints'][str(step)],
                                     'package_sha256':ENGINE.sha(sprint.PACKAGE/'manifest.json')}
            result = run_stage(name,'screen20',state,lock)
            zero = result['by_fault']['wrist_fault/zero']
            total = result['counts']['wrist_fault']
            if total >= 14 and zero >= 6:
                candidates.append((total,zero,-step,name))
        if candidates:
            name = max(candidates)[-1]
            first = run_stage(name,'full60',state,lock)
            if first['score'] >= 73.5:
                rounds = [first,*[run_stage(name,f'round_{i}',state,lock) for i in (2,3)]]
                mean = sum(Decimal(str(r['score'])) for r in rounds)/3
                state['trials'][name]['formal_mean'] = str(mean.quantize(Decimal('.01'),rounding=ROUND_HALF_UP))
                if mean >= sprint.THRESHOLD:
                    state['eligible'].append(name)
        state['status'] = 'complete'
    except BaseException as error:
        state.update(status='failed',error=repr(error))
        raise
    finally:
        state.update(active=None,finished_at=sprint.previous.now().isoformat())
        WRITE(INDEX,state)


if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == '--worker':
        worker(*sys.argv[2:])
    else:
        main()
