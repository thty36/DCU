"""Complete an interrupted official evaluation from its verified case prefix."""
from pathlib import Path
from unittest.mock import patch

import run_c01_causal_suite as suite


SOURCE = Path(__file__).resolve().parent
RESUME = SOURCE/'ablation_resume_20261120'
STATUS = RESUME/'status.json'
TRIAL = 'k10_b1_ns10'


def case_ids(results):
    return [row['case']['case_id'] for row in results]


def resume(state):
    root = suite.ROOT
    source = root/TRIAL/'official60/diagnosis.json'
    prefix = suite.read(source)
    p = prefix['results']
    manifest = state['official_cases']
    ids, count = case_ids(prefix['plan']), len(p)
    if (state['interrupted'] != {'name':TRIAL,'cases':count} or state['status'] != 'deadline'
            or ids != suite.CASE_IDS or not 0 < count < len(ids) or case_ids(p) != ids[:count]
            or any(row['case'] != expected for row, expected in zip(prefix['plan'], manifest, strict=True))
            or prefix['package_sha256'] != state['package_sha256']
            or prefix['head_override']['trained_sha256'] != state['wrist_sha256']):
        raise RuntimeError('Prior checkpoint differs from the official case prefix')
    source_hash = suite.ENGINE.sha(source)
    missing = set(ids[count:])
    original_plan = suite.BASE.plan

    def remaining(cases, variants):
        return [item for item in original_plan(cases,variants) if item['case']['case_id'] in missing]

    scratch = RESUME/'suffix'
    result = {'status':'running', 'resumed_after':count,'remaining':ids[count:], 'original_report_sha256':source_hash}
    suite.WRITE(STATUS,result)
    with patch.object(suite,'ROOT',scratch), patch.object(suite.BASE,'plan',remaining), patch.object(suite.ENGINE,'scores',return_value={}):
        suite.run_trial(TRIAL)
    suffix_path = scratch/TRIAL/'official60/diagnosis.json'
    suffix = suite.read(suffix_path)
    if (suffix['status'] != 'complete' or case_ids(suffix['results']) != ids[count:]
            or suffix['package_sha256'] != prefix['package_sha256'] or suffix['head_override'] != prefix['head_override']
            or suffix['loaded'] != prefix['loaded'] or suite.ENGINE.sha(source) != source_hash):
        raise RuntimeError('The continuation does not match the saved official prefix')
    rows = [*p,*suffix['results']]
    counts = [sum(row['success'] for row in rows if row['case']['condition'] == group) for group in suite.GROUPS]
    c, m, w = counts
    report = {**prefix, 'status':'complete', 'active':None, 'results':rows,
              'scores':{suite.ARM:{'C':c,'M':m,'W':w,'score':2*c+1.5*(m+w)}},
              'resume':{'prefix':str(source),'prefix_sha256':source_hash,
                        'suffix':str(suffix_path),'suffix_sha256':suite.ENGINE.sha(suffix_path)}}
    merged = RESUME/'combined'
    folder = merged/TRIAL/'official60'
    folder.mkdir(parents=True)
    suite.WRITE(folder/'diagnosis.json',report)
    with patch.object(suite,'ROOT',merged):
        result['result'] = suite.validate(TRIAL,state)
    result['status'] = 'complete'
    return result


def main():
    try:
        status = resume(suite.read(suite.INDEX))
    except BaseException as error:
        previous = suite.read(STATUS) if STATUS.is_file() else {}
        suite.WRITE(STATUS,{**previous,'status':'failed','error':repr(error)})
        raise
    else:
        suite.WRITE(STATUS,status)


if __name__ == '__main__':
    main()
