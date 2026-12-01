"""Reject a normal20/20 candidate after its first observed failure.

Only a consecutive official-state prefix is run. A rejected prefix is never a
success-rate estimate or a complete evaluation; the raw evaluator report stays
untouched and a separate screen journal records the rejection.
"""
import hashlib
import json
from pathlib import Path

import eval_libero_faults as evaluator


class CandidateRejected(Exception):pass


def main():
    args=evaluator.parse_args()
    if (args.scenario!='clean' or args.episodes!=20 or args.max_steps!=500 or args.seed!=42
            or args.suite!='libero_10' or args.task_id!=9 or args.control_mode!='relative'
            or not args.fresh_env_per_episode or args.resume or not args.out):
        raise SystemExit('Clean20/500/seed42/officialtask9/fresh environment/new --out are required')
    raw=Path(args.out)
    journal=raw.with_suffix('.screen.json')
    if raw.exists() or journal.exists():raise FileExistsError(raw)
    original=evaluator.run_episode
    failed=False
    def screened_episode(*a,**kw):
        nonlocal failed
        if failed:raise CandidateRejected('The previous official initial state failed')
        outcome=original(*a,**kw)
        failed=not outcome[0]
        return outcome
    evaluator.run_episode=screened_episode
    try:
        try:evaluator.main()
        except CandidateRejected:pass
    finally:evaluator.run_episode=original
    report=json.loads(raw.read_text(encoding='utf-8'))
    rows=report['episode_details']['clean']
    outcomes=report['per_episode']['clean']
    assert [r['init_state_id'] for r in rows]==list(range(len(rows)))
    assert [r['success'] for r in rows]==outcomes
    assert report['score'] is None and report['metadata']['full_protocol'] is False
    assert (all(outcomes) and len(outcomes)==20) or (outcomes[-1] is False and all(outcomes[:-1]))
    passed=report['complete'] and len(outcomes)==20 and all(outcomes)
    summary={'status':'normal20_of20_passed' if passed else 'rejected_after_observed_failure',
             'control_episodes_completed':len(outcomes),'successes_observed':sum(outcomes),
             'normal20_target_met':bool(passed),'first_failed_state':next((i for i,v in enumerate(outcomes) if not v),None),
             'scope':'Consecutive prefix only unless all20completed; no total score or inferred success rate',
             'raw_report':str(raw.resolve()),'raw_report_sha256':hashlib.sha256(raw.read_bytes()).hexdigest(),
             'screen_entry_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    with journal.open('x',encoding='utf-8') as f:json.dump(summary,f,indent=2)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
