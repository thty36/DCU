"""Copy small evidence and new source snapshots to the authorized Agent board."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]
DEST=Path(r'D:\agent对话\DCU\07_交接\20261024_恢复执行')
files={
    'DCU_PROGRESS_20261024.md':'handoff/DCU_PROGRESS_20261024.md',
    'DCU_REMOTE_VALIDATION_20261024.md':'handoff/DCU_REMOTE_VALIDATION_20261024.md',
    'WORK_SUMMARY_AND_NEXT_20261024.md':'handoff/WORK_SUMMARY_AND_NEXT_20261024.md',
    'TRANSFER_TO_COMPETITION_20261024.md':'handoff/TRANSFER_TO_COMPETITION_20261024.md',
    'evidence/reset_sampler_growth.json':'outputs/reset_sampler_growth_20261024/report.json',
    'evidence/reset_body_names.json':'outputs/reset_body_names_20261024/report.json',
    'evidence/reset_fresh_environment.json':'outputs/reset_fresh_environment_20261024/report.json',
    'evidence/reset_portable_fresh.json':'outputs/reset_portable_fresh_20261024/report.json',
    'evidence/training_loss_cpu.json':'outputs/training_loss_compat_cpu_20261024/report.json',
    'evidence/training_loss_cpu_tests.log':'outputs/training_loss_compat_cpu_20261024/tests.log',
    'evidence/controlled_full60.json':'outputs/reset_controlled_eval_20261024/zero_ns1_full60.json',
    'evidence/controlled_experiment.json':'outputs/reset_controlled_eval_20261024/experiment.json',
    'evidence/controlled_trace_review.json':'outputs/reset_controlled_eval_20261024/trace_review_final.json',
    'source_snapshot/probe_libero_reset.py':'scripts/probe_libero_reset.py',
    'source_snapshot/camera_specific_adapter_policy.py':'scripts/camera_specific_adapter_policy.py',
    'source_snapshot/audit_fault_visual_prefix.py':'scripts/audit_fault_visual_prefix.py',
    'source_snapshot/run_wrist_prefix_optimization_20261024.py':'scripts/run_wrist_prefix_optimization_20261024.py',
    'remote_new/training_loss_compat.py':'handoff/remote/training_loss_compat.py',
    'remote_new/audit_adapters_training_semantics_20261024.py':'handoff/remote/audit_adapters_training_semantics_20261024.py',
    'remote_new/eval_libero_image_fresh_20261024.py':'handoff/remote/eval_libero_image_fresh_20261024.py',
    'evidence/remote_legacy_full60_validated.json':'outputs/dcu_remote_validation_20261024/validated_full60.json',
    'evidence/remote_training_and_initial_arrays_validated.json':'outputs/dcu_remote_validation_20261024/validated_training_and_initial_arrays.json',
    'evidence/remote_loss_semantics_audit.json':'outputs/dcu_remote_validation_20261024/progress_1440/adapter_audit_training_semantics_20261024__report.json',
    'evidence/remote_semantics_queue.json':'outputs/dcu_remote_validation_20261024/progress_1440/remote_semantics_queue_20261024.json',
    'evidence/remote_reset_fresh.json':'outputs/dcu_remote_validation_20261024/progress_1440/reset_fresh_probe_20261024__report.json',
    'evidence/wrist600_saved_weights_audit.json':'outputs/wrist_prefix_optimization_20261024/saved_weights_audit.json',
    'source_snapshot/screen_clean_perfection.py':'scripts/screen_clean_perfection.py',
    'source_snapshot/run_normal_and_wrist_controls_20261024.py':'scripts/run_normal_and_wrist_controls_20261024.py',
    'source_snapshot/fetch_dcu_navigation_20261024.ps1':'tmp/fetch_dcu_navigation_20261024.ps1',
}
optional={
    'evidence/remote_fresh_full60_validated.json':'outputs/dcu_remote_validation_20261024/validated_fresh_full60.json',
    'evidence/wrist_new_full60_comparison.json':'outputs/wrist_prefix_optimization_20261024/full60_comparison.json',
    'evidence/normal_wrist_controls.json':'outputs/normal_and_wrist_controls_20261024/experiment.json',
    'evidence/camera_feedback_controls.json':'outputs/camera_feedback_controls_20261024/experiment.json',
    'evidence/automatic_collection_state.json':'outputs/dcu_remote_validation_20261024/monitor_v2/state.json',
    'LIVE_PROGRESS_20261024.md':'handoff/LIVE_PROGRESS_20261024.md',
    'source_snapshot/run_camera_feedback_controls_20261024.py':'scripts/run_camera_feedback_controls_20261024.py',
}
files.update({relative:source for relative,source in optional.items() if (ROOT/source).exists()})
entries=[]
for relative,source in files.items():
    original=ROOT/source
    target=DEST/relative
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(original,target)
    expected=hashlib.sha256(original.read_bytes()).hexdigest()
    assert hashlib.sha256(target.read_bytes()).hexdigest()==expected
    entries.append({'path':relative,'source':str(original),'bytes':original.stat().st_size,'sha256':expected})
manifest={'updated_at':datetime.now().astimezone().isoformat(timespec='seconds'),
    'scope':'Small evidence/source snapshots only; run current project files in D:\\project\\DCU, not copied snapshots',
    'remote_scripts_status':'RealDCU loss/vision-aligned load/forward/BF16backward/scratch optimizer audit passed; fresh-environment full60 is in progress, not a complete score.',
    'files':entries}
if (ROOT/'outputs/dcu_remote_validation_20261024/validated_fresh_full60.json').exists():
    manifest['remote_scripts_status']='RealDCU training semantics audit and fresh-native full60 completed; both validated. Refer to the individual evidence files for actual counts and limits.'
temp=DEST/'更新材料清单.json.tmp'
temp.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
temp.replace(DEST/'更新材料清单.json')
print(json.dumps({'copied_verified':len(entries),'directory':str(DEST)},ensure_ascii=False))
