"""Create a frozen, transferable runnable reference; never a qualification claim."""
from datetime import datetime,timezone
import ast
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'handoff/COMPETITION_TRANSFER_20261024'


def sha(path):
    value=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):value.update(block)
    return value.hexdigest()


def main():
    OUT.mkdir(exist_ok=False)
    payload=ROOT/'handoff/dcu_validation_payload_20261023'
    baseline=ROOT/'outputs/reset_controlled_eval_20261024/zero_ns1_full60.json'
    report=json.loads(baseline.read_text())
    assert report['complete'] is True
    assert {k:sum(v) for k,v in report['per_episode'].items()}=={'clean':15,'image':16,'image2':10}
    runtime={}
    core=('adapter_model.safetensors','adapter_config.json','config.json',
          'policy_preprocessor.json','policy_postprocessor.json',
          'policy_preprocessor_step_5_normalizer_processor.safetensors',
          'policy_postprocessor_step_0_unnormalizer_processor.safetensors')
    for name in ('clean','fault'):
        for filename in core:runtime[f'payload/{name}/{filename}']=payload/name/filename
    for folder in ('fixtures','wheels'):
        for path in (payload/folder).iterdir():
            if path.is_file():runtime[f'payload/{folder}/{path.name}']=path
    remote_names=('eval_libero_image.py','eval_libero_image_positions.py',
        'eval_libero_image_fresh_20261024.py','software_render_context.py',
        'vision_position_compat.py','training_loss_compat.py','audit_adapters_training_semantics_20261024.py')
    for name in remote_names:runtime['scripts/'+name]=ROOT/'handoff/remote'/name
    for name in ('camera_adapter_policy.py','camera_health_policy.py','dual_adapter_loading.py',
                 'grasp_recovery.py','gripper_hysteresis.py','grasp_phase_feedback.py','action_sampling_policy.py',
                 'probe_libero_reset.py'):
        runtime['scripts/'+name]=ROOT/'scripts'/name
    for name,source in {
        'controlled_local_full60.json':baseline,
        'rejected_wrist600_full60_comparison.json':ROOT/'outputs/wrist_prefix_optimization_20261024/full60_comparison.json',
        'validation_account_legacy_full60.json':ROOT/'outputs/dcu_remote_validation_20261024/validated_full60.json',
        'validation_account_training_capability.json':ROOT/'outputs/dcu_remote_validation_20261024/validated_training_and_initial_arrays.json',
    }.items():runtime['evidence/'+name]=source
    hashes={'clean':'e18f396659329908e9b82aae3269ce9eec3d1d3fd92e55875ac62d2b9d36d227',
            'fault':'ffe350536614620343390975a5dd696cd2c3b3b9794db82b9ca6611428deca6e'}
    for name,digest in hashes.items():assert sha(payload/name/'adapter_model.safetensors')==digest
    records={}
    archive=OUT/'baseline_runtime.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as zipped:
        for relative,source in sorted(runtime.items()):
            content=source.read_bytes()
            if source.suffix=='.py':ast.parse(content.decode('utf-8-sig'),feature_version=(3,11))
            records[relative]={'bytes':len(content),'sha256':hashlib.sha256(content).hexdigest()}
            zipped.writestr(relative,content)
        configuration={'classification':'runnable_reference_baseline_not_final_qualified_model',
            'clean_inference_steps':10,'fault_inference_steps':1,'action_steps':10,
            'fault_input_mode':'zero','empty_grasp_recovery':'L0',
            'selection_inputs':'observed images and normalized robot state only',
            'controlled_diagnostic_environment':'fresh_native_per_episode',
            'competition_evaluator':'Use supplied competition runner; do not silently replace its lifecycle',
            'official_competition_score':None,'normal20_target_met':False,'weights_sha256':hashes}
        text=json.dumps(configuration,indent=2).encode()
        zipped.writestr('baseline_configuration.json',text)
        records['baseline_configuration.json']={'bytes':len(text),'sha256':hashlib.sha256(text).hexdigest()}
        zipped.writestr('runtime_manifest.json',json.dumps({'files':records,'weights_modified':False},indent=2))
    with zipfile.ZipFile(archive) as zipped:
        assert zipped.testzip() is None
        for relative,record in records.items():
            assert hashlib.sha256(zipped.read(relative)).hexdigest()==record['sha256']
    mapping={'simulation_assets.zip':ROOT/'handoff/DCU_SIMULATION_ASSETS_20261023.zip',
        'simulation_wheels.zip':ROOT/'handoff/DCU_SIMULATION_WHEELS_20261023.zip',
        'competition_stage_baseline.py':ROOT/'handoff/competition_stage_baseline.py',
        'README.md':ROOT/'handoff/TRANSFER_TO_COMPETITION_20261024.md',
        'WORK_SUMMARY_AND_NEXT_20261024.md':ROOT/'handoff/WORK_SUMMARY_AND_NEXT_20261024.md'}
    for name,source in mapping.items():
        shutil.copy2(source,OUT/name)
        assert sha(source)==sha(OUT/name)
        if name.endswith('.zip'):
            with zipfile.ZipFile(OUT/name) as copied:assert copied.testzip() is None
    files={path.name:{'bytes':path.stat().st_size,'sha256':sha(path)} for path in sorted(OUT.iterdir()) if path.is_file()}
    manifest={'created_at':datetime.now(timezone.utc).isoformat(),
        'classification':'runnable_reference_baseline_not_final_qualified_model',
        'current_DCU_account_role':'validation_account_not_competition_account',
        'uploaded_to_competition_account':False,'competition_account_entry':None,
        'weights_origin':'Local NVIDIA training; realDCU validation account execution verified',
        'official_training_eligibility_established':False,'normal20_target_met':False,
        'controlled_local_counts':{'clean':15,'main':16,'wrist':10},'controlled_local_internal_score':69.0,
        'base_model_sha256':'7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb',
        'base_model_included':False,'complete_training_dataset_included':False,
        'runtime_verified_file_count':len(records),'files':files}
    (OUT/'transfer_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    check=subprocess.run([sys.executable,str(OUT/'competition_stage_baseline.py'),'--verify-only'],
                         capture_output=True,text=True,encoding='utf-8',errors='replace')
    assert check.returncode==0,check.stdout+check.stderr
    verification={'status':'archive_CRC_per_file_SHA_and_transfer_verification_passed',
        'runtime_verified_files':len(records),'transfer_verified_files':len(files),
        'python311_syntax_checked':True,'weights_sha256':hashes,'weights_modified':False,
        'competition_upload_performed':False,'linux_staging_on_competition_account_performed':False,
        'verify_only_stdout':check.stdout,'manifest_sha256':sha(OUT/'transfer_manifest.json')}
    (OUT/'package_verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
    print(json.dumps({'status':verification['status'],'directory':str(OUT),
        'bytes':sum(p.stat().st_size for p in OUT.iterdir() if p.is_file()),'runtime_files':len(records)},indent=2))


if __name__=='__main__':main()
