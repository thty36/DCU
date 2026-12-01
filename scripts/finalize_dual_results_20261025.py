"""CPU-only provenance and full video decode checks for this experiment."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path('/public/home/xdzs2026_b0154/smolvla_start/document_runs/dual_strategy_20261025_01')


def main():
    records = []
    ffmpeg, ffprobe = shutil.which('ffmpeg'), shutil.which('ffprobe')
    assert ffmpeg and ffprobe
    for video in sorted(ROOT.rglob('*.mp4')):
        assert video.resolve().is_relative_to(ROOT)
        probe = subprocess.run([ffprobe, '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                                'stream=codec_name,width,height,nb_frames,duration', '-of', 'json', str(video)],
                               capture_output=True, text=True, check=True, timeout=30)
        subprocess.run([ffmpeg, '-v', 'error', '-i', str(video), '-f', 'null', '-'],
                       capture_output=True, check=True, timeout=90)
        records.append({'path': str(video), 'bytes': video.stat().st_size,
                        'sha256': hashlib.sha256(video.read_bytes()).hexdigest(),
                        'probe': json.loads(probe.stdout), 'full_decode_passed': True})
    reports = []
    for report in ROOT.rglob('*.json'):
        if report.name in ('eval_info.json', 'result.json', 'full60.json', 'resume_audit.json', 'ablation_state.json'):
            reports.append({'path': str(report), 'sha256': hashlib.sha256(report.read_bytes()).hexdigest()})
    result = {'status': 'passed', 'videos': records, 'reports': reports,
              'all_videos_full_decode_passed': True, 'training_or_inference_started_by_finalizer': False}
    (ROOT / 'artifact_validation.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({'validated_videos': len(records), 'validated_reports': len(reports)}), flush=True)


if __name__ == '__main__':
    main()
