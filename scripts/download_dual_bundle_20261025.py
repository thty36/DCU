"""Resume and verify the completed experiment's final checkpoint archive."""
import base64
import hashlib
import json
from pathlib import Path
import zipfile

import download_local_image_snapshot_20261024 as transport
from jupyter_page_kernel_client import call

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/dual_training_20261025'


def main():
    result = json.loads((OUT / 'independent_final_checkpoint_audit.json').read_text(encoding='utf-8'))
    bundle = result['bundle']
    assert result['status'] == 'passed' and result['complete']
    assert bundle['path'] == '/public/home/xdzs2026_b0154/smolvla_start/document_runs/dual_strategy_20261025_01/final_checkpoints_and_evidence.zip'
    transport.SOURCE, transport.SIZE, transport.SHA = bundle['path'], bundle['bytes'], bundle['sha256']
    session = json.loads((OUT / 'session.json').read_text(encoding='utf-8'))
    directory = OUT / 'artifacts'
    directory.mkdir(exist_ok=True)
    final = directory / 'final_checkpoints_and_evidence.zip'
    if final.exists():
        assert final.stat().st_size == bundle['bytes'] and transport.sha(final) == bundle['sha256']
        print('Verified archive already present')
        return
    partial = final.with_suffix('.zip.part')
    offset = partial.stat().st_size if partial.exists() else 0
    assert 0 <= offset <= bundle['bytes']
    state = {**bundle, 'confirmed_bytes': offset, 'completed': False}
    with partial.open('ab') as stream:
        while offset < bundle['bytes']:
            count = min(4 * 1024 * 1024, bundle['bytes'] - offset)
            tag, record = transport.read_chunk(session, offset, count)
            data = base64.b64decode(record['data'], validate=True)
            assert record['offset'] == offset and len(data) == count
            assert hashlib.sha256(data).hexdigest() == record['sha256']
            assert stream.tell() == offset
            stream.write(data)
            stream.flush()
            offset += count
            state['confirmed_bytes'] = offset
            (OUT / 'bundle_download_progress.json').write_text(json.dumps(state, indent=2), encoding='utf-8')
            call(session['target_id'], "(()=>{const v=window.__dcuValidation,tag=" + json.dumps(tag) + ";const id=v.requests[tag];v.messages=v.messages.filter(m=>m.parent_header?.msg_id!==id);delete v.requests[tag];return true})()")
            if offset % (32 * 1024 * 1024) == 0:
                print(json.dumps({'confirmed_bytes': offset, 'total': bundle['bytes']}), flush=True)
    assert transport.sha(partial) == bundle['sha256']
    with zipfile.ZipFile(partial) as archive:
        manifest = json.loads(archive.read('files_manifest.json'))
        assert len(manifest) == bundle['files']
        for name, expected in manifest.items():
            path = Path(name)
            assert not path.is_absolute() and '..' not in path.parts
            data = archive.read(name)
            assert len(data) == expected['bytes'] and hashlib.sha256(data).hexdigest() == expected['sha256']
    partial.rename(final)
    state.update(completed=True, local_path=str(final), member_sha256_verified=True)
    (OUT / 'bundle_download_progress.json').write_text(json.dumps(state, indent=2), encoding='utf-8')
    print(json.dumps(state), flush=True)


if __name__ == '__main__':
    main()
