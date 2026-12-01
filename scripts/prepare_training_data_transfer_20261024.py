"""Package unchanged official files referenced by the 34 allowed episodes."""
import hashlib
import json
from pathlib import Path
import zipfile

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/libero_local'
OUT = ROOT / 'outputs/dcu_wrist_train_20261024/transfer'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'task2_training_data.zip').exists()
    episodes = [int(x) for x in (ROOT / 'data/meta/episodes_task2.txt').read_text().strip().split(',')]
    assert len(episodes) == len(set(episodes)) == 34
    rows = [r for p in (SOURCE / 'meta/episodes').rglob('*.parquet')
            for r in pq.read_table(p).to_pylist() if r['episode_index'] in episodes]
    assert sorted(r['episode_index'] for r in rows) == episodes
    assert sum(r['length'] for r in rows) == 9990
    paths = {p.relative_to(SOURCE).as_posix() for p in (SOURCE / 'meta').rglob('*') if p.is_file()}
    for r in rows:
        paths.add(f"data/chunk-{r['data/chunk_index']:03d}/file-{r['data/file_index']:03d}.parquet")
        for camera in ('observation.images.image', 'observation.images.image2'):
            paths.add(f"videos/{camera}/chunk-{r['videos/'+camera+'/chunk_index']:03d}/file-{r['videos/'+camera+'/file_index']:03d}.mp4")
    observed = []
    for name in sorted(p for p in paths if p.startswith('data/')):
        observed.extend(r for r in pq.read_table(SOURCE / name).to_pylist() if r['episode_index'] in episodes)
    assert len(observed) == 9990 and {r['task_index'] for r in observed} == {2}
    manifest = {'revision': 'a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4',
                'episodes': episodes, 'frames': 9990, 'task_index': 2,
                'source_files_unchanged': True,
                'shared_files_note': 'Official videos may contain other episodes; the loader must strictly filter the 34 allowlisted episodes.',
                'files': {}}
    temporary = OUT / 'task2_training_data.zip.part'
    with zipfile.ZipFile(temporary, 'x', compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for name in sorted(paths):
            p = SOURCE / name
            manifest['files'][name] = {'bytes': p.stat().st_size, 'sha256': sha(p)}
            z.write(p, name)
        z.writestr('task2_training_manifest.json', json.dumps(manifest, indent=2))
    final = OUT / 'task2_training_data.zip'
    temporary.rename(final)
    transfer = {'files': {final.name: {'bytes': final.stat().st_size, 'sha256': sha(final)}}}
    (OUT / 'transfer_manifest.json').write_text(json.dumps(transfer, indent=2), encoding='utf-8')
    (OUT / 'task2_training_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps({'episodes': 34, 'frames': 9990, 'source_files': len(paths), **transfer}), flush=True)


if __name__ == '__main__':
    main()
