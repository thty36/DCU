"""Create a source-checked Notebook gallery from saved model evaluation videos."""
import argparse
import base64
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess


DISPLAY_SOURCE = '''"""Play saved, source-checked evaluations; never load a policy or run inference."""
import hashlib
import json
from pathlib import Path
from IPython.display import Markdown, Video, display

ROOT = Path(__file__).resolve().parent
SCENES = {"clean": "正常视觉", "image": "主相机黑屏", "image2": "腕相机黑屏"}

def show_model(model_id):
    catalog = json.loads((ROOT / "model_showcase_manifest.json").read_text(encoding="utf-8"))
    group = next(x for x in catalog["models"] if x["id"] == model_id)
    display(Markdown("### " + group["title"]))
    print(group["summary"])
    print("当前检查点副本：")
    for role, item in group["weights"].items():
        print(" ", role, item["path"])
    if group.get("note"):
        print(group["note"])
    for clip in group["clips"]:
        path = Path(clip["video"])
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != clip["video_sha256"]:
            raise ValueError("录像已变化，请重新生成展示清单：" + str(path))
        outcome = "成功" if clip["success"] else "失败"
        display(Markdown("**" + SCENES[clip["scenario"]] + " · " + outcome + "**"))
        print("录像范围：", clip["scope_label"])
        for role, checkpoint in clip["inference_checkpoints"].items():
            print("推理 checkpoint [" + role + "]:", checkpoint)
        if clip.get("steps") is not None:
            print("控制步数：", clip["steps"])
        print("原始结果：", clip["report"])
        print("视频：", path)
        display(Video(str(path), embed=True, width=640))
'''


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_preserving(path, data):
    if path.exists():
        assert path.read_bytes() == data, 'Preserve existing file: ' + str(path)
    else:
        with path.open('xb') as stream:
            stream.write(data)


def build(source_catalog, home):
    import nbformat
    from IPython.utils.capture import capture_output

    home = home.resolve()
    course = home / 'smolvla_start'
    output = course / 'model_showcase_20261025'
    catalog = deepcopy(source_catalog)
    assert not catalog['missing'] and len(catalog['models']) == 5
    probe = shutil.which('ffprobe') or str(course / '.venv/bin/ffprobe')
    decoder = shutil.which('ffmpeg') or str(course / '.venv/bin/ffmpeg')
    labels = {
        'merged_baseline_single_episode': '此前稳定策略的独立单局演示；不是完整60局统计',
        'historical_full60_episode0': '历史完整60局评测中的初始状态0选段',
        'partial_evaluation_episode0': '未完成评测中的初始状态0选段；不代表完整成绩',
        'course_single_episode': '课程单局推理；不代表20局或完整60局成功率',
    }
    verified = []
    for group in catalog['models']:
        assert digest(Path(group['report'])) == group['report_sha256']
        for item in group['weights'].values():
            p = Path(item['path']) / 'adapter_model.safetensors'
            assert p.resolve().is_relative_to(home) and digest(p) == item['sha256']
        if group['id'] == 'previous_stable':
            history = group['historical_full60']
            assert history['complete']
            normal = next(c for c in group['clips'] if c['scenario'] == 'clean')
            group['summary'] = '独立正常单局：{}步成功。历史完整60局：正常{}/20、主故障{}/20、腕故障{}/20，内部{}分。'.format(
                normal['steps'], history['counts']['clean'], history['counts']['image'],
                history['counts']['image2'], history['score'])
            group['note'] = '以下录像来自不同已保存运行：正常为独立演示，故障为历史60局选段；不合并成新成绩。'
        elif group['id'] == 'fault_continuation300':
            progress = group['partial_evaluation']['counts']
            group['summary'] = '候选评测未完成：正常{}/{}、主故障{}/{}、腕故障{}/{}；无完整综合分数。'.format(
                progress['clean']['successes'], progress['clean']['episodes'],
                progress['image']['successes'], progress['image']['episodes'],
                progress['image2']['successes'], progress['image2']['episodes'])
            group['note'] = '此候选仅更改故障头，正常头未变；正常结果差异不能直接解释为故障头训练收益。'
        else:
            result = group['single_evaluation']
            group['summary'] = '{}条训练轨迹，累计{}步；正常单局：{}/{}。'.format(
                group['training_episodes'], group['training_steps'], result['successes'], result['episodes'])
        for clip in group['clips']:
            path = Path(clip['video'])
            report_path = Path(clip['report'])
            assert path.resolve().is_relative_to(home) and report_path.resolve().is_relative_to(home)
            report = json.loads(report_path.read_text())
            if 'per_episode' in report:
                index = clip['init_state_id']
                assert report['per_episode'][clip['scenario']][index] is clip['success']
                load = report['metadata']['adapter_selection']['load_audit']
                assert all(load[role + '_sha256'] == value['sha256'] for role, value in group['weights'].items())
                clip['inference_checkpoints'] = {'clean': load['clean_path'], 'fault': load['fault_path']}
            else:
                assert report['overall']['n_episodes'] == 1
                assert report['per_task'][0]['metrics']['successes'][0] is clip['success']
                checkpoint = (report_path.parent / 'inference_checkpoint.txt').read_text().strip()
                assert Path(checkpoint).resolve() == Path(group['weights']['policy']['path']).resolve()
                clip['inference_checkpoints'] = {'policy': checkpoint}
            raw = subprocess.run([probe, '-v', 'error', '-select_streams', 'v:0',
                                  '-show_entries', 'stream=codec_name,width,height,nb_frames,duration,r_frame_rate',
                                  '-of', 'json', str(path)], check=True, capture_output=True, text=True, timeout=30)
            subprocess.run([decoder, '-v', 'error', '-i', str(path), '-f', 'null', '-'],
                           check=True, capture_output=True, timeout=60)
            clip.update(video_sha256=digest(path), video_bytes=path.stat().st_size,
                        report_sha256=digest(report_path), video_probe=json.loads(raw.stdout),
                        full_decode_passed=True, scope_label=labels[clip['scope']])
            verified.append({'model': group['id'], 'scenario': clip['scenario'], 'sha256': clip['video_sha256']})
    output.mkdir(exist_ok=True)
    catalog['purpose'] = 'Display saved real rollouts; no training or inference is performed by this gallery.'
    manifest_bytes = (json.dumps(catalog, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
    write_preserving(output / 'model_showcase_manifest.json', manifest_bytes)
    helper = output / 'show_saved_models_20261025.py'
    write_preserving(helper, DISPLAY_SOURCE.encode('utf-8'))

    overview = '# 已训练模型的真实推理展示\n\n'
    overview += '每个模型单元格可独立运行；先运行第一组即可查看此前稳定模型312步成功的录像。\n\n'
    overview += '这里播放已保存的真实推理录像，并显示对应检查点和原始结果。不同配置、运行批次不作为严格同条件对照。\n\n'
    overview += '| 模型 | 已有结果 |\n| --- | --- |\n'
    overview += '\n'.join('| ' + g['title'] + ' | ' + g['summary'] + ' |' for g in catalog['models'])
    cells = [nbformat.v4.new_markdown_cell(overview)]
    for index, group in enumerate(catalog['models'], 1):
        cells.append(nbformat.v4.new_markdown_cell('## {}. {}\n\n{}'.format(index, group['title'], group['summary'])))
        code = 'import sys\nif {!r} not in sys.path:\n    sys.path.insert(0, {!r})\nfrom show_saved_models_20261025 import show_model\nshow_model({!r})\n'.format(str(output), str(output), group['id'])
        cells.append(nbformat.v4.new_code_cell(code))
    for index, cell in enumerate(cells):
        cell['id'] = 'saved-model-showcase-{:02d}'.format(index)
    notebook = nbformat.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'display_name': 'Python 3 (ipykernel)', 'language': 'python', 'name': 'python3'}})
    nbformat.validate(notebook)
    notebook_bytes = nbformat.writes(notebook).encode('utf-8')
    write_preserving(output / 'models_view.ipynb', notebook_bytes)
    entry = course / 'previous_models_view_20261025.ipynb'
    write_preserving(entry, notebook_bytes)

    spec = importlib.util.spec_from_file_location('verified_saved_model_display', helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rendered = []
    for group in catalog['models']:
        with capture_output() as capture:
            module.show_model(group['id'])
        html_outputs = [x.data['text/html'] for x in capture.outputs
                        if 'text/html' in x.data and '<video' in x.data['text/html']]
        assert len(html_outputs) == len(group['clips'])
        for clip, html in zip(group['clips'], html_outputs):
            encoded = re.search(r'data:video/mp4;base64,([^\"]+)', html).group(1)
            data = base64.b64decode(''.join(encoded.split()), validate=True)
            assert hashlib.sha256(data).hexdigest() == clip['video_sha256']
            rendered.append(clip['video_sha256'])
    result = {'status': 'passed', 'entry_notebook': str(entry), 'output_directory': str(output),
              'models': len(catalog['models']), 'clips': len(verified),
              'all_videos_full_decode_passed': True, 'display_functions_executed': len(catalog['models']),
              'embedded_video_outputs_verified': len(rendered), 'notebook_schema': 'passed',
              'manifest_sha256': digest(output / 'model_showcase_manifest.json'),
              'helper_sha256': digest(helper), 'notebook_sha256': digest(entry),
              'training_or_inference_started': False, 'verified_videos': verified}
    write_preserving(output / 'showcase_validation.json', (json.dumps(result, indent=2) + '\n').encode('utf-8'))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', required=True, type=Path)
    parser.add_argument('--home', type=Path, default=Path('/public/home/xdzs2026_b0154'))
    args = parser.parse_args()
    print(json.dumps(build(json.loads(args.catalog.read_text(encoding='utf-8')), args.home)))


if __name__ == '__main__':
    main()
