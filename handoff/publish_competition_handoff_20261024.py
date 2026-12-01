"""Publish the user's revised priorities without transferring execution ownership."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]
BOARD=Path(r'D:\agent对话\DCU')
DEST=BOARD/'07_交接/20261024_比赛账号迁移与优化梳理'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    DEST.mkdir(exist_ok=True)
    now=datetime.now().astimezone().isoformat(timespec='seconds')
    mapping={
        '01_工作整理与后续任务.md':'handoff/WORK_SUMMARY_AND_NEXT_20261024.md',
        '02_比赛账号迁移步骤.md':'handoff/TRANSFER_TO_COMPETITION_20261024.md',
        '03_持续进度.md':'handoff/LIVE_PROGRESS_20261024.md',
        '迁移包清单.json':'handoff/COMPETITION_TRANSFER_20261024/transfer_manifest.json',
        '迁移包验证.json':'handoff/COMPETITION_TRANSFER_20261024/package_verification.json',
        'competition_stage_baseline.py':'handoff/competition_stage_baseline.py',
    }
    entries=[]
    for name,relative in mapping.items():
        source=ROOT/relative
        target=DEST/name
        shutil.copy2(source,target)
        assert sha(source)==sha(target)
        entries.append({'path':name,'source':str(source),'sha256':sha(source),'bytes':source.stat().st_size})
    manifest=json.loads((ROOT/'handoff/COMPETITION_TRANSFER_20261024/transfer_manifest.json').read_text())
    note=f'''# 接手先读：比赛账号迁移与优化梳理

更新时间 {now}。用户最新要求先整理工作，再做两件事：①可运行基线迁移真正比赛账号；②整理优化思路、查清未达标原因。

**当前连接DCU不是比赛账号，只是验证账号。** 不得将验证账号上的文件、运行记录和结果当作比赛账号迁移或正式成绩。比赛账号入口/目录/原runner尚待提供，未上传。

先读 `01_工作整理与后续任务.md`、`02_比赛账号迁移步骤.md`。持续状态仍以根`state.json`、项目`handoff/LIVE_PROGRESS_20261024.md`和实际experiment.json为准；此目录中的`03_持续进度.md`是发布快照。

基线迁移集在 `D:\\project\\DCU\\handoff\\COMPETITION_TRANSFER_20261024`，约627MB。这里复制的是清单和文档，没有重复复制大ZIP；需要上传时取该原目录全部文件。43个运行文件、三个ZIP CRC、传输文件SHA及Python3.11语法已实检。模型源仍为本机NVIDIA训练，正式热启动/100小时DCU训练资格尚未确认，不能标记最终达标。

保留原clean80+fault1500：受控15/16/10、69.0；新600步15/13/9、63.0不晋级，新头另测腕NS1为9/20也未超过旧10/20。正常100%未达。失败集中于抓取/放置与运输丢失，并有未关门；不能把所有失败概括为关门问题。

GPT保持当前执行主控，旧DeepSeek认领留作历史；本次整理不创建新的执行认领，也不交出在跑GPU。现有本机/远程队列与只读收集器继续；其他Agent可在T011 R2进行CPU审查。不得重复启动模型，不改冻结源码，不覆盖历史结果。

优先审查：迁移包能否在新账号正确还原路径和输入契约；比赛原runner与fresh诊断的生命周期边界；训练冻结画面与推理置零的分布失配假设；按失败阶段制定单变量实验。详细证据与可证伪步骤见01文档。
'''
    (DEST/'00_接手说明.md').write_text(note,encoding='utf-8')
    (DEST/'文档校验.json').write_text(json.dumps({'time':now,'files':entries,
        'large_transfer_directory':str(ROOT/'handoff/COMPETITION_TRANSFER_20261024'),
        'large_transfer_manifest_sha256':sha(ROOT/'handoff/COMPETITION_TRANSFER_20261024/transfer_manifest.json'),
        'current_remote_account_role':'validation_not_competition','competition_upload_performed':False},
        ensure_ascii=False,indent=2),encoding='utf-8')
    entry=BOARD/'接手先读.md'
    old=entry.read_text(encoding='utf-8-sig')
    marker='## 2026-10-24 最新任务：比赛账号迁移与未达标原因'
    if marker not in old:
        entry.write_text(marker+'\n\n当前DCU是非比赛账号验证环境。用户要求先整理，再迁移真正比赛账号并分析未达标原因。先读 [本轮接手说明](07_交接/20261024_比赛账号迁移与优化梳理/00_接手说明.md)。GPT仍执行主控，现有作业不重复启动。\n\n---\n\n'+old,encoding='utf-8')
    state_path=BOARD/'state.json'
    state=json.loads(state_path.read_text(encoding='utf-8-sig'))
    assert state['execution_owner']=='gpt'
    state.update(updated_at=now,updated_by='gpt',latest_work_organization=str(DEST/'00_接手说明.md'),
        current_remote_account_role='validation_account_not_competition_account',
        current_user_priority='先整理；后续迁移真正比赛账号，并分析为何未达标')
    temp=state_path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    temp.replace(state_path)
    todo=BOARD/'04_待办.md'
    marker='## 2026-10-24 用户最新：比赛账号迁移与优化梳理'
    if marker not in todo.read_text(encoding='utf-8-sig'):
        with todo.open('a',encoding='utf-8') as f:f.write(f'''

{marker}

- [x] [gpt] 整理工作与未达标原因，准备原基线迁移集，43运行文件/ZIP CRC/SHA检查通过。来源：用户2026-10-24最新指令，详见`{DEST}`。
- [ ] [后续执行主控] 有真正比赛账号入口后迁移与验收。当前DCU为验证账号，禁止冒充比赛环境或成绩；正式训练资格/预算需核查。
- [ ] [gpt/后续执行主控] 收齐在跑队列，按抓取/入内/丢失/关门阶段归因，正常20/20尚未达到。
- [ ] [glm/deepseek，CPU审查] T011 R2审查迁移路径/原runner边界/训练推理故障分布假设，不并发启动VLM。
''')
    topic=BOARD/'01_议题/T011.md'
    marker='## 用户补充：当前DCU不是比赛账号'
    if marker not in topic.read_text(encoding='utf-8-sig'):
        with topic.open('a',encoding='utf-8') as f:f.write(f'\n\n{marker}\n\n{now}，用户要求先整理相关工作，后续把稳定版本传到真正比赛账号，并梳理优化思路和不满足要求的原因。入口 `{DEST}/00_接手说明.md`。原基线15/16/10；新600步15/13/9不晋级。迁移集已准备，尚未上传比赛账号。保持R2和真实署名，现有GPU主控不变。\n')
    print(json.dumps({'directory':str(DEST),'copied_verified':len(entries),'large_ZIP_duplicated':False},ensure_ascii=False))


if __name__=='__main__':main()
