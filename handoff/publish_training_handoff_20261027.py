"""Publish verified documentation to the user's discussion folder and add indexes."""
from datetime import datetime
from pathlib import Path
import hashlib,json,re,shutil,zipfile

ROOT=Path('D:/project/DCU');D=Path('D:/agent对话/DCU')
O=ROOT/'handoff/TRAINING_HANDOFF_20261027';E=O/'evidence'
T=D/'训练交接/20261027_1531'
BACKUP=ROOT/'handoff/documentation_backup_20261027_1531'
assert O.is_dir() and not T.exists() and not BACKUP.exists()
assert T.resolve().is_relative_to(D.resolve())
BACKUP.mkdir()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False),encoding='utf-8')
snapshot=json.loads((O/'交接快照.json').read_text(encoding='utf-8'))
assert sha(D/'讨论.md')==snapshot['discussion_sha256_before']
index=json.loads((E/'source_manifest.json').read_text(encoding='utf-8'))
for name,source in {
    'old_job_snapshot.json':D/'老模型续训任务.json',
    'new_job_snapshot.json':D/'新模型续训任务.json',
    'training_state_snapshot.json':D/'训练状态.json',
    'scheduler_state_snapshot.json':D/'调度状态.json',
    'old_latest_followup_report.md':D/'轮次/dual_resume_20261027_1300/接管_20261027_151843_7c4bc7/本轮报告.md',
}.items():
    data=source.read_bytes();(E/name).write_bytes(data)
    index[name]={'original_path':str(source),'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
for name,item in index.items():assert sha(E/name)==item['sha256']
save(E/'source_manifest.json',index)
post=json.loads((E/'scheduler_postcheck.json').read_text(encoding='utf-8-sig'))
snapshot.update(updated_at=datetime.now().astimezone().isoformat(),source_evidence=index)
snapshot['scheduler'].update(observed_state=post['task_state'],last_result=post['last_result'],next_run=post['next_run'],
                             checked_at=post['checked_at'],agent_status='agent_completed',
                             note='The 15:18 followup completed at15:33; verify ownership again before starting work.')
save(O/'交接快照.json',snapshot)

# Check the actual Markdown links in the authored documents before publication.
links=[]
for p in O.glob('*.md'):
    text=p.read_text(encoding='utf-8')
    assert '\ufffd' not in text,p
    for m in re.finditer(r'\]\(([^)]+)\)',text):
        target=m.group(1).strip('<>')
        if target.startswith('D:/'):
            assert Path(target).exists(),(p.name,target)
            links.append(target)

authored=[p for p in O.rglob('*') if p.is_file()]
manifest={p.relative_to(O).as_posix():{'bytes':p.stat().st_size,'sha256':sha(p)} for p in authored}
save(O/'文件清单.json',manifest)
shutil.copytree(O,T)
for name,item in manifest.items():assert sha(T/name)==item['sha256'],name

entry='''# DCU训练交接入口

2026-10-27整理，调度状态复核到15:50。后续agent先读这份交接，不必逐条翻阅聊天。

1. [完整交接说明](D:/agent对话/DCU/训练交接/20261027_1531/README.md)
2. [直接发给下一位agent的任务](D:/agent对话/DCU/训练交接/20261027_1531/给下一位agent的任务.md)
3. [当前状态与检查点](D:/agent对话/DCU/训练交接/20261027_1531/01_接手与当前状态.md)
4. [续训、上传、验证操作手册](D:/agent对话/DCU/训练交接/20261027_1531/02_续训与验证手册.md)
5. [问题、指标与证据索引](D:/agent对话/DCU/训练交接/20261027_1531/03_问题与证据索引.md)

目前已核实：本机老模型2500训练与完整保存完成，待上传和服务器配对验证。新模型本轮目标16000，最后服务器直接观测13:02为15600；浏览器调试连接超时，当前状态待核实。不要沿用旧“两个模型正在训练”的结论。

原每小时任务仍保留：15:50为Ready，下次16:25:27，接手时须重新核占用。本次只整理文档，没有新启动或停止模型、没有改调度。原始课程文档、讨论.md、历史报告和权重保留。

可复制给下一位agent：

> 请先读 D:\\agent对话\\DCU\\训练交接入口.md，按交接文档核实两端实时任务，优先完成老2500上传/配对验证与新16000状态核验和本轮收尾，再继续训练。沿用现有环境和资源锁，先协调每小时执行器，避免重复开训。每轮结果仍写入 D:\\agent对话\\DCU。

项目内同版交接：[TRAINING_HANDOFF_20261027](D:/project/DCU/handoff/TRAINING_HANDOFF_20261027/README.md)。本包仅含文档和小型证据，不包含模型、数据与完整优化器；跨机器接手须按手册映射和传输原资产。
'''
entry_path=D/'训练交接入口.md';assert not entry_path.exists()
entry_path.write_text(entry,encoding='utf-8')

def prepend(p,notice,name):
    original=p.read_bytes();(BACKUP/name).write_bytes(original)
    text=original.decode('utf-8-sig')
    assert p.read_bytes()==original,'Concurrent document edit; preserve and retry'
    temp=p.with_name(p.name+'.handoff.tmp');temp.write_text(notice+'\n\n'+text,encoding='utf-8');temp.replace(p)

prepend(D/'README.md','**2026-10-27训练交接：** 请先读[统一交接入口](D:/agent对话/DCU/训练交接入口.md)。老2500已完成待服务器验证，新16000当前状态需重连核实；下文初始计划保留作历史。','discussion_README_before.md')
prepend(D/'AGENTS.md','最新交接索引（2026-10-27）：先读 D:\\agent对话\\DCU\\训练交接入口.md。交接包是带时间的快照，真实state、检查点和最新用户指令优先；协调既有每小时任务，禁止重复启动同一候选。以下原规则继续适用。','discussion_AGENTS_before.md')
prepend(ROOT/'README.md','**2026-10-27训练接手入口：** [新旧模型训练交接](D:/project/DCU/handoff/TRAINING_HANDOFF_20261027/README.md)。老2500已完整保存待验证；新16000状态需重连核实。后续训练先读本入口，下方2026-10-23～25内容为历史。','project_README_before.md')
prepend(ROOT/'handoff/README.md','**2026-10-27最新训练交接：** [完整说明与接手任务](D:/project/DCU/handoff/TRAINING_HANDOFF_20261027/README.md)，讨论目录入口为[训练交接入口](D:/agent对话/DCU/训练交接入口.md)。以下旧交接保留作历史，不据其旧路径重复训练。','handoff_README_before.md')

archive=ROOT/'handoff/TRAINING_HANDOFF_20261027.zip';assert not archive.exists()
with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
    for p in O.rglob('*'):
        if p.is_file():z.write(p,Path(O.name)/p.relative_to(O))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
assert sha(D/'讨论.md')==snapshot['discussion_sha256_before']
result={'published_at':datetime.now().astimezone().isoformat(),'entry':str(entry_path),
        'workspace_copy':str(O),'discussion_copy':str(T),'archive':str(archive),'archive_bytes':archive.stat().st_size,
        'archive_sha256':sha(archive),'checked_authored_local_links':len(links),'manifest_files':len(manifest),
        'original_discussion_preserved':True,'models_or_live_state_modified':False,'scheduler_modified':False,
        'readme_backups':str(BACKUP)}
save(ROOT/'handoff/TRAINING_HANDOFF_20261027_delivery.json',result)
print(json.dumps(result,ensure_ascii=True))
