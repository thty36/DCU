"""Publish user-authorized resumption, preserving the earlier execution claim."""
from datetime import datetime
import json
from pathlib import Path
import shutil

root=Path(r'D:\agent对话\DCU')
source=Path(__file__).with_name('RESUME_STATUS_20261024.md')
now=datetime.now().astimezone().isoformat(timespec='seconds')
state_path=root/'state.json'
old=state_path.read_text(encoding='utf-8-sig')
backup=root/'07_交接'/'20261024_恢复执行'
backup.mkdir(exist_ok=True)
with (backup/'恢复前_state.json').open('x',encoding='utf-8') as f:f.write(old)
shutil.copy2(source,backup/source.name)
state=json.loads(old)
state.update(updated_at=now,updated_by='gpt',execution_owner='gpt',
    protocol_revision='1.3',previous_execution_owner=state.get('execution_owner'),
    user_authorization='最新用户明确要求：现在继续干活',
    resume_note=str(backup/source.name),
    notes='用户明确恢复 GPT 执行；保留 DeepSeek 历史认领。正在取回远程 full60，连接待恢复，禁止重启远程模型。本机无 VLM，仅 CPU/仿真重复性诊断，Docker 保持停止。发现 LIBERO 固定微波炉位置随 hard reset 漂移，正在验证每回合重建原生环境。其他 Agent 继续 CPU 审查。')
state['active_remote_job']['channel_status']='edge_listener_live_proxy_not_connected_20261024'
tmp=state_path.with_suffix('.json.tmp')
tmp.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
tmp.replace(state_path)
with (root/'00_协议.md').open('a',encoding='utf-8') as f:
    f.write('\n\n## 12. v1.3 用户明确恢复原主控（2026-10-24）\n用户最新明确要求 GPT“现在继续干活”，优先于此前交接安排。本次由 GPT 恢复主控，state.json execution_owner=gpt。DeepSeek 认领文件保留为历史，不删除或覆盖。其他 Agent 继续各自 CPU 协作，禁止并发启动模型；将来执行交接仍须明确记录。\n')
with (root/'05_变更日志.md').open('a',encoding='utf-8') as f:
    f.write(f'\n- {now} gpt：用户明确恢复执行，协议 v1.3，保留 DeepSeek 历史认领；新增重置漂移证据，详见 07_交接/20261024_恢复执行/RESUME_STATUS_20261024.md。\n')
entry=root/'接手先读.md'
text=entry.read_text(encoding='utf-8-sig')
entry.write_text('# 最新状态：2026-10-24 用户已恢复 GPT 执行\n\n先读 [本轮恢复与新证据](07_交接/20261024_恢复执行/RESUME_STATUS_20261024.md)，执行主控以 state.json 为准；下方为历史交接，不能当作当前运行状态。\n\n'+text,encoding='utf-8')
print(json.dumps({'published':str(backup),'execution_owner':state['execution_owner'],'claim_preserved':state['claim_file']},ensure_ascii=False))
