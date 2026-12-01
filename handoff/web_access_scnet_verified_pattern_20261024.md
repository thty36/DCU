---
domain: zzhpc.scnet.cn
aliases: [超算互联网Jupyter, SCNet JupyterLab]
updated: 2026-10-24
---

## 平台特征

- 2026-10-24实测：用户登录的Edge可访问Jupyter转发地址，路径形式为 `/jupyter-forward/<instance>/lab/tree/<home>`。实例路径和账号目录须以本次用户提供的链接为准，不能把旧实例或旧账号目录复制为当前目标。
- 用户原始页签保持不动；在自有页签中读取 `jupyter-config-data` 的 `baseUrl`。Jupyter的API和WebSocket均在该前缀下，由浏览器保留登录态，无需导出Cookie。
- 自有空闲kernel可用同一ID重连。用带parent msg_id的WebSocket请求区分执行回复、stream和idle；接到完整回复后再判断完成。

## 有效模式

- 2026-10-24：通过自有页签现存Jupyter WebSocket上传三个约627MB的档案成功。silent执行防止execute_input把二进制编码再次回传；每块3MiB，核对偏移和块SHA，完整文件SHA通过后才将 `.part` 改为最终文件。断点恢复先确认旧上传进程已经结束。
- 2026-10-24：Edge暂停后台页签网络后，在**自有**页签插入按钮，用proxy `/clickAt` 真实点击，让按钮 `window.open(location.href, uniqueName)` 打开新自有前台页签，能够恢复活动网络。新页签重连原kernel，确认连接可用后关闭旧自有页签。此过程不操作用户原始页签。
- 2026-10-24：上传后的Linux控制器用 `subprocess.Popen(..., start_new_session=True)` 独立运行。启动标记、独占进程锁和新输出目录防止重复任务。浏览器只负责收集状态，暂时断连不会停止模型作业。
- 2026-10-25：已成功分块下载1444136729字节的Linux运行环境归档并核对整包SHA。大块base64通过stdout返回会触发Jupyter IOPub速率限制，出现执行成功但stream缺失；改用 `execute_reply.user_expressions` 的 `application/json`（对象实现 `_repr_json_`）后可用4MiB分块下载。每块校验SHA并清理该请求的大消息，避免浏览器累计持有整个归档。实现见项目 `scripts/download_local_image_snapshot_20261024.py`。
- 只读取用户授权目录里的指定产物；二进制下载保存原始字节，并校验大小及SHA。JSON快照重排和Windows换行可能改变文件字节，正式原始报告应单独下载并核对源SHA。

## 已知陷阱

- 2026-10-24：后台页签在隐藏一段时间后，fetch和WebSocket都会积压；JS计时器和DOM读取仍可用，WebSocket.readyState也可能仍是1。要同时看 `bufferedAmount`、最后服务端消息时间和实际请求确认，不能仅凭readyState判定通畅。
- 2026-10-24：`window.focus()` 未能可靠恢复前台；上述真实点击打开新自有页签的方式成功。前台恢复会创建新targetID，必须更新本地会话元数据。
- 2026-10-24：网络超时不代表远程操作没执行。先检查启动标记和远程实际文件长度；不要重复启动模型或无条件重写文件。
- 内容API的404有时返回纯文本，直接调用 `.json()` 会报解析错误。应先读取文本并检查状态。
- 多账号home可能互不可见；未证实共享存储前不能假设可直接跨账号复制文件。
- 记录只说明上述日期的实测，不保证后续实例、浏览器策略和服务端行为相同。完成后仅清理自己创建的页签和kernel，不关闭用户页签或未知作业。
