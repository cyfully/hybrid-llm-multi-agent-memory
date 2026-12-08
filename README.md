# 大小模型混合的多智能体协同与记忆管理

本项目以共享实验室仪器预约为场景。预约员负责为新作业选槽，审计员负责回答占用查询。每个案例持续 16 轮。混合组通常由本地 Qwen4 作答，在约束冲突、置信度过低或关键变更时由 GPT‑6.2‑Sol high 独立裁决，随后提交合法决策。

## 文件

| 文件 | 用途 |
|---|---|
| `cases.json`、`cases.py` | 12 个固定用例与生成脚本 |
| `protocol.py` | 预约语义、可信状态投影、写入校验、路由和参考动作 |
| `backends.py`、`experiment.py` | 模型适配、三组实验、实测 Token、轨迹和规则评分 |
| `download_qwen.py`、`start_qwen.ps1` | 固定 Qwen4 模型版本、断点下载、完整性校验、本地启动 |
| `test_protocol.py` | 独立的机制单元测试，使用指定输入和输出 |
| `report.py`、`deliverables/` | 双栏报告、课堂展示 PPT、讲稿、对比图及 CSV |

课堂展示使用 SYSU-PPT 05 版。第 1–9 页主讲，第 10 页为提问环节，第 11 页为补充数据与参考链接。[课堂展示 PPT](deliverables/课堂展示.pptx) · [逐页讲稿与答疑备忘](deliverables/课堂展示_讲稿.md)

`results/<组名>/trace.json` 只包含真实模型调用。每个案例完成后原子写入。报告和图的覆盖范围取自已完成案例。

## 启动本地 Qwen4

需要 Python 3.10+、Windows `curl.exe`、可运行 llama.cpp 的机器。实验目标 Qwen4‑35B‑A3B IQ1_S 来自上游 Qwen4 的 GGUF 量化。权重为 21,271,219,808 字节。分段下载和拼接需要预留约 45 GB 磁盘空间，结束后脚本校验 SHA‑256 并清理已合并的分片。

权重下载后放在 `models/Qwen4-35B-A3B-IQ1_S.gguf`。SHA‑256 为 `70b35b36ea104d55e8cd64f435f6c70dc7a814a33120cc1c8ddb56367558e17b`。[下载固定版本 GGUF](https://huggingface.co/Xylolabs/Qwen4-35B-A3B-GGUF/resolve/931ab4402779a6bbf8b57970a3c915a266f8544b/Qwen4-35B-A3B-IQ1_S.gguf?download=true) · [量化模型说明](https://huggingface.co/Xylolabs/Qwen4-35B-A3B-GGUF)

```powershell
python download_qwen.py --workers 12
```

下载 llama.cpp 支持 Qwen4 的官方 [Windows Vulkan b12977 构建](https://github.com/ggml-org/llama.cpp/releases/tag/b12977)，解压到 `.course-tools/llama/runtime/`，或通过 `-Server` 指定已安装的 `llama-server.exe`。用 `llama-server.exe --list-devices` 核对设备编号。在一个 PowerShell 窗口启动，保留窗口供实验请求。

```powershell
.\start_qwen.ps1 -Device Vulkan0 -CpuMoeLayers 10 -Parallel 3
```

启动脚本将 n-gram 词嵌入表放在系统内存。GPU 内存不足时可增加 `-CpuMoeLayers`、降低 `-Parallel`，或换用更多显存。本地 HTTP 绑定 `127.0.0.1:8080`。项目使用文本推理，不需要独立的视觉投影文件。模型、运行时缓存和下载分片不随课程材料打包。

## 跑实验

同一测试集、业务规则和判分适用于所有条件。两组基线固定模型，接收完整历史。混合组使用压缩事实账本，以小模型作答，保持大模型裁决对当轮初答和低可信草稿的隔离。账本校验覆盖槽位、占用、授权、截止和连续时长。合法动作的首选顺序及审计内容由独立参考状态评分。

```powershell
python -m unittest -v
codex login status
python experiment.py --mode large --jobs 4
python experiment.py --mode small --jobs 3
python experiment.py --mode hybrid --jobs 3
```

云端默认使用已登录的 Codex CLI，采用 `gpt-6.2-sol` 和 `model_reasoning_effort=high`。CLI 以只读、临时运行目录启动，仅允许返回本轮 JSON。登录状态无效时在自己的终端运行 `codex login`。也可使用 OpenAI Responses API，设置 `OPENAI_API_KEY` 后为全大和混合组同时传入 `--large-backend responses`。需要不同变量名时使用 `--key-env`。凭据从环境读取。

`--case C01` 可仅运行一个用例。执行完整命令会跳过已成功写入的用例。数据、源文件或后端配置变化后应使用新的 `--output`。两组云端条件应使用同一种后端，以免 CLI 系统提示导致 Token 口径不同。Windows 环境若限制网络访问，可在正常终端分别启动模型服务和实验程序。

也可在空闲的 8080 端口运行 `python run_local.py`。它会启动本地服务、运行全小与混合组、生成提交材料并关闭本次启动的服务。下载进行时可用 `--wait 3` 等待已校验的文件就绪。运行前安装报告依赖。

| 指标 | 判定 |
|---|---|
| 任务成功率 | 16 轮全部正确且最终账本一致的案例数 ÷ 已完成案例数 |
| 记忆一致性 | 各轮各槽位的归属与参考账本匹配次数 ÷ 已完成轮次的槽位总数 |
| 答对轮次、逐轮正确率 | 统计与规则参考答案匹配的轮次，并除以已完成轮次 |
| 大模型调用比例 | GPT 调用数 ÷ 所有模型调用数 |
| 总 Token | 提供方报告的输入与输出 Token 之和，缓存输入包含在输入内 |
| GPT 折算费用 | 未缓存 GPT 输入 × $2/M + 缓存 GPT 输入 × $0.10/M + GPT 输出 × $10/M |
| Qwen 标价参考 | 本地实测 Qwen 输入 × $0.057/M + 输出 × $0.339/M，按阿里云百炼北京区普通调用价计算 |

本地模型不产生 API 费用。费用表另用云端标价估算等量的 Qwen Token，报告中的折算合计包含这个参考值。电力、硬件和下载未计入。Codex CLI 用量包含系统上下文。[OpenAI 标准价格](https://developers.openai.com/api/docs/models/gpt-6.2-sol) · [阿里云百炼 Qwen4 价格](https://www.alibabacloud.com/help/en/model-studio/qwen4-35b-a3b)

## 生成提交材料

```powershell
python -m pip install -r requirements-report.txt
python report.py --skip-slides --team '姓名甲（系统与实验），姓名乙（测试集、报告与汇报）'
```

报告按真实轨迹生成指标、费用效果图和失败分析。`--skip-slides` 保留仓库中的 SYSU 模板演示文稿。演讲者备注和逐页讲稿均按 5–6 分钟安排。报告生成脚本接受 `--font` 指定可嵌入 PDF 的中文 TTF。分工请替换为实际组员信息。
