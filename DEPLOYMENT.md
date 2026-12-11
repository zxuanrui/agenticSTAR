# AgentSTAR 独立部署

AgentSTAR 已作为独立的上游 Git 仓库部署在 `ObjectRT/modules/object_reconstruction/AgentSTAR/`。它与根目录的 NVIDIA 3D Object Reconstruction、`ObjectForesight/` 不共享源码、Python 环境、Blender、模型缓存、运行输出或 Agent 配置。

- 上游：https://github.com/makezur/agenticSTAR
- 部署提交：`a8eac9b1a4e8423bc148839e88a930f5f6aab1e5`（2026-09-23）
- 许可证：MIT；详见 `LICENSE`
- 本机环境：Linux x86_64、NVIDIA A100、独立 micromamba 2.10.0

## 目录隔离

| 内容 | 位置 |
| --- | --- |
| 上游源码与本地启动脚本 | `AgentSTAR/` |
| micromamba、`artscript` 与 `pi3x` 环境 | `AgentSTAR/.runtime/mamba/` |
| Blender 4.2.5 | `AgentSTAR/.runtime/blender/` |
| Pi3 源码 | `AgentSTAR/third_party/Pi3/` |
| Pi3X/Hugging Face 模型缓存 | `AgentSTAR/.runtime/cache/huggingface/` |
| Agent 配置与凭据（配置后） | `AgentSTAR/.runtime/config/`、`.runtime/state/` |
| 重建输出 | `AgentSTAR/runs/` |
| 安装和验证日志 | `AgentSTAR/.runtime/logs/` |

`.runtime/`、`runs/`、`captures/` 和 `third_party/` 已在 AgentSTAR 自己的 `.gitignore` 中排除。根项目的 `.gitignore` 排除整个 `AgentSTAR/`，避免把上游仓库的文件混入根项目提交。没有修改 `ObjectForesight/` 或 `deploy/compose/`。

## 使用

每次操作前加载独立环境：

```bash
cd /data2/tom/code/ObjectRT/modules/object_reconstruction/AgentSTAR
source ./env.sh
```

`env.sh` 只设置 AgentSTAR 自己的路径，不包含 API Key。由于本机直连 `huggingface.co` 超时，默认通过 `HF_ENDPOINT=https://hf-mirror.com` 下载同一个公开的 `yyfz233/Pi3X` 模型仓库；可在 `source ./env.sh` 前自行覆盖该变量。镜像的 Xet 通道在本机不稳定，因此同时默认 `HF_HUB_DISABLE_XET=1`，使用普通 HTTP 文件下载。安装可重复执行：

```bash
./install.sh
```

### 配置模型后端

官方 harness 使用 Claude Code 或 Codex 编写和迭代 Blender `scene.py`。本部署默认使用 **DSH 已配置的 ArcheBase AIFlow**，无需再次输入 API Key：

- endpoint：`https://aiflow.archebase.ai/v1`（OpenAI Responses API）
- provider：`aiflow`
- 默认模型：`gpt-6.1-sol`
- 凭据来源：DSH 的 `AIFLOW_API_KEY`，由 `setup-agent.sh aiflow` 读取并仅写入 AgentSTAR 独立状态

```bash
cd /data2/tom/code/ObjectRT/modules/object_reconstruction/AgentSTAR
source ./env.sh
./setup-agent.sh aiflow
```

可切换为其他 gpt-6 模型，例如：

```bash
export ARTSCRIPT_CODEX_MODEL=gpt-6-astra
./setup-agent.sh aiflow
```

已在 endpoint 的模型列表中确认 `gpt-6-astra`、`gpt-6-luna`、`gpt-6-sol`、`gpt-6.1-sol` 可用；实际调用和 shell 工具测试使用 `gpt-6.1-sol`。

如需改用 OpenAI 官方后端：

```bash
export ARTSCRIPT_CODEX_PROVIDER=openai
export OPENAI_API_KEY='你的 key'
./setup-agent.sh codex
unset OPENAI_API_KEY
```

Claude Code（可选）：

```bash
cd /data2/tom/code/ObjectRT/modules/object_reconstruction/AgentSTAR
source ./env.sh
export ANTHROPIC_API_KEY='你的 key'
./setup-agent.sh claude
unset ANTHROPIC_API_KEY
```

`setup-agent.sh` 将凭据保存在 `.runtime/state/` 内，权限由上游安装脚本设为仅所有者可读；不会写入根项目、`ObjectForesight/` 或全局 Agent 配置。Codex 主程序、ripgrep 和 Code Mode host 均复制到 `.runtime/bin/`，避免沙箱受 `/home/tom` 目录权限影响。ArcheBase 沙箱仅允许访问 `aiflow.archebase.ai:443`，不会把模型请求发送到 OpenAI 官方 endpoint。

### 运行官方 garden-shears 示例

配置后端后：

```bash
cd /data2/tom/code/ObjectRT/modules/object_reconstruction/AgentSTAR
source ./env.sh
agentstar-run --agent codex --timeout-hours 4 examples/garden_shears/capture:0
# 或 --agent claude
```

`agentstar-run` 通过 `sudo -n -E` 为上游网络命名空间提供所需权限，同时保留本文件的隔离路径。需要当前用户具备免密 sudo；已在部署机器上验证网络命名空间可创建和删除。进入网络命名空间后会降回当前用户，保证运行目录可写。不要使用 `SANDBOX_NET=open` 作为常规运行方式。

输出位于 `runs/<run-name>/`，主要包括：

- `mesh/object.glb`：带命名部件的模型；
- `mesh/pose.json`：逐帧姿态和关节状态；
- `iterations/`：渲染和对比图；
- `supervisor/`：运行状态与网络访问日志。

查看运行（将路径换成实际输出目录）：

```bash
source ./env.sh
tools/agent-supervisor attach --run-dir runs/<run-name>       # Codex
tools/claude-supervisor attach --run-dir runs/<run-name>      # Claude
```

### 处理自己的单目视频

输入需要视频帧、逐帧物体 mask；手部/遮挡 mask 可选。Pi3X 用于估计相机。

```bash
source ./env.sh
tools/video_to_frames.sh clip.mov my_input --every 5
# 在 my_input/mask_object/ 中放入同名 PNG 物体 mask
micromamba run -n pi3x python tools/make_capture.py \
  --src my_input --out captures/my_object
agentstar-run --agent codex --timeout-hours 4 captures/my_object:0
```

`capture:0` 最后的数字是 GPU ID。当前 GPU 3、6、7 有其他 Python 进程；示例默认使用空闲的 GPU 0。不要与根项目的 Docker/Jupyter 服务混用环境或输出目录。

## Depth Pro 2（独立深度推理）

Apple 官方 [ml-depth-pro-2](https://github.com/apple-aiml-research/ml-depth-pro-2) 已部署为独立组件，不修改 Pi3X 环境，也不会自动替换 AgentSTAR 的深度输入：

- 源码：`third_party/ml-depth-pro-2/`，部署提交 `aa389cbb0b74341664ed663a0966c859905cd6c0`；
- Python 环境：源码目录内的 `.venv/`，由 `uv` 按上游锁文件创建；
- 模型与 uv 缓存：`.runtime/cache/`；首次运行会从 Apple CDN 下载所选权重；
- 启动器：`tools/depth_pro_2.sh`，默认使用 GPU 0，可通过 `CUDA_VISIBLE_DEVICES` 覆盖。

在 AgentSTAR 根目录运行（输入、输出路径相对于当前目录解析）：

```bash
# 单张图片；默认 H+（depthpro2-h，约 3.5 GB 权重）
tools/depth_pro_2.sh predict \
  -i third_party/ml-depth-pro-2/assets/example.jpg \
  -o runs/depth_pro_2/example --save-npz --save-png16

# 视频；快速测试可改用 -m depthpro2-s（约 97 MB 权重）
tools/depth_pro_2.sh predict -i clip.mp4 -o runs/depth_pro_2/clip

# 查看全部参数，或选择其他 GPU
tools/depth_pro_2.sh predict --help
CUDA_VISIBLE_DEVICES=1 tools/depth_pro_2.sh predict -i image.jpg -o runs/depth_pro_2/image
```

彩色 PNG/MP4 仅用于预览；`--save-npz` 输出以米为单位的相机 z 深度和 `focallength_px`，`--save-png16` 输出经过缩放的 16 位逆深度。视频默认使用 16 帧窗口、4 帧重叠的 buffered 模式；实时模式可选择 `--mode unbuffered`。

**许可证限制：**代码与模型权重分别适用上游 `LICENSE` 和 `LICENSE_MODEL`。权重仅允许非商业科学研究和学术开发，不可用于商业产品或服务。

## 验证

已完成的本地验证：

- 官方 garden-shears capture：22 帧，schema 校验通过；
- `artscript` 的 `trimesh`、`cv2`、`PIL`、`manifold3d` 导入通过；
- PyTorch 2.10.0 + CUDA 在 A100 上张量计算通过；
- Pi3X 的 5,440,325,620 字节权重已按官方元数据 SHA256 `69972d6e1c4492cb4d737a84fe940e357087d81c52f5c9b7c160b49c1f41669a` 校验，离线加载通过；
- 两帧 Pi3X GPU 推理成功，生成的 `captures/deployment_pi3x_smoke/` 通过 schema 校验；日志为 `.runtime/logs/pi3x-inference-smoke.log`。Pi3 提示没有编译版 RoPE2D 时会使用较慢的 PyTorch 实现，不影响本次验证；
- 完整 `./install.sh --check` 全部通过；
- Blender 4.2.5 的 `bpy` 导入通过；
- 使用两帧测试场景完成 EEVEE 渲染、GLB 导出、mask 评分和聚合报告。测试几何只是立方体，**不是重建结果**，其低 IoU 是预期现象；
- 测试输出：`runs/deployment_smoke/iterations/000001/renders/0001/`；
- 测试图像：`runs/deployment_smoke/iterations/000001/renders/0001/side_by_side_000000.png`；
- 渲染日志：`.runtime/logs/render-smoke.log`；
- Codex 和 Claude 的独立 launcher 已安装；ArcheBase 的完整 `--check-isolation` 已通过，确认项目可写、规则只读、外网拒绝且仅允许 ArcheBase；
- `gpt-6.1-sol` 的实际模型调用成功，日志为 `.runtime/logs/aiflow-model-smoke.log`；
- ArcheBase + Codex shell 工具调用成功，模型读取测试 `layout.json` 并返回 `000000.jpg`，完整成功日志为 `.runtime/logs/aiflow-tool-smoke-7.log`；
- `agentstar-run` 的 supervisor 启动验证通过，状态为 `running`、`codex_provider=aiflow`、模型为 `gpt-6.1-sol`。该启动测试已停止，**当前没有重建任务在后台运行**；测试日志为 `runs/capture_kf_20261118-064352/supervisor/combined.log`；
- Depth Pro 2 H+ 在 GPU 0 上以 bfloat16 完成官方 1920×1440 图片推理，输出 `runs/depth_pro_2/example/example-depth.npz`（`depth` 为 1440×1920 float32，另有 `focallength_px`）、彩色预览和 16 位 PNG；再次运行可复用缓存权重；
- Depth Pro 2 H+ 完成官方 1920×1440、约 2 秒视频的 61 帧联合推理，生成 H.264 `runs/depth_pro_2/video/example-depth.mp4`；两次推理均无 GPU 显存残留。

可重复执行以下检查：

```bash
source ./env.sh
./install.sh --check
micromamba run -n artscript env PYTHONPATH="$PWD" \
  python -m datasets.common.validate examples/garden_shears/capture
"$BLENDER" --background --factory-startup --python-expr 'import bpy; print(bpy.app.version_string)'
```

配置 Codex 后检查沙箱（不会启动模型重建）：

```bash
source ./env.sh
agentstar-sandbox tools/codex-articulated \
  --run-dir "$PWD/runs/deployment_smoke" --check-isolation
```

安装日志：`.runtime/logs/install.log`；镜像安装和完整检查也可直接重跑。完整模型推理会持续数小时并消耗大量 API tokens，只有明确运行上述 `agentstar-run` 命令后才会开始。
