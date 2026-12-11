---
name: agentstar-object-reconstruction
description: 用 ObjectRT/modules/object_reconstruction/AgentSTAR 按论文流程（Pi3X 相机 + 掩码 capture → 监督式编码 Agent → Blender scene.py 迭代 → GLB/pose.json）重建单目视频中的物体。含本项目已验证的 ArcheBase AIFlow 模型后端与 Codex 启动细节。
whenToUse: 用户要求"跑 AgentSTAR / 重建某个物体 / 用 Astra 或其他 gpt-6 模型做 agentic 重建"，或需要把采集数据（assets/raw）接入 AgentSTAR 管线时。
---

# AgentSTAR 物体重建技能（项目内规范）

本技能只描述**已有设施的正确用法**。不安装依赖、不新建 conda/micromamba 环境、不写新的打包/渲染脚本；
`AgentSTAR/install.sh`、`AgentSTAR/.runtime/`（artscript、pi3x、blender 4.2.5）在部署时已就绪。

流程严格对应论文与上游文档：README → `runs/<name>/AGENT_TASK.md` → `harness/*.md` 才是唯一权威。
本文件与其冲突时，以上游 `--help` 和同目录 Markdown 为准。

---

## 0. 前置检查（只读，失败即停）

```bash
cd /data2/tom/code/ObjectRT/modules/object_reconstruction/AgentSTAR
source ./env.sh            # 设置 PATH / MAMBA_ROOT_PREFIX / ARTSCRIPT_* / agentstar-run、agentstar-sandbox 函数
./install.sh --check       # 只验证环境，不重装
command -v bwrap tmux ffprobe micromamba
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader   # 选空闲 GPU，下文记作 GPU
```

**命名空间能力检查**（决定第 4 节用哪种启动方式）：

```bash
ip netns add agentstar-probe && ip netns delete agentstar-probe && echo NETNS_OK || echo NETNS_UNAVAILABLE
```

- `NETNS_OK` → 用**标准路径**（上 `/` 默认 `SANDBOX_NET=allowlist`，模型请求只允许发往 provider 主机）。
- `NETNS_UNAVAILABLE`（本机容器即此情况，报 `mount --make-shared /run/netns failed: Operation not permitted`）
  → 只能用 `tools/codex-articulated` 自带的 `SANDBOX_NET=open` 模式，见 §4.2 的说明与限制。

---

## 1. 模型后端：ArcheBase AIFlow，Astra 6.2 Medium

| 项 | 值 |
| --- | --- |
| provider | `aiflow` |
| endpoint | `https://aiflow.archebase.cn/v1`（**不是** `aiflow.archebase.ai`，该域名已 NXDOMAIN） |
| 模型 id | `gpt-6.2-astra` |
| reasoning | `medium`（`install_codex_bwrap.sh` 写死 `model_reasoning_effort = "medium"`，即用户所说的 "Astra 6.2 Medium"） |
| 凭据 | 从 DSH 的 `~/.dsh/.credentials.yaml` 读取 `AIFLOW_API_KEY`，`setup-agent.sh` 负责导入，**不要打印到日志/文档** |

配置（幂等，可重跑）：

```bash
cd /data2/tom/code/ObjectRT/modules/object_reconstruction/AgentSTAR
set -a; source ./env.sh; set +a
export ARTSCRIPT_AIFLOW_BASE_URL=https://aiflow.archebase.cn/v1
export ARTSCRIPT_CODEX_MODEL=gpt-6.2-astra
./setup-agent.sh aiflow
grep -E '^(model|model_reasoning_effort) =|base_url' \
  .runtime/state/codex-articulated/codex-home/config.toml
# 期望: model = "gpt-6.2-astra" / effort = "medium" / base_url = "https://aiflow.archebase.cn/v1"
```

**endpoint 健康检查**（curl 直连，属部署诊断，不属于重建流程；失败先修 endpoint 再往下走）：

```bash
K=$(python3 -c "import yaml;print(yaml.safe_load(open('$HOME/.dsh/.credentials.yaml'))['refs']['AIFLOW_API_KEY'])")
curl -sS -H "Authorization: Bearer $K" https://aiflow.archebase.cn/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"gpt-6.2-astra","reasoning":{"effort":"medium"},"input":"ping","store":false}' \
  | python3 -c "import json,sys;print(json.load(sys.stdin).get('status'))"
```

说明：该 provider 的**图像输入调用约 60 s/次**，纯文本约 10–20 s。turn 看起来"卡住几分钟"常属正常，不要急着打断。

---

## 2. Capture：frames + 掩码 → Pi3X 相机

上游唯一入口：`tools/make_capture.py`（`pi3x` 环境里跑，权重已在 `.runtime/cache/huggingface`）。

### 2.1 普通单目视频

```bash
tools/video_to_frames.sh CLIP.mov captures/<obj>_input --every 5 [--max-dim 960]
# 在 captures/<obj>_input/mask_object/<stem>.png 放二进制物体掩码（可选 mask_hand/）
micromamba run -n pi3x python tools/make_capture.py \
  --src captures/<obj>_input --out captures/<obj> --name <obj> [--depth]
```

### 2.2 本项目 EgoPortal 采集（`assets/raw/<会话>/segment_000`，3840×1200 左右眼 SBS）

`video_to_frames.sh` 直接吃 SBS 会把两只眼并排拍进同一帧，**必须先拆左眼**：

```bash
source ./env.sh
mkdir -p captures/<obj>_input/frames captures/<obj>_input/mask_object
# 用 artscript 环境里的 OpenCV（不要另建环境）：左眼 = frame[:, :1920]，可顺带做 ROI 掩码
micromamba run -n artscript python - <<'PY'
import cv2
src = cv2.VideoCapture('/data2/tom/code/ObjectRT/assets/raw/Object_Spray/segment_000/rgb.mp4')
i = 0
while True:
    ok, fr = src.read()
    if not ok: break
    cv2.imwrite(f'captures/<obj>_input/frames/{i:06d}.jpg', fr[:, :1920])   # 左眼
    i += 1
print(i)
PY
# 掩码来源二选一：
#   (a) 用 `tools/egoportal_to_capture.py` 的参考帧掩码路径（有外部标注时，推荐）
#   (b) 颜色/ROI 阈值掩码，仅当物体颜色与背景可分（如蓝色喷罐 HSV 85–125）
micromamba run -n pi3x python tools/make_capture.py \
  --src captures/<obj>_input --out captures/<obj> --name <obj> --fps 30
```

要点：
- 关键帧靠 `--every N` 或 `--frames` 选取；16–25 个关键帧是常见规模。
- 掩码必须与帧同尺寸、二值、非空；**掩码质量直接决定 IoU 上限**。
- `--depth` 会额外保留 Pi3X 点图，启用深度评分；默认 masks-only。
- `make_capture.py` 结束会跑 schema 校验，打印 `capture validates OK` 才算成功。

---

## 3. 启动前的自检（相机质量，务必做）

Pi3X 是单目估计，**相机错了，之后 agent 再努力也到不了 IoU 0.98**。启动前先验证：

```bash
cd /data2/tom/code/ObjectRT/modules/object_reconstruction/AgentSTAR && source ./env.sh
# 用一个任意已存在的 workdir；sweep 只看 scene.py + capture 的相机与掩码
harness/render.sh runs/<已有run>/scene.py /tmp/probe --views sweep \
  --tracking captures/<obj>/tracking --frames <frame>.jpg --ref-frame <frame>.jpg \
  --match-res captures/<obj>/frames/<frame>.jpg --sweep-mask captures/<obj>/mask_object/<frame>.png \
  --sweep-ranges "roll:-45,45;yaw:-60,60;pitch:-60,60;dpx:-0.35,0.35;dpy:-0.35,0.35;tz:-0.6,0.6" \
  --sweep-topk 1 --sweep-visuals none
# 看输出末尾: best iou_raw=...
```

判定：
- 6 自由度全范围搜索后 `best iou_raw` 仍 **< 0.5** ⇒ 该帧几何/相机不匹配，**先修相机再启动，别靠 agent 硬修**。
- 低成本复核：逐帧看掩码 bbox 的宽高比是否随视角连续变化；若同一物体在同一帧的"渲染比例"与"掩码比例"矛盾
  （例如俯视帧掩码是方形、渲染却是侧面细长），就是相机朝向错。
- 更可靠的相机来源：`tools/egoportal_to_capture.py`（头显 `head_pose.csv` + 双目标定 + 参考帧掩码），
  比 Pi3X 更接近论文里"已知相机"的设定。

## 4. 启动重建（论文主流程：`run_kf.sh` → 监督式 agent）

### 4.1 标准路径（`NETNS_OK`）

```bash
tools/run_kf.sh --agent codex --codex-provider aiflow --timeout-hours 8 \
  captures/<obj>:GPU
# 例: 同时多台机器多 GPU: tools/run_kf.sh captures/a:1 captures/b:2

python3 tools/agent-supervisor status --run-dir runs/<obj>_kf_<stamp>
python3 tools/agent-supervisor attach --run-dir runs/<obj>_kf_<stamp>   # 观察；Ctrl-b d 脱离
```

`run_kf.sh` 内部就是 `run.sh --capture CAP --frames <keyframes> --gpu GPU --no-depth-cost --no-depth-report --detach`，
骨架脚本、task doc、supervisor 都由它创建——**不要手抄骨架步骤**。

### 4.2 本机限制（`NETNS_UNAVAILABLE`）

egress 中继要绑定命名空间内的 veth 地址，容器里建不了 namespace，标准路径会失败；
`tools/codex-articulated` 自带 `SANDBOX_NET=open`（README：仅用于调试），用它代替、
**只对单个 run** 生效，不要写进全局配置：

```bash
cd /data2/tom/code/ObjectRT/modules/object_reconstruction/AgentSTAR && set -a && source ./env.sh && set +a
# 1) 先 scaffold（run.sh 只建骨架/任务书，--prompt-only 不启动 agent）
./run.sh --capture captures/<obj> --agent codex --codex-provider aiflow \
         --gpu GPU --timeout-hours 8 --prompt-only <obj>
R=$PWD/runs/<obj>_<stamp>
# 2) 用 SANDBOX_NET=open 拉起同一个 run 的 supervisor（不修改任何受审计脚本）
SANDBOX_NET=open python3 tools/agent-supervisor start --run-dir "$R" \
  --launcher "$PWD/tools/codex-articulated" --codex-provider aiflow \
  --gpus GPU --timeout-hours 8 --detach
python3 tools/agent-supervisor status --run-dir "$R"
```

`SANDBOX_NET=` 是上游启动器已支持的开关，带在环境里即可，不必包一层新脚本、也不改 `codex-articulated`。
（`run.sh --prompt-only` 不启动 supervisor；第 2 步的 `start` 才是监督式启动，与标准路径完全一致，只是多了这个环境变量。）

`SANDBOX_NET=open` 下文件系统、/proc、GPU 设备隔离仍然生效，**只失去"模型请求只能发往 provider"这一约束**；
本机仅因容器无 `CAP_NET_ADMIN` 才使用。使用它的 run，必须在**交付说明**（而非 run 内文件）里注明
"egress allowlist 未启用，原因为容器无法创建网络命名空间"。

### 4.3 模型/参数选择

- 默认 `gpt-6.2-astra` + `medium`。
- 机制模块（论文设置）用 `--enable mechanism`；上游说明**较新模型关掉更好**，`gpt-6.2-astra` 建议保持默认 off
  （`run.sh` 会写进只读的 `RUN_DIR/modules.json`）。
- 关节类物体在 `--enable mechanism` 下才有 A/B 机制门禁；非关节物体保持 off。
- `--timeout-hours` 必须给（通常 4–8 h）；一次完整重建耗时数小时、消耗大量 token。

---

## 5. 运行期：观察，不要替 agent 写产物

- 监督器状态：`python3 tools/agent-supervisor status --run-dir RUN`（`status`∈ running/starting/backoff/stopping/stopped/finished）。
- 日志：`RUN/supervisor/combined.log`（TUI 抓屏）、`RUN/supervisor/state.json`。
- 进度：`ls RUN/iterations`（每次 `shape_pass.sh` 一个新编号目录）、`RUN/mesh/`。
- **agent 自己负责**：写 `scene.py`、跑 `harness/utils/shape_pass.sh`、看图、写 `NOTES.md`、导出 `mesh/object.glb` 与 `mesh/pose.json`。
  我们只观察与排障，不手写 `scene.py`、不替它拼收益报告。
- 判断"真卡死"的依据：`RUN/supervisor/combined.log` 与 rollout 文件
  （`.runtime/state/codex-articulated/codex-home/sessions/*/*/*/*.jsonl`）同时超过 ~10 min 无变化。
  此时用 `python3 tools/agent-supervisor stop --run-dir RUN` 停止，再 `run.sh --resume-run RUN` 续跑。
  **不要**用 `tmux send-keys` 往 TUI 里灌指令、不要用 `codex exec` 另起会话顶替监督流程——会绕过监督器与沙箱约定。
- 交互提示（审批/确认）由 Codex 的 `--dangerously-bypass-approvals-and-sandbox` 策略自动放行，正常情况下不会出现。

---

## 6. 产物与验收

| 产物 | 路径 |
| --- | --- |
| 场景脚本（唯一权威） | `RUN/scene.py` |
| 模型 | `RUN/mesh/object.glb`（命名部件、水密，`watertight_report.json`） |
| 逐帧位姿/关节 | `RUN/mesh/pose.json` |
| 每轮渲染与对比 | `RUN/iterations/NNNNNN/renders/NNNN/`（`side_by_side_*.png`、`overlap_*.png`、`metrics_*.json`） |
| 记录 | `RUN/NOTES.md`、`RUN/wish.md` |

验收对照 `runs/<name>/AGENT_TASK.md` 的 *Stopping criteria* 与 *Finalization lock*，关键硬指标：
- 每帧门禁 IoU（`gate_field`，通常 `iou_raw`；有手掩码时 `iou_visible`）**≥ 0.98**；
- `python -m multiagent.windows adjudicate --run-dir RUN --check` 退出码 0；
- turntable 每个状态页、全部 side-by-side、水密报告均已人工查看。

运行 `artscript` 环境命令的写法（不要另建环境）：

```bash
cd /data2/tom/code/ObjectRT/modules/object_reconstruction/AgentSTAR && source ./env.sh
micromamba run -n artscript env PYTHONPATH=harness python -m bookkeeping status --run-dir RUN
```

---

## 7. 结果交付（AGENTS.md 可视化约定）

- 必须通过**服务器非回环地址**交付（如 `http://192.168.121.187:<port>/`），进程绑 `0.0.0.0`，并写明端口与防火墙要求。
- `AgentSTAR/viewer/server.py` 已有 `--bind 0.0.0.0 --port P --run RUN --capture CAP` 参数，直接用它，
  需要不同页面时仿照其路由改一个只读页面即可（three.js 已 vendored 在 `viewer/vendor/`）。
- 展示"渲染 vs 原帧"时用 `iterations/*/renders/*/side_by_side_*.png` 原图，不要重新渲染。
- 未达到 §6 验收指标时，交付页必须明确标注"重建未收敛"及卡点，不能把未收敛结果描述成重建完成。

## 8. 禁止事项

- ✗ `pip install` / 新建 micromamba 环境 / 装 ultralytics、SAM 等（本机直接装 torch 会重复拉十几 GB 且拖死任务）。
- ✗ 修改 `tools/codex-articulated`、`tools/run_kf.sh`、`run.sh` 的沙箱与 egress 逻辑；本机限制用 `SANDBOX_NET=open` 表达，并记录在 `NOTES.md`。
- ✗ 把 API key 写入任何文件、日志或文档。
- ✗ 让 agent "重来一遍" 覆盖已有有效迭代：续跑一律用 `run.sh --resume-run RUN`。
- ✗ 用 IoU 单独判定形状对错；形状看 side-by-side 与 turntable，IoU 只做局部精修与门禁。

---

## 9. 参考

- `AgentSTAR/README.md`、`AgentSTAR/AGENT_TASK.md`、`AgentSTAR/DEPLOYMENT.md`
- `harness/utils/shape_pass.md`、`harness/views/sweeps/sweep.md`、`harness/analysis/temporal/report.md`
- `harness/multiagent/windows.md`（逐帧精修）、`harness/analysis/check_watertight.md`
- 论文：Mazur et al., *AgentSTAR: Agentic Shape Tracking and Reconstruction from Monocular Videos*, arXiv 2609.24487
