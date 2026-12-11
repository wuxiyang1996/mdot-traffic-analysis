# CHART 多路采集 + Gemma 4 12B 基础设施

范围：三路高速公路计算过线数量、车型和暂定速度；两路交叉路口只计进入指定区域的车辆轨迹。
按用户最新要求，本轮暂不评估准确率，所有吞吐以分钟为单位报告。

Cerra 已在共享 RTX 5090 上提供 YOLO11s 检测接口，单次可处理 1–16 帧。
远程车型复核默认使用 Gemma 4 12B Q4_K_M，也可以用同一把 Gemma key 选择 BF16。
主机实测数据和接口见 [Cerra 服务交接](CERRA_HANDOFF.md)，操作步骤见
[CPU 容器运行说明](../../webcam_site/CONTAINER.md)。线上批量检测的吞吐、延迟和车辆输出见
[Cerra YOLO 直播测试结果](CERRA_YOLO_PILOT_20261211.md)。下文的性能数字来自本地双 A5000 测试。
共享 5090 的车型复核结果见 [12 张单车图的 Q4 与 BF16 对照](CERRA_GEMMA_AB_20261211.md)。

五路已采集并完成回放测试。默认真实直播启用四路（两路高速、两路路口）；MD97 在直播验证中
反复出现上游 503、媒体下载超时和 playlist 停止更新，已通过 `live_enabled=false` 排除，
其成功采集的回放与失败直播证据均保留。源恢复后可通过 `--cameras` 显式选择摄像头。

本地默认模型为用户指定的 `google/gemma-4-12B` 基座版，**保留完整 12B、原始 BF16 权重和 280 视觉 token 预算**。
本机通过 Slurm 使用两张 RTX A5000；模型分布在双卡上。检测器 YOLO11s 共享一份权重；
每路摄像头保留独立跟踪状态，使用项目现有的 PTS、运动预测和足点匹配逻辑。
Gemma 只复核高速公路过线车辆的裁剪图，不逐帧生成长文本。

```mermaid
flowchart LR
  C[每路独立 HLS 采集线程] --> Q[有界分段队列]
  Q --> D[共享 YOLO11s / FP16 / batch 16]
  D --> T[按摄像头隔离的 PTS 跟踪]
  T --> N[过线或进入路口计数]
  T --> S[轨迹与尺度 / 暂定速度]
  N --> G[高速车辆裁剪 / 常驻 Gemma 12B]
  G --> J[JSONL 增量结果与指标]
  S --> J
```

## 输入与输出口径

`cameras.json` 固定摄像头、原始图像尺寸、计数线/区域和速度尺度。计数仅覆盖所配置的
车道方向或路口区域；已经位于区域内的初始车辆不算作新进入。结果是自动跟踪产生的
过线记录，不是经过人工验证的物理车辆真值；遮挡、漏检和轨迹切换仍可能导致错漏计数。

每路目标采样上限 10 Hz，始终使用实际帧 PTS。可变帧率或源流停顿会使实际采样数量
低于每路每分钟 600 帧。所有性能配置使用相同的采样策略；“帧/分钟”指采样帧。

- `i95_403028`：使用项目已有的航片虚线间距尺度，只在原标定范围内给出速度。
- `i495_md97`：用当前图像可见的虚线中心拟合透视模型，**假定**重复间距为 12.192 m。
- `i495_md190`：标线被阴影遮挡。检测器判为小客车的轨迹可尝试 **4.5 m 假定车长**与图像框尺度的粗略代理，
  输出 `rough_object_scale_proxy`，受车身高度、车型与透视影响很大。其他车型不套用此假定。
- 两路路口不输出车型或速度统计。

所有 mph 都保留 `speed_status` 与 `speed_source`；失败、轨迹不够或尺度不适用时输出 null。
`provisional` 和 `rough_object_scale_proxy` 必须分别汇总。新视角需要重新设置几何参数。
目前只检查图像尺寸、源时间连续性和明显黑屏；自动 PTZ/视角变化检测尚未接入。

## 已实现的优化

1. 模型常驻，共享检测器，避免每路/每个窗口反复加载 12B 权重。
2. 检测批量 16；车型复核批量最多 8，仅处理新过线轨迹。16/32 已做对照，但收益较小且标签发生变化，未采用。
3. Gemma 使用五个声明类别的下一 token 打分，一次前向就完成分类；不生成 JSON 长回答。
   分数只是这五个候选内的 softmax，不是经过校准的置信度。
4. 可用 `--prefetch` 把下一批图像的 CPU 预处理与当前批 GPU 推理重叠，保持原始权重、提示词和图像处理参数。
   NF4 和 70 token 的历史结果仅用于对照，不作为默认配置；已有测试显示标签变化较大，尚不能据此计算准确率。
5. 直播按 HLS 分段边到达边处理，跟踪状态跨分段保留。队列最多 15 个分段，持续拥塞时
   显式失败，避免静默丢帧或无限增大内存。
6. GPU 内存由 NVML 按当前进程 PID 每 0.2 秒采样，另记录 PyTorch allocated/reserved。
   不把同节点其他用户的 GPU 显存算进来。
7. HTTP 503 等临时错误有限重试；过期 chunklist 重新解析 master，但仍检查分段序号，真实缺口会明确失败。

## 运行

在仓库根目录运行；输出目录必须是新的，已有证据不覆盖。

```bash
# Python 3.10+；无现有环境时安装独立依赖，下载并校验 YOLO11s。
bash traffic_analysis/multicam/setup.sh
# 首次使用下载固定 revision 的完整 Gemma 12B BF16 权重（约 24 GB）。
.venv-gemma/bin/python traffic_analysis/download_gemma.py

# 一次有界的四路真实直播，模型常驻、边采集边分析
sbatch traffic_analysis/multicam/live_stream.sbatch \
  --seconds 60 --prefetch --output .runtime/five-live-new

# 完整 BF16 套件：当前启用的四路采集回放、预取对照、直播、报告
bash traffic_analysis/multicam/run_suite.sh .runtime/five-suite-new

# 验证过线去重、区域迟滞、时间缺口和不均匀 PTS 测速
.venv-gemma/bin/python -m unittest traffic_analysis.multicam.test_engine traffic_analysis.multicam.test_capture
```

环境在 `.venv-gemma` 内；存在 `.venv-detector` 时只读复用它，否则安装独立检测依赖。
可用 `GEMMA_PYTHON` 指定 Python 3.10+ 解释器；已有 Torch 环境可通过 `GEMMA_SHARED_SITE`
选择只读复用。主要依赖固定在 `../requirements-gemma.txt` 和 `requirements.txt`。
模型固定 revision 与下载记录沿用 [本地部署说明](../GEMMA_LOCAL.md)。
Slurm 脚本中的 partition/account/QoS 和 GPU 类型是当前 gamma 集群配置，迁移时需按目标集群调整；
已分配 GPU 的环境也可直接运行 `python -m traffic_analysis.multicam.live_stream --help` 所示命令。

直播输出：

- `updates.jsonl`：每个收到并处理的分段，含队列等待、处理时间、累计计数和新增事件。
- `final_events.json`：最后完成的事件、Gemma 车型、方法标记的 mph。
- `reviews.json`：全部 Gemma 车型结果与候选分数。
- `live_result.json`：每分钟完成量、P50/P95 延迟、队列峰值、显存时间序列。
- `capture/`：各路 MP4、分段序号、哈希、收到时间、预览图；`analysis/crops/` 保存复核输入。

测速会在后续分段补齐轨迹后更新，所以增量 JSONL 中刚过线事件的速度可能暂不可用。
该 worker 是有界采集任务，结束后释放 GPU；不是已经部署的全天候服务。

## 性能测试定义

回放数据对照在相同的五段真实视频上完成，比较检测 batch 1/16 和 Gemma batch 1/8，
重复两次，额外测试 CPU 预取与更大批次。精度模式比较复用完全相同的过线裁剪图；配置间标签一致率只能称为一致率，
不能替代准确率。初版 ByteTrack 的性能结果单独保留，最终报告只比较 PTS 跟踪版本。

- **采样帧/分钟**：完成的采样帧数 × 60 / 实测墙钟时间。
- **车型复核请求/分钟**：完成的车辆裁剪图请求数 × 60 / 实测墙钟时间。
- **60 秒摄像头窗口/分钟**：输入视频总秒数 / 实测墙钟秒数，即摄像头分钟/分钟。
  这是回放处理容量，不能直接当作已验证的最大线上并发数。
- **批次响应时间**：预处理与模型/跟踪的批次服务时间，不含请求到达前的等待。
- **直播响应时间**：HLS 分段已被本机收到，到该分段最终结果完成。包括实际队列等待。
  摄像头曝光、编码及上游 HLS 缓冲延迟无法从当前流确认，不能称作曝光到结果延迟。

当前实测数据位于 `.runtime/multicam-20261208/`。`REPORT.md`、`report.json`、
`throughput.csv` 和 `camera_overview.jpg` 由 `report.py` 汇总。
提交到仓库的 [实测报告](BENCHMARK_20261208.md) 保存主要指标；
本次原始视频、裁剪和显存时间序列保留在本机 `.runtime/`，模型权重与虚拟环境不入库。
本轮报告可用以下命令重建：

```bash
.venv-gemma/bin/python -m traffic_analysis.multicam.report \
  --root .runtime/multicam-20261208 --selected-replay bf16_prefetch \
  --live-dir live_bf16_280_four
```

`verification.json` 另保存 10 项回归测试结果、225 个相同裁剪输入的逐项一致性核对，
以及成功直播的分段完整性、计数和路口仅计数检查。
