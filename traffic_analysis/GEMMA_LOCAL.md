# CHART 直播与本地 Gemma 4 12B

按用户最后提供的链接，默认模型为 Google 官方基座版 `google/gemma-4-12B`，
固定 revision `1a2c7729392586f5ecddae8807ee2ef741eabb9a`。同时保留最初连通性测试
使用的指令版 `google/gemma-4-12B-it`，revision
`43c9d014b231474fa7212dbb48a762566c2b255d`。两套权重各自保存，不能混淆实验结果。
项目原有远程 API 使用别名 `gemma4-12b`，不能据此确定其权重身份。

基座版没有官方 chat template，脚本使用原生图像 token 和纯文本续写；指令版使用
其自带的 chat template。基座版能加载、推理，并不代表它能遵循计数指令或返回合法 JSON。
生成过程中一旦检测到完整 JSON 对象便停止，再检查帧编号、计数类型和分类合计；
这防止基座版在已经完成回答后继续重复输出，不会修正模型预测的数量。

当前主机 `nexusgamma00` 是登录节点。权重和环境放在共享文件系统，GPU 推理通过
Slurm 在计算节点运行。默认测试申请两张 RTX A5000（每张 24 GiB）、64 GiB
主机内存，最长 20 分钟，结束后自动释放资源。

## 视频来源

[CHART 互动地图](https://chart.maryland.gov/InteractiveMap/GetInteractiveMap)
使用 Video.js 播放 HLS。HTML 中的 `blob:` 是浏览器内部地址，不能拿来下载。
官方摄像头目录提供 `id`、`cctvIp`、经纬度和描述：

```text
https://chartexp1.sha.maryland.gov/CHARTExportClientService/getCameraMapDataJSON.do
https://{cctvIp}/rtplive/{id}/playlist.m3u8
```

2026-12-08 读取到 553 个目录条目。摄像头名称 `403028` 对应的 ID 是
`9d010b5800f700d700437a45351f0214`，名称本身不是流 ID。当天实测流地址为：

```text
https://strmr5.sha.maryland.gov/rtplive/9d010b5800f700d700437a45351f0214/playlist.m3u8
```

`chart_stream.py` 每次查询目录，不固定缓存中的分段 URL。它从最新完成的分段开始，
拒绝分段缺失、重复或不连续，保存 MP4、预览图、目录快照和采集记录。请求时长按完整
分段向上取整。记录中的 UTC 时间是主机收到数据的时间，不代表摄像头曝光时间。

## 当前机器上的环境

- `.venv-gemma/`：独立虚拟环境；通过 `.pth` 只读复用现有
  `Video_Skills/.venv-qwen35-vllm/lib/python3.10/site-packages`。
- Python 3.10、PyTorch 2.11.0、Transformers 5.14.1、PyAV 16.1.0、Accelerate 1.12.0。
- `.models/Gemma-4-12B/`：用户指定的基座版；`.models/Gemma-4-12B-it/`：指令版对照。
  每套官方 BF16 权重约 23.92 GB，另有处理器、tokenizer 和下载记录。
- 推理使用本地文件，不调用原有远程 Gemma API。

从仓库根目录重建环境并下载固定版本：

```bash
GEMMA_SHARED_SITE=/fs/gamma-projects/vlm-robot/Video_Skills/.venv-qwen35-vllm/lib/python3.10/site-packages \
  bash traffic_analysis/setup_gemma.sh
.venv-gemma/bin/python traffic_analysis/download_gemma.py
# 若需重新获取指令版对照，显式选择它：
.venv-gemma/bin/python traffic_analysis/download_gemma.py --model-id google/gemma-4-12B-it
```

若移到其他机器，可用 `GEMMA_PYTHON=/path/to/python3.10` 指定解释器并省略
`GEMMA_SHARED_SITE`，安装独立依赖。当前环境依赖上述共享 runtime 的存在。

## 采集与推理

以下命令在仓库根目录运行，输出目录必须尚不存在，避免覆盖旧样片。

```bash
# 搜索公开摄像头
.venv-gemma/bin/python traffic_analysis/chart_stream.py --list --search 'MD 193'

# 采集一段高速公路直播
.venv-gemma/bin/python traffic_analysis/chart_stream.py \
  --camera 403028 --seconds 20 --output .runtime/chart-example

# 在 GPU 节点运行四帧图像推理
sbatch traffic_analysis/gemma_smoke.sbatch \
  .runtime/chart-example/window.mp4 --task freeway --frames 4 \
  --output .runtime/gemma-example
```

默认加载用户链接中的基座版。若需要复现指令版计数测试，在上述推理命令中添加
`--model .models/Gemma-4-12B-it`。

交叉路口选择相应摄像头，并使用 `--task intersection`，提示词只要求车辆数量。
不使用 GPU 的抽帧检查可以直接运行 `gemma_video.py ... --prepare-only`。
`--frames` 控制均匀抽样数量，不是视频帧率。输出保存抽帧时间、图像、完整提示词、
模型原始回答、JSON 解析状态、权重版本、GPU、加载耗时、生成耗时和显存占用。

## 指标含义

用户已确认目标范围：高速公路统计车辆数/车道流量、车型和速度；intersection（交叉路口）
仅统计车辆数。当前脚本用于验证直播采集与本地视觉模型推理是否可运行，输出的是
**抽样画面中可见的车辆数**。不能把不同帧的数量相加当作通过车辆总数。

`unique_crossing_count`、`flow_vehicles_per_hour` 和 `speed_mph` 保持 null，
`validated_traffic_metrics` 保持 false。模型给出的数量、分类也尚未做人工准确率验证。
正式通过计数需要明确计数区域/过线规则、连续跟踪和去重；速度需要该视角的距离标定。

现有 [单视频分析流程](README.md#process-one-video) 已提供车道过线计数、车型和
暂定速度，但绑定 camera 403028 的已标定视角，且主要验证过夜间片段。不能直接把
现有几何参数用于新的交叉路口，也不能假定本次白天画面沿用原参数就准确。

## 本次样片

文件保存在 `.runtime/chart-gemma-20261208/`：

- `freeway/window.mp4`：I-95 south of I-195，20.000 秒，640×480，600 帧。
- `intersection/window.mp4`：University Blvd (MD 193) & Veirs Mill Rd (MD 586)，
  27.740 秒，704×480，233 帧；源视频帧间隔不均匀，使用实际 PTS。
- 每路的 `capture.json` 包含分段序号、SHA-256、收到时间和视频元数据。
- `gemma-freeway/result.json` 和 `gemma-intersection/result.json` 保存各次推理结果。
  只有 `status` 为 `inferred_unvalidated` 才表示生成完成且输出通过 JSON 检查，
  不代表车辆数量已经验证准确。
- `gemma-base-freeway/result.json` 保留基座版初试：生成了完整 JSON 后继续重复，
  在 256 token 上限处截断，整段回答未通过 JSON 解析，状态为 `inferred_invalid_json`。
- `gemma-base-freeway-json-stop/`、`gemma-base-intersection-json-stop/` 保存加上
  JSON 完成停止条件后的基座版测试，原始试验不覆盖。

用户指定的**基座版**两路测试也完成，输出通过 JSON 与计数结构检查：

| 场景 | Slurm job | 图像数 | 生成耗时 | 模型报告的各帧可见车辆数 |
| --- | --- | ---: | ---: | --- |
| 高速公路 | 8806341 | 4 | 17.66 s | 10、11、12、13 |
| 交叉路口 | 8806342 | 4 | 8.52 s | 10、12、14、16 |

两次均使用纯文本续写与原生图像 token，在完整 JSON 生成后停止，分别生成 211 和
98 tokens，均未触及 512 token 上限。基座版高速公路结果与初次输出中的第一个完整
JSON 对象逐字段一致；停止条件只阻止后续重复，没有更改计数。基座版初试 job
8806308 及两次修正后作业均已退出，GPU 已释放。完整核验记录在
`.runtime/chart-gemma-20261208/verification.json`。

下列两次**指令版 IT** GPU 作业均完成，退出码为 0，资源已释放：

| 场景 | Slurm job | 图像数 | 加载耗时 | 生成耗时 | 模型报告的各帧可见车辆数 |
| --- | --- | ---: | ---: | ---: | --- |
| 高速公路 | 8806153 | 4 | 74.50 s | 21.12 s | 14、11、10、12 |
| 交叉路口 | 8806173 | 4 | 6.57 s | 11.54 s | 11、13、13、13 |

两次运行在 `gammagpu08` 的两张 RTX A5000 上。第二次加载利用了文件系统缓存，
加载耗时不能视为同等冷启动条件的比较。高速公路测试的两张卡峰值张量分配约为
11.53 / 11.49 GiB。生成耗时不含加载、采集和预处理；这不是持续实时处理的性能证明。
数量仅为未经人工核验的模型输出，不能求和成为两段视频的总车流量。

模型与用法参考：[用户指定的基座版](https://huggingface.co/google/gemma-4-12B)、
[指令版对照](https://huggingface.co/google/gemma-4-12B-it)。
