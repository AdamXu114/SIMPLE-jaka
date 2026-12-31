# 从 B12 实际状态轨迹生成 Isaac Sim 头图和 LeRobot 数据

[导出入口](../../scripts/render_jaka_lab_lerobot.py) 使用原始记录的每行反馈姿态。适用于有原生基座位姿、无动态物体交互的 Khan Mini 录制。原始数据、渲染后的 MP4 和训练数据分别存放。整个导出过程无需 Pico、ZMQ 或 MF 推理。

## 运行

在仓库根目录激活[完整渲染环境](../../README.md#运行环境)，确认 Isaac Sim 能使用 NVIDIA GPU。[转换器](../../src/simple/datasets/convert_jaka_raw_to_lerobot.py) 和[字段定义](../../src/simple/datasets/jaka_schema.py) 已内置。导出和复检均使用 SIMPLE 环境，无需另备训练侧脚本。

```bash
RECORDS="$HOME/workspace/jaka_real_teleop/record_teleop/record_data"
SOURCE="$RECORDS/20261230-204605_sim_b12_motion_pico_base_pose/level-0"
OUT=data/rendered_jaka_lab

python scripts/render_jaka_lab_lerobot.py \
  --data-dir "$SOURCE" --output "$OUT" --repo-id simple/jaka_lab
```

示例使用 C++ SDK 仿真搭配外部录制器生成的 350 帧数据。录制不随仓库分发。若已将其复制到渲染机的 `data/motion/`，将 `RECORDS` 改为该目录即可。

- `--data-dir` 可指向单个 `episode_0000` 或含多集的目录。每集需要原始 `data.json` 和完整的 `videos/head_image_left.mp4` 占位视频。允许视频全黑，仍会解码检查帧数和尺寸。原始 `data.parquet` 可选。全部 episode 应有一致的帧率和图像尺寸。输出按源目录排序从 0 重新编号。
- 输出目录必须尚不存在。脚本会拒绝覆盖原数据和已有结果。只复检时加 `--verify-only`，此时不启动 Isaac。
- 默认保留原世界坐标。可选 `--aligned` 将每集首帧的水平位置平移到 XML 的 `jaka_start`，保留原始高度和旋转，此选项只改变渲染位置。使用前检查视觉场景与标签的空间一致性。
- 默认沿用原始任务文本。本例的文本描述动作回放。若实际训练需要其他指令，使用 `--task` 指定经过确认的描述。
- 每集启动单独的 Isaac 子进程，按原图分辨率采集，临时 RGB 占用约为帧数 × 宽 × 高 × 3 字节。MP4 编码完成后移除临时 RGB 文件。

## 结果与回放

| 输出路径（相对于 OUT） | 用途 |
|---|---|
| `rendered_raw/episode_0000/videos/head_image_left.mp4` | 机器人头部第一视角，保留原帧率 |
| `rendered_raw/episode_0000/data.json` | 原始记录和渲染来源，原有时间戳代表录制时刻 |
| `playback/episode_0000/poses.npz` | 用于第三人称和头部双视口回放的世界位姿 |
| `lerobot/` | 训练数据根目录，包含 Parquet、meta 和 conversion_manifest.json |

```bash
python scripts/view_jaka_lab.py --trajectory "$OUT/playback/episode_0000/poses.npz" --once
python scripts/render_jaka_lab_lerobot.py --data-dir "$SOURCE" --output "$OUT" --verify-only
```

查看器按墙钟播放，显示跟不上时可能跳帧。导出端使用[独立的渲染进程](../../scripts/_render_jaka_rgb.py)，按行设置 28 个连杆的世界矩阵并采集头部相机，使用零时间增量和每帧 4 个 RTX 子帧。视口为 4:3，导出按原视频宽高比设置相机，本例为 16:9。

## 数据约定与验收

- 读取 `raw.state.base_pos_w`、`raw.state.sim_base_quat_wxyz` 和原始 `state[:27]`，通过 MuJoCo `mj_forward` 得到机器人连杆位姿。箱子按 XML 固定。只有 IMU 姿态的旧版录制（如 `20261230-194417_sim_b12_motion_pico`）缺少这些字段，无法直接渲染。在线状态与落盘字段的对应关系见 [SDK 状态 JSON](lab_teleop.md#c-sdk-状态-json)。
- 原始关节顺序供正向运动学使用。训练侧调用仓库内置转换器，按默认规则将 state 和 actions 的前 27 维各重排一次，双臂在前。保留 state 反馈速度，按标称帧率前向差分生成 actions 的第 29 至 32 列（从 0 开始）。最后一行这四列为零。
- 转换器解码新 MP4，将 RGB 以 PNG 嵌入 LeRobot v2.1 的 Parquet。编码 MP4 会有压缩损失。不要单独替换训练目录外的 MP4 后继续使用旧 Parquet。
- 验证阶段逐行对比原始转换结果和新数据的 30 维 state、40 维 actions，核对索引、时间、关节名称、图像像素与新 MP4 的解码结果。该校验不验证相机标定或物体接触。训练前还需确认任务文本和训练环境的归一化统计。
