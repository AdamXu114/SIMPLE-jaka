# JAKA Khan Mini 安装与操作指南

首次使用按顺序完成[准备环境](#准备环境)、[离线验收](#离线验收)和[查看实验室](#查看实验室)。只回放数据时，直接跳到 [Parquet 回放与校验](#parquet-回放与校验)，无需启动遥操作。

| 要做什么 | 操作入口 |
|---|---|
| 实时控制机器人 | [实验室遥操作](#实验室遥操作) · [配置与场景](#配置与场景) · [控制和重置](#控制和重置) |
| 采集和回放 | [录制数据](#录制数据) · [Parquet 回放与校验](#parquet-回放与校验) · [旧格式回放](#旧格式回放) |
| 验证控制策略 | [NPZ 验证与模拟输入](#npz-验证与模拟输入) · [VLA 链路测试](#vla-链路测试) · [辅助自检](#辅助自检) |
| 定位问题 | [故障排查](#故障排查) · [端口与频率](#端口与频率) |

所有 SIMPLE 命令均从仓库根目录运行。环境安装完成后，每开一个终端都要执行 `source .venv/bin/activate`。真实 Pico 发布端使用独立环境。

## 准备环境

当前验证环境为 Linux、Python 3.10、MuJoCo 3.3.6、ONNX Runtime 1.23.2 和 Isaac Sim 4.5。图形窗口需要可用的桌面，RTX 视口还需要 NVIDIA 显卡和驱动。已有可用的 `.venv` 时直接跳到[离线验收](#离线验收)。

Git 克隆后先获取模型和场景大文件。部分第三方子模块使用 SSH 地址，需要接收方具备访问权限。以下命令只初始化 SIMPLE 安装需要的第三方目录，避开没有子模块映射的历史重建目录。

```bash
git lfs install --local
git lfs pull --include="data/robots/jaka/**,data/jaka_mf/**,data/scenes/*.usdz"
git submodule update --init --recursive -- third_party/curobo third_party/openpi-client \
  third_party/gear_sonic third_party/unitree_sdk2_python \
  third_party/XRoboToolkit-PC-Service-Pybind_X86_and_ARM64 third_party/decoupled_wbc
UV_HTTP_TIMEOUT=3000 uv sync --frozen --all-groups
bash scripts/install_curobo.sh
```

首次安装需要 `uv`、Git LFS 和项目的 CUDA 编译环境，详见 [SIMPLE 安装说明](README.md#installation)。全量同步可能移除单独安装的 cuRobo，因此在同步后运行安装脚本。真实 Pico 的重定向程序由外部 `sim2real-jaka` 环境提供。

## 离线验收

```bash
source .venv/bin/activate
python scripts/check_jaka.py --demo-dir .test-output/jaka
```

检查会读取机器人、策略、XML 和 USDZ，验证 28 个连杆与箱子的位姿、距桌沿约 1 米的站位和箱子稳定性，再生成两秒抬臂动作，通过 MF 策略运行 101 个控制帧。末行应为 `OK: synthetic Parquet replay with the MF policy`。

本步无需 Pico、桌面或已有录制。输出的 `demo.npz` 供模拟发布端使用，`demo.parquet` 只含回放所需的动作和时间戳。重复验收可省略 `--demo-dir`，样例会写入临时目录并自动清理。指定目录时脚本不会覆盖已有样例。

## 查看实验室

先检查第三人称和头部视角，再关闭静态窗口，播放刚生成的样例。

```bash
python scripts/view_jaka_lab.py
python scripts/replay_jaka_lab.py --parquet .test-output/jaka/demo.parquet --once
```

机器人沿 +X 面对橙色箱子。箱子边长 25 cm，朝机器人一侧伸出桌沿约 2 cm。回放默认循环，`--once` 播放一次后停在末帧。

起始位置由 `data/scenes/conference_table.xml` 中的 `jaka_start` 和 `grasp_cube` 决定。MuJoCo 计算机器人、地面、会议桌和箱子的碰撞。USDZ 中的其他物品只参与显示。合成样例可以验证运动跟踪与通信，真实抓取还需用 Pico 验收。

## 实验室遥操作

迁移或联调这套系统时，请参阅 [Lab 双视角遥操作与迁移指南](docs/jaka/lab_teleop.md)，其中包含消息布局、独立验包脚本、相机变换和逐步验收方法。

用同一 Linux 用户打开三个终端。终端 A 和 B 可以按任意顺序启动。等 A 打印状态发布日志后，再在终端 C 启动一个动作发布端。模拟 Pico、真实 Pico 和 [VLA](#vla-链路测试) 都使用 TCP 28701，同时只能运行一个。

**终端 A · MuJoCo 和 MF**

```bash
python -m simple.cli.teleop_jaka_mf simple/JakaLabTeleop-v0 --controller keyboard --no-headless
```

**终端 B · Isaac Sim 双视角**

通过本机 ZMQ IPC 接收机器人 28 个连杆和箱子的世界位姿。只使用 MuJoCo 时可跳过此终端。

```bash
python scripts/view_jaka_lab.py --live
```

**终端 C · 模拟 Pico**

使用[离线验收](#离线验收)生成的样例。

```bash
python scripts/fake_pico_motion_pub.py --motion-npz .test-output/jaka/demo.npz --keyboard
```

在终端 C 按 `x` 开始或冻结动作，观察两个窗口中的左臂是否同步，按 `a` 切换录制标志，按 `q` 退出发布端。省略 `--keyboard` 时发送一帧站姿后自动播放。终端 A 的 `--controller keyboard` 不会生成全身动作。状态正常而机器人静止时，先确认发布端已经开始运动。

**终端 C · 换成真实 Pico**

停止终端 C 的模拟发布程序，保留 A 和 B。在外部 `sim2real-jaka` 仓库和对应的 Pico 环境中运行下列命令。示例身高为 1.70 米，按操作者实际情况调整。

```bash
python sim2real/teleop/pico_retarget_pub.py \
  --bind 'tcp://*:28701' --publish_hz 50 --actual_human_height 1.70 --robot jaka
```

两个 Pico 发布端默认还会通过 5592 发布手柄状态。需要在录制结束时自动重置仿真，请按下表切换到 `zmq` 并启用 `reset_on_record_end`。

### 配置与场景

运行配置见 [teleop_jaka_mf.yaml](data/jaka_mf/teleop_jaka_mf.yaml)。`--config` 可选独立 YAML，省略的键取 CLI 内置缺省值。建议复制完整配置后修改。

| 项目 | 当前行为 |
|---|---|
| `motion_backend: zmq_vla` | 随仓库的配置。兼容 Pico JSON 和 VLA 二进制，当前不会向控制循环提供录制结束标志 |
| `motion_backend: zmq` | Pico JSON 专用。打开 `reset_on_record_end` 后，录制电平从 1 变 0 会重置环境 |
| `--controller keyboard` | 避免依赖 Pico 手柄通道，运动仍来自 28701 |
| `--controller pico` | 连接手柄通道。当前策略在启动和重置时自动进入 policy，手柄和键盘的模式切换已禁用 |
| `--headless` | 隐藏 MuJoCo 窗口。需要相机的任务仍依赖可用的 OpenGL 上下文 |
| `--debug-log /tmp/jaka.jsonl` | 写入每步状态、关节目标和参考，使用新文件名以免覆盖 |
| `JakaLabTeleop-v0` | 使用会议桌 XML 的起点与 25 cm 箱子。头部相机可用，支持 Isaac 实时同步 |
| `JakaTabletopPickTeleop-v0` | 原桌面任务，默认 `objaverse:425`，缩放 1.2。需另备 HSSD 与目标物资产，可用 `--target` |
| `JakaWholebodySim-v0` | 仅机器人与地面，无相机、目标物或实验室同步 |

原桌面任务和空场景的独立启动命令如下，每次运行一条。

```bash
python -m simple.cli.teleop_jaka_mf simple/JakaTabletopPickTeleop-v0 --controller keyboard --no-headless
python -m simple.cli.teleop_jaka_mf simple/JakaWholebodySim-v0 --controller keyboard --no-headless
```

### 控制和重置

- MuJoCo 窗口的 `7/8` 调整弹力带长度，`9` 切换启用状态。默认关闭。
- 遥操作终端输入 `r` 并回车，重建环境并重新进入 policy。实验室回到 `jaka_start`，其他任务使用配置的 `init_base_z`。
- 需要冻结实时动作时，在发布端按 X。终端空格只切换策略的 paused 标志，不保证暂停实时输入。
- 结束进程用 Ctrl+C。停止发送后，Isaac 会保留最后一帧。

## 录制数据

按[实验室遥操作](#实验室遥操作)启动终端 A 和一个 Pico JSON 发布端。在 SIMPLE 环境另开终端 D 运行录制程序。录制使用 MuJoCo 的头部相机，不依赖终端 B 的 Isaac Sim 画面。

```bash
python -m simple.cli.record_jaka_zmq \
  --save-dir data/teleop_jaka_mf_zmq \
  --desc "pick up the orange cube on the conference table" \
  --frequency 30 \
  --policy-config data/jaka_mf/latest56k_pico_dr.yaml \
  --trigger pico
```

按 Pico 的 A 键开始或结束录制。省略 `--trigger` 时默认使用 `both`，也可在终端 D 按回车。

**三路 ZMQ 数据来源(全部 latest-only)**

| 流 | 端口 | 来源 | 频率 |
| --- | --- | --- | --- |
| `action` | `:28701` | pico hub(`pico_retarget_pub`)**直接订阅,不经 motion buffer** | hub `--publish_hz` |
| `state` | `:28711` | 终端 A 的 teleop | 50Hz |
| `camera` | `:28712` | 终端 A 的 teleop(head_stereo_left) | 30Hz |

录制进程按 `--frequency 30` 采样:每次取三路各自的**最新一帧**。`action` 是**参考运动**
(frozen MF 策略要跟踪的目标),不是策略输出。

保存格式(LeRobot,`state`(30) + `actions`(40) + 头图 224×224):
`<save-dir>/<run-id>/level-<dr-level>/`,PNG 字节内嵌 parquet(读数据只读它),
`videos/*.mp4` 只是浏览副本。**已录数据不会被覆盖/删除**:run-id 撞名自动加 `-2`/`-3`。

> ⚠️ 录制端是**跟随电平**的:若它启动时 pico 已经开始录制(电平已是 True),会立即开录。
> 想测"第 N 帧开启沿",要么先起录制端再起 hub,要么把 `--record-start` 调大。
> 另:`--trigger keyboard`(旧默认)完全不看 pico 开关,仅以回车触发录制。录制端直接订阅 Pico JSON，独立于遥操作进程的重置逻辑。

## Parquet 回放与校验

`record_jaka_zmq` 的原始 Parquet 每行含 40 维 `actions`，前 27 维为 MuJoCo 关节序。回放使用时间戳、关节位置和最后 7 维腰部世界位姿，重采样到 50 Hz。请勿直接传入已重排关节的训练数据。

```bash
# 指定单文件，默认循环
python scripts/replay_jaka_lab.py --parquet .test-output/jaka/demo.parquet

# 将 RUN_ID 换成录制目录名
export JAKA_DATA_DIR="data/teleop_jaka_mf_zmq/RUN_ID/level-0"
python scripts/replay_jaka_lab.py --data-dir "$JAKA_DATA_DIR" --episode 0 --once
python scripts/replay_jaka_lab.py --episode 0 --check
```

`--check` 只运行仿真。未提供路径时，脚本优先使用 `JAKA_DATA_DIR`，其次按目录名字典序选择 `data/teleop_jaka_mf/*/level-0` 的最后一组。交付复现请显式指定数据。仅检查运动学轨迹可用下列命令，此方式通过速度积分估计腰部位姿，不运行 MF 或碰撞仿真。

```bash
python scripts/replay_jaka_action_mujoco.py --parquet .test-output/jaka/demo.parquet --fps 50
```

若录制来自一段已知的长 NPZ，可对比同一参考运动。下面的例子适用于 30 Hz 录制，需要另备对应的原始 NPZ。

```bash
python scripts/verify_jaka_action_recon_error.py --data-dir "$JAKA_DATA_DIR" \
  --motion-npz data/motion/motion_mf.npz --episode 000000 --fps 30 --horizon 30
```

## NPZ 验证与模拟输入

```bash
python scripts/run_jaka_mf_npz.py --env-id simple/JakaLabTeleop-v0 \
  --motion-npz .test-output/jaka/demo.npz --steps 101 --headless
```

预期输出包括 `all finite: True` 和 `SURVIVED` 为真。直接输入 NPZ 时使用策略顺序，模拟 Pico 会按名称转换成 JAKA 顺序。以下示例可替换[实验室遥操作](#实验室遥操作)中的终端 C，适合测试冻结、恢复和录制电平。

```bash
python scripts/fake_pico_motion_pub.py --motion-npz .test-output/jaka/demo.npz \
  --live-at 50 --pause-at 200 --pause-frames 100 --record-start 100 --record-stop 400
```

`--live-at -1` 一直保持空闲姿势。`--keyboard` 下由手动按键控制录制，忽略 `--record-start` 和 `--record-stop`。

## 旧格式回放

> 仅适用于**旧 jaka-replay 格式**(含 `observation.body_poses` / `observation.scene_qpos` + mp4)。
> [录制数据](#录制数据)中的命令写的是 openhlm 格式(仅头图 + state 30 + action 40),**没有** body_poses/scene_qpos,
> 不能用此命令回放。

```bash
python -m simple.cli.replay_jaka simple/JakaTabletopPickTeleop-v0 \
  --data-dir data/jaka_teleop/jaka_tabletop_pick_teleop/level-0 \
  --save-dir data/replay_jaka --sim-mode mujoco --save-all --direct
```

常用选项包括 `--render-hz`、`--dr-level`(仅输出目录后缀)、`--num-episodes`(默认 -1 全部)、
`--policy-model` / `--policy-config`(闭环回放)、`--direct`(直放不跑策略)。

## VLA 链路测试

无需 VLA 服务器或机器人。用录制数据模拟 30 Hz 的下发节奏和周期性推理停顿，检查 `RealtimeMotionBufferVla` 的响应。使用 `motion_backend: zmq_vla` 和 `motion_zmq_connect: tcp://127.0.0.1:28701`。先关闭占用相同地址的遥操作和 Pico 进程，在发送端终端设置好 [JAKA_DATA_DIR](#parquet-回放与校验)。

### 两终端仿真测试

先在终端 A 启动接收端。

```bash
python -m simple.cli.teleop_jaka_mf simple/JakaLabTeleop-v0 \
    --headless --controller keyboard --debug-log /tmp/vla.jsonl
```

看到 `[zmq] state ... Hz` 后，在终端 C 启动模拟发送端。ZMQ PUB 不会补发订阅前的消息。若先启动发送端，加上 `--loop` 循环播放。

```bash
python scripts/test_vla_motion_stream.py --session "$JAKA_DATA_DIR" --episode 0
```

检查 `/tmp/vla.jsonl` 中的 `ref_joint`、`joint_qpos` 和 `base_pos`，对比参考动作与实际运动。

### 数据源与发送参数

- 数据源用 `--session` 或[Parquet 回放与校验](#parquet-回放与校验)中的 `JAKA_DATA_DIR` 指定
  (也可 `--parquet` 直指 episode 文件,或 `--session` 指别的目录——两种落盘布局
  `<session>/data/chunk-000/episode_*.parquet` 与
  `<session>/<run-id>/level-0/data/chunk-000/episode_*.parquet` 都能直接指)。
- 下发模式(对标 openpi-eval):`--control-hz 30`(控制拍)、
  `--open-loop-horizon 25`(每 25 拍重推理一次)、`--inference-ms 120`(该拍阻塞、
  一帧不发)、`--num-frames-to-send 2`(2 帧滑动窗口 `[i-1, i]`)。
- `--anchor-source recorded`(默认,发录制 anchor 真值,参考 === 录制轨迹)vs
  `integrated`(只用 VLA 真会输出的 `[30:33]` 积分,与真实部署逐位一致,但有
  mean 5.6cm / max 8.0cm 漂移,脚本会打印漂移量)。
- `--hold-s`(数据放完后保持末帧的秒数,默认 0;跑长实验加大)、`--connect-settle-s`
  (开流前等订阅者,默认 1s)、`--seed`、`--max-seconds`、`--bind`(默认 `tcp://*:28701`)。

### 延迟与异常场景

```bash
python scripts/test_vla_motion_stream.py --inference-ms 0            # 无停顿的理想流(基线)
python scripts/test_vla_motion_stream.py --inference-ms 400          # 停顿比 delay(120ms)还长(长停顿语义)
python scripts/test_vla_motion_stream.py --inference-ms 120 --inference-jitter-ms 60   # 推理耗时抖动
python scripts/test_vla_motion_stream.py --drop-every 10             # 每 10 条消息丢 1 条(验滑动窗抗丢帧)
python scripts/test_vla_motion_stream.py --final-stall-s 5           # VLA 服务挂掉:数据流彻底停住
python scripts/test_vla_motion_stream.py --anchor-source integrated  # 复现 openpi-eval 的积分路径 + 漂移报告
```

### 使用 OpenHLM 环境发送动作

`test_vla_motion_stream.py` 是按 openpi-eval 逻辑**复刻**的发送端。要验证**真代码**,
直接用 `docs/openhlm_vla/jaka_tabletop_env.py`,它的 `step()` 就是那条打包路径:

```python
from jaka_tabletop_env import JakaTabletopEnv
env = JakaTabletopEnv(mock=False, publish=True, control_hz=30)   # PUB :28701
env.step(actions33[i])                                            # 逐帧下发
```

(规范集的 `actions[:, 0:33]` 正好就是它要的策略序 action。2026-09-19 实测:
真 env 与复刻发送端两条路径的参考链路误差 / 闭环相关系数一致,复刻是忠实的。)

### 测试注意事项

1. **`[send]` 显示 ~27 Hz 而不是 30 Hz 是正常的**,不是丢帧:每 25 帧里有 1 拍要阻塞
   推理时间,`25 / (24×33.3ms + 120ms) ≈ 27.2 Hz`。openpi-eval 真机同样到不了 30Hz,
   这也意味着**参考被放慢约 9%** 播放。
2. **两份数据集的 `actions[0:27]` 关节序不一样**,喂参考时按 `meta/info.json` 的
   `features.actions.names` 按名字判、别按位置猜:
   - `data/simple/JakaTabletopPickTeleop-v0/level-0`(规范集,VLA 训练用)——
     **OpenPI 策略序**(手臂在前),= VLA 的输出空间;
   - `data/teleop_jaka_mf/<run>/level-0`(`record_jaka_zmq` 直出)——
     **JAKA/MuJoCo 序**(腿在前)。
   搞错不会报错,只会让参考关节整体错位、机器人直接摔。脚本启动会打印
   `[data] actions 关节序: ...`,接别的数据源先看这一行。
3. `--anchor-source integrated` 时若 episode 有全零 action 行(pico 未就绪时录到的),
   积分链会塌到零位姿 —— 建议换一集。
4. 观测流对齐:openpi-eval 侧 `main.py` 的 `jaka_state_port` / `jaka_head_image_port`
   要与 `teleop_jaka_mf.yaml` 的 `state_zmq_bind` / `camera_zmq_bind`(28711/28712)同步改。

## 辅助自检

```bash
# action_trunk_reconstruct 自检:从 action trunk 反推参考轨迹与 155 维 command
# (实测:位置误差 3e-8 m,command 误差 4e-9。⚠️ 自检里 fps 硬编码 50,录制数据是 30,套用要改)
PYTHONPATH=src python -m simple.jaka_rl.action_trunk_reconstruct
```

```bash
# 查看已录 episode 列表 / 删除 episode(delete_episodes.py)
python scripts/delete_episodes.py --help
```

## 故障排查

| 现象 | 检查项 |
|---|---|
| 场景或模型只有几百字节 | 检查是否拿到 LFS 指针，按[准备环境](#准备环境)拉取实际文件 |
| Isaac 只有静态站姿 | 确认用了实验室任务与 `--live`，两个进程在同一 Linux 用户下，发布端有动作 |
| 机器人静止，收包频率为 0 | 核对 28701、发布端状态、`--robot jaka` 和后端选择 |
| 地址已占用 | 同一端口或同一 IPC 地址只保留一个发布进程 |
| 录制无图像 | 先看 MuJoCo 的头相机和 28712 发布频率，空场景没有图像，Isaac 窗口不会替代该通道 |
| 找不到 episode | 确认路径指向包含 `data/chunk-*` 的目录，或直接传 `--parquet` |
| 出现无效腰部四元数 | 检查录制开头是否在 Pico 就绪前写入了全零动作，先核对原始数据 |

## 端口与频率

| 端口 | 协议 | 方向 | 内容 |
| --- | --- | --- | --- |
| `ipc://@simple-jaka-lab-<uid>` | ZMQ PUB/SUB | MuJoCo → Isaac Sim | 29 × 7 个 float64，最新位姿 |
| `:28701` | ZMQ PUB(JSON(pico)或二进制 v1(VLA)) | pico hub / openpi-eval → SIMPLE | 参考运动(30~50Hz) |
| `:28711` | ZMQ PUB(裸 JSON) | SIMPLE → 录制端 / openpi-eval | state(`joint_pos` 27 JAKA 序 / `body_quat_w` …),50Hz |
| `:28712` | ZMQ PUB(裸字节) | SIMPLE → 录制端 / openpi-eval | `struct.pack("iii", w,h,c)` + MuJoCo HWC uint8 RGB 头图,30Hz |
| `:5592` | ZMQ(手柄按钮) | pico hub → SIMPLE | A/B/X/Y 电平(模式切换已禁用,A 只当录制开关) |

| 频率 | 值 | 含义 |
| --- | --- | --- |
| `rl_rate` | 50 Hz | 策略控制循环(get_obs 每 tick 推进播放时钟 20ms) |
| `camera_hz` | 30 Hz | 头相机发布 |
| 录制 `--frequency` | 30 Hz | record_jaka_zmq 采样 |
| VLA 下发 | 30 Hz 名义 / ≈27.2 Hz 实际 | 30Hz 控制拍,每 25 拍 1 次 120ms 推理停顿 |

---

## 相关文档

- [代码结构、同步协议与交付清单](docs/jaka/handoff.md)
- [录制字段与坐标系](JAKA_RECORDED_DATA_REFERENCE.md)
- [训练数据格式](TRAINING_DATA_FORMAT.md)
