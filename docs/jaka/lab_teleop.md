# JAKA Lab 双视角遥操作与迁移指南

本文面向接手 `simple/JakaLabTeleop-v0` 的工程师。先在原仓库用模拟 Pico 建立可重复的基线，再替换输入、物理引擎或渲染器。若只想给现有 MuJoCo 仿真接入新渲染器，直接看[位姿协议](#位姿协议)、[双视角渲染](#双视角渲染)和[独立验包](#独立验包)。

[启动与操作](#启动与操作) · [场景和碰撞](#场景和碰撞) · [控制循环](#控制循环) · [通信接口](#通信接口) · [录制与回放](#录制与回放) · [迁移步骤](#迁移步骤) · [验收与排障](#验收与排障)

## 系统边界

**MuJoCo 决定机器人和箱子的实际运动。Isaac Sim 读取同一份仿真结果，在实验室中从两个角度渲染。** 启用全部窗口时能看到一个 MuJoCo 调试窗口和一个带两个视口的 Isaac Sim 窗口。关闭 Isaac 窗口后控制与物理仍可运行。

```text
C  真实 Pico + 外部重定向程序，或 fake_pico_motion_pub.py
   │  TCP 28701  参考运动 JSON，目标 50 Hz ───────────────┐
   │  TCP 5592   手柄状态，可选                          │
   ▼                                                    │
A  teleop_jaka_mf                                       │
   运动缓冲 → MF ONNX → 27 个关节目标，50 Hz             │
                    ↓ 进程内共享 PD 命令                 │
   MuJoCo → 10 × 2 ms，接触、重力和关节力矩，500 Hz      │
      ├─ TCP 28711  仿真状态 JSON，50 Hz ───────────────┤
      ├─ TCP 28712  MuJoCo 头部 RGB，30 Hz ─────────────┤
      │                                                 ▼
      │                                       D  record_jaka_zmq（可选）
      │                                          30 Hz → Parquet / MP4
      └─ ZMQ IPC  29 个刚体的世界位姿，目标 50 Hz
                     ↓
B  view_jaka_lab.py --live → 写 USD 变换 → Isaac Sim 更新一帧
                                ├─ 主视口，固定第三人称
                                └─ JAKA Head，随颈部连杆运动
```

A、B、C、D 是独立进程。B 不接收 Pico 指令，不求解第二套抓取物理，也不向 A 回传图像或力。D 可以在 B 关闭时录制。所有频率都是目标值。控制循环、相机发送线程和 Isaac 视口各自运行，系统没有逐帧握手。

## 启动与操作

### 准备工作

以 Linux、Python 3.10、MuJoCo 3.3.6、ONNX Runtime 1.23.2、Isaac Sim 4.5 为复现基线。新机器先按[环境安装](../../JAKA_QUICKSTART.md#准备环境)拉取 Git LFS 实体、初始化依赖并安装环境。Isaac 图形窗口需要桌面和可用的 NVIDIA 驱动。A 和 B 默认要求同机、同 Linux 用户、同网络命名空间。

以下 SIMPLE 命令都在仓库根目录执行。每个新终端先激活环境。C 使用真实 Pico 时例外。

```bash
source .venv/bin/activate
python -c "import sys, mujoco, onnxruntime, zmq; print(sys.executable, mujoco.__version__, onnxruntime.__version__, zmq.zmq_version())"
```

首次运行生成约两秒的合成抬臂动作。无需真实设备、个人录制或外部 Pico 仓库。

```bash
python scripts/check_jaka.py --demo-dir .test-output/jaka
```

末行应为 `OK: synthetic Parquet replay with the MF policy`。保留生成的 `demo.npz` 和 `demo.parquet`。脚本拒绝覆盖同名样例，重复自检可省略 `--demo-dir`。自检检查资产、USDZ 归档、初始位姿、桌沿距离、箱子稳定性和 101 帧 MF 回放。它没有验证实际 USD 组合、GPU 成像或 IPC 连通性。

### 先单独验证显示

```bash
python scripts/view_jaka_lab.py
```

观察日志 `JAKA dual view ready`。主视口应能看见机器人、会议桌和橙色箱子，右侧为 `JAKA Head`。没有 `--live` 时只显示初始姿势。检查后关闭窗口，再按下列顺序联调。无需在 Isaac 中点击 Play。

### 终端 A 启动物理和控制

```bash
python -m simple.cli.teleop_jaka_mf simple/JakaLabTeleop-v0 \
  --controller keyboard --no-headless
```

- 等待 `[publish]` 和周期性的 `[zmq]` 状态、相机频率日志。启动时没有动作源也能检查站姿。MuJoCo 窗口默认跟踪 base，方便观察脚底、桌面接触和箱子运动。
- `--controller keyboard` 允许在没有 5592 手柄通道时运行。全身参考运动仍从 28701 接收，连接真实 Pico 也可以保持这个选项。需要手柄订阅时改用 `--controller pico`。
- 只保留 Isaac 窗口时用 `--headless` 替换 `--no-headless`。MuJoCo 头部图像仍需可用的离屏 OpenGL 上下文。这个参数只影响 A。
- 使用完整任务名。原桌面任务和空场景任务不会创建实验室 IPC 发布端。

### 终端 B 启动双视口

```bash
python scripts/view_jaka_lab.py --live
```

先显示初始化姿势，再打印 `Following MuJoCo laboratory poses`。这行只说明订阅循环已启动。是否真正收到位姿，需用动态动作或[独立验包](#独立验包)确认。B 可以晚于 A 启动，连接后从新到达的帧开始显示。

### 终端 C 二选一

**模拟 Pico** 使用 SIMPLE 环境和刚生成的 NPZ。

```bash
python scripts/fake_pico_motion_pub.py \
  --motion-npz .test-output/jaka/demo.npz --keyboard
```

在 C 按 `x` 开始或冻结，观察 MuJoCo 和 Isaac 中的左臂，按 `a` 切换录制电平，按 `q` 退出。冻结参考时物理仍推进。若要自动测试，以下命令替换上面的手动命令，帧计数参数由模拟发布端解释。

```bash
python scripts/fake_pico_motion_pub.py --motion-npz .test-output/jaka/demo.npz \
  --live-at 50 --pause-at 200 --pause-frames 100 --record-start 100 --record-stop 400
```

**真实 Pico** 先停止模拟发布端，保留 A 和 B。在外部 `sim2real-jaka` 仓库根目录激活其环境，完成设备连接与重定向准备，按操作者身高修改米数。外部仓库、设备配对和标定需另交接。

```bash
python sim2real/teleop/pico_retarget_pub.py \
  --bind 'tcp://*:28701' --publish_hz 50 --actual_human_height 1.70 --robot jaka
```

先用小幅抬臂确认左右和朝向，再向桌前移动。抓取验收时观察推箱、双臂夹持、抬离桌面和松开后落下。A 的箱子应先由接触力产生运动，B 同时跟随其位置和旋转。合成抬臂只覆盖运动传输。

### 重置与退出

- 在 A 输入 `r` 并回车，环境重建，箱子和机器人返回起点。先在 C 冻结参考，避免新帧恢复后立即动作。MuJoCo 窗口可能重开，B 无需重启。
- MuJoCo 窗口内 `7`、`8` 调整虚拟弹力带长度，`9` 切换弹力带。默认关闭，抓取验收时保持关闭。
- 默认 [teleop_jaka_mf.yaml](../../data/jaka_mf/teleop_jaka_mf.yaml) 使用 `zmq_vla`，其录制电平接口恒为 `None`。需要 Pico 停录时自动重置，先停 A，再用以下命令替代 A。临时配置保留原文件其他参数。

```bash
mkdir -p .test-output/jaka
sed 's/^motion_backend:.*/motion_backend: zmq/' data/jaka_mf/teleop_jaka_mf.yaml \
  > .test-output/jaka/pico.yaml
python -m simple.cli.teleop_jaka_mf simple/JakaLabTeleop-v0 \
  --config .test-output/jaka/pico.yaml --controller keyboard --no-headless
```

保留 `reset_on_record_end: true`。只有先观察到 True 再收到 False 才触发。D 的回车触发不改变 Pico 电平。结束时先停录并等 D 写盘，再停止 C，关闭 B，最后在 A 按 Ctrl+C。单独停止 A 时，B 会停留在末帧。

## 场景和碰撞

| 资产或对象 | 当前约定 | 迁移时核对 |
|---|---|---|
| [会议桌 XML](../../data/scenes/conference_table.xml) | `conference_table` 为静态网格组合，桌面、边条和桌体有各自 geom | 保留 body 姿态、mesh 局部偏移和 `multiccd` 标志 |
| `jaka_start` | 世界 site，位置 (0.959, −0.610, 0.649) m，机器人朝 +X | base 投影距近侧桌沿约 1 m，站稳后高度会变化 |
| `grasp_cube` | 中心 (2.064, −0.610, 0.878) m，`grasp_cube_joint` 为 freejoint | 半尺寸各 0.125 m，边长 0.25 m，质量 0.5 kg |
| 箱子接触 | `contype=1`、`conaffinity=1`、`condim=4`、摩擦参数 (1.5, 0.005, 0.0001) | 保留接触与转动自由度，夹持依靠物理接触 |
| [机器人 MJCF](../../data/robots/jaka/Khan_mini_simplified_new_bigfeet.xml) | 浮动基座，27 个受控关节 | 连同引用的网格目录迁移 |
| [实验室 USDZ](../../data/scenes/1203_Laboratory_IsaacSim.usdz) | 视觉实验室、静态会议桌和已有箱子 Prim | USDZ 其他家具没有自动生成 MuJoCo 碰撞体 |
| [机器人 USD](../../data/robots/jaka/Khan_mini_simplified/Khan_mini_simplified.usd) | 28 个可按名称直接访问的连杆 | 保留相对引用、材质、模型原点和大小写 |

**布局计算。** 世界以米为单位，Z 向上，+X 指向桌子，+Y 是机器人初始左侧。沿 base 前方在 z = 0.74 m 发射射线，近桌沿 x 约为 1.959 m。箱子靠机器人一侧 x = 2.064 − 0.125 = 1.939 m，伸出约 2 cm。箱子中心距 base 的水平距离为 1.105 m。移动机器人和箱子时先保持二者 y 一致，再检查两侧空间。移动桌子时需同步更新静态 USD 和 XML，IPC 中没有桌子行。

**组装顺序。** [Gym 注册](../../src/simple/envs/__init__.py) → [JakaSimEnv](../../src/simple/envs/jaka_sim.py) → [JakaLabTeleop](../../src/simple/tasks/jaka_lab_teleop.py) → [MuJoCo 引擎](../../src/simple/engines/mujoco.py)。

1. 任务通过 [layout()](../../src/simple/jaka_lab.py) 从 XML 读取两个 `pos`，用 site 设置机器人初始位置。实验室用该高度覆盖通用 `init_base_z`。当前读取函数不解析 site 朝向或嵌套父变换。若改初始偏航，需同时改任务初始化和静态预览。
2. `prepare_robot_mjcf()` 删除机器人自带的 −5 cm 地板，清零 `base_link` 自带平移，避免重复应用。引擎在 z = 0 创建唯一的 `ground`。
3. 引擎先组装机器人，再用 `MjSpec.attach` 附加场景，继承 XML 的 enableflags。保留这一顺序，当前 CLI 直接写 `qpos[7:34]` 设置机器人关节。把箱子 freejoint 插在机器人之前会破坏该假设。
4. CLI 写入 `DEFAULT_QPOS` 的关节段，设置 2 ms 步长并调用 `mj_forward`。箱子由场景 freejoint 初始化。静态预览单独对机器人做正向运动学，再拼接 XML 箱子中心与单位四元数。若给箱子增加初始旋转，也要修改 `initial_frame()`。

## 控制循环

[主循环](../../src/simple/cli/teleop_jaka_mf.py) 读取运行 YAML。[策略 YAML](../../data/jaka_mf/latest56k_pico_dr.yaml) 定义关节映射、观测、动作缩放和参考窗口。`policy_model` 留空时使用同名 `latest56k_pico_dr.onnx`，默认后端为 `onnx-cpu`。迁移时将模型、策略配置与机器人版本一起固定。

1. [运动缓冲](../../src/simple/jaka_rl/motion_buffer.py) 在后台接收参考帧。默认 `RealtimeMotionBufferVla` 用首字节 `{` 识别 Pico JSON，其他消息进入 VLA 二进制解码。JSON 参考按本机到达间隔建立时间轴，第一帧为零。默认间隔超过 50 ms 时将下一帧重新锚定到上一帧加约 33.3 ms。空缓冲用默认站姿，停流时播放时钟受末帧限制。
2. [状态处理](../../src/simple/jaka_rl/state_processor.py) 和 [MF 观测](../../src/simple/jaka_rl/observations/jaka_mf.py) 组合实际状态、历史与参考。窗口 `[0,1,2,3,4]` 覆盖当前及未来 80 ms，腰部锚点为 `waist_yaw_Link`。默认缓冲目标延迟为 4 × 20 + 40 = 120 ms。此数值只描述参考窗口，尚未计入设备、推理、显示和调度延迟。
3. [JakaMFAgent](../../src/simple/agents/jaka_mf_agent.py) 调用 [BasePolicy](../../src/simple/jaka_rl/base_policy.py)。按当前配置，网络动作裁剪到 [−5, 5]，乘 0.5，加默认关节角，再按受控关节索引映射。27 维网络输出、27 维目标角和 27 维实际角是三个不同的量。
4. [ActionManager](../../src/simple/jaka_rl/action_manager.py) 通过进程内命令更新 [ZMQSimBridge](../../src/simple/interfaces/zmq_bridge.py)。创建方式为 `create_without_zmq()`，这一步没有网络端口。每次 `env.step()` 中，[机器人 step()](../../src/simple/robots/jaka.py) 保持本拍目标，重复 10 次计算 PD 和 `mj_step`。
5. 每个子步按当前角度和速度计算 `τ = τ_ff + Kp·(q_cmd − q) + Kd·(dq_cmd − dq)`，按关节力矩上限裁剪后写入 `mjData.ctrl`。**当前 apply_pd() 将 Neck_yaw_joint 和 Neck_pitch_joint 的目标覆盖为默认角度**。头部画面会跟随机身，独立转头受到限制。迁移时先保持一致。
6. `env.step()` 返回后先 `lab_pub.send(mj_data)`，再调用状态与相机发布器，随后检查重置条件并按剩余时间等待。默认 50 Hz 即每拍 20 ms。主线程计算或渲染超时会降低实际频率。每拍只有一份 IPC 消息。

重置会重新编译模型。必须重新获取 `mjData`，恢复站姿并做正向运动学，调用 `agent.rebind_bridge()`、`zmq_pub.refresh()` 和 `lab_pub.refresh(robot.mjModel)`。随后更新弹力带锚点、清空参考缓冲和状态缓存、重新进入跟踪模式。复用旧指针会导致力矩写入旧模型，复用旧 body ID 会导致画面串位。

## 通信接口

所有通道使用 ZeroMQ PUB/SUB。发布者 bind，接收者 connect。以下为仓库默认值，迁移时优先核对实际加载的 YAML 和命令行。

| 地址 | 发布 → 订阅 | 内容 | 频率 |
|---|---|---|---|
| `tcp://*:28701` | C → A、D | Pico 全身参考 JSON | 示例 50 Hz |
| `tcp://*:5592` | C → A 的可选手柄控制器 | `<QBBBB`，小端纳秒时间戳和 A/B/X/Y 按钮，12 字节 | 模拟端随参考循环 |
| `ipc://@simple-jaka-lab-<uid>` | A → B | 28 个连杆和 1 个箱子的实际世界位姿 | 每个控制周期，约 50 Hz |
| `tcp://*:28711` | A → D 或 VLA 客户端 | 仿真状态 JSON | 约 50 Hz |
| `tcp://*:28712` | A → D 或 VLA 客户端 | MuJoCo 头部 RGB | 默认 30 Hz |

`*` 是监听地址。A 默认连接 `tcp://127.0.0.1:28701` 和 `tcp://127.0.0.1:5592`。当 C 在其他主机时，将 A 的 `motion_zmq_connect`、必要时的 `pico_zmq_connect` 和 D 的动作订阅地址改成 C 的可达地址。用 `python -m simple.cli.record_jaka_zmq --help` 核对录制端选项。通配监听可能允许其他机器接入，请在受控网络使用，按需限制监听接口。

### 参考与实际状态

[模拟 Pico](../../scripts/fake_pico_motion_pub.py) 是兼容发送端的可运行样例。28701 每次发送一条 UTF-8 JSON 对象，无主题前缀。自定义发布端应发送完整数组，禁用 NaN，按 [config.py](../../src/simple/jaka_rl/config.py) 的 `JOINT_NAMES`、`BODY_NAMES` 排列。输入不包含箱子。

| 字段 | 类型与单位 | 消费语义 |
|---|---|---|
| `publish_t_ns`、`smplx_t_ns` | 整数，纳秒 | 发布时钟与源动作时间；真实头显与主机时钟可能不同 |
| `paused` | 布尔值 | 发送端状态。默认 VLA 缓冲的 JSON 路径按收到的数组采样，冻结时应实际保持姿势 |
| `toggle_data_collection` | 模拟端发送单元素布尔数组 | 持续录制电平，供 D 和 `zmq` 后端使用，区别于 5592 的瞬时按钮 |
| `joint_pos` | 27 个弧度值 | 参考关节角，JAKA 顺序 |
| `body_pos_w` | 28 × 3，米 | 参考连杆世界坐标 |
| `body_quat_w` | 28 × 4，无量纲 | 参考连杆单位四元数，wxyz |

模拟发布端通过名称将 NPZ 策略顺序变为 JAKA 顺序。移植时用单关节动作验证左右肢体，不能凭数组长度判断顺序。参考坐标与实验室起点也不能直接相加后写进 USD，机器人是否完成动作取决于策略、平衡和接触。

[状态与相机发布器](../../src/simple/interfaces/jaka_zmq_pub.py) 生成另外两条独立的流。

- **28711** 含 `seq`、`publish_t_ns`（主机时间）、`smplx_t_ns`（这里为仿真时间乘 10⁹）、`paused`（当前固定为 false）、`joint_pos`、`body_pos_w`、`body_quat_w` 和完整 `qpos`。具名连杆数组仅包含机器人。完整 `qpos` 依赖模型编译布局，可能带箱子自由关节。不能把它当作 IPC 的 29 行位姿。
- **28712** 每条消息是 `struct.pack("iii", width, height, channels)` 加连续 HWC uint8 RGB。当前 Linux 环境中头部 12 字节，224 × 224 × 3 时整包 150540 字节。无 JPEG 压缩、时间戳或帧号。解码时用 `struct.calcsize("iii")` 取头长，先读宽再读高，数组重排为 `(height, width, channels)`。仿真主线程每拍渲染并更新最新图像，独立线程按 30 Hz 发送。因此降低发送频率未必能减少渲染开销。

### 位姿协议

权威实现为 [LabPublisher](../../src/simple/jaka_lab.py) 和 [follow()、apply_frame()](../../scripts/view_jaka_lab.py)。地址由 `os.getuid()` 构造，例子为 `ipc://@simple-jaka-lab-1000`。`@` 表示 Linux 抽象 Unix 域套接字，不会生成普通文件。UID 是名称的一部分，不能用来鉴权。地址没有 YAML 开关。

| 项目 | 当前实现 |
|---|---|
| 消息边界 | 每次 send 一条完整二进制消息，无 topic、头部、分段或压缩 |
| 字节布局 | NumPy 原生字节序 float64，C 行优先，29 × 7 × 8 = **1624 字节**。当前 x86-64 为小端 |
| 行内容 | `[x, y, z, qw, qx, qy, qz]`，世界坐标米和单位四元数，标量在前 |
| 索引 | 行号从 0 开始，第 i 行从偏移 `56*i` 字节开始，箱子位于 1568 至 1623 字节 |
| 来源 | 按名字解析 `model.body(name).id`，读取 `data.xpos[ids]` 和 `data.xquat[ids]`。使用 body 坐标系，不能换成惯性中心 `xipos` 或单个 geom 的位姿 |
| 时序 | 两端均启用 `ZMQ_CONFLATE=1`，订阅空前缀，B 用 `poll(0)`。只保留最新消息，接收慢时跳帧 |
| 未传输 | 无名字、版本、序号、时间戳、关节角、速度、力矩、接触点、相机图像、桌子或灯光 |

**当前行号映射** 由 `body_names() = [*BODY_NAMES, "grasp_cube"]` 产生。保留大小写和右腕名称中的双下划线。

```text
00 base_link                  14 Left_shoulder_pitch_Link
01 Left_hip_pitch_Link        15 Left_shoulder_roll_Link
02 Left_hip_roll_Link         16 Left_shoulder_yaw_Link
03 Left_hip_yaw_Link          17 Left_elbow_Link
04 Left_knee_Link             18 Left_wrist_roll_Link
05 Left_ankle_pitch_Link      19 Left_wrist_yaw_Link
06 Left_ankle_roll_Link       20 Right_shoulder_pitch_Link
07 Right_hip_pitch_Link       21 Right_shoulder_roll_Link
08 Right_hip_roll_Link        22 Right_shoulder_yaw_Link
09 Right_hip_yaw_Link         23 Right_elbow_Link
10 Right_knee_Link            24 Right_wrist_roll_Link
11 Right_ankle_pitch_Link     25 Right_wrist_yaw__Link
12 Right_ankle_roll_Link      26 Neck_yaw_Link
13 waist_yaw_Link             27 Neck_pitch_Link
28 grasp_cube
```

发送端核心为 `np.column_stack((data.xpos[ids], data.xquat[ids])).tobytes()`。接收端按固定顺序 `np.frombuffer(raw, dtype=np.float64).reshape(29, 7)`。消息没有自描述信息，交换两行也能正常解码。迁移到非 Python 语言时按每行 7 个连续 double 读取，避免结构体填充，按目标库需要转换为 xyzw。比较旋转时使用归一化四元数点积的绝对值，因为 q 和 −q 表示同一旋转。

### 独立验包

保持 A 运行，在另一个 SIMPLE 终端执行。这个只读订阅者可与 B 同时运行。无需启动 Isaac 或真实 Pico。若要观察动态变化，在采样前启动 C。以下脚本检查接收端本地名称表、消息长度、有限值和四元数，并显示抽样位置。它无法从裸字节证明发送方的名称顺序，仍需进行单侧动作和箱子测试。

```bash
python - <<'PY'
import time
import numpy as np
import zmq
from simple.jaka_lab import ENDPOINT, body_names

names = body_names()
assert len(set(names)) == 29 and names[0] == "base_link" and names[-1] == "grasp_cube"
with zmq.Context.instance().socket(zmq.SUB) as sub:
    sub.setsockopt(zmq.CONFLATE, 1)
    sub.subscribe(b"")
    sub.connect(ENDPOINT)
    print("listening", ENDPOINT)
    for i in range(101):
        if not sub.poll(3000):
            raise TimeoutError(f"no pose frame from {ENDPOINT} for 3 s")
        raw = sub.recv()
        if i == 0:
            start = time.monotonic()
        assert len(raw) == 1624, len(raw)
        f = np.frombuffer(raw, dtype=np.float64).reshape(29, 7)
        assert np.isfinite(f).all()
        np.testing.assert_allclose(np.linalg.norm(f[:, 3:], axis=1), 1, atol=1e-5)
        if i % 25 == 0:
            for row in (0, 19, 27, 28):
                print(i, names[row], f[row, :3].round(4))
    print("received Hz", round(100 / (time.monotonic() - start), 1))
PY
```

刚重置时 base 的 x、y 应接近 (0.959, −0.610)，箱子中心接近 (2.064, −0.610, 0.878)。站稳后允许高度变化。采样频率为本订阅者实际收包率，不能据此计算网络时延或判断 Isaac 的帧率。

## 双视角渲染

[view_jaka_lab.py](../../scripts/view_jaka_lab.py) 在创建 `SimulationApp` 后导入 Kit、USD 和视口 API。脚本启用图形模式，关闭多 GPU，应用窗口 1680 × 900，启动渲染尺寸 960 × 720。渲染器、采样和曝光沿用当前 Isaac 应用设置，代码没有固定 RTX 模式或输出帧率。

### Stage 与变换

1. 在临时 Stage 设置 `metersPerUnit=1`、`upAxis=Z`。将实验室引用到 `/World/Lab`，将机器人引用到 `/World/JakaMount/JAKA`。检查 `/World/Lab/Laboratory` 和机器人子节点 `Neck_pitch_Link`。这些运行时编辑不会保存到源 USDZ 或 USD。
2. `pose_ops()` 为每个 `/World/JakaMount/JAKA/<body_name>` 以及 `/World/Lab/grasp_cube` 创建矩阵变换操作。箱子是 Lab 的直接子节点。程序没有新建第二个箱子。找不到任意名称会报 `Missing USD body`。
3. `apply_frame()` 用 `Gf.Quatd(qw, qx, qy, qz)` 设置旋转，再以 `SetTranslateOnly` 写平移。所有写入放在同一个 `Sdf.ChangeBlock()` 中。网格自身相对 body 的局部偏移保留。不要把 28 个已处于世界系的位姿再次沿关节树累乘。
4. 调用 `initial_frame()` 设置初始布局，创建两个视口。实时循环每次最多读取一条最新消息，然后调用 `app.update()`。即使没有新消息也持续更新 UI，画面保留最后已应用的位姿。没有插值、超时清屏或自动回零。
5. 只有 A 求解刚体运动。不要在 B 另启会覆盖这些变换的物理驱动或关节控制器。若桌面与箱子存在固定视觉偏差，先核对静态场景配准，再检查碰撞几何。

**更换 USD 层级时必须转换坐标。** 当前矩阵操作写的是局部变换，现有资产假定父节点与世界对齐、body 原点与可写 Prim 原点一致。若新资产存在父变换、厘米单位、Y-up 或几何中心偏移，先明确世界轴和单位，再转换到目标父坐标。以下使用列向量记法，`T_A_B` 表示将 B 坐标转换到 A。

```text
T_world_visual  = T_world_body × T_body_visual
T_parent_visual = inverse(T_world_parent) × T_world_visual
```

其中 body 位姿已换到目标世界，`T_body_visual` 为需要补偿的固定安装偏移。若偏移已在子网格内，不要重复加。USD Gf 使用行向量，直接用 Gf 矩阵运算时乘法次序相反。轴变换可对平移使用 `p' = s C p + t`，当世界轴和局部轴都按同一基变换 C 重表达时旋转为 `R' = C R C⁻¹`。仅更改世界原点或朝向时改用外部刚体变换左乘。用已知点和向前单位向量验证，不能直接对四元数乘长度比例。

### 两台显示相机与录制相机

| 属性 | Isaac 主视口 | Isaac JAKA Head | MuJoCo 录制头图 |
|---|---|---|---|
| 用途 | 看全身和桌面 | 看操作者第一视角 | 28712、录制与 VLA 输入 |
| 运动 | 启动时放置，之后固定，可手动导航 | 继承 `Neck_pitch_Link` | 任务挂载于同名颈部连杆 |
| 画面 | 完整 USD 实验室 | 完整 USD 实验室，640 × 480 | MuJoCo 模型，224 × 224 RGB |
| 创建点 | `set_camera_view()` | `UsdGeom.Camera.Define()` | [jaka_vla_sensor_cfgs()](../../src/simple/tasks/jaka_vla_cameras.py) 与引擎相机构建 |

- **第三人称** 设初始 base 为 (x, y, z)，箱子中心横坐标为 cx。眼点为 `(x−0.6, y−2.25, 1.65)`，目标为 `((x+cx)/2, y, 0.78)`。当前约为 (0.359, −2.860, 1.650) 看向 (1.5115, −0.610, 0.780)。搬到新场景先检查眼点是否落入墙或家具。
- **Isaac 头部** 路径为 `/World/JakaMount/JAKA/Neck_pitch_Link/JakaHead`。颈部局部眼点 (0.0665, 0, 0.055) m，朝局部 +X，向上 +Z。USD 相机光轴为 −Z，通过 `SetLookAt(eye, eye + X, Z).GetInverse()` 获得相机局部变换。近远裁剪 0.05 和 100 m，水平光圈 20、焦距 7。右侧窗口停靠比例 0.42。只需更新第 27 行颈部，相机自动继承运动。
- **MuJoCo 头部** 任务添加 `head_stereo`，发布 `head_stereo_left`。相机配置包含相同安装偏移、110° FOV、0.05 m 基线，具体变换由引擎构建。两套相机的内参、画幅、材质和可见物体不同。用方向和相对运动验收，不应要求逐像素一致。
- 若新项目需要 Isaac RGB，需在 B 单独增加相机采集、颜色与尺寸约定、时间标记和发送端，并切换 D 的来源。当前 B 没有这条输出，不能让 A 和 B 同时绑定 28712。

## 录制与回放

### 终端 D 录制示教

保持 A 和 C 运行。等状态、图像和 Pico 参考都有效后，在单独的 SIMPLE 终端执行。

```bash
python -m simple.cli.record_jaka_zmq \
  --save-dir data/teleop_jaka_mf_zmq \
  --desc "pick up the orange cube on the conference table" \
  --frequency 30 --policy-config data/jaka_mf/latest56k_pico_dr.yaml \
  --trigger pico
```

真实 Pico 按 A 或模拟端按 `a` 开始，再按一次结束。若启动时电平已经为 True，D 会直接开始。改成 `--trigger keyboard` 后在 D 回车切换。跨机器时分别指定 `--motion-zmq-connect`（C 的 28701）、`--state-zmq-connect` 和 `--camera-zmq-connect`（A 的 28711 和 28712）。

[录制器](../../src/simple/cli/record_jaka_zmq.py) 以 30 Hz 取三路各自的最新帧。动作来自 C 的参考，状态来自 A 的物理结果。两者存在缓冲和跟踪延迟，三路没有硬件同步。默认输出到 `data/teleop_jaka_mf_zmq/<run-id>/level-0/`，含 30 维状态、40 维动作和 MuJoCo 头图，字段见[数据参考](../../JAKA_RECORDED_DATA_REFERENCE.md)。D 不订阅实验室 IPC。

### 从 Parquet 重新仿真

先退出实时实验，以下命令独立运行。第一条只跑 MF 和 MuJoCo，第二条再启动双视口，第三条用实际录制替换样例。

```bash
python scripts/replay_jaka_lab.py --parquet .test-output/jaka/demo.parquet --check
python scripts/replay_jaka_lab.py --parquet .test-output/jaka/demo.parquet --once

# 将 RUN_ID 替换为实际目录名
python scripts/replay_jaka_lab.py \
  --data-dir data/teleop_jaka_mf_zmq/RUN_ID/level-0 --episode 0 --once
```

[回放脚本](../../scripts/replay_jaka_lab.py) 要求原始 `actions[T,40]` 与严格递增的秒级 `timestamp`。前 27 维按 JAKA 顺序映射为策略关节序，`[33:36]` 是腰部位置，`[36:40]` 是 wxyz。去除初始水平平移和航向后，关节与位置线性插值、旋转用 SLERP，重采样至 50 Hz。脚本先跑完整物理轨迹，再将临时 `poses.npz` 交给 B 的 `--trajectory` 模式。默认循环，`--once` 停在末帧。`--trajectory` 与 `--live` 互斥。

**复现动作与复现画面的区别。** Parquet 没有逐帧箱子位姿。重新运行策略和接触求解时箱子可能滑向不同方向。需要复现某次抓取画面时，应另外在 A 每次物理步组结束时保存与 IPC 相同的位姿数组，并记录仿真时间、控制帧号和重置边界。当前实时入口没有自动保存这条轨迹。B 的回放格式为 `names[29]` 字符串、`poses[T,29,7]` 和标量 `fps`，按名称重排，按单调时钟选帧。变频记录应先按时间重采样。模拟 Pico 的 `demo.npz` 使用运动参考格式，不能传给 `--trajectory`。

## 迁移步骤

### 推荐顺序与最小依赖

| 阶段 | 保留的基准 | 需要迁移或替换的内容 | 通过条件 |
|---|---|---|---|
| 1. 固定基线 | 原仓库和合成样例 | 记录提交、未提交修改、依赖版本、模型及场景校验值 | 离线自检通过，原版能显示两个视口 |
| 2. 单测渲染 | 固定初始位姿 | USD 引用、Prim 映射、父子变换和相机 | 静态机器人不散架，脚底、箱子和桌面与原图一致 |
| 3. 接入传输 | 原版 A 和模拟 C | 新订阅器或新的进程间传输 | 验包通过，抬左臂时正确一侧移动，暂停和恢复正常 |
| 4. 替换物理端 | 原版 B 和同一参考 | 模型装配、控制步长、PD、碰撞、位姿导出、重置 | 无人输入能站立，箱子稳定，重置后仍能动作 |
| 5. 接入设备 | 已验证的 A、B | 真实 Pico 重定向、身高、动作顺序、录制触发 | 行走、转身、推箱、抓放和录制分别通过 |

若只替换 B，不需要移植 MF、PD 或机器人碰撞模型来计算运动。当前查看器的 `initial_frame()` 仍依赖 MuJoCo 和 MJCF。要在没有 MuJoCo 的渲染机上运行，可以在源机器导出下方静态样本，目标端读取初始数组或等待首个完整包。另需移除对 `simple.jaka_lab.initial_frame` 的运行时依赖。

```bash
mkdir -p .test-output/jaka
python - <<'PY'
import numpy as np
from simple.jaka_lab import initial_frame
names, frame = initial_frame()
np.savez(".test-output/jaka/lab_static.npz", names=np.asarray(names),
         poses=frame[None, :, :], fps=50.0)
PY
python scripts/view_jaka_lab.py --trajectory .test-output/jaka/lab_static.npz --once
```

若只替换 A，保留 B 的名称和 29 行顺序。新引擎每 20 ms 导出一次实际 body 世界位姿。若引擎只给关节角，必须先做正向运动学，并单独读取箱子自由刚体。保持世界单位、关节轴、质心与连杆坐标系、初始朝向、接触参数和执行器限幅一致。逐关节比较站姿、单臂运动和接触前后的偏差。

### 跨主机或容器

默认 IPC 不能跨主机。不同网络命名空间的容器即使用相同 UID 也可能互不可见。若仅 Pico 在另一台机器，优先保持 A、B 同机，只修改 TCP 订阅地址。

A 和 B 必须拆开时，在 [jaka_lab.py](../../src/simple/jaka_lab.py) 的发布端和 [view_jaka_lab.py](../../scripts/view_jaka_lab.py) 的订阅端分开配置 bind 与 connect。以下为迁移设计示例，当前代码没有对应命令行参数。

```text
A bind     tcp://<A 的受控网卡地址>:28713
B connect  tcp://<B 能访问的 A 地址>:28713
```

- 28713 仅为示例，先确认未占用。保留单消息、最新帧和非阻塞轮询，约 81.2 kB/s 的有效载荷不含传输开销。跨架构时显式约定小端 float64，同步更新两端。
- 先保持原始 1624 字节兼容。要增加时间戳、序号、版本号或第二个道具，应另设版本化接口并更新两端校验。不要直接在原帧前加头或拆成 multipart。现有 B 使用固定 reshape，CONFLATE 不适合多段消息。
- 对实时性有要求时分别记录 A 的仿真时间、发送时刻、B 的收包和显示时刻。跨机先同步时钟，按序号检查跳帧。当前协议只能测本地到达间隔，无法还原精确端到端延迟。
- 多实例运行时同时隔离 IPC 名称和所有会 bind 的 TCP 地址。单独修改 28701 无法避免 28711、28712、5592 或实验室 IPC 冲突。

### 更换房间或增加道具

1. 确立米制、Z-up、地面原点和机器人前向。用桌角、地面和桌面高度检查两套资产是否配准。静态模型分别导入 MJCF 与 USD，只在显示层出现的物体不会阻挡机器人。
2. 每个新增可动物体需要 MuJoCo body、关节、质量与碰撞 geom，以及独立可写的 USD Prim。维护有序的 body 名与 Prim 路径映射。当前 `pose_ops()` 只对 `grasp_cube` 做了特殊处理。
3. 同步更新 `body_names()`、`initial_frame()`、发布端 ID、订阅端矩阵操作、离线轨迹和自检。若变为 N 个刚体，每帧长度为 `N × 7 × 8`。保持原 28 个机器人行与策略数据一致，不要把道具塞进 Pico 的 28 个参考连杆。
4. 改变机器人起点、桌距或箱子尺寸后，更新 [check_jaka.py](../../scripts/check_jaka.py) 中的射线、尺寸和稳定性基准。改动静态布局也要复查主视口的眼点和头部遮挡。

## 验收与排障

按下表顺序验收。故障出现时先定位最早失败的阶段，再检查下游。

| 现象或检查点 | 判断与处理 |
|---|---|
| 模型或场景无法打开 | 检查 LFS 实体、相对引用、仓库根目录、Python 环境。USDZ 归档通过仍需在 Isaac 检查 Prim 和材质 |
| A 中机器人不动 | 检查 C 是否处于 live、28701 收包及 JSON 形状。模拟端按 `x`。检查 YAML 路径，配置文件缺失时 CLI 会回退到内置默认值 |
| A 动而独立验包超时 | 检查任务是否为 `JakaLabTeleop-v0`、UID 和容器网络命名空间。确认 A 未在绑定端口时退出 |
| 验包通过而 B 静止 | 核对 `--live`、B 的 ENDPOINT、是否持续调用 `app.update()`。观察验包中的左腕是否也在变 |
| 右腕缺失或左右颠倒 | 检查 `Right_wrist_yaw__Link` 的拼写、BODY_NAMES 和 NPZ_BODY_NAMES 的排列差异 |
| 连杆错位、旋转异常、模型变大 | 检查 float64、行优先、wxyz、单位、父变换和 body 原点。先用静态样本排除网络影响 |
| 脚穿地、箱子看似悬空 | 先看 A 的真实接触和 XML 高度；若只有 B 异常，检查 USD 桌面配准和父节点比例。避免用全局抬高机器人掩盖场景错位 |
| 头图不转或黑屏 | 先区分 B 的右视口和 D 的 28712。查看 `Neck_pitch_Link`、锁颈目标、光轴和近裁剪。D 无图时检查 MuJoCo OpenGL、相机名及 camera Hz |
| 画面卡顿或延迟 | 对比 A 控制频率、验包频率与 B 视口帧率。关闭 B 对比 A 的负载。B 慢时允许跳帧，不能据此判断物理丢步 |
| 停录后未重置 | 查 A 是否使用 `zmq`、`reset_on_record_end` 及 True → False 电平。先用 A 的 `r` 加回车单独验证重置 |
| 重置后机器人失力或箱子串位 | 检查新模型的 PD 重绑定、发布器 ID 和旧 motion buffer 是否清空 |
| 回放时抓取轨迹不同 | 确认原始关节序、时间戳和腰部姿态。Parquet 重新求解接触；精确视觉复现需要另存位姿轨迹 |

建议交接时附上同一版本的静态双视口截图、左臂动作、真实抓放及重置短片、验包输出、实际运行命令和下面的版本信息。模型文件应交付已展开的实体或可访问的 LFS 远端。仓库既有交付注意事项见[维护清单](handoff.md)。

```bash
git rev-parse HEAD
git status --short -uall
git lfs ls-files
sha256sum data/scenes/conference_table.xml data/scenes/1203_Laboratory_IsaacSim.usdz \
  data/jaka_mf/teleop_jaka_mf.yaml data/jaka_mf/latest56k_pico_dr.yaml \
  data/jaka_mf/latest56k_pico_dr.onnx
```

基于实测 base 位姿离线生成训练图像和数据集，见 [Isaac Sim 头图与 LeRobot 导出](lab_dataset_render.md)。
