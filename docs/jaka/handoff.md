# JAKA 维护与交付清单

[安装与操作指南](../../JAKA_QUICKSTART.md) · [数据参考](../../JAKA_RECORDED_DATA_REFERENCE.md)

[Lab 双视角遥操作与迁移指南](lab_teleop.md) 包含分终端启动命令、物理和渲染流程、位姿协议、验包脚本与跨主机迁移步骤。

## 代码入口

| 维护内容 | 入口及职责 |
|---|---|
| 任务注册与场景 | [Gym 注册](../../src/simple/envs/__init__.py)、[实验室任务](../../src/simple/tasks/jaka_lab_teleop.py)、[通用 MuJoCo 组装](../../src/simple/engines/mujoco.py) |
| 机器人与物理 | [JAKA 机器人](../../src/simple/robots/jaka.py) 读取状态、执行子步，[PD 桥](../../src/simple/interfaces/zmq_bridge.py) 计算关节力矩 |
| 遥操作 | [主循环](../../src/simple/cli/teleop_jaka_mf.py) 创建环境、重置及发布，[Agent](../../src/simple/agents/jaka_mf_agent.py) 连接策略和机器人 |
| MF 策略 | [BasePolicy](../../src/simple/jaka_rl/base_policy.py)、[状态处理](../../src/simple/jaka_rl/state_processor.py)、[运动缓冲](../../src/simple/jaka_rl/motion_buffer.py)、[观测构建](../../src/simple/jaka_rl/observations/jaka_mf.py)、[动作管理](../../src/simple/jaka_rl/action_manager.py) |
| 实验室同步 | [共享位姿与发布](../../src/simple/jaka_lab.py)、[Isaac 双视口](../../scripts/view_jaka_lab.py)、[动作闭环回放](../../scripts/replay_jaka_lab.py) |
| 录制 | [状态与相机发布](../../src/simple/interfaces/jaka_zmq_pub.py)、[独立录制端](../../src/simple/cli/record_jaka_zmq.py)、[字段定义](../../src/simple/datasets/jaka_lerobot.py) |
| 联调 | [离线自检](../../scripts/check_jaka.py)、[模拟 Pico](../../scripts/fake_pico_motion_pub.py)、[VLA 消息测试](../../scripts/test_vla_motion_stream.py)、[NPZ 跟踪](../../scripts/run_jaka_mf_npz.py) |

## 运行时数据流

```text
Pico JSON / VLA binary → ZMQ TCP 28701 → MF ONNX (50 Hz)
                                            ↓ 27 joint targets
                                     MuJoCo PD (500 Hz)
                                      ├─ TCP 28711 → state
                                      ├─ TCP 28712 → MuJoCo RGB
                                      └─ IPC → Isaac Sim RTX
```

- [运行配置](../../data/jaka_mf/teleop_jaka_mf.yaml) 选择后端、频率和端口。[策略配置](../../data/jaka_mf/latest56k_pico_dr.yaml) 定义关节顺序、未来窗口和腰部锚点。MF 每次推理使用 5 帧参考及历史状态，输出 27 维关节目标。每个控制周期执行 10 个 2 ms 物理步。
- 只有实验室任务启动 `LabPublisher`。发送端在 `env.step()` 后通过 `ipc://@simple-jaka-lab-<uid>` 发布一条裸字节消息。同机同用户只运行一个此类发布端。
- 消息是 C 顺序 `float64[29,7]`，共 1624 字节。前 28 行遵循 [BODY_NAMES](../../src/simple/jaka_rl/config.py)，最后一行是 `grasp_cube`。每行依次为世界坐标 `x,y,z,qw,qx,qy,qz`，位置单位米。没有帧号、时间戳、关节力矩或图像。两端都启用 `CONFLATE`，落后时读取最新帧。
- Isaac 直接写入各连杆和箱子的 USD 变换，头部相机挂在 `Neck_pitch_Link`。MuJoCo 是运动来源，桌子保持静态。第三人称和头部 RTX 图像没有回传到录制程序。
- 录制进程分别取 28701、28711、28712 的最新样本。40 维参考动作没有箱子轨迹。实验室回放重新运行物理和 MF，箱子轨迹可能与原操作不同。

## 场景约定

| 对象 | 位置或约定 |
|---|---|
| 机器人 | `jaka_start` 位于 (0.959, -0.610, 0.649)，朝 +X，离近侧桌沿约 1 m |
| 箱子 | `grasp_cube` 位于 (2.064, -0.610, 0.878)，边长 0.25 m，质量 0.5 kg |
| 桌子 | USD 中为 `/World/Laboratory/LAB_018`，XML 中为 `conference_table` |
| 坐标 | 米制，Z 向上。实验室统一用 z=0 的地面，移除机器人 XML 自带的低位地面。 |

[会议桌 XML](../../data/scenes/conference_table.xml) 是两个脚本的初始位置来源。单独打开 USDZ 时使用包内的 `/World/jaka_start` 标记和 `/World/grasp_cube`。机器人由查看器引用独立 USD。改布局时同步更新两个文件，并检查桌沿、箱底接触、通道和相机画面。若调整站位或尺寸，同时更新自检的预期值。

## 交付前核对

1. 用 `git status --short -uall` 确认新增脚本、任务注册、场景和文档都进入待交付变更。已跟踪的机器人及 ONNX 也要检查 LFS 对象。提交前核对 `git diff --cached --stat`，仅交付经过确认的文件。
2. 执行下方命令。提交后的 `git lfs ls-files` 应包含实验室 USDZ、机器人 USD 和 ONNX。交付 Git 历史时还要保证接收方能拉取对应的 LFS 内容。离线分发应复制已展开的资产和需要的第三方源码，单独导出 Git 补丁不会带上 LFS 实体。
3. 排除 `.venv`、本机凭据、`*.bak`、个人录制、推理日志和临时缓存。外部 Pico 仓库、真实录制、HSSD、Objaverse 和 `data/motion/motion_mf.npz` 均需按使用场景另行准备。实验室自检与合成示例不需要这些数据。
4. 绕开 `for_reconstruct/Teleopit` 和 `for_reconstruct/lerobot-teleopit` 两个历史 gitlink。当前 `.gitmodules` 缺少这两项的 URL，递归初始化整个仓库可能失败。JAKA 的初始化命令见快速开始。
5. 在接收环境复跑离线检查和模拟 Pico 测试。确认 Ctrl+C 能结束进程、手动重置后箱子回到起点、头部画面随机器人转动。用真实设备另验抓取和录制。记录使用的提交、显卡、配置及数据版本。

```bash
git check-attr filter -- data/scenes/1203_Laboratory_IsaacSim.usdz data/jaka_mf/latest56k_pico_dr.onnx
git lfs ls-files
git diff --check
python scripts/check_jaka.py
```

自检检查 USDZ 的包结构和 CRC，MuJoCo 负责布局与动态接触测试。自检不会打开 RTX 窗口或连接外部设备。
