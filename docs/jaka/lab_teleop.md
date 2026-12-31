# JAKA Lab 在线双视角渲染

[查看器](../../scripts/view_jaka_lab.py) 订阅外部仿真状态，更新 Isaac Sim 实验室里的机器人和头部相机。C++ SDK 在独立进程运行。查看器只接收消息，关闭窗口不影响控制或录制，也不会向 SDK 发布 RGB。

## 启动

在仓库根目录使用[渲染环境](../../README.md#运行环境)。以下命令每次选一条。等待日志 `JAKA dual view ready`，无需点击 Play。

```bash
# 直接订阅 C++ SDK 的 B12 仿真状态
python scripts/view_jaka_lab.py --state-zmq-connect tcp://127.0.0.1:28731

# 订阅原有二进制世界位姿流
python scripts/view_jaka_lab.py --live

# 不接收消息，只检查静态场景和相机
python scripts/view_jaka_lab.py
```

两种在线模式均为 ZMQ SUB、空订阅前缀、`CONFLATE=1`。查看器每次刷新最多消费一条最新消息，接收慢时会跳帧。无消息时继续刷新界面，保持初始站姿或最后一帧。要逐帧生成训练图像，请用[离线导出](lab_dataset_render.md)。

## C++ SDK 状态 JSON

`--state-zmq-connect` 指向 SDK 的 **state 发布地址**。`JAKA_comparison/sim/demo/scripts/run_super_npz_demo.sh` 默认用 28731，另有配置使用 28711。以实际 `StatePublisher` 的 bind 日志为准。28721 是示例的 motion 端口，里面是参考动作，不能用作反馈。

每条消息为单帧 JSON，不附加 topic。查看器使用以下三个字段。

| SDK 字段 | 含义 | 对应录制字段 |
|---|---|---|
| `body_pos_w[0]` | `base_link` 世界位置，XYZ，米 | `raw.state.base_pos_w` |
| `sim_base_quat_wxyz` | 同一时刻的仿真基座世界四元数，wxyz | `raw.state.sim_base_quat_wxyz` |
| `joint_pos` | 27 个反馈关节角，弧度，[原始 JAKA 顺序](../../src/simple/datasets/jaka_schema.py) | `state[:27]` |

SDK 的 `body_quat_w[0]` 是 IMU 姿态，其余连杆行可能是占位值。只有 IMU 的旧流缺少仿真基座位姿，无法还原世界轨迹。查看器和离线导出复用[正向运动学](../../src/simple/jaka_lab.py)，将上述字段转换为 28 个连杆的位姿，保持 SDK 世界坐标。SDK 没有发布箱子位姿，故 `grasp_cube` 固定在 XML 的位置。

## 二进制位姿协议

`--live` 保持原接口。外部 PUB 绑定 `ipc://@simple-jaka-lab-<uid>`，其中 UID 取查看器的 `os.getuid()`。这是 Linux 抽象套接字，要求同机、相同网络命名空间及匹配的地址。该接口可传输运动中的箱子。

- 每次发送一条完整消息，无 topic、头部或分段。原生字节序，C 行优先，`float64[29, 7]`，共 **1624 字节**。
- 每行是 body 原点的世界位姿 `[x, y, z, qw, qx, qy, qz]`，位置用米，旋转用单位四元数。MuJoCo 对应 `xpos` 和 `xquat`。
- 第 0 行为 `base_link`，第 25 行为 `Right_wrist_yaw__Link`（双下划线），第 27 行为 `Neck_pitch_Link`，第 28 行为 `grasp_cube`。消息不含名称，发布端应按名称映射，不能依赖模型内部 ID。

以下命令在本地打印准确的地址和全部行序，不启动 Isaac。

```bash
python - <<'PY'
from simple.jaka_lab import ENDPOINT, body_names
print(ENDPOINT)
for i, name in enumerate(body_names()):
    print(i, name)
PY
```

## 场景、相机与回放

- 场景为米制、Z 向上。机器人位于 `/World/JakaMount/JAKA`，箱子位于 `/World/Lab/grasp_cube`。每帧直接写入各连杆世界变换，父节点应与世界对齐。编辑仅作用于临时 Stage。
- 主视口固定朝向 XML 的 `jaka_start` 和桌面。若 SDK 从世界原点附近出生，机器人可能偏离画面中心，可手动调整主视口。头部视口跟随机器人。
- `JAKA Head` 挂在 `Neck_pitch_Link` 下，局部位置为 (0.0665, 0, 0.055) 米，朝 +X，上方为 +Z。水平光圈 20、焦距 7，近远裁剪为 0.05 和 100 米，视口为 640 × 480。
- 使用 `--trajectory <poses.npz>` 可以回放离线导出的轨迹。文件包含 `names[29]`、`poses[T,29,7]` 和标量 `fps`。默认按墙钟循环，`--once` 在末帧停留。回放与两个在线入口互斥。
