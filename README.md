# JAKA Lab 渲染

`jaka` 分支用于 Khan Mini 的 Isaac Sim 渲染。外部 C++ SDK 负责遥操作、策略推理与 MuJoCo 仿真。这里的 MuJoCo 只根据反馈计算连杆世界位姿，不执行控制或物理步进。

| 用途 | 入口 | 输入与输出 |
|---|---|---|
| [离线生成训练数据](docs/jaka/lab_dataset_render.md) | `scripts/render_jaka_lab_lerobot.py` | B12 原始 JSON 和占位 MP4 → Isaac 头图、回放轨迹、LeRobot v2.1 |
| [在线双视角查看](docs/jaka/lab_teleop.md) | `scripts/view_jaka_lab.py` | 订阅 SDK 状态或已有的 29 行位姿流，也可以播放离线导出的轨迹 |

## 运行环境

从仓库根目录运行。已有可用的 Python 3.10、Isaac Sim 4.5 环境时，可以直接激活并将本分支的 `src` 放到模块搜索路径最前面。

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

新机器使用 Linux x86-64、NVIDIA GPU 和可用的 RTX 驱动。在线查看还需要桌面。检查 [Git LFS 资产](data/README.md) 已完整下载。项目不依赖 Git 子模块。

```bash
git lfs pull --include="data/robots/jaka/**,data/scenes/*.usdz"
uv sync --locked --all-extras
source .venv/bin/activate
```

仅查看时可用 `uv sync --locked --extra isaac`。离线导出还需要 `lerobot` 依赖组，锁定的 LeRobot Python 包为 0.3.3，写出的数据格式为 v2.1。同步依赖建议使用独立环境，以免移除已有环境中额外安装的包。

## 不启动 Isaac 的回归测试

```bash
python -m unittest discover -s tests -v
```

测试用实际机器人 MJCF 检查正向运动学，在临时 IPC 和本地 TCP 地址验证 ZMQ 收包。安装 LeRobot 后还会以两帧合成 RGB 代替 Isaac 采集，验证 MP4 编码、Parquet 导出和复检。测试不会接入运行中的 SDK。
