# JAKA Lab 资产

| 文件或目录 | 用途 |
|---|---|
| `scenes/1203_Laboratory_IsaacSim.usdz` | 实验室、会议桌和箱子的 USD 场景 |
| `scenes/conference_table.xml` | 读取 `jaka_start` 和 `grasp_cube` 的初始位置 |
| `robots/jaka/Khan_mini_simplified/*.usd` 及其 `configuration/` | 机器人主 USD 和三个引用层 |
| `robots/jaka/Khan_mini_simplified_new_bigfeet.xml` 及同级 `meshes/` | 将基座位姿和 27 个关节角转换为 28 个连杆的世界位姿 |

USD 和 USDZ 由 Git LFS 管理。复制到渲染机时保留相对目录结构，并确认复制的是资产实体。录制与导出目录由命令行指定，不随仓库分发。
