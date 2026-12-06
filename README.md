# DAS MCAP → LeRobot

将 DAS Gripper 双手融合 MCAP 转换为 LeRobot 数据集，支持批量转换、追加和断点恢复。默认输出 v3.0、30 FPS，每个 MCAP 对应一个 episode。

## 安装

Linux，Python 3.10–3.12，推荐 3.11。在项目目录执行：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
```

## 使用

输入目录只放已经完成双手融合和时钟同步的 MCAP。读取 DAS Protobuf 位姿、夹爪宽度和 H264 视频，默认 robot0 为左手、robot1 为右手。

**首次转换**：输出目录必须不存在，同一批数据使用同一个任务描述。

```bash
./run.sh convert ./recordings \
  -o ./datasets/task1 --task '双爪抓起积木并放入篮子'
```

**补充数据**：把新增 MCAP 放进输入目录，再执行：

```bash
./run.sh append ./recordings -o ./datasets/task1
```

自动跳过已导入文件，仅转换新增数据，沿用原配置并更新编号和统计。输入也可以是单个 MCAP 或多个文件路径。

**验证输出**：

```bash
./run.sh validate ./datasets/task1
```

中断后，原转换或追加命令加 `--resume`，保持输入、参数和代码一致。追加期间先关闭读取目标数据集的程序。

常用选项：

| 参数 | 用途 |
| --- | --- |
| `--recursive` | 包含输入子目录 |
| `--fps 30` | 指定转换帧率 |
| `--no-images` | 仅导出轨迹 |
| `--format v2.1` | 输出旧版格式 |
| `--left-prefix robot1 --right-prefix robot0` | 交换左右手 |

追加命令自动沿用原数据集的转换参数。查看其他选项用 `./run.sh convert --help`；检查输入可用 `./run.sh check ./recordings --task '任务描述'`。

## 输出

```text
dataset/
├── data/                   # 双手状态、动作、相对时间戳
├── videos/                 # 两路同步视频
├── meta/                   # 字段、任务、episode 索引和统计
├── provenance/             # 逐帧时间对齐记录
└── conversion_report.json  # 转换参数、来源和文件校验
```

- `observation.state` 和 `action` 均为 16 维：先左手、后右手，每手为 `[x,y,z,qx,qy,qz,qw,夹爪宽度]`。位置和宽度单位为米，四元数顺序为 xyzw。
- 保留输入融合坐标系；默认 `action[t] = state[t+1]`，末帧重复。action 表示示教轨迹目标，不是关节控制指令。
- 按固定帧率对齐，位置和宽度线性插值、旋转 SLERP、视频最近邻选帧后重编码。`timestamp` 是相对秒数，绝对采样时间另存于 `provenance/`；不会无损保留 MCAP 的全部消息和原始采样点。
- 保留 `provenance/` 和转换报告，工具的校验、追加和恢复需要它们；官方训练加载器不需要这两项。

可加 `--official` 使用已安装的官方加载器验证。v3.0 已测试 LeRobot 0.4.4；v2.1 已测试 LeRobot 0.3.3 + datasets 3.6.0。转换本身不依赖 LeRobot 或 PyTorch。

## 测试

```bash
.venv/bin/python -m unittest discover -s tests -v
```

MIT 许可。上游代码归属见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
