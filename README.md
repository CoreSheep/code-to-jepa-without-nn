# Code to JEPA on Apple Silicon

在本机运行 6 个桌面操作任务、2 个 Gymnasium MuJoCo 控制任务和 1 个 Atari 接球实验。控制器使用几何、规则、解析逆运动学和经典反馈控制。**项目不使用神经网络、反向传播或梯度下降**，无需训练数据、模型权重或云服务。JEPA 在这里指四个字母的排列任务。

## 在 Mac 上运行

在 M4 Pro、原生 arm64 Python 3.12、MuJoCo 3.4.0 上测试。准备 Git、Xcode Command Line Tools、uv 和 FFmpeg。初次安装会联网获取依赖与模型，之后运行和渲染均可离线完成。

```bash
git clone --branch codex/m4-metal-heuristics git@github.com:CoreSheep/code-to-jepa-without-nn.git
cd code-to-jepa-without-nn
./setup.sh
./run.sh penspin --studio
./run.sh all
```

已有本机环境可直接进入项目根目录执行 `./run.sh`。输出按任务、随机种子和运行时间分别保存在 `output/`，不覆盖之前的结果。用 `--seed 2026` 切换种子，默认种子为 40100。

| 命令 | 用途 |
| --- | --- |
| `./run.sh airpods --studio` | 重新计算轨迹，在 Metal 窗口循环播放。拖动旋转，滚动缩放，空格暂停，左右箭头逐帧，R 复位，Esc 关闭 |
| `./run.sh tracking --reactive --studio` | 用 RGB 画面判断 J 的移动与停顿，观看机械臂四次重新抓取 |
| `./run.sh jepa --show` | 在 MuJoCo 原生窗口查看实时物理过程与简化场景 |
| `./run.sh penspin --video --speed 1` | 导出转笔原速录像 |
| `./run.sh robots --video` | 导出六项操作的分段录像和总片 |
| `./run.sh control` | 运行两项 Gymnasium MuJoCo 控制实验和 Atari 接球 |
| `./run.sh all --video` | 导出所有九项的 3840 × 2160、60 fps HEVC 文件 |
| `./run.sh all --video --hd` | 快速检查 1920 × 1080、60 fps 输出 |

`--video` 默认对转笔和触点用 1 倍速，其余用 4 倍速。可统一指定 `--speed 1`、`2` 或 `4`。`--studio` 默认按原速播放本次计算的轨迹，关闭窗口后结束当前任务。高清导出的帧率不代表实时渲染帧率。每段末尾短暂停留，组任务通过 FFmpeg 无损拼接。

## 控制方法与判定

| 任务 | 控制输入及方法 | 通过条件摘要 |
| --- | --- | --- |
| `jepa` | 双 PiPER，RGB 颜色阈值、标定投影、解析逆解 | 抬起四个字母，按 JEPA 顺序落位 |
| `tracking` | 双 PiPER，在指定时间看图，定位蓝色 J 并重新抓取 | 四次外力干扰后分别恢复 |
| `cube` | 双 PiPER，图像定位与预先设计的关节路点 | 抬起并双臂接触，转动一层 90° 后放下 |
| `marker` | 双 PiPER，按颜色找笔、逆解与夹具轨迹 | 两支笔均进入直立杯口 |
| `airpods` | Luna V3，图像质心修正右手抓取，左手合盖 | 耳机入槽、朝向正确且盒盖闭合 |
| `penspin` | 三指机械手，解析双连杆逆解、滚动指腹与接触摩擦 | 笔心绕拇指和笔杆转向均达 360° ±8°，并检查接触与漂移 |
| `pendulum` | InvertedPendulum-v5，解析线性化、矩阵指数、离散 Riccati 方程和 LQR 反馈 | 未提前终止并保持 1,000 步 |
| `reacher` | Reacher-v5，双连杆解析逆解、关节误差与速度反馈 | 最后五步的末端误差均不超过 10 mm |
| `atari` | ALE/Breakout-v5，RGB 定位，按速度和反弹位置移动球拍 | 最多 1,800 步，至少观察到一次有效回球，同时报告真实游戏得分、剩余生命和步数 |

Atari 使用 [ALE 标准环境](https://ale.farama.org/environments/breakout/)，把 frameskip 设为 1，便于逐帧定位。控制器不读取游戏内存。显示的是根据屏幕观测重建的球和球拍位置，球离开追踪区时隐藏。该视图不参与游戏物理计算。回球次数按接球区附近球速翻转估算，和游戏积分是两个指标。

转笔时笔是自由刚体，初始已放在指间。两个活动指和带电机的拇指滚动接触面共同驱动笔。它是专用三指结构，与人的五指解剖结构有差异。仿真每 0.5 ms 处理一次接触，每 20 ms 记录一次姿态和接触。没有焊接笔杆或直接设置运动中的笔位姿。

### 视觉触发的干扰恢复

`./run.sh tracking --reactive` 保留上游的四次抓放动作，改用视觉反馈决定何时开始每一次抓取。等待期间每 100 ms 读取一张头部相机的 RGB 图像。首次以起始蓝色像素质心为参照，之后以目标位置的标定质心作参照。位移至少 25 mm 且连续五帧中各次质心与末次相差均小于 0.5 mm 时，使用最新图像计算抓点。蓝色像素不足会清空静止计数。该策略仍假定固定相机、蓝色 J 和四次干扰，抓取期间按已算出的轨迹执行。

`results.jsonl` 中的 `rgb_times`、`trigger_s` 和 `cycles` 分别记录观察时刻、出手时刻和四个检查点的结果。运行 `./run.sh all --reactive --video` 可以在合辑中采用这套策略。省略 `--reactive` 可对照原来按固定时间观察的版本。

## 画面与物理

- `lab.py` 调度任务、记录实际姿态、用 MuJoCo 的关节空间插值为 60 fps。日志 `results.jsonl` 中每行一个任务，`pass_trial` 表示是否通过，`end` 给出度量。
- `studio/geometry.py` 根据机器人刚体坐标组装展示网格。耳机盒有圆角壳、左右凹槽、铰链、指示灯、耳塞、柄和传感器。其余场景增加木纹、分色机械臂、立体字母、魔方贴片和杯身细节。
- `studio/lab.metal` 和 `studio/metal.mm` 负责阴影、环境遮蔽、材质高光和本机硬件编码。观看相机与控制相机独立。升级的展示模型不会改变原来的碰撞几何、物体质量或输入策略的图像。
- MuJoCo 采用 Newton 求解器计算接触和约束力。LQR 直接求解矩阵方程。两者都不使用可训练网络或通过损失函数更新参数的过程。

## 本地验证

完成包含 Luna 的安装后，在根目录执行以下命令。

```bash
.venv/bin/python -m unittest discover -s tests -v
./run.sh all --seed 2026
```

测试会实际运行九个任务，检查控制器直接导入的库、MuJoCo 求解器、四次视觉恢复、姿态插值以及 4K HEVC 文件的帧率和尺寸。负对照固定指关节指令，验证自由笔杆无法自行转圈。依赖检查用于提示代码评审，手写算法仍需阅读源代码确认。控制入口在 `sim/policy.py`、`tracking.py`、`penspin.py` 和 `control.py`。

## 来源与复现边界

前五项使用 [intact-zero-5kb 的固定版本](https://github.com/ZhiyaoWen999/intact-zero-5kb/tree/4a611fdd5a1fe1f1a2d8d29bc0f31a300db659f5) 的独立场景、策略和判据，任务来自 [INTACT-Zero 演示](https://roboparty.github.io/INTACT-Zero/)。[code2policy](https://github.com/chingswy/code2policy) 只作为另一种字母规划方法的参考。未确认 LIGHT 所使用的引擎。原始四项操作在开始时看一次图，扰动测试使用预设时序。随机种子仅在初始位置附近产生每轴最多 ±12 mm 的扰动，无法从少量种子推断任意布局或真机成功率。

模型来自 [PiPER](https://github.com/google-deepmind/mujoco_menagerie/tree/main/agilex_piper) 和 [Gento Luna V3](https://docs.gentorobotics.ai/resources/downloads/)。仓库不包含厂商模型、ROM、录像或上游仓库副本。安装时会从公开来源获取所需文件。Luna 型号为 V3.0 M6S Lite 615 D405GA Gripper。如厂商下载暂不可用，可先运行 `./setup.sh --no-luna`，除 `airpods` 外的任务可逐个运行。将对应原包放在 `assets/luna.rar` 后重新执行 `./setup.sh` 即可完成校验与转换。
