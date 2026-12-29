# Code to JEPA on Apple Silicon

主片包含 01–06 六项机械操作和 07 Atari 打砖块。控制器使用几何、规则、解析逆运动学和经典反馈控制。**项目不使用神经网络、反向传播或梯度下降**，无需训练数据、模型权重或云服务。JEPA 在这里指四个字母的排列任务。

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
| `./run.sh atari --studio` | 观察 07 的接球、击碎砖块和留下的缺口 |
| `./run.sh all --video` | 导出七项主片和分段录像，3840 × 2160、60 fps HEVC，主片带英文章节 |
| `./run.sh all --video --hd` | 快速检查 1920 × 1080、60 fps 输出 |

### 导出七项英文主片

```bash
./run.sh all --seed 40100 --reactive --video
./run.sh all --seed 40100 --reactive --trials 10 --spin-trials 100
```

- `--trials N` 按连续种子实测 N 轮，`--spin-trials` 可单独指定转笔轮数。第一条命令导出视频，第二条单独执行批量测试。两种模式也可同时使用，视频固定展示首轮，统计涵盖全部轮次。任何一轮失败都会令命令最终返回非零退出码。
- `simulation.mp4` 按 01–07 分章。画面左上角为编号和英文任务名，左下角标注 `No neural networks / No gradient descent`，右下角仅显示回放倍速。测试统计保留在日志中。默认 01–05 使用 4 倍速，06 使用 0.25 倍慢放，07 使用 2 倍速。可指定 `--speed` 为 0.25、0.5、1、2 或 4。每段末尾短暂停留，拼接时直接复制视频流。
- `--studio` 默认对转笔使用 0.25 倍慢放，其余任务按原速回放。关闭窗口后结束当前任务。高清导出的帧率不代表实时渲染帧率。MuJoCo 原生窗口使用英文任务名。
- `trials.jsonl` 每行保存一个种子的原始结果，`pass_trial` 是该次判定。`results.jsonl` 每行给出首轮的完整指标以及该任务的 `passed` 和 `trials`。通过率只描述该任务在指定扰动和判据下的测试结果。

## 七项任务与通过条件

| 编号 | 任务 | 控制输入及方法 | 通过条件摘要 |
| --- | --- | --- | --- |
| 01 | Spell JEPA `jepa` | RGB 颜色阈值、标定投影、解析逆解 | 抬起四个字母，按 JEPA 顺序落位 |
| 02 | Restore the Letter J `tracking` | RGB 蓝色质心和运动检测，或定时观察 | 四次外力干扰后分别恢复 |
| 03 | Turn a Cube Layer `cube` | 图像定位、关节路点 | 抬起并双臂接触，转动一层 90° 后放下 |
| 04 | Place Two Pens in a Cup `marker` | 按颜色找笔、逆解与夹具轨迹 | 两支笔均进入直立杯口 |
| 05 | Dock the Earbud and Close the Case `airpods` | 图像质心修正右手抓取，左手合盖 | 开盖时对齐，合盖过程中保持对齐，最终盒盖闭合 |
| 06 | Five-Finger Pen Spin `penspin` | 五指机械手，21 个关节电机、几何逆解、接触动力学 | 笔杆水平转向 360° ±6°，检查松指、支撑、五指接触和接稳 |
| 07 | Atari Brick Breaker `atari` | ALE/Breakout-v5，RGB 定位，按速度和反弹位置移动球拍 | 最多 1,800 步，至少回球一次并击碎一块砖 |

倒立摆和机械臂触点保留为独立实验，可分别用 `./run.sh pendulum` 和 `./run.sh reacher` 运行。`all` 合辑不包含这两项。

### 05 右耳入盒

左右耳机和两侧槽口共用一组外形参数，耳柄孔向内镜像偏移 3 mm。上盖内腔按耳机相对铰链的运动轨迹留出间隙。正面特写沿盒身中线拍摄，展示网格始终跟随仿真刚体。

`docking.py` 在原场景里加入理想化的短程磁吸定位和弹性充电触点。仅在夹爪脱离、耳柄已插入右槽且位置和朝向都接近目标时，才对自由耳机施加有上限的力和力矩。机械臂仍由原来的 RGB 策略控制。磁吸与弹簧参数用于本地模拟，未经真机标定。

除了上游的抓取、放置和合盖检查，右耳还需要在开盖时连续 10 个控制采样点达到对齐要求，并一直维持到合盖结束。水平偏差和高度差分别小于 0.25 mm，整体旋转误差小于 1°。日志的 `end.max_seated_error` 记录这段时间的最大偏差。

### 06 五指协同转笔

笔初始横放在拇指指腹上，食指和无名指从相反方向拨动。中指与小指屈曲让出空间。笔借惯性在拇指指腹上转动，食指与小指先制动，中指和无名指随后合拢。四指交错夹住笔后，拇指撤开。测量角度是笔杆在水平面内的累计转向，笔心保持在拇指附近。这个动作属于指尖支撑转笔，与笔心沿拇指外侧绕行的转笔花式有区别。

- 四根长指各有侧摆、掌指屈伸、近端和远端指间屈伸四个自由度，拇指有五个自由度。控制器以时间分段规划指腹位置，用几何关系与二分法求出耦合指节角度，再下发关节伺服目标。没有训练、梯度下降或自动微分。
- 物理步长为 0.25 ms，每 2 ms 记录姿态和接触。自由笔杆没有电机、焊接或外加驱动力。仅重置时设置初始位置，沿笔轴随机偏移 ±1 mm。实验使用固定手腕、平衡配重笔和标定过的指腹摩擦参数。
- 每根手指都必须接触过笔。430–740 ms 的观察窗口内，除拇指外的四指必须松开，笔杆转向超过 180°，拇指支撑采样占比超过 10%。末尾 200 ms 要求四根长指同时接触占比超过 90%，转角波动小于 2°。另检查关节限位、倾角、笔心漂移、末速度和非手指碰撞。
- 本机种子 40100–40199 的 100 轮均通过。笔杆累计转向 360.04°–360.05°，上述松指窗口内累计转向 236.66°–238.46°。此结果只覆盖固定动作和小幅起始偏移，未验证任意握姿、普通文具或真机表现。

### 07 Atari 打砖块

[ALE 标准环境](https://ale.farama.org/environments/breakout/) 负责球的反弹、碰撞和计分，`frameskip=1`。控制器只从 RGB 图像估计球和球拍位置，根据最近几帧的速度和边墙反射预测落点。砖墙分为 6 行、18 列，每格 8 × 6 像素。根据各格亮像素占比识别剩余砖块，再从画面中排除完整砖块来定位球。球被完全遮挡时，显示端最多保留最后位置三帧。

立体球台按同一帧的观测绘制球、挡板和砖墙。一格从有砖变为空时，该砖立即消失，缺口处短暂散出碎片。碎片只用于表现碰撞。日志中 `end.impacts` 记录命中帧号和从左上角开始、以 0 为起点的行列。击碎数 `bricks_cleared`、剩余数 `bricks_remaining`、游戏得分 `score` 和按球速反转估算的回球次数 `observed_returns` 分别统计。

### 视觉触发的干扰恢复

`./run.sh tracking --reactive` 保留上游的四次抓放动作，改用视觉反馈决定何时开始每一次抓取。等待期间每 100 ms 读取一张头部相机的 RGB 图像。首次以初始位置的蓝色像素质心为参照，之后以目标位置的标定质心作参照。位移至少 25 mm 且连续五帧中各次质心与末次相差均小于 0.5 mm 时，使用最新图像计算抓点。蓝色像素不足会清空静止计数。该策略仍假定固定相机、蓝色 J 和四次干扰，抓取期间按已算出的轨迹执行。

`results.jsonl` 中的 `rgb_times`、`trigger_s` 和 `cycles` 分别记录观察时刻、出手时刻和四个检查点的结果。运行 `./run.sh all --reactive --video` 可以在合辑中采用这套策略。省略 `--reactive` 可对照原来按固定时间观察的版本。

## 画面与物理

- `lab.py` 调度任务、记录实际姿态、用 MuJoCo 的关节空间插值为 60 fps。`titles.py` 统一任务名称和编号，`studio/overlay.h` 按输出分辨率绘制字幕。
- `studio/geometry.py` 和 `studio/hand.py` 根据机器人刚体坐标组装展示网格。手部使用分段指壳、关节轴、硅胶指腹和腕部刻度盘。耳机盒有圆角壳、左右凹槽、铰链、指示灯、耳塞、柄和传感器。其余场景增加木纹、分色机械臂、立体字母、魔方贴片和杯身细节。
- `studio/lab.metal` 和 `studio/metal.mm` 负责柔和阴影、环境遮蔽、金属与柔性材料的表面纹理、棚灯反射、景深、边缘平滑和本机硬件编码。观看相机与控制相机独立。升级的展示模型不会改变原来的碰撞几何、物体质量或输入策略的图像。
- MuJoCo 采用 Newton 求解器计算接触和约束力。LQR 直接求解矩阵方程。两者都不使用可训练网络或通过损失函数更新参数的过程。

## 本地验证

完成包含 Luna 的安装后，在根目录执行以下命令。

```bash
.venv/bin/python -m unittest discover -s tests -v
./run.sh all --seed 2026
```

测试会检查七项主片的顺序和章节、控制器直接导入的库、MuJoCo 求解器、四次视觉恢复、五指运动与接触、姿态插值和 4K HEVC 文件。还会检查耳机与盒盖的几何间隙、入槽偏差以及砖墙缺口是否对应真实命中位置。负对照覆盖禁用耳机磁吸、固定手指和取消接笔。依赖检查用于提示代码评审，手写算法仍需阅读源代码确认。控制入口在 `sim/policy.py`、`tracking.py`、`penspin.py` 和 `control.py`。

## 来源与复现边界

前五项使用 [intact-zero-5kb 的固定版本](https://github.com/ZhiyaoWen999/intact-zero-5kb/tree/4a611fdd5a1fe1f1a2d8d29bc0f31a300db659f5) 的场景、策略和基础判据，05 另有上述入槽模型和精度要求。任务来自 [INTACT-Zero 演示](https://roboparty.github.io/INTACT-Zero/)。[code2policy](https://github.com/chingswy/code2policy) 只作为另一种字母规划方法的参考。未确认 LIGHT 所使用的引擎。原始四项操作在开始时看一次图，扰动测试使用预设时序。随机种子仅在初始位置附近产生每轴最多 ±12 mm 的扰动，无法从少量种子推断任意布局或真机成功率。

模型来自 [PiPER](https://github.com/google-deepmind/mujoco_menagerie/tree/main/agilex_piper) 和 [Gento Luna V3](https://docs.gentorobotics.ai/resources/downloads/)。仓库不包含厂商模型、ROM、录像或上游仓库副本。安装时会从公开来源获取所需文件。Luna 型号为 V3.0 M6S Lite 615 D405GA Gripper。如厂商下载暂不可用，可先运行 `./setup.sh --no-luna`，除 `airpods` 外的任务可逐个运行。将对应原包放在 `assets/luna.rar` 后重新执行 `./setup.sh` 即可完成校验与转换。
