# 实验 3-10：把 SIMPLE 接进我们的链路，先做“跨桌搬运”

状态（2026-12-11 22:40，开发机时间 +08）：**第 1 步（读清楚）做完；第 2 步（装起来、跑官方的东西）做完，只用纯 MuJoCo 模式**；Isaac Sim 的使用协议用户还没回话，所以 Isaac 渲染那一半（能不能在 5090 上起来、出图多快）还没测。**第 3 步第一件事（HEFT 在 SIMPLE 的机器人上能不能站、能不能走）做完：原样的机器人和换成 HEFT 关节参数的机器人都站得住、走得动，没摔。** 完整能力核对（伸手、合手、抬、带着走、放）还没做。第 4 步（Codex 那一格）要总控点头。

开发机：T2M-PLUS（`ssh root@100.74.53.113`），只用卡 2。保活核对时间（`/root/bin/xiancun status`，都是 RUNNING，pid 2749）：17:11、17:21、20:59、21:04、21:17、22:16。17:11 那次的机器情况：根盘 3.5T 用了 249G、剩 3.1T，Ubuntu 22.04.5，有 `uv`，没有 `git-lfs` 和 `docker`，驱动 580.159.04（CUDA 13.0），内存 944G，112 核。

## 问的是什么

到现在为止，“接触和夹持出问题”的结论只来自 HumanoidArena 的 P&PBox 一个任务。用户 2026-12-11 的两点意见：（1）默认条件改成模型自己看（头部相机彩色 + 深度 + 相机位姿，不给物体真值）；（2）要在别的抓握任务上看接触问题是不是共性的。本实验先把第二个基准 SIMPLE 接进“通用模型 → 七种高层指令 → HITCH 规划器 → 控制器”这条链路，先做跨桌搬运一个任务。

## 第 1 步：读清楚

### 读的是哪一份

- 论文：arXiv 2606.08278 v2（2026-10-12 修订），“SIMPLE: Simulation-Based Policy Learning and Evaluation for Humanoid Loco-manipulation”，USC PSI Lab。
- 代码：`github.com/physical-superintelligence-lab/SIMPLE`，`main` 分支 `5d6c6a8`（2026-11-16）。另有 `isaacsim-6.2-mujoco-3.12` 分支 `cb29f05`（2026-11-11）。
- 评测回合：Hugging Face 数据集 `USC-PSI-Lab/SIMPLE-eval`（公开，MIT）。
- 资产：Hugging Face 数据集 `USC-PSI-Lab/SIMPLE`（公开，不用登录）。
- 子模块（都是公开仓库）：`songlin/decoupled_wbc`、`songlin/GR00T-WholeBodyControl`（`simple` 分支）、`songlin/gear_sonic`、`songlin/amo`、`songlin/curobo`（`bodex-support` 分支）、`songlin/unitree_sdk2_python`、`songlin/openpi-client`、`songlin/XRoboToolkit-PC-Service-Pybind_X86_and_ARM64`、`graspnet/graspnet-baseline`。

### 许可

- 代码：**MIT**（仓库 `license.md`，`pyproject.toml` 也写 `license = "MIT"`；GitHub 页面显示 NOASSERTION，是它没认出 `license.md` 这个文件名）。
- 评测回合 `SIMPLE-eval`：数据集卡片写 MIT。资产库 `USC-PSI-Lab/SIMPLE`：卡片没写许可，不用登录。资产里有 GraspNet-1B 物体、HSSD 场景、NVIDIA vMaterials，原始来源各有许可，本实验只在开发机上用来跑评测，不往外分发。
- 论文 arXiv 页面的 CC BY-NC-ND 4.0 只管论文本身。
- 子模块：`unitree_sdk2_python` BSD-3，`XRoboToolkit` MIT，其余仓库 GitHub 没认出许可（NOASSERTION 或空）。都只在开发机上装来用。
- 整个过程**不需要接受任何协议、不需要注册或登录**。唯一会弹协议的地方是 Isaac Sim 自己的 EULA，SIMPLE 的评测脚本里写的是 `os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "Y")`，即脚本替用户接受了。**这一条要总控或用户点头**；我们 HumanoidArena 用的 Isaac 环境当初怎么处理的，装之前对一下。

### 装它需要什么

| | `main`（论文和官方评测用的） | `isaacsim-6.2-mujoco-3.12` 分支 |
|---|---|---|
| Python | 只能 3.10（`requires-python = "==3.10.*"`） | 3.12 |
| Isaac Sim | `isaacsim[all,extscache]==4.5.0`（pip 包） | 6.2.0 + Isaac Lab 3.0 |
| MuJoCo | 3.3.6 | 3.12.0 |
| torch | 2.7.0（cu128 源） | 2.11.0 |
| numpy | 1.26.4 | ≥ 2 |

- 还要：CuRobo（README 说目前必装，要现场编 CUDA 核，5090 设 `TORCH_CUDA_ARCH_LIST=12.0+PTX`），`decoupled_wbc`、`gear_sonic`、`unitree-sdk2py`（要 CycloneDDS）、`xrobotoolkit-sdk`（要 pybind11 现场编；只给 VR 遥操作用，评测用不上，装不上可以跳过试试）。系统包：`cmake python3-dev ffmpeg gstreamer1.0-libav git-lfs unzip`。
- 子模块里有 5 个写的是 `git@github.com:` 的 SSH 地址，开发机上要在这个仓库里局部改成 https（只改 `_local/simple/` 里这份仓库的配置，不动全局）。
- 资产：全部约 27G（自带脚本的说法）。只跑跨桌搬运用得到的：`robots_g1.zip` 134M、`robots_g1_sonic.zip` 23M、`assets_graspnet.zip` 374M、`assets_objects.zip` 146M、`scenes_hssd_102344022.zip`（scene6）389M、`vMaterials_2.zip` 3.2G，合计约 4.3G；评测回合 2.9M。Isaac Sim 4.5 的 pip 包加 torch 加 CuRobo 估计 20–30G。**合计估 30–40G，盘剩 3.1T，够。**
- 显存：仓库和文档都没写。官方一张卡跑一个评测进程（批量评测脚本每卡一个）。第 2 步实测。
- **能不能和现有 Isaac 环境共用：不能，也不该。** SIMPLE 主分支死钉 Python 3.10 和 Isaac Sim 4.5.0 / numpy 1.26；我们 HumanoidArena 的环境是另一套（上机核对：Isaac Sim 5.0.0 + Isaac Lab 2.2，Python 3.11，`kvla-cache/envs/isaaclab-2.2`）。按规矩在 `_local/simple/` 里用 `uv` 另建 `.venv`，不动现有环境。
- 风险：**Isaac Sim 4.5 在 5090（Blackwell，sm_120）上能不能正常渲染没把握**，仓库只提到 5090 编 CuRobo 的设置，没说 Isaac 4.5 在 5090 上跑过。跑不起来的退路是 6.2 分支（Python 3.12、Isaac Sim 6.2，Blackwell 支持更新），但它比主分支旧 5 天、没有 11-16 那批修复，而且不是论文和官方评测用的那一份，要记成“换了版本”。

### 跨桌搬运任务

- **准确名字**：`simple/G1WholebodyLocomotionPickBetweenTablesTeleop-v0`；任务类 `G1WholebodyLocomotionPickBetweenTablesTaskTeleop`（`src/simple/tasks/g1_wholebody_locomotion_pick_between_tables_teleop.py`），环境类 `SonicLocoManipEnv`（`src/simple/envs/sonic_loco_manip.py`）。
- 简报里提到的 `LocoPickBetweenTablesMP`（运动规划版）**在主分支的代码里没有**：任务目录里只有 Teleop 这一个跨桌任务，示教全是 VR 遥操作采的。
- **场景**：HSSD 的 scene6（`102344022`），只有这一个房间。桌 1 是一块 0.79 × 1.99 m 的板，中心 (0, 0.25)，桌面高 0.65 m；桌 2 是 1.0 × 2.39 m，中心 (−2.94, 0)，桌面高 0.65 m。机器人出生在 (−0.70, 0)，面朝 +x，即面对桌 1。
- **物体**：目标物**每个回合都是饼干盒**（GraspNet-1B 第 0 号 `cracker_box`），放在桌 1 上 (−0.31, −0.05…+0.06, 0.763)，在机器人前方约 0.39 m，绕竖直轴转 ±8° 以内。容器是一个篮子（`objects:0`，标签 `brasket`），在桌 2 上 (−2.45…−2.50, 0.16…0.25)，离出生点约 1.8 m，在机器人背后。另有 4 个干扰物（GraspNet 物体），3 个在桌 1、1 个在桌 2。
- 指令文本：“pick up the cracker box from table1,locomotion to table2,and place on table2.”
- 官方示教的分解（`decompose()`，只是数据生成的参考）：站稳 → 右手 Dex3 抓取 → 抬起 8 cm → 原地转 90°、再转到 180° → 朝桌 2 走 1.39 m → 右手移到容器上方 50 cm 处 → 松手 → 站住。即**单手（右手）抓、转身、走、放**，和 P&PBox 的双手平掌夹箱子不一样。

### 成功判定（官方代码）

每个控制步（50 Hz）算一次 `compute_reward`：

- “在容器里”= 物体和容器的碰撞体有接触（MuJoCo 的接触表），而且物体和容器的水平距离 x、y 各 ≤ 12 cm。物体和容器的位置每步从 MuJoCo 同步过来（`engines/mujoco.py` 第 84–85 行），是实时位置。
  - 代码里有一处运算符优先级的毛病：`A or B and success`，等于 `A or (B and success)`。接触表里两个物体谁在前不定，排在“物体在前、容器在后”的那种顺序时，**12 cm 的检查不起作用**，只看接触。照原样用，不改。
- “手还碰着”= 物体和名字里带 `hand` 的任何身体部件有接触。
- 在容器里且手没碰时，奖励每步加 0.02，否则清零；**奖励 ≥ 成功门槛就判成功、结束回合**。门槛：任务里写 0.4（连续 20 步，0.4 s）；官方命令行 `eval-decoupled-wbc` 不传 `--success-criteria` 时用任务的 0.4（直接调内部函数时默认是 0.5，官方入口不走那条）。
- 不看机器人摔没摔。
- 回合长度：任务写 `max_episode_steps = 1200`，评测回合数据的帧率 50，所以控制 50 Hz、**一回合最长 1200 步 = 24 s**（从机器人站稳、交给策略那一刻算起；站稳阶段最多另跑 300 步，不占这 1200 步）。成功后再多跑 50 步录像，结果在那之前就定了。
- 6.2 分支的同名判定（读过）和主分支一样，只是 MuJoCo 新版 API 写法不同。迁移计划里提到过另一个分支把这个判定改成“只看位置”，那一份没进 6.2 分支。

### 三个难度档和官方评测用哪些回合

- 官方评测不是用种子临时随机，而是**读固定的回合配置**：`USC-PSI-Lab/SIMPLE-eval` 里每个任务分 `dr-level-0`、`dr-level-1`、`dr-level-2`、`dr-level-hard` 四档，**每档 10 个回合**（每个回合只存场景配置和第一帧），一共 40 个。命令：`eval-decoupled-wbc simple/<任务> <策略> train --data-format lerobot --data-dir data/SIMPLE-eval/<任务>/<档> --num-episodes 10`。
- README 里说的三档：Level 0 换桌子材质和干扰物（种类、位置）；Level 1 再加极端灯光；Level 2 再加目标物初始位置扰动。
- **实际读这 40 个回合的配置**（2026-12-11，内存里解析，没存文件）：
  - 四档的机器人出生位置都是 x −0.691…−0.707、y −0.002，朝向 −0.2°，基本一样。
  - 目标物在四档里的位置范围都差不多：x −0.305…−0.331，y −0.051…+0.058，绕竖直轴转 −7.7°…+7.8°。Level 2 和 hard 并没有比 Level 0 明显多动。
  - Level 0 的灯光强度都是 50000，桌子材质每个回合不同；Level 1 起灯光强度 8191–11836，每回合不同，材质也换；4 档都是 4 个干扰物、都在 scene6。
  - 所以这个任务的四档主要差在**看起来**不一样（材质、灯光、干扰物），几何位置几乎一样。对“模型自己看”的那一格，难度档影响的是视觉，不是够不够得着。
- **只有 10 个 Level 0 回合**。简报建议的“Level 0 先 30 个”在官方回合里凑不出来。可选：用 4 档全部 40 个；或者用官方的随机化在 Level 0 设置下另生成 20 个（就不是官方回合了，要另记）。第 4 步开跑前定。
- 官方基线（README 表，每档 10 个，Level 0 | 1 | 2）：Ψ0 7 | 5 | 6，GR00T N1.6 0 | 0 | 0，π0.5 3 | 3 | 3，ACT 6 | 5 | 7，DreamZero 5 | 3 | 3，Diffusion Policy 4 | 0 | 0。仓库 `docs/eval_decoupled17.md` 另有后来 4 档 × 10 的数：Ψ0 单任务权重 9 | 9 | 5 | 4（27/40），17 任务合训的权重 6 | 6 | 3 | 2（17/40）。这些都是用示教微调过的模型。

### 观测接口

- **头部相机彩色：有**。`head_stereo`，Realsense D435i 样式的双目，左右各 640 × 360，视场 110°，基线 5 cm，装在头上（`eye_in_head`）。官方策略只用左目 `head_stereo_left`。图像由 Isaac Sim 渲染（`sim_mode = mujoco_isaac`）；也可以只用 MuJoCo 自己渲染（`sim_mode = mujoco`，画质差很多）。
- **深度：现成的没有**。Isaac 那边 `render()` 只取 RGBA 的前三个通道；回合配置里有 `capture_depth: false`、`depth_intrinsics: null` 这些字段，但主分支的相机配置类里没用到。可以自己加，三种办法：
  1. 同一个相机用 MuJoCo 渲深度（几何和物理完全一致，几行代码；要核对它和 Isaac 彩色图的内参、位姿是否对得上）；
  2. 在 Isaac 相机上加 `distance_to_image_plane` 输出（和彩色图同一个相机，对得上，要改 SIMPLE 的引擎代码，放在我们自己的适配层里包一层）；
  3. 用左右目算视差（不建议，多一层误差）。
  我建议用办法 1 或 2，第 3 步实测对齐后定。
- **相机内参：拿得到**。没给显式内参时按视场算：fx = fy = 640 / (2·tan 55°) ≈ 224.1，cx = 320，cy = 180（`sensors/config.py`）。Isaac 用的是焦距 1.93 加光圈，MuJoCo 的视场按竖直方向算，两边是否一致要上机核对。
- **相机外参：拿得到**。相机挂在头部固定位置；MuJoCo 里每步都有相机的世界位姿（`cam_xpos` / `cam_xmat`），按名字取。
- **物体真值位置：拿得到**。每步 `info` 里有每个物体的世界位置和四元数（`_get_info`），`task.layout.actors` 也每步同步。只用于事后读数和判定，不给模型。
- 机器人本体：`task.robot.prepare_obs()` 给浮动基座位姿和速度、躯干 IMU、29 个身体关节和两只手各 7 个关节的角度、速度、力矩。

### 动作接口和控制器

- **跨桌搬运用的不是 AMO，也不是 SONIC，而是 GR00T 的“上下身分开”全身控制器（decoupled WBC）**：环境用 `g1_sonic` 机器人（G1 29 自由度 + **两只 Dex3 手**，和我们 Arena 上的机器人同一型号），下身是 GR00T 的 ONNX 走路策略（`decoupled_wbc/control/policy/g1_gear_wbc_policy.py`），上身关节直接按目标角度跟。SONIC 只用在另一个任务 `G1WholebodyXMoveBendCarryBoxSonic-v0` 上，作为独立进程通过 Unitree DDS 接口通信；AMO 用在运动规划生成数据的那批任务（`*MP-v0`）。简报里说的“自带 AMO 和 SONIC”对这个任务不成立。
- **36 维动作**（`baselines/psi0_decoupled_wbc.py`）：0–27 是 28 个上身关节目标（两臂各 7 个、两手各 7 个），28–30 是腰的滚转、俯仰、偏航，31 是骨盆高度指令（默认 0.74 m），32–35 是走路指令。走路策略只读前 3 个（前后速度、左右速度、转向角速度，`self.cmd[:3]`），第 4 个它不读。
- **32 维状态**：左手 7、右手 7、左臂 7、右臂 7、腰 3、上一步的骨盆高度指令 1。
- 一个控制步的流程：每 50 Hz 把上面的目标交给 decoupled WBC，它算出 29 个身体关节和两手的目标角度；环境在每个物理步（200 Hz，`physics_dt = 0.005`）用 PD 算力矩加到 MuJoCo 上（身体关节的 kp/kd 取传进来的 `sonic_config` 里的 `MOTOR_KP` / `MOTOR_KD`，GitHub 上 gear_sonic 配置文件里这一项是注释掉的，代码默认 100 / 5，实际值上机核对；手的 kp 拇指 5、其余 2.5，kd 1）。
- 物理：**MuJoCo 200 Hz**（4 个物理步一个控制步），椭圆摩擦锥，`impratio = 10`，`noslip_iterations = 2`。Isaac Sim 只同步状态做渲染。
- 时间：decoupled WBC 按**墙上时钟**插值目标，官方评测循环会把每个控制步拉到不快于真实时间（`_pace`），所以一个回合不会比 24 s 更快；每步都用 Isaac 渲染时会更慢（论文说同步渲染约每秒 4 帧，第 2 步实测）。用不读图的步只用 MuJoCo 出图（`--isaac-render on-query`）可以快很多。

### 把我们的链路接上去的路线

我们现成的东西：七种指令和执行循环（`kimodo_vla/agent/`）；HITCH 规划器的接口（`kimodo_vla/agent/kinematic.py`，HITCH 在它自己的环境里作为子进程跑，Dex3 手）；HEFT 跟踪器（`kimodo_vla/controllers/heft.py`，和仿真器无关，50 Hz，输入参考帧加机器人状态，输出 29 个关节目标，配 PD 增益）；Arena 上的移植（`agentic/arena/heft_bridge.py`）；“模型自己看”那一格（`agentic/pilot_experiments2/experiment5/exp5_vision.py`）。

**（a）在 SIMPLE 的 MuJoCo 里跑 HITCH 规划器 + HEFT（主线）**
- 做法：自己写评测循环（不用官方的 `eval-decoupled-wbc`，但用它同样的方式建环境、读官方回合、用官方判定）。每个控制步：从 `prepare_obs()` 取骨盆位姿、角速度、关节角，交给 `HeftTracker.step`，得到 29 个关节目标，换成 SIMPLE 的关节顺序，作为 `ActionCmd("decoupled_wbc", target_q, left_hand_q, right_hand_q)` 发出去——这条动作路径本来就是“每个物理步按目标做 PD”，正好是 HEFT 要的。PD 增益用 HEFT 自己的（在传给环境的 `sonic_config` 里给 `MOTOR_KP` / `MOTOR_KD`，不改 SIMPLE 代码）；力矩上限按 HEFT 的表裁剪（要在适配层里做，或看 SIMPLE 的模型有没有设执行器力矩范围）。手的开合用 HITCH 的 Dex3 开合姿态。
- 有利：HITCH 自己的 MuJoCo 也是 0.005 s 一步、50 Hz 控制、每个物理步做显式 PD，和 SIMPLE 完全同频；同一型号的 G1 + Dex3；我们的规划器、跟踪器、执行循环都已经和仿真器分开写了；不依赖墙上时钟，能比真实时间快。
- 工作量估计：适配层（建环境、读回合、状态和关节顺序换算、PD 和力矩裁剪、相机彩色和深度和位姿）约半天到一天；能力核对（站、走、伸手、合手、抬、带着走、放）约一天。
- 风险：
  1. **机器人动力学模型不一样**。SIMPLE 的 G1 模型来自 gear_sonic（`g1_29dof_with_hand.xml`，GitHub 上那一份是所有关节统一 `armature = 0.01`、`damping = 0.05`、`frictionloss = 0.1/0.2`），HITCH / HEFT 用的模型每个关节的转子惯量各不相同（比如髋 0.0102 / 0.0251、踝 0.0072）。HEFT 可能站不稳或走偏。办法：先测；不行就在加载时把关节参数换成 HEFT 的（等于改了官方机器人，要单独记）。SIMPLE 资产包里实际用的那份模型要上机器核对。
  2. Dex3 手的增益很小（kp 5 / 2.5），饼干盒能不能单手抓稳，和 Arena 上不一样。这本身就是要看的“接触问题是不是共性”，但要先用脚本参考确认“能做成”。
  3. 单手抓是新动作，P&PBox 是双手平掌夹。七种指令能表达（`hand_pose` 给右手、`hand` 只合右手），HITCH 规划器的单手伸手和合手没在搬运任务上验证过。
  4. 深度要自己加（见上）。

**（b）用 SIMPLE 自带的控制器（这个任务是 decoupled WBC），由我们的规划器出目标**
- 做法：HITCH 规划出的参考帧里取上身关节（两臂、腰）当 `target_upper_body_pose`，骨盆高度当 `base_height_command`，走路改成速度指令（`navigate_cmd`），用实测根部位姿闭环到目标点。
- 有利：控制器就是官方基线用的那一个，结果和官方表直接可比；不用移植 HEFT；SIMPLE 的模型本来就是为它调的。
- 不利：不是主线的 HEFT，和我们 Arena 上所有结论换了控制器，混在一起分不清是任务的问题还是控制器的问题；HITCH 规划的腿部动作和骨盆轨迹全被扔掉，只剩速度指令，走到桌边的精度靠我们自己闭环；按墙上时钟跑，不能快于真实时间。
- 工作量约半天到一天，风险主要是走路精度。
- SONIC：这个任务的官方配置里没有挂 SONIC。要用 SONIC 得像 `XMoveBendCarryBoxSonic` 那样另起 SONIC 进程（要编它的部署程序 `g1_deploy_onnx_ref`），工作量更大，不建议。

**（c）不经 HITCH，七种指令直接变成 decoupled WBC 的输入**
- walk / turn → 速度指令闭环，pelvis_height → 骨盆高度，torso_pitch → 腰俯仰，hand_pose → 手臂逆解得到上身关节，hand → Dex3 开合姿态。
- 最快能跑起来，最接近 SIMPLE 原生接口。但规划器那层（会拒收做不到的指令）没了，和其他实验的链路不一样，只建议当备用或对照。

**建议**：主线走（a）。第 3 步第一件事先做“HEFT 在 SIMPLE 的机器人模型上能不能站住、能不能走”的半天检查：过了就按（a）做完整能力核对；站不住或走不稳，先试把关节参数换成 HEFT 的（记成改了官方机器人），还不行再报总控，退到（b）。（b）可以顺带当对照：同一批指令走官方控制器，看差别出在控制器还是任务本身。

### 读完后要总控 / 用户定的事

1. Isaac Sim 的 EULA：SIMPLE 的评测脚本默认替用户接受。可以照这样装吗？
2. 版本：先装 `main`（Isaac Sim 4.5、Python 3.10，论文和官方评测用的）；5090 上跑不起来再换 6.2 分支。
3. 路线：（a）为主，（b）备用和对照。
4. 回合数：官方 Level 0 只有 10 个回合。第 4 步用 4 档全部 40 个，还是 Level 0 的 10 个加上另生成的 20 个？

## 第 2 步：装起来，跑通官方的东西（纯 MuJoCo 部分做完）

### 装了什么、装在哪

全部在 T2M-PLUS 的 `/root/workspace/humanoidVLA/_local/simple/` 下，没动现有的 Isaac 环境和 `_local` 下别的东西，`/root/workspace` 顶层没放文件。安装脚本在同目录 `setup/`（`env.sh`、`a_clone.sh` 到 `f_curobo.sh`，不进 git，里面没有密钥），日志在 `logs/`，跑出来的结果在 `runs/` 和 `SIMPLE/runs/`。

- 代码：`SIMPLE/`，`main` 分支 5d6c6a8（和第 1 步读的同一份）。连 Git LFS 大文件共 5.9G。子模块的 SSH 地址只在这份仓库的配置里改成 https。子模块版本：AMO 2582cb2、GR00T-WholeBodyControl 948022a、XRoboToolkit 2dbbc11、curobo 5810bc9、decoupled_wbc 5b304e4、gear_sonic e61eeb1、gsnet 280c215、openpi-client 4b8a1dd、unitree_sdk2_python cf26cce。`git-lfs` 用的是放在 `_local/simple/tools/` 里的 3.6.1 单文件版，没装到系统里。
- 环境：`SIMPLE/.venv`（19G），`uv` 的缓存和它自己下的 Python 也在 `_local/simple/cache/`（19G）。主要版本：simple 0.1.0、isaacsim 4.5.0.0（只装了，没起）、mujoco 3.3.6、torch 2.7.0+cu128、numpy 1.26.4、gymnasium 1.2.3、onnxruntime 1.23.2。
- 资产（只下跨桌搬运用得到的）：robots 1.2G、assets 1.1G、scene6 581M、vMaterials_2 3.1G；评测回合 `SIMPLE-eval` 这个任务的 4 档 3.7M；官方示教只下了这个任务的前 3 条（第 440–442 条，26M）。
- 没有要登录才能下的东西，没接受任何协议，没注册账号。

### 装的时候碰到的问题（都已解决）

1. 系统自带的 Python 3.10 没有开发头文件，`xrobotoolkit-sdk` 现场编不过。改成只用 `uv` 自己下的 Python 3.10（`UV_PYTHON_PREFERENCE=only-managed`）重建环境，过了。
2. **纯 MuJoCo 模式也必须装 CuRobo**：机器人类一加载就检查它（`robots/mixin.py` 第 40 行），没有就报错。按官方脚本 `scripts/install_curobo.sh` 现场编（`TORCH_CUDA_ARCH_LIST=12.0+PTX`），在 5090 上编过了，几个 CUDA 扩展都能加载（curobo 2.7.0+cu128）。
3. 回放命令的 `--episode-start` 是示教数据里真实的回合编号，不是“第几条”。这个任务的示教编号是 440–538（共 99 条），所以要写 `--episode-start 440`。

### 官方示教回放（纯 MuJoCo，22:16–22:17）

命令：`python -m simple.cli.replay_decoupled_wbc simple/G1WholebodyLocomotionPickBetweenTablesTeleop-v0 --data-dir data/demos-teleop --sim-mode mujoco --headless --no-webrtc --no-record --episode-start 440 --num-episodes 3 --render-hz 50`。这是官方自带的回放程序：建官方环境，把示教的 36 维动作一步步交给官方的 decoupled WBC 控制器，用任务自己的判定（门槛 0.4），判定成功就停。

| 示教 | 示教长度（步） | 官方判定 | 判成功时是第几步 | 仿真时间 |
|---|---|---|---|---|
| 440 | 631 | 成功 | 589 | 11.8 s |
| 441 | 764 | 成功 | 668 | 13.4 s |
| 442 | 796 | 成功 | 711 | 14.2 s |

- **能跑，官方判定能给出“成功”，3/3。** 判成功时的奖励读数是 0.38（程序在越过 0.4 的那一步之前记录，判定本身是任务代码给的）。
- 速度：3 条共 1968 步，除去约 16 s 的启动，约 61 s，**约每秒 32 步，约 0.65 倍真实时间**。这个回放程序每步会等墙上时钟（不会快于真实时间），每步也用 MuJoCo 渲头部相机。整个进程最多占内存 3.8G。
- 启动约 16 s（加载场景、控制器、CuRobo）。
- 没测的：Isaac Sim 渲染（能不能在 5090 上起来、每秒几帧、显存多少）。要等用户回 Isaac Sim 使用协议的话，回话之前不带 `OMNI_KIT_ACCEPT_EULA` 起 Isaac Sim。

## 第 3 步：能力核对（路线（a）：HITCH 规划器 + HEFT，在 SIMPLE 自己的 MuJoCo 里）

### 3a. HEFT 在 SIMPLE 的机器人上能不能站、能不能走（做完）

程序：本目录 `simple_heft.py`（在 SIMPLE 的环境里跑，Isaac Sim 不导入，程序结尾核对过）。做法：建官方环境（`sim_mode='mujoco'`），读官方 Level 0 第 0 个评测回合的初始状态，每个控制步（50 Hz）把骨盆姿态、角速度、29 个关节交给 `HeftTracker`，得到的关节目标通过 SIMPLE 自己的 `decoupled_wbc` 动作路径发出（每个物理步做 PD、按力矩上限裁剪），PD 增益用 HEFT 的。走路的参考由 HITCH 规划器现场规划（Dex3 手的那一版）。手一直张开，没有用手。SIMPLE 的代码一行没改。

动作顺序：站 3 s → 向前 0.5 m → 左转 90° → 再左转 90° → 向前 1.4 m → 向左侧移 0.3 m。两个版本：
- **原样**：SIMPLE 的机器人模型照它自己加载的（29 个身体关节转子惯量都是 0.01、阻尼 0.05、摩擦损耗 0.1–0.2）。
- **换 HEFT 参数**：在加载后把 HITCH `g1.xml` 里每个关节的转子惯量、阻尼、摩擦损耗、力矩上限写到这 29 个关节上（等于改了官方机器人，单独记）。

| 动作 | 计划 | 原样：实际 | 原样：摔了吗 | 换 HEFT 参数：实际 | 换 HEFT 参数：摔了吗 |
|---|---|---|---|---|---|
| 站 3 s | 不动 | 漂移 1.4 cm，转 0.3° | 没 | 漂移 1.4 cm，转 0.2° | 没 |
| 向前 0.5 m | 0.5 m | **0.15 m**（被桌 1 挡住，见下） | 没 | **0.14 m**（同） | 没 |
| 左转 90° | 90° | 88.5° | 没 | 88.3° | 没 |
| 再左转 90° | 90° | 91.1° | 没 | 90.8° | 没 |
| 向前 1.4 m | 1.4 m | 1.399 m，偏航 0.8°，距离误差 1% | 没 | 1.406 m，偏航 0.7°，误差 0.9% | 没 |
| 向左侧移 0.3 m | 0.3 m | 0.297 m，误差 4.8% | 没 | 0.300 m，误差 4.1% | 没 |

- 全程骨盆最低 0.716 m（原样）/ 0.723 m（换参数），站立时 0.745 m；都远高于“摔倒”线 0.4 m。关节跟踪误差最大 0.43 rad（原样，出现在被桌子挡住的那一步），其余动作 ≤ 0.2 rad。
- **向前 0.5 m 只走了 0.15 m 的原因**：用同一个回合量了场景（22:30 前后，在开发机上算）：桌 1 前沿在 x = −0.395，机器人出生时骨盆在 x = −0.705，离桌沿只有 0.31 m；往前 0.5 m 会让骨盆停在 −0.205，已经在桌面底下。走了 0.15 m 后骨盆在 −0.55，脚尖和腿已到桌沿附近。所以是我选的动作撞桌子，不是 HEFT 走不动；没有逐个接触核对，算推断。也说明**这个任务里“走到桌 1”这一步基本不用走**，出生点已经在伸手范围边上（饼干盒在桌沿内 3–13 cm）。
- 被挡之后参考和实际位置差了约 0.33 m，后面几步一直带着这个差（规划从参考的末尾接着规划），但转身、走 1.4 m、侧移的相对位移都准。正式跑时规划要从实测位置起步。
- **两个版本几乎一样**：原样的 SIMPLE 机器人就够 HEFT 站和走，**不需要改官方机器人的参数**。后面默认用原样，换参数的版本只作对照。
- 速度：HEFT 这套每个控制步墙上约 8–9 ms（含 HEFT 推理、MuJoCo 4 个物理步和渲染），约每秒 110–125 步，约 2.3 倍真实时间（不等墙上时钟）。
- 结果文件（开发机上，没取回 Mac）：`_local/simple/SIMPLE/runs/heft-simple/simple-heft-simple.json`、`_local/simple/SIMPLE/runs/heft-heftparams/simple-heft-heft.json`；日志 `_local/simple/logs/d_heft_simple.log`、`d_heft_heft.log`。

### 场景几何（同一回合，开发机上量的）

| 东西 | x 范围（m） | y 范围（m） | 高（m） |
|---|---|---|---|
| 桌 1 | −0.395 … 0.395 | −0.745 … 1.245 | 桌面 0.55–0.65 |
| 饼干盒 | −0.362 … −0.267 | −0.109 … 0.065 | 0.648–0.870 |
| 桌 2 | −3.44 … −2.44 | −1.195 … 1.195 | 桌面 0.55–0.65 |
| 篮子 | −2.583 … −2.363 | −0.001 … 0.322 | 0.646–0.820 |

机器人出生骨盆 (−0.705, −0.002, 0.747)。篮子在桌 2 靠近桌 1 的那条边上（还探出桌沿 8 cm）。转身后要走到骨盆约 x = −2.1 才能把手伸到篮子上方，**要走约 1.4 m**（官方示教是 1.39 m）。

### 24 s 时限：先估一个数

已经量到的：转 180°（两次 90°）约 4.3 s，走 1.4 m 约 4.3 s。伸手、合手、抬、放、松手还没做，先粗估共 6–8 s，加判定要的 0.4 s，**合计估 15–17 s，在 24 s 之内**。官方示教判成功在 11.8–14.2 s。能力核对时实测；如果实测超过 24 s，开跑前把“按官方 24 秒截”和“放宽时限”两种读法写在这里，不悄悄改官方时限。

另外：HITCH 规划和 Codex 想事情的时候仿真是停着的（我们自己的循环，不等墙上时钟），所以 24 s 只算机器人动的时间，不算模型思考时间。这一点和官方评测（每步等墙上时钟）不同，第 4 步要写明。

### 3b. 完整能力核对（还没做）

用脚本给定的指令（不经模型，物体位置用真值，只为确认“这条链路做得成”）：伸手到饼干盒 → 右手 Dex3 合手 → 抬 → 转身 → 带着走到桌 2 → 手移到篮子上方 → 松手，用官方判定看成功没有，并实测总仿真时间。
