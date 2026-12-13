# 第三批实验 12（3-12）：把手上的接触力写进模型的观测（P&PBox，HEFT + 运动学规划器，Codex，自己看位置）

状态（2026-12-13，开发机时间）：读法、代码、测试先提交；冒烟和正式回合在这之后跑。本节以下到“结果”之前的内容开跑前写定；开跑以后要改，在“开跑后的改动”一节另记，写明原因和时间。

## 问的是什么

实验 5 的“自己看位置”那一格（`vision_codex`，对照格 `vscx`；gpt-6.2-astra，medium，经 Codex CLI）搬箱子是 1/30（冻结判定，截在宣布完成处）。3-9 对这 30 个回合的保真重放（实验 9 README，`p3e11-b0`）读出：22 个合手前箱子已被碰偏；抬起后 2 s 还拿着的 8 个；抬起后 1 s 两手平均力 < 2.5 N 的 9 个、2.5–5.8 N 的 1 个、那一刻已不在手里的 20 个（参考脚本每只手 17–18 N）。模型从头到尾看不到手有没有碰上东西、夹得多紧。3-11 第 2 步在测“底层加两处改动（碰上就停、夹住保持），模型看到的不变”。

这一格走另一条路：**底层不动（两个开关都关），只把每只手的接触力写进模型每一步的观测**，看模型会不会自己用上、做成。

## 只改一处（开关，默认关）

- **观测**：`robot` 里多一栏 `hand_force_n`，形如 `{"left": 12.3, "right": 0.0}`。每只手的数 = 仿真里这只手的 `<side>_hand_*` 各连杆和 `<side>_wrist_yaw_link` 的接触合力大小之和（牛，一位小数）。这就是 3-11 的 `KVLA_HAND_FORCE_LOG=1` 记进 `steps.jsonl` 的 `hand_force_n` 的同一个读法（`agentic/arena/command_loop.py` 的 `hand_forces()`；这里机器人不和自己碰撞，所以是和机器人以外的东西的接触力），取的是问模型的那一刻。
- **提示词**：只在观测标题下加一句（`exp12_force.FORCE_SENTENCE`）：
  `Each observation also reports the contact force on each hand in newtons (robot.hand_force_n); 0 means the hand touches nothing.`
  不加任何“该夹多紧、该压多深、碰到就停”之类的话，不说碰着的是哪个物体，不给物体真值（自己看位置那一格本来就不给）。
- **开关**：命令端 `p3e12_harness.json` 的 `vision_force_codex` 条目 `contact_force: true`；仿真端 `KVLA_HAND_FORCE_OBS=1`（每次请求带上两只手的力，`steps.jsonl` 也照 3-11 的读法记下）。命令端开着而仿真端没送力，模型那一步直接报错（两端不会悄悄对不上）。
- **开关关着时和对照格逐字节相同**：`make_commander` 在 `contact_force` 关着时返回实验 5 的 `VisionCommander` 本身。测试（`test_p3e12.py`）核对了：提示词模板相同；同一个观测、同一张图拼出的整段提示词 sha256 相同；仿真端送了力、命令端关着时也相同。提示词文件：对照格 `experiment5/vision-prompt.txt` sha256 `3395cbd4…57ccc87f`；本格 `force-prompt.txt` sha256 `d547a6b2…9123642`（驱动开跑前核对这个数），两者正文只差加的那一行（`diff` 只有这一行）。生成的模板本身（不含文件头）：对照 sha256 `8e3e8970…cb0707`，本格 `00c6d260…cd2c6d`。
- 共用代码只加不改、默认关：`agentic/arena/command_loop.py`（`KVLA_HAND_FORCE_OBS`，加 10 行）、`kimodo_vla/agent/loop.py`（把请求里的 `hand_force_n` 存成 `loop.hand_force`，加 6 行；回路自己不用它，也不放进观测）。新文件都在本目录。

## 和对照格 `vscx` 逐项对照（开跑前写定）

| 项 | 对照格 `vscx`（实验 5） | 本格 `fcx` |
|---|---|---|
| 回合表 | `exp3eval-pp_box-episodes-sub30.json`（固定 30 个） | 同一个文件（驱动核对 sha256 前缀 `6a03ffc49fe0afec`） |
| 模型 / 档位 / 超时 | gpt-6.2-astra / medium / 300 s（`codex_gpt`） | 同（同一条 `codex_gpt`，没改） |
| 命令行程序 | `_local/tools/codex/codex`，codex-cli 0.174.0，sha256 `3ad531ae…` | 同（驱动核对） |
| 登录 | `CODEX_HOME=_local/codex-home`，ChatGPT 订阅登录 | 同（驱动核对；不用 `/root/.codex`） |
| 出口 / 节点 | 美国，美国 Z02 | 同（驱动核对，不对就停） |
| 机器 | T2M-PLUS | T2M-PLUS |
| 提示词 | `vision-prompt.txt`（冻结 c7dfe88 的提示词 + 自己看位置的改动 + 放哪一层那句） | 同 + 一句力的说明 |
| 观测 | 机器人自己的状态、相机位姿和内参、测距结果、预算 | 同 + `robot.hand_force_n` |
| 规划器、跟踪器、上限 | HITCH 运动学规划器、HEFT、`codex_gpt` 的上限；指令 40、调用 60、测距 30 | 同 |
| 运行参数 | `--steps 7000 --tracker heft --after-success-steps 1500 --gpu-min-free-mib 16384 --done-tail-s 6`，`--refusals`、`--tries` 默认（30、2） | 同 |
| 并行 | 4 个回合位（`--gpus 1 1 2 2`） | 4 个回合位（卡按当时空闲排，见“资源”） |
| 底层开关 | 没有（当时还没有） | `KVLA_CONTACT_GUARD_N`、`KVLA_GRIP_HOLD`、`KVLA_BOX_CONTACT_BODIES` 都不设（驱动核对） |
| 代码 | 7b19594 | 本分支（3-9 第 2 步在开发机上跑的 2374ef6 + 3-9 分支 28ef4f0 + 本格的改动）；7b19594 以后对照格走到的代码只多了默认关的开关和只记日志的字段（`backends.py` 多记 CLI 报的模型名） |
| 日期 | 2026-12-10 | 2026-12-13/14 |
| DDS 域 | 84 | 另取一个没人用的（驱动开头记下） |

## 读法（开跑前写定）

都在开发机上算，数字写进本文件；不往 Mac 取任何文件。

1. **主比较**：冻结的判定程序（`exp5_analysis.judge_run`，不改），截在宣布完成处的成功，和 `vscx` 的 1/30 逐回合配对（同一个回合表的 30 个），精确 McNemar（双侧）。**提高 ≥ 25 个百分点且 p < 0.01 → 写“有用”**；否则写“说明不了”。带 6 s 空跑的读法（`judge_run` 的整份日志）并列报，带 Wilson 区间，不另下结论。
2. **联合判读**（和 3-9 第 2 步写定的一样，README of experiment 9 “九”；用 3-9 的 `p3e11_b.py` 原样读，`--orig-prefix exp5eval-pp_box-vision_codex-vscx- --replay-prefix p3e12eval-pp_box-vision_force_codex-fcx-`）：三个中间读数逐回合配对，各报 2×2 和精确 McNemar 的 p：
   - **合手前被拨动**（从第一条记录到第一条执行了的合手，箱子转过 45° 或挪过 9.95 cm）；
   - **抬起后 2 s 还拿着**（`p3e9_xtask` 的抬起读法）；
   - **带进放置区域**（`exp5_analysis.staged` 的“到了放置区域”，截在宣布完成处）。
   结论（事先定）：主比较过线 → **“有用”**；主比较没过线，但“合手前被拨动”或“抬起后 2 s 还拿着”至少一项配对 p < 0.01 且方向变好 → **“模型用上了接触信息、补上了这一环，成功率没上来”**；都没有 → **“说明不了 / 没用上”**。
3. **机制读数**（只作描述，不做检验；脚本 `p3e12_mech.py`，开跑后、读主结果前写好提交，只读）：
   - **抬起后 1 s 每只手的力**：`p3e11_b.py` 的 `force_1s`（抬起指令结束后 0.9–1.1 s，`box_contact` 每只手的中位数）和它的分档，两格并列；和对照格“拿着的里两手平均 < 2.5 N”比。
   - **模型在力为 0 时合手的次数**：本格每条执行了的合手指令（`hand` 里某只手 `close`），那只手在那一刻给模型看的力（`hand_force_shown`）是不是 0.0；报次数和占全部合手的比例。两格可比的读法另报一份：合手那一刻那只手对箱子的力（`steps.jsonl` 的 `box_contact`）< 0.05 N 的次数（对照格没记 `hand_force_n`，只能用这个）。
   - **第一次碰上以后模型下一条指令**：本格取模型第一次看到某只手的力 > 0 的那次调用；两格可比的读法取第一次某只手对箱子的力 ≥ 1 N 之后的第一次调用。它回的那条身体指令分成：合手（`hand` 里有 `close`）；伸手往前（`hand_pose`，两只手腕目标的中点离箱子中心——日志里的真值，只用于分析——比当时近了 1 cm 以上）；伸手后退（远了 1 cm 以上）；伸手没怎么动（±1 cm 内）；其他（走、转、骨盆高度、躯干前倾、宣布完成）；没有下一条（回合结束）。报每类回合数。
   - 用量：Codex 调用数（含测距）、失败数、“助手回复以外的条目”数、输入输出 token、每次调用耗时；结束方式；规划器拒收数和理由。

## 限定语（每个结论都带）

- 一个模型（gpt-6.2-astra 经 Codex CLI，medium；Codex 自己带约 2.5 万 token 的指令，不是裸模型），每格一次运行、未重复；同一张图同一提示词两次回复不完全一样，逐回合复现不了。
- 接触力是仿真给的全手合力（各连杆合力大小之和，方向相反的力不抵消、也不分是谁碰的），没有噪声；真机上未必测得到这个量。
- 只在 HEFT + 运动学规划器、P&PBox、固定 30 个回合上；物体位置模型要自己测（自己看位置那一格）。
- 这一格是 2026-12-13 晚上看了 SIMPLE 开环重放的结果之后加的；加的时候 3-11 第 2 步还没有任何结果。
- 提示词比对照格多了一句话（只说明这一栏是什么），所以严格说差的是“多一栏数 + 一句说明”，不只是“多一栏数”。
- 对照格是 2026-12-10 跑的，代码 7b19594；本格是 12-13/14 跑的，代码不同（差别见上表，都默认关或只记日志），同一台机器、同一个程序文件、同一个出口和节点。

## 跑法（开跑前写定）

- **代码**：本 README 所在的提交之后不再改实验代码（`p3e12_mech.py` 是只读的分析脚本，另提交）。开发机上用自己的工作目录 `_local/worktrees/p3-exp12`（git worktree），不碰 3-9 的 `p3-exp11d`。
- **驱动**：照 3-9 第 2 步的 `_local/runs/p3e11-step2.sh` / `p3e11-step2-driver.py` 改，放在 `_local/scratch-p3e12/`：
  - 同样的五项启动核对（出口美国、节点美国 Z02、ChatGPT 订阅登录、codex-cli 0.174.0 且 sha256 相同、`CODEX_HOME` 是实验自己的文件夹且没有 config.toml），加上：模型表里还有 gpt-6.2-astra 和 medium、提示词文件 sha256、回合表 sha256、工作目录的提交且干净、环境里没有按量付费的密钥变量（只查变量名，不显示值）、`KVLA_HAND_FORCE_OBS=1` 而三个底层开关都没设。
  - 断网判定、看守同 3-9：一次调用只因网络断了失败的回合，这一格跑完后移到 `infra-failed/`、原样重跑，最多 3 轮；回合里 Codex 接口断或开发机自身断网 10 分钟内 3 次、或任何别的 Codex 失败（限流、用量限制、登录失效）→ 全停、报总控，不自己降并行硬撑。Mac 到开发机的 ssh 断不算。
  - 调用上限 1,800 次（每次 Codex 调用都算，含测距、含移走重跑的回合），到了就停。
  - 加一条（实验 4 的教训）：启动时显存不够、两次都一步没走的回合，跑完后用同样的命令补跑，记下来。这不是挑回合重跑。
- **冒烟**（不算结果，标签 `fsm`）：开发布局 90012 一个回合，找一张剩 ≥ 10 GB 的卡。看的是：模型的观测里有 `hand_force_n`、提示词是 `force-prompt.txt` 那份、碰上箱子时力不是 0、日志里 `hand_force_shown` 和 `steps.jsonl` 的 `hand_force_n` 对得上。冒烟只看“通没通”，不改规则；要改就停下报总控。
- **正式**（`p3e12eval`，标签 `fcx`）：固定 30 个，每个一次，带 6 s 空跑。等 3-9 第 2 步跑完让出卡 2、3 再开；或者有卡剩够位置时先开 2 个位置。每次起回合前看显存，不挤掉别人的回合（启动器的空闲显存检查照旧）。最多 4 个并行。
- **交付**：代码和读法提交后报总控一次；冒烟过了报一次；主结果一出单独提交、发总控，机制读数随后。目标开发机时间 12-14 08:00 前有主结果；来不及就报跑完了几个，不凑数，不提前读没跑完的格。
- 每格判完在开发机 `_local/bundles/` 打一个文本包（不含录像），报文件名、大小、sha256。

## 代码和测试

- `exp12_force.py`：`ForceVisionCommander`（继承实验 5 的 `VisionCommander`，只多 `force_template` 和 `shown` 里的 `hand_force_n`；每条记录多一个 `hand_force_shown`，进 `vlm.jsonl`）、`make_commander`。
- `p3e12_harness.json`：`extends` 实验 5 的配置，只加 `vision_force_codex`；和 `vision_codex` 只差 `file` 和 `contact_force` 两项（测试核对）。
- `force-prompt.txt`：本格的提示词模板（测试核对和代码一致）。
- 第二格：`exp12_principles.py`（`PRINCIPLES`、`principles_template`、`make_commander`）、`p3e12_harness.json` 的 `vision_principles_codex`、`principles-prompt.txt`；`test_p3e12.py` 加 4 个测试（这一段只加在 FRAMES AND UNITS 前、没有数字和箱子、提示词文件和代码一致、命令端就是对照格的 `VisionCommander` 只换模板且开关关着逐字节相同、配置只差两项）。
- `test_p3e12.py`：8 个测试（不开仿真、不调模型）——模板只多那一句、位置在观测标题下、那句里没有 grip / squeeze / press / stop / box / object；开关关着时整段提示词和观测 sha256 和对照格相同（仿真端送了力也一样）；开关开着时观测只多 `hand_force_n`（一位小数）、记录的观测不被改动、仍没有物体真值；开关开着而没收到力时报错；配置只差两项；回路和仿真端加的那几行在。
- Mac 上全套测试（`tests agentic/tests agentic/pilot_experiments2 agentic/pilot_experiments3`）：本分支 357 通过、13 跳过；改动之前的基线（9330e06）349 通过、13 跳过——多的 8 个就是本格的测试，原有测试结果不变。加第二格以后（945e2cd 之后）：361 通过、13 跳过（基线 349 + 本实验 12 个），同一个收集错误。`p3e12_mech.py` 原来把开发机的回合目录写死在代码里，被仓库的 `test_repo_hygiene` 查出来（945e2cd 时 1 个失败），改成用共用的 `agentic/scripts/paths.RUNS`（开发机上由 `KVLA_AGENTIC_RUNS` 指到同一个 `_local/runs`），读法不变。两边都有同一个收集错误：`experiment2/test_exp2_funnel.py` 里一个嵌套引号的 f-string，Mac 这份 Python 不认（基线就有，和本格无关，没改它）。

## 两种拿住和漏斗（两格都报，读结果前写定）

总控 12-13 22:0x 加的，只做描述，不做检验、不下结论；本格（`fcx`）在读它的任何结果之前写进来，第二格（`pcx`）开跑之前写进来。

- **拿住（一）：第一次抬起后第 2 秒还拿着**。就是联合判读里 `p3e11_b.py` 的“抬起后 2 s 还拿着”（第一条抬起指令结束后 2 s），对照格 8/30。
- **拿住（二）：整个回合里曾连续拿住 2 s**。3-2 的 `exp2_funnel.py`（不改，sha256 前缀 `fe98827f789303ee`）漏斗第 3 关“拿住至少 2 s”：两手合着、箱子中心比开局高出冻结阈值 `lifted_height_m` 以上，连续 2 s。对照格 22/30。
- **漏斗**：`exp2_funnel.py --cell <格> <文件夹>` 原样出一列（累积通过数，九关加冻结判定两行）。对照格在开发机上用同一个脚本重算过一遍（12-13 22:1x，只读对照格），和 3-2 的数一样：两手合上 30 / 抬起 5 cm 29 / 拿住至少 2 s 22 / 参考开始搬运时还拿着 14 / 带进放置区域 4 / 放到层板上 3 / 两手离开 3 / 松手后 5 s 还在 2 / 模型正确说了完成 2；冻结判定截在说完成 1、带 6 s 空跑 3。（总控消息里的 30 / 29 / 22 / 14 / 4 / 3 / 2 是同一列，没列第 7 关。）第 4 关的“参考开始搬运”在没有参考的格里是“抬起后第一条执行了的走或转”（脚本原有的读法）。
- 每格的文件夹：开发机 `_local/scratch-p3e12/cells/<标签>/` 里放指向各回合的符号链接（不复制、不改原回合）。

## 第二格：只给操作原则（总控 12-13 22:0x 加，开跑前写定）

**问的是什么**：和“接触力给模型”那一格并列，用来区分“缺信息”和“缺操作知识”。这一格模型看到的信息和对照格完全一样（不给接触力），只在提示词里多一段操作原则。

**只改一处**：提示词在 THE ROBOT 和 FRAMES AND UNITS 两段之间加一段（`exp12_principles.PRINCIPLES`，原文如下，提交后一个字不再改）：

```
HANDLING AN OBJECT
- Two hands hold an object by pressing it inward between them. Once both hands have closed on it, every later "hand_pose" (the lift included) must keep both wrists pressing in on the object: the distance between the two wrists must never become wider than it was when the hands closed on it.
- While holding an object, keep the two hands' positions and orientations relative to each other unchanged when you walk or turn.
- A command the planner refuses was not carried out: do not treat its target as reached.
- Base every decision on the wrist positions measured and reported after the previous command (robot.wrists in the observation), not on the targets you sent.
```

- 四条对应总控给的四条（夹住靠往里压、合手后每条 hand_pose 包括抬起两腕都继续往里压且间距不比合手时宽；拿着走或转时两手相对位置和朝向不变；规划器拒收就是没执行；依据上一条之后报回来的实测手腕位置，不依据发出去的目标），措辞按提示词已有的指令名（`hand_pose`、`walk`、`turn`、观测里的 `robot.wrists`）改顺。没有任何数值（测试核对这段里没有数字）、不提箱子和架子、不给参考脚本、不给任务坐标、不练习。
- 开关：`p3e12_harness.json` 的 `vision_principles_codex` 条目 `principles: true`。`make_commander` 返回的就是实验 5 的 `VisionCommander`，只换了提示词模板；关着时和对照格逐字节相同（测试核对整段提示词 sha256）。这一格不许同时开接触力（`contact_force` 开着就报错），仿真端 `KVLA_HAND_FORCE_OBS`、`KVLA_CONTACT_GUARD_N`、`KVLA_GRIP_HOLD`、`KVLA_BOX_CONTACT_BODIES` 都不设（驱动核对）。
- 提示词文件 `principles-prompt.txt`：sha256 `eba25338…f360353ac`；和对照格 `vision-prompt.txt` 正文的 `diff` 只有这一段（6 行，含段后空行）。
- 其余设置和对照格逐项相同，同上面“和对照格 `vscx` 逐项对照”那张表，差别只有：提示词多这一段、观测不多任何东西、命令端条目 `vision_principles_codex`、代码是本分支的提交（含这一格的文件）。

**读法**（和本格完全一样，开跑前写定）：
1. 主比较：冻结判定截在宣布完成处的成功，和 `vscx` 1/30 逐回合配对，精确 McNemar（双侧）；提高 ≥ 25 个百分点且 p < 0.01 → “有用”，否则“说明不了”。带 6 s 空跑的读法并列报。
2. 联合判读：同上（`p3e11_b.py` 原样，`--replay-prefix p3e12eval-pp_box-vision_principles_codex-pcx-`），三个中间读数各报 2×2 和 p，三种结论的规则同上。
3. 两种拿住和漏斗：同上一节，只做描述。
4. 机制读数：`p3e12_mech.py` 原样（这一格没有给模型看的力，只有和对照格可比的那几项：合手时那只手对箱子的力 < 0.05 N 的次数、第一次对箱子 ≥ 1 N 之后的下一条指令、用量、结束方式、拒收）。另加一项只描述的：合手以后每条执行了的 `hand_pose` 的两腕目标间距，比合手那一刻（两手都合上的那条 `hand` 指令结束时）实测两腕间距宽了多少，从那次合手算到下一次有手张开为止；只算两只手都给了位置的 `hand_pose`。报这样的指令条数、其中宽了 > 0 的条数和宽了 > 1 cm 的条数，两格和对照格并列，看模型照没照第一条做。

**限定语**：同本格（一个模型、一次运行、只在 HEFT + 运动学规划器 + P&PBox 固定 30 个上）；加：这一格是 12-13 晚上 22 点、本格还在跑、没有任何结果时加的；四条原则是总控按前面实验的失败环节写的（合手后放宽、拿着时两手相对位置变、把拒收当执行了、依据发出的目标而不是实测），所以是“告诉它我们已经知道的失败点”，不是一般的操作常识；提示词多了 689 个字符。

**跑法**：
- 等 3-9 第 2 步 30 个跑完再起；起之前先回总控进度和要用的卡。2 个位置，16 GB 门槛照旧，卡 1、卡 3 留给 3-9（除非总控另说）。同时调 Codex 的回合总数不超过 6（本格 2 + 这一格 2 + 6.3 那一格 2）。
- 开发机上自己的工作目录 `_local/worktrees/p3-exp12p`（这一格的提交），不碰本格正在用的 `p3-exp12`（72d117f）。驱动 `_local/scratch-p3e12/p3e12p-driver.py` 照本格的驱动改：命令端 `vision_principles_codex`、提示词文件核对 `principles-prompt.txt` 的 sha256、开关核对四个都不设、标签 `pck` / `psm` / `pcx`、DDS 125（不在总控说的 113、115–122、131 里，也不和本格的 124 共用）、日志 `p3e12p.log`。启动核对、断网规则、3 轮重跑、调用上限 1,800、启动没起来的回合补跑、`--refusals 600`，都和本格一样。
- 冒烟：开发布局 90012 一个回合，只看接口通、那一段确实进了提示词（核对实际发出的提示词长度比同一观测下对照模板长出这一段），不算结果。
- 结果一出单独提交、发总控；本格的主结果优先。

## 开跑后的改动

- 2026-12-13 18:2x（冒烟开跑以后、任何结果之前）：上面 `force-prompt.txt` 的 sha256 原来写成 `0eb045e5…`，是我改文件头之前算的；实际提交的文件是 `d547a6b2…`（Mac 和开发机上算的一样），驱动核对的也是这个。只改了这个数，文件和代码都没动。
- 同一时间：机制读数的脚本 `p3e12_mech.py`（只读）写好提交，读的就是上面“读法”3 写定的几项；在对照格上试跑过一次核对（调用 1459、拒收 381，和实验 5 README 的对照格读数一致），本格任何回合都还没读。
- 冒烟（12-13 18:18–18:39，T2M-PLUS 卡 1，DDS 124，不算结果）：通。46 次 Codex 调用，0 次失败，用完 40 条指令结束。每次调用给模型看的力（`hand_force_shown`）和 `steps.jsonl` 的 `hand_force_n` 一位小数内相同，没碰东西时是 0.0，合手抓着时 34.6 / 36.3 N 这样的数。保活前后都在。只看了“通没通”，没看成败。
- 18:41（正式开跑时）：总控 12-13 18:3x 的安排——先开 2 个位置，哪张卡剩 16 GB 就起，不挤 3-9 第 2 步；DDS 不用 113、115–122、131（本格 124）。当时卡 3 和卡 1 有第 2 步、卡 0 有 3-9 的重放、卡 2 有 3-10 的 SIMPLE，所以 2 个位置都排在卡 2（`--gpus 2 2`），等 SIMPLE 退出、剩够 16 GB 再起。为此驱动给启动器传 `--refusals 600`：每个回合最多等卡 600 次、每次 60 s（对照格用默认 30）。这只管“卡忙时启动器等多久”，卡不够时回合根本没开始，不影响回合本身；3-9 第 2 步的加位置那一路也是 600。
- 18:43–18:44 重开：18:41 起跑后 SIMPLE 刚好退出，两个位置都在卡 2 起了（g0r00、g0r01）。总控 18:4x 改了安排：卡 0 和卡 2 各一个位置（`--gpus 0 2`，卡 0 跟 3-9 的重放先到先得），卡 2 先给 3-9 第 2 步的第 4 个位置，卡 1、卡 3 不去。我按进程号停了自己的驱动和那两个回合（停的时候两个回合都是 0 步、0 次模型调用），两个空文件夹挪进 `infra-failed/*-restart-20261213-1843`，用同样的设置以 `--gpus 0 2` 重开（18:44:09，启动核对全过）。没有任何读数被看过。
- 12-13 22:1x（本格正式 30 个还在跑、任何回合的结果都没读之前）：总控加了两种“拿住”和一列漏斗，两格（本格、下面的“只给操作原则”格）都报，只做描述，不做结论，见下“两种拿住和漏斗（两格都报，读结果前写定）”。同时加了第二格，见“第二格：只给操作原则”。
- 12-13 22:2x，总控确认：945e2cd 那一段和第二格的读法定稿不再改；漏斗对照列以开发机重算的 30 / 29 / 22 / 14 / 4 / 3 / 3 / 2 / 2 为准；机制读数里“合手后目标腕间距有没有变宽”保留——它是两格开跑（第二格）/ 读结果（本格）之前加的，只做描述，两格都报。第二格的起跑条件：3-9 第 2 步的驱动自己退出以后（s2cx 有 30 个 `episode.json` 且驱动进程不在）再起冒烟，冒烟过了直接起正式 30 个，卡 3 两个位置，DDS 125。

## 结果

（待跑）
