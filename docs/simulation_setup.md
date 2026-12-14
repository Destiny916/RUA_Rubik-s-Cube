# G2 MuJoCo 仿真构建与场景运行

**核对日期：** 2026-12-11

**机器人来源：** EVA-CLIENT `Noietch/EVA-CLIENT`，提交 `3dd210a0be767257a2bf5f7c2ba32e7d3d226c23`，Apache-2.0。

**运行平台：** Windows Python 3.12 与 WSL Ubuntu 24.04.5 / Python 3.12.3。MuJoCo 4.1.0 的 G2 conversion smoke 和 RGB-D 渲染已在 Windows 成功，也已在 WSL 通过 EGL 后端成功。WSL 有可用的 GPU passthrough。下列结果均为仿真检查。

## 安装

```powershell
cd E:\workspace\src\RUA_Rubik-s-Cube
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[test,simulation]"
.venv\Scripts\python.exe -m pytest -q
```

如果只需要 RGB-D 感知、不安装 MuJoCo 仿真依赖，可改用 vision extra：

```powershell
.venv\Scripts\python.exe -m pip install -e ".[test,vision]"
```

在 WSL 中使用相同项目依赖时，创建 Linux 虚拟环境并使用 `.venv/bin/python`。Windows 创建的 `.venv` 不能跨操作系统复用。

已核验的 WSL 环境为 Ubuntu 24.04.5、Python 3.12.3，安装 `python3.12-venv` 后将虚拟环境建在 `/root/.venvs/rua-rubiks-cube`。从 WSL 项目根目录安装 extras 并运行测试：

```bash
sudo apt-get update
sudo apt-get install -y python3.12-venv
python3.12 -m venv /root/.venvs/rua-rubiks-cube
/root/.venvs/rua-rubiks-cube/bin/python -m pip install -e '.[test,simulation]'
/root/.venvs/rua-rubiks-cube/bin/python -m pytest -q
```

只需要 RGB-D 感知且不运行 MuJoCo 时，可以使用 `.[test,vision]` 安装测试和感知依赖。

MuJoCo headless smoke 使用 EGL 渲染。具体执行时需要在 WSL 中从项目根目录调用 `scripts/convert_g2_to_mjcf.py`，并为 smoke-render 指定固定版本 EVA-CLIENT G2 Ominipicker URDF 和输出 MJCF。

获取固定版本机器人模型到缓存目录，转换脚本读取 URDF 相邻的 `meshes/`，不复制或提交厂商资产。

```powershell
git clone https://github.com/Noietch/EVA-CLIENT.git E:\workspace\cache\rua-eva-client
git -C E:\workspace\cache\rua-eva-client checkout 3dd210a0be767257a2bf5f7c2ba32e7d3d226c23
```

## 转换 G2 和生成场景

转换时需提供 G2 Ominipicker URDF 的绝对路径和输出 MJCF 路径。

```powershell
$urdf = "E:\workspace\cache\rua-eva-client\src\robots\zoo\agibot_g2\assets\g2_description\urdf\G2_rokae_ominipicker.urdf"
$build = "E:\workspace\cache\rua-g2-build"
New-Item -ItemType Directory -Force $build | Out-Null
.venv\Scripts\python.exe scripts\convert_g2_to_mjcf.py $urdf "$build\G2.xml" --smoke-render
.venv\Scripts\python.exe scripts\create_mujoco_scene.py "$build\G2.xml" "$build\stationary.xml" --mode stationary_random --seed 41
.venv\Scripts\python.exe scripts\run_mujoco_scenario.py "$build\stationary.xml" "$build\stationary_run"
```

运动后停止模式使用同一转换结果。

```powershell
.venv\Scripts\python.exe scripts\create_mujoco_scene.py "$build\G2.xml" "$build\motion.xml" --mode motion_then_stop --seed 123
.venv\Scripts\python.exe scripts\run_mujoco_scenario.py "$build\motion.xml" "$build\motion_run" --move-duration 1.5 --settle-duration 1.2
```

输出场景旁有 JSON manifest，其中包含 seed、合法 scramble、54 格状态、魔方起始位置和 yaw。运行输出目录包含左右腕 RGB PNG、对齐渲染时刻的 depth NPY 与 `scenario_report.json`。场景创建时从标准面转打乱生成魔方，并在写出场景前通过合法状态校验。

## 目前已验证的仿真能力

- MuJoCo 模型可加载 58 个上游 URDF link，并输出 59 bodies、46 joints、32 个剩余 actuator 和 102 个 G2 自身几何体。51 个 URDF inertial 都通过主轴旋转对角化保留原 link 系惯性张量。场景另外添加桌面、魔方核心及 54 个贴纸。Ominipicker 的 swept-volume base hull 已替换为厂商 convex base mesh，并在左右手各 8 个活动手指 link 上加入对应厂商 convex mesh，总计新增 18 个碰撞几何体。
- 场景运行器把夹爪主关节初值对齐到固定版 EVA-CLIENT G2 初始向量的 `-0.785 rad`。EVA G2 teleop 配置将 `gripper_open=0`、`gripper_close=-0.785`。本机 MuJoCo 直接按 URDF mimic 比率设置关节时，厂商网格指间几何距离随负向角度增大，和 teleop 的开合标签相反。启用 mimic 与球铰闭环时，home 姿态下两组连接点残差为 35–39 mm。将约束与网格单独诊断，释放两个内指从动关节并在角限内优化后，`-0.785 rad` 下内指闭环残差仍为 24.18 mm。故当前场景主关节值仅复现上游 home 向量，不可将其描述为已验证的仿真张开位。开合语义、内指 mimic 和闭环锚点仍需与硬件/厂商模型核对。
- 转换脚本把 `package://g2_description/meshes/...` 安全解析到上游 `meshes/` 目录，将空 material name 规范化，使用上游 14 个 mimic 比例创建 joint equality，使用 4 个自定义闭环关节创建 connect equality，并移除 mimic joints 上的独立 actuator。
- 底盘固定。双臂使用 EVA-CLIENT 发布的初始关节姿态。只针对预抓取位置做过位置 IK 与碰撞抽样检查，当前默认魔方范围限制为 x=0.76–0.87 m、y=−0.10–0.10 m。夹爪现在有逐 link convex 碰撞体，但仍未通过抓取测试。在一组覆盖该桌面区域的固定腕部方向/目标中心静态探测中，未找到同时满足张开时无碰撞、闭合时内外指均接触魔方且基座/腕相机无穿透的姿态；探测候选中仍出现基座与魔方约 38–41 mm 穿透。该探测使用位置型 DLS IK，不是可达性证书，也没有闭合抬升保持。因此当前碰撞几何只提供更真实的接触查询条件，不证明可夹持。当前场景运行器在每个物理步将机器人关节保持在初始姿态，魔方目标运动由可复现的有界轨迹生成，随后由 MuJoCo 接触和桌面摩擦完成静止阶段。
- 在 G2 初始姿态下根据魔方工位中心配置腕部相机外参初值，渲染 640×480 RGB 和 depth。场景运行器输出目标物体模拟位姿和用于回放对照的真值静止判定。
- `cube_vision.py` 已从腕部 RGB 与 depth frame 分割红、黄、绿、蓝、橙和白贴纸组件，按像素位置与深度一致性聚类并投影可见贴纸簇追踪点到世界系。`StableCubeTracker` 连续检查平移速度与 RGB 贴纸外观变化，低置信时不开放静止许可。测试在 MuJoCo 渲染的静止和运动后停止 RGB-D 帧上完成，动态阶段未误报 stable。
- `cube_facelets_vision.py` 接收调用方同步的左、右腕部 RGB-D 视图，每次最多两路，拟合可见贴纸面、3×3 grid 和中心色 face ID，并输出方向规范化的部分 URFDLB facelets。只接受唯一且两两一致、在 `cube_size / 6` 范围内的面中心候选。并列候选返回 `needs_reorient`。测试覆盖稀疏可见面有 5 个贴纸命中时仍可拟合。canonical decoder result 的 mock runtime 接入见下一条。
- `rua_runtime.py` 提供单步 mock runtime。它从 `track_cube_until_stable` 开始，要求目标 ID、世界位姿、近似单位四元数、置信度、线/角速度、稳定时长和未重放的 observation ref 均有效，才开放 `grasp_and_stabilize_cube`。跟踪丢失、目标改变或不稳定报告会清除稳定许可；持有期间收到的 target report 也须匹配目标、保持稳定且引用新鲜。明确 `cube_held_stable`、`held=true` 和匹配 target ID 才允许 inspect、reorient、rotate 或 release。executor 对 held 状态的明确矛盾会进入恢复且不会推进 solver queue。每个 `RuntimeStep` 记录 task/sequence、当前 observation ref 与 runtime wall-clock duration。runtime 累积 canonical decoder partial results，拒绝冲突，且要求每帧面片 observation ref 非空并在 task 内唯一，重抓后也不清除已用引用。只有五面完整且第六面全未知时执行唯一补全，再由确定性 solver queue 调度一项 face turn。每个 turn 必须有 `move_applied`、精确 move 和 post-turn partial-facelet observation，且所有可见 facelet 与预测状态一致、至少一个变化格可见、并能排除其他 17 种面转结果后才推进。缺少、重放、歧义、没有变化位置证据或颜色不符时只开放 `stop_and_reobserve`；executor 明确报告 `needs_regrasp` 时只开放 `regrasp` 与重观测，regrasp 成功后清除旧 solver suffix 并重新读面。释放须报告 `held=false`、匹配目标 ID 和已求解状态，finish 还检查已 release 及执行器 held 状态一致。脚本化 planner/executor 测试覆盖稳定门控、目标运动/丢失、抓取失败、held 状态冲突、重抓后重复帧、regrasp 与重新求解、视觉部分结果合并、reorient、逐 turn 状态核对、恢复、release 和 finish。runtime 输入要求已由调用方转换为结构化 canonical 目标/RGB-D 结果，测试不连接实时 GPT、RGB-D 相机或机器人控制器。
- `cube_kinematics.py` 提供逻辑/运动学 cube backend，使用同一 canonical URFDLB facelet convention 逐个应用 `U/R/F/D/L/B`、逆转和半转，并可回放 solver sequence。它不改变当前单刚体 MuJoCo 场景，也不验证夹爪接触、扭矩或真实层转。
- `scripts/layered_cube_mjcf.py` 提供独立 MuJoCo 层转和 RGB-D fixture。26 个自由 cubie 初始通过 world-anchor weld 固定。每次转动仅释放目标面的 9 个 cubie，将其焊接到该面 hinge carrier，由 position actuator 驱动 quarter/half turn，再按新位姿更新 anchor weld。自动化测试覆盖全部 18 种单面动作、selected 9 / unchanged 17、贴纸法向和 facelet 对照、逆转及 5 步 scramble 加 solver sequence 回放。`render_rgbd()` 输出相机实际渲染的 RGB/depth 与 fovy、世界位姿，将 R 面转动后的视图传给 `RGBDFaceletDecoder`，27 个已知格均匹配预测状态。overhead 单面视图返回 `needs_reorient`。比较真值只在 decoder 输出后单独执行，使用 simulator body pose oracle。该模型的支撑来自世界锚定夹具，不包含真实双臂抓持或接触驱动。
- 在对固定版 G2 模型的探索性腕部相机渲染中，seed 1、3、41 输出有效 partial facelets，分别含 17、25、26 个已知格且与场景真值无 oracle mismatch；seed 0、8 因面中心共识不明确而返回 `needs_reorient`。渲染来自仿真模型，不是实体机器人腕部相机。
- WSL 使用固定 wrist-camera mounts，在空中固定中心位置渲染 AgiBot G2 仿真模型的全部 24 种离散朝向。10 个朝向解出 partial facelets，离线并集为 53/54 格且没有观测分歧，包含五个完整面和 L 面的 8/9 格。将整个 L 面遮为未知后调用 `infer_missing_face`，得到唯一状态并精确匹配场景 scramble。`solve_facelets` 返回 22 步，回放结果为 solved。这是离线姿态扫描与后处理，未执行机器人运动、抓取或 runtime accumulation。
- WSL MuJoCo 4.1.0 EGL G2 转换 smoke 加载 59 bodies、46 joints、32 actuators 和 102 个 G2 geometries，并能渲染左右腕部 RGB-D。完整 G2 stationary scene 渲染 640×480 RGB/depth 且报告 `stable_at_end: true`。seed 123 的 `motion_then_stop` 在 28 次 observation 后报告 `stable_at_end: true`。运行器保持机器人关节在初始姿态。
- Fixture 从 MuJoCo body pose 导出状态面片用于仿真 oracle；这不是相机 observation。伺服达到目标角度前若超出步数上限，fixture 会尝试将 carrier 回零后重新锚定。回滚失败，或转动后的 cubie/贴纸/facelet 状态与预测值不一致时，标记 `requires_reset`，阻止继续动作和 canonical 状态查询，直到调用 `reset()`。
- 安装 `test`、`simulation` 和 `eva-transport` extras 后，Windows 与 WSL 全量测试均为 260 passed，两端各有两条既有的 `urdf2mjcf` Pydantic 弃用警告。

## 双腕 RGB-D 静止判定

场景执行器从同一个 MuJoCo 状态渲染左右腕 RGB 与深度，通过相机世界位姿还原魔方中心和朝向。每帧在 `scenario_report.json` 中带有 `target_report`，其中记录图像证据生成的位姿、置信度、相邻帧速度和连续静止时长。顶层 `stable_at_end` 及每帧的 `stable` 保留为物理状态对照。姿态无法消歧、可见性不足、目标变化或观测不连续时，视觉静止窗口会重新计时。

在实际 G2 MJCF 的固定腕位上，Windows 静止场景（seed 41）从 0.8 s 起满足 RUA 默认的 0.8 s 静止时长。WSL EGL 运动后停止场景（seed 123）的移动区间为 0–1.5 s，期间报告的视觉静止时长始终为零。停止后的第一个完整达到阈值的采样为 2.5 s。另有相机夹具的回归场景在物理停止后只剩一面可解，跟踪器保留未跟踪报告。RUA 的阶段切换在使用 MuJoCo 双 RGB-D 渲染输入和测试执行器的用例中通过。

## Ominipicker 闭环扫角

使用 `simulation` 环境，在项目根目录对转换后的 G2 MJCF 运行：

```powershell
.venv\Scripts\python.exe -m scripts.measure_g2_gripper "$build\G2.xml" --max-angle 0.785 --samples 158 --output "$build\gripper_sweep.json"
```

扫角固定内外指驱动为等幅反向角，各自只在角限内拟合两个影响球铰位置的从动角。终端关节保持零位。报告包含球铰端点残差、驱动/从动限位、径向可达范围，以及厂商内外指 `link4` 碰撞网格的带符号最短距离。负距离表示采样姿态中的网格重叠。结果适用于扫到的从动分支和终端角，使用运动学计算。

Windows 与 WSL 对两只手、两个方向各扫 158 点，得到相同的端点残差和指尖距离。在原方向 `0.785 rad` 时，固定约束端点到自由连杆支点的径向距离为 58.17 mm，两段连杆可达上限约 34.00 mm，四个指链各剩 24.17 mm 的闭环残差。原方向零位的选定从动分支已有约 2.37 mm 指尖网格重叠。反向试算在 `0–0.535 rad` 的端点残差约 0.099 mm，但非零驱动超出厂商角限，扫到的指尖姿态存在网格重叠，且到 `0.550 rad` 时从动关节也触限。仿真开合模型仍需有效的几何与同步关系。

## 视觉定位后的夹持与放置对照

使用上文生成的静止场景（seed 41）及对应的双腕观测报告运行：

```powershell
.venv\Scripts\python.exe -m scripts.compare_g2_grasp_contact "$build\stationary.xml" "$build\stationary_run\scenario_report.json" --output "$build\contact_comparison.json"
```

脚本使用视觉报告里的魔方位姿构造独立碰撞模型，通过 IK 计算右臂预抓取、夹持和抬升位置。试验保留厂商指节网格与 mimic 关系，临时关闭已知不相容的四条球铰约束，魔方由 MuJoCo 自由积分。限力试验使用 1 ms 隐式步进和仿真指节惯量、阻尼，并限制夹爪主关节力矩为 1.0 N·m。机械臂位置伺服试验使用关节驱动器和偏置力补偿，关节运动由仿真积分产生。

| 驱动方式 | Windows | WSL Ubuntu 24.04.5 |
|---|---|---|
| 规定关节位置 | 离桌 51.86 mm，0.7 s 内 350/350 采样双指接触 | 离桌 54.16 mm，0.7 s 内 350/350 采样双指接触 |
| 规定臂关节位置和限力夹爪 | 保持阶段末回到初始高度，616/700 采样由桌面支撑 | 保持阶段末仅升高 10.22 mm，593/700 采样由桌面支撑 |
| 机械臂位置伺服和限力夹爪 | 离桌 47.28 mm，700/700 采样双指接触 | 离桌 47.37 mm，700/700 采样双指接触 |

机械臂位置伺服组使用 0.25 rad 接近倾角和 164 mm 的夹爪基座到魔方中心目标距离。两端峰值指尖法向力约为 8.6 N，保持阶段魔方中心在腕部坐标系中的位移均小于 0.8 mm。保持阶段无桌面支撑，夹爪基座未接触魔方，退开后魔方由桌面支撑。JSON 同时包含用相同规划轨迹直接规定臂关节位置的限力对照。

运动后停止场景使用上文生成的 `motion.xml` 和对应的 `scenario_report.json`。旧报告需重新生成，以包含场景 XML 校验值、最终 RGB-D 观测引用与停止后的魔方状态。

```powershell
.venv\Scripts\python.exe -m scripts.compare_g2_grasp_contact "$build\motion.xml" "$build\motion_run\scenario_report.json" --output "$build\motion_contact.json"
```

运动场景沿用 0.8 s 视觉静止门限。独立的接触试验从停止后的自由关节位置和速度初始化，IK 的目标来自最后一帧双腕 RGB-D 位姿。规划根据可见魔方朝向选择与右臂工作方向最接近的夹持轴并检查分段进场间隙。seed 123 在 Windows 和 WSL 的保持阶段末分别离桌 47.33 mm 和 47.57 mm，700/700 个采样均为双指接触且无桌面支撑。退开后两端均由桌面支撑。该验证覆盖静止 seed 41 和运动后停止 seed 123 的右臂操作。闭环连杆模型、左右臂交接和接触转层仍待验证。

## 双臂交接

使用静止场景 seed 41 的双腕观测报告运行：

```powershell
.venv\Scripts\python.exe -m scripts.run_g2_handoff "$build\stationary.xml" "$build\stationary_run\scenario_report.json" --output "$build\handoff.json"
```

右手通过限力夹持抬起魔方后，左手先移至经过间隙检查的观察位。脚本使用该位置采集的双腕 RGB-D 位姿求解左臂接近轨迹。右手释放要求共享保持阶段连续 0.4 秒都检测到四个指尖接触。右手退出和随后左手独立保持分别要求连续 0.7 秒和 0.8 秒仅由左手双指夹持。阶段报告包含双臂碰撞、桌面接触、支撑连续性及腕部相对位移。接触异常或进场间隙不足时，脚本写入失败报告并返回非零退出码。

Windows 与 WSL 的静止场景均通过，右手退出后左手独立保持均为 800/800 个双指接触采样，整个交接段无桌面接触和检测到的双臂碰撞。夹爪主关节力矩限值保持在 1.0 N·m，继续使用临时停用四条球铰约束的仿真模型。

运动后停止 seed 123 的原观察轨迹在 Windows 检测到约 10 mm 的左内指与右夹爪基座重叠。现在脚本可尝试三个经过 IK、间隙和实时视觉检查的观察位。Windows 对该种子的复现参数为 `--preferred-observation lower`，WSL EGL 为 `--preferred-observation higher`。参数只调整候选顺序。Windows 与 WSL 分别完成 400/400 个四指共享采样、700/700 个左手双指退让采样及 800/800 个左手独立保持采样，整个交接段未出现桌面支撑或双臂碰撞。独立保持段魔方相对左腕的最大位移分别为 1.84 mm 和 10.55 mm。该结果覆盖当前种子与相机配置。

交接前后各记录一次部分面片供对照。静止场景中 Windows 交接后的 16 个已知格中有 1 格误读，WSL 的 16 个已知格均与打乱状态一致。面片须经过后续一致性和合法性校验才能进入求解。

## G2 接触驱动的顶层转动

用已生成的 G2 静止场景运行正向和反向的独立试验。

```powershell
.venv\Scripts\python.exe -m scripts.run_g2_contact_turn "$build\stationary.xml" --move U --output "$build\turn_u.json"
.venv\Scripts\python.exe -m scripts.run_g2_contact_turn "$build\stationary.xml" --move "U'" --output "$build\turn_u_inverse.json"
```

脚本将下两层固定在可达工位，保留原来的 54 个贴纸，并把顶层及其 21 个贴纸装到无驱动铰链。规划依据该工位的位置和姿态，右臂沿目标层旋转轴执行分段 IK 轨迹。夹爪主关节力矩上限为 1.0 N·m，仿真继续暂时停用四条存在几何冲突的球铰。顶层由双指接触带动。转动、松开和静置后，脚本从贴纸几何体的位置和法向恢复 54 格状态，与确定性面转结果逐格比较。张开夹爪沿同一轨迹运行的对照用于确认该轨迹在无接触时不会推动顶层。

| 实测转角 | Windows | WSL Ubuntu 24.04.5 |
|---|---:|---:|
| `U` | −90.05° | −90.39° |
| `U'` | +89.81° | +89.81° |

四次试验松开后的面片均完全匹配，峰值单接触法向力约为 11.0–12.0 N。张爪对照的实测转角均为 0°。

松爪后，右臂沿反向轨迹退开并回到观察位。脚本从同一场景采集双腕 RGB-D，调用与 RUA 运行时相同的视觉验收函数。Windows 与 WSL 对 `U` 各读出 18 格，对 `U'` 各读出 25 格。所有已知格均匹配预期状态，且足以区分目标转动与另外 17 种标准单面动作。JSON 的 `post_turn_vision` 记录部分面片、已知格数、验收结果和失败原因。该试验用仿真贴纸几何恢复动作前的完整输入状态，用双腕图像独立检查动作后的结果。

试验仍采用单右臂和固定下两层夹具。在同一工位进行的左手支撑姿态搜索中，有 114 个候选通过桌面间隙筛查，但均未达到与目标顶层至少 1 mm 的静态间隙。独立的自由魔方双臂试验见下文。

## 带被动顶层的自由魔方左手抬升

用同一个 G2 场景运行左腕支撑试验。

```powershell
.venv\Scripts\python.exe -m scripts.run_g2_layer_support "$build\stationary.xml" --output "$build\layer_support.json"
```

WSL 使用项目虚拟环境中的 Python 和 WSL 生成的场景 XML。脚本将带无驱动顶层铰链的魔方放在窄支撑台上，中心初值为 (0.70, −0.10, 0.811) m。仿真锁住躯干在上游 home 姿态，左臂从张爪预抓取位连续伺服进场、闭合和抬升。夹爪力矩上限为 1.0 N·m，靠指尖接触支撑自由魔方。检查桌面、支撑台、对侧机械臂、躯干网格和待转顶层之间的非预期碰撞。

Windows 与 WSL Ubuntu 24.04.5 分别抬升约 15 mm。0.3 s 保持期均有 300/300 个双指接触采样，桌面与支撑台接触均为零。相对左腕的保持位移约 0.27 mm，顶层偏角小于 0.01 rad，全部 54 格几何状态保持一致。

该试验的抓取目标来自工位坐标。由 home 启动的两段候选转接轨迹在躯干网格检查中被淘汰。右臂双指带动顶层及转后视觉验收仍待接入此自由魔方试验。

## 双臂支撑的自由魔方顶层转动

```powershell
.venv\Scripts\python.exe -m scripts.run_g2_supported_turn "$build\stationary.xml" --output "$build\supported_turn.json"
```

WSL 使用 Linux 虚拟环境里的 Python、WSL 生成的同种场景和 `MUJOCO_GL=egl`。左臂从张爪预抓取位抬起魔方，持续握住下两层。双指接触采用了带扭转摩擦的 MuJoCo 四维接触模型，使用试验系数 0.015 m。夹爪主关节力矩仍限制为 1.0 N·m。待转顶层为无驱动铰链，右臂经避开左腕相机的过渡位进场，沿分段关节轨迹驱动顶层，随后松开并退让。右腕相机重新瞄准后采集双腕 RGB-D。

| 单步 `U` | Windows | WSL Ubuntu 24.04.5 EGL |
|---|---:|---:|
| 右手退让后实测角度 | −89.15° | −89.92° |
| 转动及退让阶段左指双侧接触采样 | 15,050 / 15,050 | 15,050 / 15,050 |
| 魔方接触支撑台或桌面采样 | 0 | 0 |
| 相对左腕最大位移 | 4.80 mm | 4.14 mm |
| 匹配的视觉面片 | 17 | 17 |
| 张爪对照实测角度 | +0.02° | +0.08° |

完整几何终态均与确定性 `U` 结果逐格一致。双腕视觉验收只使用实际渲染的 RGB-D，并能区分另外 17 种标准单面动作。抓取仍使用已知工位初始位姿。右臂拧面的中心与轴向来自转前实拍的双腕 RGB-D，右腕也使用同一个视觉中心重新瞄准。转后读面用转前中心限制贴纸网格搜索，候选中心偏移最多半格。贴纸颜色仍从转后图像读取。验收使用几何状态作为转前完整输入。指尖摩擦系数和转面轨迹补偿量仍需真机标定。场景随机取件和交接后的连续转面、第六面补读以及放置仍待接入。

## 同一仿真中的分层魔方跟踪、抓取和交接

从前文生成的桌面场景直接运行。程序在启动跟踪前为魔方加入被动顶层铰链和搬运时的对齐约束。在同一份 MuJoCo 状态内生成物体运动、采集双腕 RGB-D、等待至少 0.8 秒视觉静止、抓取和交接。检测到静止后，抓取规划只使用最后一帧报告的视觉位姿。交接后用贴纸几何核对合法的初始面片是否保持一致。

```powershell
.venv\Scripts\python.exe -m scripts.run_g2_layered_tabletop "$build\stationary.xml" --output "$build\layered_stationary.json"
.venv\Scripts\python.exe -m scripts.run_g2_layered_tabletop "$build\motion.xml" --output "$build\layered_motion.json"
```

WSL 使用 Linux 虚拟环境、Linux 生成的 XML 和 `MUJOCO_GL=egl`。运动模式加 `--preferred-observation lower_shallow`。静止模式使用默认参数。默认右手退让 65 mm，逆运动学无解时尝试 45 mm，并继续检查接触。

| 场景 | Windows | WSL Ubuntu 24.04.5 EGL |
|---|---:|---:|
| 静止 seed 41 交接前抬升 | 46.98 mm | 46.65 mm |
| 运动后停止 seed 123 交接前抬升 | 46.55 mm | 46.11 mm |
| 每次交接的四指共同持有采样 | 400 / 400 | 400 / 400 |
| 每次交接的左手独立保持采样 | 800 / 800 | 800 / 800 |

四次试验的 54 格几何状态均保持一致。电脑环境、观察位和接触模型会影响交接后的姿态。运动模式最终保持期间魔方相对左腕的最大位移在 Windows 为 12.42 mm，在 WSL 为 0.21 mm。转层前应重新估计魔方位姿并确认支撑手避开待转层。此流程目前运行到交接和保持，顶层约束在搬运阶段保持启用。

## 交接到下两层并解开顶层约束

使用静止场景 seed 41。

```
.venv\Scripts\python.exe -m scripts.run_g2_layered_tabletop "$build\stationary.xml" --lower-layer --output "$build\lower_layer_handoff.json"
```

WSL 使用 Linux 虚拟环境、Linux 生成的场景和 `MUJOCO_GL=egl`。左腕经过观察位，从双腕 RGB-D 获取魔方中心和朝向，计算在下两层夹持的关节目标。仿真左指采用四维接触和 0.015 m 扭转摩擦系数。左手与顶层发生接触时，交接检查立即失败。双手同时持有后，右手释放并退让，左手独立保持 0.8 秒，再在同一仿真中解开顶层搬运约束。

Windows 和 WSL 解锁后各有 1,000/1,000 个左手独立双指支撑采样，期间零桌面接触、零左指与顶层接触，54 格几何状态保持一致。顶层漂移分别为 0.00245° 和 0.00013°，魔方中心相对左腕的最大位移为 0.76 mm 和 0.79 mm。该记录覆盖静止 seed 41 的低位夹持。运动场景仍需适配低位夹持观察位。右腕退让位只能解出一个可定向面。程序用夹持前视觉估计的中心规划右腕新视点，移动时继续验证左手支撑与双臂间隙。Windows 和 WSL 在新的视点均读取 U 和 L 两面的完整 18 格。右手移动和稳定期间的 1,700 次采样均为左手双指独立支撑。

## 从桌面拾取连续执行一次 U

用静止 seed 41 场景从 home 启动。跟踪、右臂拾取、左手低位交接、解锁、持件重定位、转层和转后读面共享同一份 MuJoCo 状态。

```
.venv\Scripts\python.exe -m scripts.run_g2_layered_tabletop "$build\stationary.xml" --turn-u --output "$build\tabletop_turn.json"
```

WSL 使用 Linux 虚拟环境和生成于 WSL 的场景 XML，设置 `MUJOCO_GL=egl`。两端使用同一组工位参数。左臂先将魔方移到转层工位。右臂根据重定位后新采集的双腕 RGB-D 位姿规划 U，通过指尖接触驱动无动力顶层。转动及退让期间每个模拟步检查左手双指支撑、桌面接触和非预期接触。退回观察位后再次用双腕 RGB-D 检验。

| 结果 | Windows | WSL Ubuntu 24.04.5 EGL |
|---|---:|---:|
| 相对于转前的顶层转角 | −90.93° | −90.95° |
| 左手双指持续支撑采样 | 12,300 / 12,300 | 12,300 / 12,300 |
| 魔方接触桌面采样 | 0 | 0 |
| 转后匹配并足以区分动作的面片 | 18 | 18 |

几何读取的完整终态在两端均与确定性 U 结果一致。试验使用固定工位及仿真的指尖扭转摩擦参数，转前完整状态由仿真几何提供。连续多面转动、五面读取和第六面补读、还原后放置及真机联调仍待验证。

## 运动后停止场景的低位交接与解锁后读面

使用运动后停止 seed 123 场景运行 `python -m scripts.run_g2_layered_tabletop <场景.xml> --lower-layer --output <报告.json>`。左腕按该工位标定的观察路径移动，使用末站的新双腕 RGB-D 估计夹持姿态。右腕退让后解开顶层，再从机器人右上方重新观察。

| 结果 | Windows | WSL Ubuntu 24.04.5 EGL |
|---|---:|---:|
| 抓取前连续视觉静止 | 1.0 s | 1.1 s |
| 四指共同持有 | 400 / 400 | 400 / 400 |
| 解锁后左手独立双指夹持 | 1,000 / 1,000 | 1,000 / 1,000 |
| 右腕重新观察期间左手独立双指夹持 | 2,000 / 2,000 | 2,000 / 2,000 |
| 解锁后读到的面片 | 26（U、R、B） | 26（U、R、B） |

交接、解锁和观察期间无桌面接触或非预期碰撞。两端最终 54 格几何状态与场景初态一致。静止 seed 41 的 `--turn-u` 在两端复跑通过。这些观察与抓取参数只在上述种子上验证过。

### 运动后停止场景连续执行一次 U

对同一 seed 123 场景运行 `python -m scripts.run_g2_layered_tabletop <场景.xml> --turn-u --output <报告.json>`。左臂依据解锁后读到的魔方位姿，将持件移至运动场景的转层工位。抵达后重新用双腕 RGB-D 确定转轴。右臂经过过渡位后接触顶层，退回观察位时重新从图像估计魔方位姿。该路径采用仿真标定的指尖摩擦、转面力矩预算，以及为 Windows 与 WSL 分别验证的右腕逆运动学初值。

| 结果 | Windows | WSL Ubuntu 24.04.5 EGL |
|---|---:|---:|
| 转角 | −89.73° | −90.12° |
| 从持件移动到转后观察的左手双指支撑 | 19,100 / 19,100 | 19,100 / 19,100 |
| 转后识别并足以确认 U 的面片 | 25 | 16 |

两端的持件移动、转面和转后观察均无桌面接触或非预期碰撞。转后的完整几何状态与确定性 U 结果一致。视觉验收仍以仿真几何提供的转前完整状态作为参考。全量 pytest 两端各通过 262 项。

## 转后放置

用静止 seed 41 场景运行 `python -m scripts.run_g2_layered_tabletop <场景.xml> --turn-u --place-after-turn --output <报告.json>`。单次 U 通过视觉验收后，左手用双腕 RGB-D 重新估计持件姿态，将魔方转到侧面着桌的姿态。桌面连续支撑 0.7 秒后才张爪，再在桌面支撑下退让。报告同时保留转面结果、放置结果和最终几何状态。

Windows 与 WSL Ubuntu 24.04.5 EGL 均完成张爪和退让。两端张爪期间桌面支撑为 700/700，退让期间为 900/900。末帧魔方中心高约 0.75248 m，无夹指接触。最终 54 格与转后状态一致，两端 pytest 各通过 262 项。运动 seed 123 的放置接近轨迹仍待验证。


## 桌面与持件读面

运行 `python -m scripts.run_g2_layered_tabletop <场景.xml> --inspect-held --output <报告.json>`。程序在确认魔方静止后保存一份双腕 RGB-D 读数，再和低位交接后及补拍时的读数按 URFDLB 位置合并。静止场景第二次补拍时，左手翻转持件，右腕转到能看见原底面的视角。程序通过贴纸所在平面的深度检查筛掉遮挡区域的颜色，返回后用新帧验证位姿。回位门槛为 4 mm 和 5°，最多校正两次。

| 场景 | Windows 面片与回位误差 | WSL Ubuntu 24.04.5 EGL 面片与回位误差 |
|---|---|---|
| 静止 seed 41 | 45 格，1.76 mm、1.46° | 45 格，1.70 mm、1.46° |
| 运动后停止 seed 123 | 33 格，0.73 mm、4.25° | 33 格，0.69 mm、4.07° |

四次连续仿真读到的面片均与仿真参考状态一致。贴纸中心受遮挡时，采样在同一网格和深度平面内扩展，仅接受一致的颜色。静止场景在第一次持件补拍时多取一帧，两端均完整读取 U、F、D、L、B。程序唯一补全 R 面并由确定性求解器给出同一组 22 步，首步为 U。运动场景已完整读取 U、R、B，并读到 F 面 6 格，仍报告 `need_more_faces`。这是读面与解法生成的验证，仍需从该视觉状态执行连续求解。两端各通过 267 项 pytest。

## 使用调用方提供的状态执行首个 U

场景生成器的 `--initial-facelets` 在写入 MJCF 和 manifest 前校验标准 54 格 URFDLB 状态。默认仍由种子生成合法打乱，种子也控制桌面位置和场景运动。

```powershell
$facelets = "BDRRUUUFDLRUURURRULLFLFLBUFRBDDDBLFLDDBRLBBLUFBRFBFFDD"
.venv\Scripts\python.exe -m scripts.run_g2_layered_tabletop "$build\scene.xml" --turn-u --initial-facelets $facelets --place-after-turn --output "$build\supplied_state_place.json"
```

调用方给出完整状态时，这个单步试验要求确定性求解器的下一步为 `U`。抓取和交接后先读取新的腕部 RGB-D，观测到的格色必须与提供的状态一致。转面后再用新帧复核变化，报告包含状态来源、解法队列、转前和转后读数。静止 seed 41 在 Windows 与 WSL Ubuntu 24.04.5 EGL 均通过。转前各核对 15 格，右手接触驱动约 −90.93° 的 U，转后各读到 18 格并通过验收，两端都完成放置。

运动后停止 seed 123 的原打乱仍通过 `--turn-u` 回归。换用上述状态生成运动场景时，左腕在预抓取位置无法从当前相机视角解出两个已定向的面，交接停止。静止场景若先执行完整持件补拍，之后的转面轨迹也仍需调试。Windows 和 WSL 均通过 269 项 pytest。

确定性求解器对单次面转打乱直接返回对应的逆转。测试覆盖六面各三个转法，Windows 与 WSL 各通过 286 项 pytest。将 `U'` 作为单次打乱生成静止 seed 41 后，求解器只输出 `U`。两个主机上默认低位交接视角都缺少第二个可定向的面，试验停在左手交接前。

## 自由魔方的被动转层轴

`build_layered_tabletop(scene, active_face=...)` 在加载时指定 URFDLB 中的一个转层。魔方保留自由关节，选中的外层包含 21 张贴纸和一个无执行器的铰链。建模测试释放定位约束后直接设置铰链角度，核对六面各自的正转、逆转和半转，所得 54 格均与逻辑转动一致。

Windows 和 WSL 各通过 292 项 pytest，静止 seed 41 的 `U` 接触转面、转后视觉复核与放置在两端均回归通过。当前双臂闭环使用 `U` 轨迹。运行中换层、其他面的抓持姿态和连续转面仍待接入。

## 双臂接触执行 U2 并放置

```powershell
.venv\Scripts\python.exe -m scripts.run_g2_layered_tabletop "$build\scene.xml" --turn-u2 --place-after-turn --output "$build\u2_place.json"
```

静止 seed 41 中左手继续支撑，右手完成第一次 U 后松开并退回观察位置。新的双腕 RGB-D 核对第一次转动的结果，重新估计魔方位姿并确定第二次接近方向。第二次夹紧按仿真标定使用 0.5 N·m 力矩上限和 1.8 的支撑指尖滑动摩擦系数。第二次转后重新估计中心并核对新图像。

| 验证项 | Windows | WSL Ubuntu 24.04.5 EGL |
| --- | ---: | ---: |
| 两次接触转角 | −90.93°、−91.27° | −90.95°、−91.28° |
| 两次转后核对的格数 | 18、25 | 18、25 |
| 转面及观察阶段左手双指支撑 | 27,400 / 27,400 | 27,400 / 27,400 |
| 放置张爪阶段的桌面支撑 | 700 / 700 | 700 / 700 |

两端均完成放置，最终 54 格与 U2 预期一致。该场景首次转动的完整参考状态来自仿真贴纸位置，随后以 RGB-D 验证结果推进。两端均通过 292 项 pytest。运动后停止的 U2、跨面转动和求解器自动调度仍待联调。

## 从五面 RGB-D 读数执行求解首步

```powershell
.venv\Scripts\python.exe -m scripts.run_g2_layered_tabletop "$build\scene.xml" --turn-from-vision --place-after-turn --output "$build\visual_first_turn.json"
```

静止 seed 41 在同一仿真回合中依次完成视觉静止确认、抓取与交接、持件补拍和回位。读取 45 格后唯一补全 R 面。确定性求解器使用所得 54 格生成 22 步，执行器选取首步 U，重新观测对准后的魔方并核对格色，再接触驱动转面。仿真贴纸位置用于评测终态。

| 验证项 | Windows | WSL Ubuntu 24.04.5 EGL |
| --- | ---: | ---: |
| 转角 | −89.71° | −89.08° |
| 转后新帧核对格数 | 18 | 18 |
| 转面及观察阶段左手双指支撑 | 15,100 / 15,100 | 15,100 / 15,100 |
| 转后放置 | 通过 | 通过 |

右爪使用经仿真验证的侧向偏移与力矩上限，左腕使用补拍回位后的试验工位。两端 pytest 各通过 292 项，原 `--turn-u2 --place-after-turn` 均回归通过。运动 seed 123 读到 33 格，返回 `visual_state_unresolved`，保持持件并停止转面。该试验只执行求解首步，放置是可选的单步验收。

## 视觉首步后的 D 面换层

```powershell
.venv\Scripts\python.exe -m scripts.run_g2_layered_tabletop "$build\scene.xml" --turn-from-vision --prepare-next-face --output "$build\next_face.json"
```

静止 seed 41 完成视觉首步 U 后，求解队列下一步为 D2。左手根据新双腕 RGB-D 将魔方以 D 面朝上放到桌面。Windows 和 WSL Ubuntu 24.04.5 EGL 均完成张爪和退让，桌面支撑分别为 700/700 和 900/900 个采样。结束时 D 轴朝上。

仿真在桌面稳定后切换被动铰链。程序验证上一步的终态与当前贴纸几何一致，再将同一自由体的内部坐标系和贴纸索引映射到下一面。两端切换后均读回完整的 U 转后状态。模型测试覆盖六面之间切换、机器人状态与格色世界位置保留，以及连续七个跨面几何转动。两端各通过 293 项 pytest。此命令停在 D 面朝上的桌面状态。

加上 `--regrasp-next-face` 后，右腕根据新 RGB-D 抬起同一块 D 面朝上的魔方，左腕补拍后规划交接。Windows 与 WSL 分别抬升 44.11 mm 和 43.19 mm。两端在右手的持稳、抬升和悬空保持阶段均有 2,200/2,200 个双指接触采样。交换支撑时两手共同保持 400/400 个采样，右手张开、退让与左手保持期间左手双指接触覆盖 2,300/2,300。新观测确认 D、L 两面共 18 格，魔方保持 U 后的状态和锁定的 D 层。

## RUA 单技能运行入口

```powershell
.venv\Scripts\python.exe -m scripts.run_g2_rua_runtime "$build\scene.xml" --scripted-planner --output "$build\rua_stationary.json"
.venv\Scripts\python.exe -m scripts.run_g2_rua_runtime "$build\contact-motion.xml" --scripted-planner --output "$build\rua_motion.json"
```

运行入口将确定性求解器、单技能调度和同一 MuJoCo 仿真实例连起来。使用在线调度时，配置 `LLM_BASE_URL`、`LLM_API_KEY` 并去掉 `--scripted-planner`。可用 `LLM_MODEL` 指定模型，默认是 `gpt-6.2-sol`。下表保留脚本化客户端复测结果，在线模型结果见本节后续记录。

| 场景 | Windows | WSL Ubuntu 24.04.5 EGL | 结束状态 |
| --- | --- | --- | --- |
| 静止 seed 41 | 首步 U 转角 −89.71° | 首步 U 转角 −89.08° | 新腕部 RGB-D 核验通过，仍持件，剩余 21 步，下一步 D2 |
| 运动后停止 seed 123 | 读到 52/54 格，回位误差 2.861 mm、4.608° | 读到 52/54 格，回位误差 3.965 mm、3.894° | U、R、F、D、B 五面完整，唯一合法推理补齐 L 面两格，下一步 B2 |

两端带场景资源的全量测试各通过 323 项。动态场景先融合运动与停止时的 28 次腕部 RGB-D 观测，再用持件补拍增加可见格。回位用新观测验证，动态场景持件检查各阶段均有左手双指支撑，无桌面接触与碰撞。Windows 在回位后移动右腕补拍姿态，并保留该观察位置。上述运行在待执行动作超出已绑定的物理技能时写出 `incomplete` 报告，并以状态码 2 退出。

可添加 `--initial-facelets <URFDLB>` 使用与场景清单一致的合法 54 格状态。程序在加载仿真模型前校验状态，确认抓到稳定目标后直接进入求解队列首步。静止 seed 41 的来参模式在 Windows 与 WSL 分别完成 −90.93°、−90.95° 的 U，转前各核对 15 格，转后各核对 18 格，下一步为 D2。若来参已复原，实际放置前仍需用持件观测确认复原。

### 按需补拍缺失面

G2 单技能入口现在把首次持件观察与缺失面补拍分成两次调度。首次观察不足五个完整面时，runtime 进入 `REORIENT_CUBE`，向调度器提供空参数的 `inspect_missing_faces` 和 `stop_and_reobserve`。补拍技能根据当前缺失格选择观察姿态，在同一仿真实例中保持左手支撑，完成双腕 RGB-D 采集和回位。它校验回位误差不超过 4 mm、5°，被动层角漂移小于 0.02 rad、速度小于 0.04 rad/s，并在全部检查通过后提交新的 canonical 面片和观察引用。第一条补拍轨迹仍不足时，可继续尝试四个有界观察转角，耗尽后进入恢复。

2026-12-14 的正常入口复测中，Windows 运动 seed 123 依次调用跟踪、抓取、首次读面、缺失面补拍，读到 52/54 格并唯一补齐 L 面，回位误差为 2.861 mm、4.608°，随后因 B2 尚未绑定而返回 `incomplete`。WSL 静止 seed 41 通过相同四个技能读到 45 格并唯一补齐 R 面，回位误差为 1.699 mm、1.457°，随后完成 U 并在 D2 接近阶段触发碰撞门控。对应报告为 `cache/rua-g2-build/runtime_missing_faces_motion_win.json` 和 `runtime_missing_faces_stationary_wsl.json`。补拍后 runtime 继续逐条执行求解队列，默认技能调用上限为 40，可用 `--max-steps` 调整。

## D 接触转动与 B 面可达性试验

## RUA 入口中的 D2 尝试

静止 seed 41 的 RUA 求解队列在 U 后以 D2 开头。正常运行入口现在把这一条 D2 命令连接到 D 面朝上放置、D 层选择、同一 `MjData` 的双臂重抓、持件工位对齐、右腕相机移位和 `run_d2`。每个准备和对齐阶段保留左手双指支撑、无碰撞、无桌面接触以及新 RGB-D 状态核对门控。D2 控制器在每个 quarter 稳定后读取铰链速度并用新 RGB-D 验证面片。任何阶段失败时执行器返回失败，runtime 不推进求解队列并进入重观测恢复。

复现 WSL 正常入口可运行以下命令。

```bash
cd /mnt/c/Users/Administrator/.codex/worktrees/rua-rubiks-cube/RUA_Rubik-s-Cube
PYTHONPATH=.:/mnt/e/workspace/src/LLM_VLA RUA_G2_TEST_ASSETS=/mnt/e/workspace/cache/rua-g2-build MUJOCO_GL=egl \
  /root/.venvs/rua-rubiks-cube/bin/python -m scripts.run_g2_rua_runtime \
  /mnt/e/workspace/cache/rua-g2-build/wsl-support-scene.xml --scripted-planner --max-steps 8 \
  --output /mnt/e/workspace/cache/rua-g2-build/rua_d2_runtime_wsl_camera.json
```

WSL 运行通过 U、D-up 放置、重抓交接、D 工位对齐及右腕观测。四段右臂过渡均保持左手双指支撑，未观测到桌面接触或碰撞。首次 D 接近阶段触发 `first_D_approach_collision_or_table_contact`，没有执行 quarter，D2 留在队列首位。报告保存在 `cache/rua-g2-build/rua_d2_runtime_wsl_camera.json`。Windows 同一入口此前在工位对齐时以 `carry_path_blocked` 停止，报告为 `cache/rua-g2-build/rua_d2_runtime_win2.json`。带 `--initial-facelets` 的 WSL 运行在 D-up 放置规划时也可能因 `carry_path_blocked` 停止。

独立准备工位 D2 测试仍验证了两次接触转动、每次转后新 RGB-D 核对和合成 D2 状态。它不能替代上面正常桌面运行入口中尚未通过的首次 D 接近与转动阶段。

在 WSL 的独立 D-up 工位试验中，先用新 RGB-D 确定转轴，再通过右爪接触完成一次 D 转动。转角为 −89.05°，左手双指支撑覆盖 12,300/12,300 个采样，右手双指接触覆盖转动阶段 2,800/2,800 个采样，两者均以每指 0.1 N 为门槛。转后 18 格新 RGB-D 足以唯一确认 D，完整仿真面片与确定性结果一致。试验采用 2.0 的仿真指垫滑动摩擦系数，起点为保存的 D-up 持件工位。

从第一转继续使用同一仿真实例，在松爪、退让和右腕补拍后重新读到 D、L 两面，再按视觉位姿规划第二转。第二转右腕夹取偏航 −5°，轨迹终点 −1.427 rad，仿真滑动摩擦系数 2.5，实测转角 −90.92°。第二次搬运、观察与转面共 25,350/25,350 个采样保持左手双指支撑，转动阶段右手也连续双指接触。新读到的 18 格可独立验证第二次 D 和累计 D2。该轨迹仍在独立工位试验中，正常运行入口在下一步 D2 前停止。

运动 seed 123 的左手 B-up 分段搬运在第二段丢失双指支撑，96 个朝上放置候选均未通过路径检查，直接侧向转动未找到可达的右腕轨迹。没有执行 B 面转动。

`scripts/g2_d_face_turn.py` 的 `run_d2` 接收已切换到 D 面、处于准备工位的实时仿真。在 WSL 上设置 `RUA_G2_D2_TEST_ASSETS` 为包含 `d_placed_scene_wsl.xml`、它所引用的模型资产和 `d_workcell_wsl.npz` 的实验目录后，可运行 `python -m pytest -q tests/test_g2_d_face_turn.py`。控制器在同一实例中通过两次接触转面，累计 −3.143294 rad，左手双指支撑 37,650/37,650，转动期间右手双指接触 5,600/5,600。两次转后各有 18 格新 RGB-D 唯一确认 D。最后双手仍持件。带准备工位测试的 WSL 全套通过 324 项。Windows 通过 323 项，跳过该工位测试。

## EVA G2 协议验证

在项目环境中安装可选的 `eva-transport` extra，然后运行 `python -m pytest -q tests/test_eva_zmq_transport.py`。测试在本机临时端口交换消息，校验固定版本 EVA-CLIENT 的关节分组顺序、彩色图像转换、最新有效观测、重复时间戳及目标形状和值。

`EVAZMQClient` 从观测端点读取 `left_arm`、`right_arm`、`head` 和 `body`，按 8、8、3、5 的顺序拼接关节位置。`top_head`、`hand_left` 与 `hand_right` 图像输出为 RGB。EVA G2 的 GDK 节点提供彩色图像，腕部深度需由其他来源提供。动作端点使用 ZMQ PUB，每次调用发送一个 `target="real"` 的关节位置目标。应用状态需根据后续观测确认。Windows 与 WSL 的协议回环已通过。Windows 上还使用 Python 3.12.13、临时依赖和 import shim 启动固定版上游 EVA fake G2 子进程，验证收到 3 路 12×16 RGB 及 8/8/3/5 分组的 24 维关节数据，单次位置目标出现在后续观测中。该实验使用 fake node 的 direct 动力学模式。官方 Python 3.11 环境、GDK 节点和 RUA 技能执行器的联调仍待验证。

## 物理和感知限制

项目转换脚本对 URDF 对称惯性张量执行本征分解，并将主轴方向合成惯性 origin 姿态，保持质心位置与 link 坐标系下的完整张量。原始 51 个 G2 link 张量在转换后均符合正定与物理转动惯量三角不等式，专项数值保真测试通过。专项测试还通过 `_normalize_urdf` 完整入口验证非对角张量保真及 COM 不变。该验证仍不构成夹爪力学精度或物理抓取可靠性验证。

自定义闭环和 mimic equality 已写进转换结果，已完成运动学闭环扫角。仿真已分别验证限力抓取保持、双臂交接和固定夹具上的接触驱动顶层转动。球铰几何、双臂持有状态下的转层及真机仍待联调。RGB-D 相机外参以 G2 初始姿态和假设工位中心自动瞄准，仍须用腕部 RGB 相机实际标定值替换和复核。

G2 桌面场景的机械臂关节保持初始姿态，场景魔方仍是单刚体，不能通过该场景的接触物理执行 `rotate_face`。独立 `LayeredCubeSimulator` 以世界锚定 fixture 实现伺服 hinge/carrier 层转，模拟 turn 完成后从 body pose 读回状态；它没有机器人、夹爪或相机，不能证明真实接触操作。Ominipicker 新增的 18 个逐 link convex 碰撞几何体已通过转换加载与结构测试，但上述桌面区域探测没有得到可用的张开进场、双指夹持组合，尚无抬升保持证据。早期 `StableCubeTracker` 以贴纸簇参考点和外观变化监测运动。RUA 的 `RGBDCubePoseTracker` 则以标定双腕 RGB-D 拟合魔方中心与朝向，并从相邻有效帧估计线速度、角速度和连续静止时长。facelet decoder 和 mock runtime 已在模拟数据上验证部分 facelet 输出、合并与逐步逻辑状态核对，但真实相机颜色/外参泛化、手臂运动补偿、物理重定向后的观测融合和实体 runtime 相机读面尚未验证。桌面 plane 只用于约束中心高度，少面时的完整中心/姿态约束仍有限。

`rubik_partial.py` 的五面唯一补全算法现在由 `rua_runtime.py` 在 mock runtime 中调用。canonical observation accumulation、失败恢复和逐 turn 的视觉 postcondition 检查已有模拟测试。实际 RGB-D acquisition、机械臂重定位后的相机/world 至 canonical 变换、目标跟踪报告输入、RUA 控制器 adapter、低层动作 executor 和物理 postcondition 仍未实现。尚未在 RUA repo、LLM_VLA/EVA cache 中找到 G2 抓取/拧面训练 checkpoint。Windows PnP 检查未发现 G2 控制器或腕部相机硬件，没有进行实体机器人测试。预抓取 IK 只验证无碰撞预抓取点。此前使用 swept-hull 的 55 mm 侧向接触试验约有 18–24 mm 夹爪基座穿透；更换逐 link convex 碰撞网格后的桌面扫描仍无有效 pinch pose，探测候选出现约 38–41 mm 基座穿透。位置型 DLS 探测不是可达性证书，且没有闭合抬升保持测试。`rua_planner.py` 的在线 GPT-6.2-sol 调用结果见上文单技能入口记录。魔方分层物理、完整 pose/angular velocity 估计、抓取、重定向、转面和放置闭环仍待实现。惯性专项测试直接运行 `_normalize_urdf`，确认非对角 URDF 张量在 URDF 规范化后保持 link 系张量不变、COM 位置不变，并输出主轴对角张量。


## 在线 GPT-6.2-sol 单技能仿真记录

2026-12-14，本机复用已配置的 Codex OpenAI-compatible provider，将 endpoint、凭据和 `gpt-6.2-sol` 写入 Windows 用户环境变量 `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL`。终端需重新打开以继承这些变量。模型请求使用应用 User-Agent，当前可用技能的参数 JSON schema 随结构化观测发送，模型输出继续经过原有 validator。

Windows seed 41 普通入口依次收到 `track_cube_until_stable`、`grasp_and_stabilize_cube`、`inspect_cube_state`、`inspect_missing_faces`、`rotate_face(U)`、`rotate_face(D2)`。补拍合计读取 45 格并唯一补齐 R 面，回位误差 1.758 mm、1.457°。U 通过新 RGB-D 的 18 格核验。D-up 放置和重抓后，D 工位路径检查返回 `carry_path_blocked`，运行进入 `REOBSERVE_AFTER_ERROR`，保持 `held=true`，D2 仍为队列首步。报告位于 `E:/workspace/cache/rua-g2-build/live_gpt62sol_runtime_windows.json`。

```powershell
.\.venv\Scripts\python.exe -m scripts.run_g2_rua_runtime `
  E:\workspace\cache\rua-g2-build\scene.xml `
  --max-steps 8 `
  --output E:\workspace\cache\rua-g2-build\live_gpt62sol_runtime_windows.json
```

缺失面补拍、planner、runtime 和 G2 adapter 的带场景资源目标测试在 Windows 与 WSL 各通过 97 项，包含一次本机 HTTP 服务验证和两条既有第三方 Pydantic 弃用警告。在线运行仍受 D2 接触路线及后续跨面技能限制。

## 2026-12-14 后续 D2 与 U2 入口边界

Windows 和 WSL 的 standalone U2 场景各通过两次接触 quarter。每次 quarter 有新的腕部 RGB-D 状态核验，最后几何与 U2 预期一致。这一结果使用 `scripts.run_g2_layered_tabletop --turn-u2`，正常 RUA runtime 的 U2 入口仍因持件 handoff/姿态解码失败，或 supplied facelet 与转前 RGB-D 冲突而未执行 U2。scratch 报告在 `E:/workspace/cache/rua-g2-build/u2_runtime_probe_*_report.json`。不能把 isolated U2 结果记作完整 runtime 的 U2 能力。

Windows D2 搬运诊断将 `carry_path_blocked` 定位到左臂 link 5/6/7 与桌面相交。1,500 个目标姿态的离线检查中，标准偏航偏置下没有 IK 解；绝对偏航扩展中 62 个候选通过静态 35 样本路径门控。最稳健三个候选分别有 9.126–10.281 mm 最小裕度。完整动态复跑中，一个候选因工作台 RGB-D facelet 状态冲突停止，一个完成搬运但在 `first_D_hold_lost_right_bilateral_support` 停止，另一个在右腕观测路径失败。报告为 `d2_carry_search_windows.json`、`d2_carry_robust_candidates.json` 和 `d2_carry_robust_candidate_01.json` 至 `_03.json`。

在 WSL midpoint 上，夹闭使未锁定层偏转约 −0.188 rad。将后续转弧按闭夹后的铰链角补偿至目标 detent 后，保存工位检查点上的第二个 D quarter 实测 −1.572115 rad、速度 0.000227 rad/s，左右双指接触各覆盖全部 2800 个旋转采样，且无桌面接触或碰撞。新的右腕 RGB-D 姿态（yaw −90°、elevation 45°、距离 0.18 m）在不使用闭夹前中心提示时读出 16 格并通过精确 D 状态核验。这是已保存 midpoint checkpoint 上的单 quarter 验证。正常桌面 RUA 全程复跑在第二个 D 转的 `spin_7` 仍失去右手双指支撑，solver 仍保留 D2。报告分别为 `d2_postturn_single_view_wsl.json` 与 `d2_full_runtime_feedback_wsl.json`。

## WSL 正常桌面入口的 D2 验证

静止 seed 41 从桌面开始运行，同一个 MuJoCo 实例完成观察、抓取、U、D 面朝上放置、重抓和 D2。工位高度为 0.875 m。第二次夹取把夹爪移动前的 RGB-D 魔方位姿变换到左腕坐标，并用闭夹后的左腕位姿更新旋转轴。第二段基准取自第一段松爪后的稳定角度。闭夹引起的转层位移和松爪时约 0.036 rad 的回摆计入后续轨迹。

两段分别通过 17 格和 16 格新腕部 RGB-D 贴纸验证。累计转角为 −3.134318 rad，右手松开后的铰链速度为约 −0.000044 rad/s。转面控制器全程 46,500/46,500 样本保持左手双指支撑，两段旋转共 5,600/5,600 样本保持右手双指接触，桌面接触及碰撞均为零。求解队列前移到 `R2 B D' R …`，左手继续持件。

相同 WSL 场景已在线复跑 `gpt-6.2-sol`。模型依次调用跟踪、抓取、读面、缺失面补拍、U 和 D2，最终同样停在 R2。在线报告为 `cache/rua-g2-build/d2_production_gpt62sol_wsl.json`。

WSL 复现命令如下。完整任务因下一步 R2 尚无控制绑定而返回 `incomplete`，D2 通过记录见输出的 `evidence.D2_setup`。

```bash
MUJOCO_GL=egl PYTHONPATH=. python -m scripts.run_g2_rua_runtime \
  /mnt/e/workspace/cache/rua-g2-build/wsl-support-scene.xml \
  --scripted-planner --output /mnt/e/workspace/cache/rua-g2-build/d2_production_wsl.json
```

## 单步复原与跨面测试

Windows 另用合法的单步 `U'` 场景检验完整流程。在线 `gpt-6.2-sol` 从找稳、抓取、执行 U 到放下和结束共调用五项技能。运行提供合法初始面片状态，执行前仍用新腕部图像核对。转角 −1.582667 rad，转后 18 格新 RGB-D 面片符合复原状态，松爪过程 700/700 样本保持桌面支撑，最终为 `COMPLETE`、`held=false`、空求解队列。该场景在位置约 (0.805, −0.075, 0.753) m、偏航 +90°，采用 −0.30 rad 的实验右爪闭合目标。报告位于 `cache/rua-g2-build/uprime_contact_c-0.3_f-1_t1_gpt62sol.json`。该闭合目标目前仅在这组 Windows 场景中复现。

静止 seed 41 的 R2 路径诊断使用正常桌面入口刚核验 D2 的持件状态。右腕停在转后观察位时，576 个 R 面朝上目标中 260 个被携带路径门控拒绝，316 个超出所测腕部工作空间。清开右腕后复查同一组目标，仍无可执行路径。运动后停止 seed 123 的 B2 路径诊断分别预检了 960 个 B 面朝上放置候选、720 个右手换持候选，均在逆运动学或静态净空检查退出。这两组随机场景的跨面操作仍需验证。报告位于 `crossface_r2_entry_carry_wsl.json`、`crossface_b_staged_placement_wsl.json` 和 `crossface_b_handoff_wsl.json`。

### R 面分段搬运和首次转面

从 WSL 正常入口结束 D2 的持件检查点出发，逐点检查发现直接翻转路径主要扫过桌面。分段路线先抬高 35 mm，分四段转至 R 面朝上，再降到约 (0.74, −0.06, 0.87) m。静态搜索得到 25 条合格路线。首条实跑在搬运、保持和拍照的 11,000/11,000 样本均有左手双指支撑，桌面接触和碰撞均为零。新图像确认 R 面朝上，偏离竖直约 3.02°。换到 R 层时两左指仍接触魔方核心，面片状态保持一致。

从该持件状态在 WSL 试验两次 R 转面。以左指扭转摩擦系数 0.04、右爪俯倾 30°、腕部接近距离 0.148 m 完成第一个 R，累计 2,800/2,800 个旋转样本有四指支撑。松爪后实测 −1.595737 rad、速度约 0.000005 rad/s。26 格新 RGB-D 面片唯一确认了 R。第二段接近最后几度时左手外侧指尖碰到转动层，夹取高度和工作姿态的试验仍有接触或可达性限制。整条 `R2` 保留在正常入口的求解队列。试验报告位于 `cache/rua-g2-build/crossface_r2_raised_wsl.json`、`crossface_r2_layer_wsl.json` 和 `crossface_r2_spin_f0.04_wsl.json`。

### R2 换持后的检查点复跑

从已核验的第一个 R 检查点出发，右手先夹稳，再由左手在低 9 mm、俯倾修正 −5° 的位置重新夹持。两手交换支撑及右腕补拍共 12,700 个样本，未触发碰撞和桌面接触。新腕部图像与第一转后已核验的面片一致。重新夹持后的 R 面倾离竖直约 38°，直接规划第二转无法得到完整的腕部轨迹。

右臂退开后，将魔方分段扶正至 (0.74, −0.06, 0.89) m 附近，重新用 RGB-D 确认，再以右爪俯倾 20°、接近距离 0.148 m 执行第二转。双手双指接触覆盖全部 2,800 个旋转样本。松爪后第二转实测 −1.594242 rad，25 格新面片独立确认了此次 R 及累计 R2，累计角度 −3.154257 rad。可复查本机 `crossface_r2_regrasp_targeted_wsl.json` 和 `crossface_r2_after_regrasp_f0.04_h0_up_wsl.json`。桌面正常入口的实验绑定尚未通过，队列仍保留 R2。

### WSL 正常入口连续核验 R2

在线 GPT-6.2-sol 从静止 seed 41 依次调度跟踪、抓取、检查、补拍、U、D2 和 R2。R2 在同一个 MuJoCo 实例上执行。左手先抬高并分段翻转，第一个 R 核验后经右手过渡，左手下移 5 mm 重新夹持，再把 R 面扶正到第二工位。两次转动后分别由 27 格和 25 格新面片确认，松爪后的累计角度为 −3.128850 rad。两次旋转共 5,600/5,600 个采样保持双手双指接触。该技能的 68,170 个采样中没有碰撞或桌面接触。结束时左手持件，队首为 B。

在 WSL 的项目虚拟环境中运行正常入口。模型配置需要 `LLM_BASE_URL`、`LLM_API_KEY` 和 `LLM_MODEL=gpt-6.2-sol`。

```bash
MUJOCO_GL=egl PYTHONPATH=. python -m scripts.run_g2_rua_runtime \
  /mnt/e/workspace/cache/rua-g2-build/wsl-support-scene.xml \
  --output /mnt/e/workspace/cache/rua-g2-build/r2_production_gpt62sol_wsl.json
```

当前标定用于 WSL 静止随机模式、视觉获取初始面片、已核验 D2 的持件状态。B、运动模式的 B2、Windows 的 D2 搬运和真机接入仍待验证。

### B 面朝上与换持诊断

从静止 seed 41 的连续入口保存 R2 后的持件状态，再以 `mj_forward` 恢复派生力。1,080 条分段笛卡尔搬运候选在腕部逆运动学或净空检查处退出。关节路径搜索从 1,800 个终点候选找到 48 个静态合格终点，随后找到两条在接触仿真中通过的 B 面朝上路线。目标中心为 (0.72, −0.14, 0.96) m 和 (0.72, −0.08, 0.91) m。每条路线的搬运、保持与拍照均为 5,350/5,350 个样本保持左手双指支撑，无桌面接触或碰撞，新图像确认面片一致。切到 B 层后，原左手夹持点触及待转层，第一采样即退出。

从 R2 原持件姿态也验证了两次直接交给右手，均在放开左手前保持 450/450 个采样四指接触，放开后 1,750/1,750 个采样有右手双指支撑，新 RGB-D 确认魔方状态。之后尝试右手继续翻至 B 朝上，候选均未通过腕部可达性或净空。对两个 B 朝上检查点尝试右手接近时出现左手双指支撑丢失。报告与检查点存于本机 `cache/rua-g2-build` 下的 `b_after_r2_joint_holds_wsl.json`、`b_live_b_up_joint_1_wsl.npz`、`b_live_b_up_joint_2_wsl.npz` 和 `b_postturn_right_transfer_wsl.json`。求解队列仍为静止模式 B、运动模式 B2。

两处朝上姿态的左爪闭合轴与 B 法线方向点积均约 −0.953，切层后碰到旋转层的是左手内侧指尖。运动 seed 123 另从跟踪到静止的桌面状态走正常右手抓取，左腕移动期间保持右手双指支撑并用新 RGB-D 读取 R/F。该右手持件姿态保存到 `motion_b2_normal_pickup_right_carry_start_wsl.npz`。第一组 72 条 B 面朝上搬运候选因腕部可达性、躯干或双臂净空退出。

运动场景将左臂停到净空位置后，144 条新候选中有 20 条通过静态检查。其中 16 条实跑均通过右手持件的四段翻转和保持，共各 8,800/8,800 个样本保持右手双指支撑。停在原位的相机未得到两个定向面，无法据此确认翻转后的面片状态。另在正常 B2 决策状态验证了从左手交给右手，保存了 `seed123_held_b_locked_handoff_wsl.npz`。翻转和换持使用独立试验入口，尚未推进正常求解队列。

运动 seed 123 的第二条路线从已验证的右手交接状态出发。右爪指尖用 `condim=4` 和 `(2.0, 0.12)` 的滑动及扭转摩擦，搬运时右爪力矩上限为 1.0 N·m。四段各 720 个采样和 650 个悬停采样持续保持右爪双指支撑。左腕移至观测点后，新 RGB-D 观测确认 B 面法线的竖直分量为 0.999622。切至 B 层后又通过 500 个右手双指支撑采样，面片状态一致，无桌面接触及碰撞。对应报告和检查点为 `seed123_held_b_right_torsion_wsl.json` 和 `seed123_held_b_right_torsion_wsl.npz`。

运动 seed 123 的正常 RUA 场景入口已使用 `gpt-6.2-sol` 在线运行至求解器首步 B2。左手持件转姿后交给右手，右手连续四段搬运至 (.74, 0.0, .91) m、附加偏航 60° 的目标姿态。新腕部 RGB-D 读到 16 格且与已验证状态一致，B 面法线竖直分量为 0.999789。选中 B 层后又通过 500 个右手双指支撑采样。B2 准备共 8,600 个采样，无桌面接触或碰撞。报告和检查点为 `seed123_normal_b_preparation_wsl_online_retry.json` 与 `seed123_normal_b_selected_wsl_online_retry.npz`。独立试验从同一搬运姿态重新读面并在左手闭合后完成 450 个双手双指交叠采样。当前右手夹持姿态的完整拨转轨迹仍待验证。

运动 seed 123 的独立 B 拨转试验使用左手夹持非旋转层，右手调整 B 层夹点。首个 90° 转动在 2,800/2,800 个旋转采样内保持两手双指接触，无碰撞或桌面接触。右手松爪并撤离后，腕部 RGB-D 解码 24 格，核对规范 B 转动后的状态。测得角位移 −1.549851 rad，角速度 0.00001938 rad/s。报告为 `seed123_b_quarter_verified_wsl.json`，检查点为 `seed123_b_quarter_verified_wsl.npz`。试验从准备好的交接检查点开始，第二次 B 转动和正常入口的 B2 验证还在进行。角色化校验和转面映射的回归使用本机仿真资产，WSL 360 项通过，Windows 359 项通过并跳过 WSL 专用 D2 资产项。

后续试验在两手继续闭合的条件下，也用 24 格新 RGB-D 复核首个 B 转动，角位移为 −1.555877 rad。相同夹点连续拨动到 180° 的后半段超出腕部逆运动学工作空间。独立试验中，首步松爪撤离后的左手固定持件在第 168 个 1 ms 采样失去一指接触。保留两手夹持或在松爪前调整支撑仍在测试。

在已验证的 B1 检查点新增并实测 `SwitchableCubeLayer.lock_at_detent(verified_facelets=...)`。它将当前 hinge 坐标作为 equality 目标，维持原魔方世界位姿和两手夹点，不把 hinge 归零。WSL seed 123 检查点的锁定角为 −1.556031 rad。左手松爪 650 个采样、撤退 650 个采样后，右手独立持稳 1,200 个采样，右指接触力分别为 3.399、3.284 N；无碰撞或桌面接触。新腕部 RGB-D 的 24 个面片与 B1 状态一致。报告为 `seed123_b_exact_lock_production_method_wsl.json`。另一个锁定后的左核心重抓候选通过 700 个交接采样及 600 个左手持稳采样，指端力约 5.29 N；延长到 4 秒时在第 898 个采样掉指，尚未满足完整第二季度转动时长。回归覆盖锁定角设置、颜色面片保持和重新 select 时复位到零。Windows 359 passed、1 skipped；WSL 360 passed。

运动 seed 123 在脚本化规划器的正常跟踪入口上，贯通了补读缺失面、RUA 请求 B2、B 面朝上、左手夹持核心和右手拨转。试验入口在同一个 `MjData` 内完成首个 B，2,800/2,800 个拨转采样均保持四指接触，无碰撞或桌面接触。锁定前测得角位移 −1.551899 rad、角速度 −0.014727 rad/s，24 格新腕部 RGB-D 确认 B。随后在当前角度锁住 B 层并保留两手夹持。报告和检查点为 `seed123_b1_normal_live_trim07.json` 和 `.npz`。求解器仍保留 B2，等待第二次拨转验证。

静止 seed 41 从 R2 后的姿态先选中并锁住 B，再交给右手。独立路线将魔方放回桌面，目标为 R 面朝上，桌面坐标 (0.70, −0.14) m。右手在四段各 800 个搬运采样、1,300 个下降采样和 500 个就位采样中均保持双指接触。桌面支撑覆盖所有 650 个松爪和 950 个撤离采样，随后新腕部 RGB-D 从 R、F 读取 18 格，核对面片状态。复现报告与检查点为 `b_stationary_right_table_wsl.json` 和 `.npz`。重新抓取与 B 拨转仍在验证。

在线 `gpt-6.2-sol` 复跑运动 seed 123，首个 B 转动后在同一 `MjData` 中完成精确角度锁定及两次支撑交接。右手单独支撑 1,200 个采样，左手重新抓住核心并单独保持 3,000 个采样。下一次右腕观察移动的 1,400 个采样也保持左手支撑，读到与 B1 状态一致的 22 格新面片。报告为 `seed123_b1_normal_live_online.json`，第二次拨转准备检查点为 `seed123_b1_normal_live_online_B2_ready.npz`。B2 仍在求解队列。转段末尾对积分后的仿真副本核验支撑，并记录各指载荷和桌面接触，回归 WSL 361 项通过，Windows 360 项通过并跳过 WSL 资产测试。

静止 seed 41 的 R 面朝上桌面检查点已经完成右手重新抓取。台面支撑覆盖接近和闭爪，右手双指接触覆盖四段各 500 个采样的抬升，新腕部 RGB-D 重新读到 B/R 并核对状态。再从该持件状态执行六段各 600 个采样的旋转搬运和 550 个保持采样，右手持续双指支撑且无桌面接触或碰撞，B 面法线竖直分量达到 0.908082。对应 `b_stationary_right_repicked_wsl.json` 和 `b_stationary_repicked_b_up_wsl.json`，左手拨转仍待完成。
