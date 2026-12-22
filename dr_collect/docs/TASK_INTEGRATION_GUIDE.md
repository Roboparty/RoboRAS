# `dr_collect` 任务接入接口说明（`1210qimai` 数采主干）

本文档面向需要在 `Roboparty/RoboRAS` 上**复用 `1210qimai` 数采主干并接入新操作任务**的工程师与 AI Agent，全部路径、字段、形状、单位与退出码均核对自本仓源码。

---

## 1. 整体架构与五阶段流水线

```text
Stage 1  场景与域随机化组装 (USD + DR)
         compose_reach.py -> case/{scene.usda, case.json, scene.json, plan.json, domain_randomization.json, roboras_dr.json}
            |
Stage 2  MuJoCo 250 Hz (4 ms) 物理仿真与专家规划
         physics_reach.py / run_r6_mujoco.py -> case/episode/{poses.npz, trajectory.npz, raw_physics.npz, common_command_readback.json, ...}
            |  退出码 0=接受 / 42=正常物理拒绝 / 其他=基础设施故障
Stage 3  Isaac Sim 6.1 纯运动学回放渲染（无 PhysX，支持多卡/多机渲染池）
         render_isaac_r6_61.py -> rgb_snapshots.npz, camera_calibration.json, raw-episode.hdf5, roboras_dr_render_readback.json
            |
Stage 4  111data HDF5 导出、数据集汇总与审计
         roboras_export.py + collect_spec.py:manifests() + run_collect_1207qimai.sh --audit-only
         -> <out>/<split>/<slot>/episode.hdf5 + contexts.npz + *_manifest.json + normalization.json + AUDIT_1207QIMAI.json
            |
Stage 5  闭环策略评测（可选）
         eval_protocol.py (`ras-policy-jsonl/1`) <-> render_isaac_r6_61.py --serve PORT
```

### 仓内内置内容 vs 外部二进制资产

- **本仓库已内置**：`1210qimai` 全部主干 Python/Bash 代码、标定参数 JSON、纯 Python 运行时（`packages/rp121-calib1204/fast/package/{code,tools,config,ops,scene/*.json,scene/calibration/*,scene/layers/task.usda,domain_assets/catalog.json,release-manifest.json}`）、20° 腕部支架网格（`mj_code/assets/wrist_mount_20deg_shipped.npz`、`d435_wrist_mount_20deg_shipped.step`）及 51 项零硬件单元测试。
- **需外部挂载/提供（`RP_PKG_DIR`）**：`312` 个大体积二进制文件（约 `380 MB`），包括 `19` 个核心场景/机器人/物体文件（`scene/*.usdc`、`scene/assets/bottles/*`、`scene/assets/baskets/*`）与 `293` 个域随机化杂物与贴图文件（`domain_assets/`）。所有文件 SHA-256 已固定在 `packages/rp121-calib1204/fast/package/release-manifest.json`。启动完整采集前，将其放到 `dr_collect/packages/rp121-calib1204/fast/package/` 或设置环境变量 `RP_PKG_DIR=/path/to/rp121-calib1204/fast/package`。

---

## 2. 模块复用边界（直接复用 vs 新任务适配）

| 层级 | 文件路径（相对 `dr_collect/`） | 角色 | 新任务接入 |
| --- | --- | --- | --- |
| 入口与调度 | `run_collect_1207qimai.sh` | 一键入口（参数校验、`RP_PKG_DIR` 检查、8:1:1 审计） | 直接复用或薄封装 |
| 入口与调度 | `mj_code/collect_spec.py` | 槽位规划、导出、清单/归一化汇总（`manifests()`） | 直接复用 |
| 渲染池 | `mj_code/spec_render.py`、`mj_code/spec_gpu_pool.py` | 持久渲染通道与跨机队列（`rp-gpu-pool/1`） | 直接复用 |
| 标定与视觉 DR | `c2_dr.py`、`mj_code/roboras_full_dr.py` | 16 维 SAEP + 全量标定/物理 DR（`roboras-full-dr/1`） | 直接复用 |
| 视觉与光照 DR | `mj_code/pkg_override/hayfung_r6_dr.py` | `mixed_1204`（8:1:1 光照）、杂物、桌高偏移 | 直接复用 |
| 相机与外观 | `mj_code/sim2real_visual_cal.py`、`mj_code/wrist_mount_visual.py` | R2 内外参、20° 腕支架视觉替换 | 直接复用 |
| 渲染器 | `mj_code/render_isaac_r6_61.py` | 纯运动学 3 视角回放、冷启动前臂重同步、`--serve` | 直接复用 |
| 控制与导出 | `packages/.../code/{r6_abc_control.py,dense_motion.py,calib_dr16_r6.py,export_and_audit_111data.py}`、`mj_code/roboras_export.py` | 250 Hz A/B/C 控制链、111data HDF5 导出与属性校验 | 直接复用 |
| 闭环评测 | `mj_code/eval_protocol.py` | `ras-policy-jsonl/1` 协议与 TCP 桥接 | 直接复用 |
| 场景组装 | `mj_code/reach_g5/compose_reach.py`（参考实现） | 生成任务 USD 场景、布局采样与 `case/` 元数据 | **新任务需适配** |
| USD→MJCF | `mj_code/usd_to_mjcf.py`（参考实现） | 静态碰撞网格缓存与逐集 `model.xml` 生成 | **新任务需扩展物体映射** |
| 规划与物理 | `mj_code/reach_g5/{level_plan.py,reach_dense.py,physics_reach.py}`、`mj_code/run_r6_mujoco.py`（参考实现） | 专家轨迹规划、250 Hz 物理执行与成功判定 | **新任务需实现** |
| 槽位绑定 | `mj_code/spec_physics.py` | `compose_bin`/`physics_bin` 路径与 `PAIRS` 调度 | **新任务需接线** |

---

## 3. 各阶段数据与接口契约（源码核实）

### 3.1 Stage 1 → Stage 2：`case/` 输入目录

由任务 composer（参考 `mj_code/reach_g5/compose_reach.py`）写出：

| 文件 | 必选关键字段与要求 |
| --- | --- |
| `scene.usda` | 完整引用机器人、桌面、任务物体与光照层；可相对引用 `RP_PKG_DIR` 内资产 |
| `case.json` | `seed`（int）、`split`（`train`/`validation`/`evaluation`）、`asset_split`（`evaluation` 必须为 `unseen`，其余为 `seen`）；开启全量 DR 时写入 `roboras_dr` |
| `scene.json` | 任务几何与初始位姿描述（供规划器/恢复模式读取） |
| `plan.json` | 初始任务规划元信息 |
| `domain_randomization.json` | `plan.lighting.appearance_mode` 取 `dr3d`、`lights_off_1204` 或 `lights_on_1204`（审计脚本按此核对 8:1:1 配比） |
| `roboras_dr.json` | 启用全量 DR 时必须存在，由 `roboras_full_dr.sample(seed, group, skus)` 生成，`schema` 固定为 `"roboras-full-dr/1"` |

### 3.2 Stage 2 → Stage 3：`case/episode/poses.npz` 与伴随文件

物理执行退出码约定（由 `mj_code/spec_physics.py` 强制判定）：
- `0`：任务成功且回放/夹爪/物理约束全过（接受）。
- `42`：正常的物理拒绝/不可达/碰撞等任务失败（同槽位换下一个 seed 重试）。
- 其他非零退出码：视为基础设施/代码故障并中止（避免白白耗尽种子）。

`render_isaac_r6_61.py` 读取的 `case/episode/poses.npz` 键与形状（所有 4×4 位姿均为**世界系列向量变换矩阵**）：

| 键名 | 形状与类型 | 说明 |
| --- | --- | --- |
| `obs_times` | `(N,)` float64 | 60 ms 均匀观测时间戳（`OBS_STEPS=15` × `DT=0.004 s`） |
| `obs_ticks` | `(N,)` int64 | 对应的 250 Hz 物理 tick 序号 |
| `obs_phases` | `(N,)` str | 每帧阶段标签 |
| `link_names` | `(L,)` str | 格式 `"{side}_{lname}"`，映射到 `/World/Robots/{side}/{lname}` |
| `link_mats` | `(N, L, 4, 4)` float64 | 双臂连杆世界位姿 |
| `bottle_prims` | `(M,)` str | 可移动任务物体 USD Prim 路径（可填任意 `/World/Objects/...` 刚体，不限于瓶子） |
| `bottle_mats` | `(N, M, 4, 4)` float64 | 任务物体逐帧世界位姿 |
| `clutter_prims` | `(C,)` str | 桌面杂物 USD Prim 路径（无杂物时可为空数组） |
| `clutter_mats` | `(N, C, 4, 4)` float64 | 杂物逐帧世界位姿 |
| `basket_prim` | 标量 str | 静态容器/目标座 Prim 路径 |
| `basket_mat` | `(4, 4)` float64 | 容器/目标座世界位姿 |
| `robot_q12` | `(N, 12)` float64 | 双臂 12 关节角 |
| `robot_slides4` | `(N, 4)` float64 | 左右两臂共 4 指滑轨位移 |
| `table_height_delta_m` | 标量 float64 | 桌面高度偏移（m） |

`case/episode/` 伴随文件：`trajectory.npz`、`raw_physics.npz`、`common_command_readback.json`（含 `command_period_s: 0.004`、`limits`、`peaks`，受 `velocity_rad_s <= 3.0`、`acceleration_rad_s2 <= 15.0`、`jerk_rad_s3 <= 500.0` 硬门检查）、`task_success.json`、`alignment_control.json`、`selected_C_gripper.json`、`roboras_dr_readback.json`（开 DR 时）、`domain_randomization.json`、`events.json`、`result.json`、`identity.json`。

### 3.3 Stage 3 → Stage 4：渲染器与导出接口

- **渲染入口** `mj_code/render_isaac_r6_61.py`：
  - 批处理：`--pkg <RP_PKG_DIR> --gpu <idx> --subframes 4 --case <case...>`（或 `--tickets <ticket...>`）。
  - 渲染池 worker：`--pool-dir <pool> --out-dir <out> --worker-id <id> --gpu <idx>`（互斥于 `--case`/`--tickets`/`--serve`）。
  - 闭环评测服务：`--serve <PORT>`（连接 `127.0.0.1:PORT` 的长度前缀 NPZ 协议）。
  - 完成协议：每完成一集向 stdout 打印一行 `RENDER_DONE {json}`（包含 `slot`、`peak_cam_err`、`views_verified`）。
- **相机固定契约**：
  - `head_camera`: `/World/Visual/cam_high/cam_high`
  - `left_camera`: `/World/Robots/left/link6/cam_left_wrist/cam_left_wrist`
  - `right_camera`: `/World/Robots/right/link6/cam_right_wrist/cam_right_wrist`
  - 原生渲染 `640×360`，`INTER_AREA` 缩至 `320×240` JPEG（Q95）。
- **渲染产物**：`rgb_snapshots.npz`、`camera_calibration.json`、`raw-episode.hdf5`（含属性 `roboras_dr`、`roboras_dr_readback`、`roboras_dr_render_readback`）、`roboras_dr_render_readback.json`。

### 3.4 Stage 4 输出：数据集与审计契约

由 `mj_code/roboras_export.py` 与 `mj_code/collect_spec.py:manifests()` 产出，并由 `run_collect_1207qimai.sh --audit-only` 复核：

- **单集目录** `<out>/<split>/<slot>/`：`COMPLETE.json` + `episode.hdf5`：
  - `signals/label`: `(T, 14)` float64，`[L_j1..6, L_grip_m, R_j1..6, R_grip_m]`，夹爪单位**米** `[0.0, 0.070]`
  - `signals/state`: `(T+1, 14)` float64
  - `signals/previous_action`: `(T, 14)` float64，强制校验 `previous_action[1:] == label[:-1]`（`atol=1e-7`）
  - `timestamps`: `(T+1,)` float64，强制校验相邻差值为 `0.06 s`（`atol=1e-8`）
- **数据集级文件** `<out>/`：
  - `contexts.npz`（键名为相对路径 `/` 替换为 `__`）、`train_manifest.json`、`eval_manifest.json`、可选 `val_manifest.json`
  - `normalization.json`：`domain="RoboRAS"`、`scope="train_only_t_ge_train_start_index"`，第 `[6, 13]` 维夹爪除以 `0.07` 后裁剪到 `[0.0, 1.0]`
  - `AUDIT_1207QIMAI.json`：合格标准为 `errors == []`

### 3.5 Stage 5：闭环评测接口（`mj_code/eval_protocol.py`）

- 协议名：`ras-policy-jsonl/1`
- 固定常量：`CAMERAS = ('head_camera', 'left_camera', 'right_camera')`、`HORIZON = 16`、`PERIOD = 0.060`、`GRIPPER_MIN_M = 0.0`、`GRIPPER_MAX_M = 0.070`
- 传输层：`render_isaac_r6_61.py --serve PORT` 与评测驱动通过 4 字节小端长度前缀 + `np.savez` 字节流交换帧与位姿（`send_npz` / `recv_npz`）。

---

## 4. 新任务接入 6 步清单（面向工程师 / AI Agent）

1. **准备资产包**：将 `rp121-calib1204/fast/package` 二进制资产放到 `dr_collect/packages/rp121-calib1204/fast/package/` 或设置 `RP_PKG_DIR`，再放入新任务物体的 `.usdc`/贴图。
2. **编写场景组装器**：参考 `mj_code/reach_g5/compose_reach.py`，按第 3.1 节生成 `case/` 全部文件，保持 `evaluation` 使用 `unseen` 贴图池。
3. **扩展 `usd_to_mjcf.py` 缓存**：为 `/World/Objects/*` 下的新物体补充凸包/碰撞网格缓存与刚体质量映射。
4. **编写专家规划与物理脚本**：参考 `mj_code/reach_g5/{level_plan.py,reach_dense.py,physics_reach.py}` 与 `mj_code/run_r6_mujoco.py`，输出第 3.2 节的 `poses.npz` 与 `common_command_readback.json`（严格满足 `4 ms` 三阶限速），返回 `0`（成功）或 `42`（物理拒绝），并在 `mj_code/spec_physics.py` 注册入口。
5. **10 集冒烟与审计门禁**：
   ```sh
   PY=/path/to/isaacsim/python bash dr_collect/run_collect_1207qimai.sh \
     --out-dir /tmp/smoke_newtask_10ep --gpus "0" \
     --total-train 10 --eval 0 --val 0 --speed-profile medium --visual-dr mixed_1204
   PY=/path/to/isaacsim/python bash dr_collect/run_collect_1207qimai.sh \
     --out-dir /tmp/smoke_newtask_10ep --audit-only
   ```
   验收标准：`AUDIT_1207QIMAI.json` 中 `errors == []`，`roboras_dr_episodes == roboras_dr_render_episodes == 10`，`max_ctx_err <= 1e-7`。
6. **回归检查**：
   ```sh
   python tests/test_opensource_smoke.py
   python -m unittest discover -s dr_collect/mj_code/tests -p "test_*.py"
   ```

---

## 5. 常见注意事项与坑点

- **缺失外部二进制资产会前置退出**：`run_collect_1207qimai.sh` 会在启动前检查 `$RP_PKG_DIR/scene/scene.usdc`，缺失则立即报错退出（码 `2`）。
- **`roboras_full_dr.py` 与 16 维 SAEP 的职责切分**：在 `G2..G5` 模式下，16 维 SAEP（`c2_dr.py` / `calib_dr16_r6.py`）负责每臂 `J2–J5` 零偏、基座 6 维与腕相机外参；`roboras_full_dr.py` 负责互补的 `J1/J6` 零偏、头相机内外参、腕相机焦距、法兰 6-DOF、每臂双指共享夹爪斜率/零偏、A 层控制参数及物体质量缩放，禁止重复叠加。
- **夹爪量纲已统一为 `0.0–70.0 mm`**：所有新任务与导出链路必须使用 `GRIPPER_MIN_M = 0.0`、`GRIPPER_MAX_M = 0.070`（归一化除以 `0.07`）；不要写死旧版 `0.008 m` 下限。
- **`mixed_1204` 8:1:1 配比按槽位取模**：`slot_idx % 10` 为 `0` → `lights_on_1204`、`1` → `lights_off_1204`、其余 → `dr3d`，因此任意整十规模（如 `10`、`250`、`500`、`1000`）都自动保持 `8:1:1`。
- **运行环境差异**：本仓零硬件测试仅需 `numpy`/`scipy`/`opencv-python`/`pyyaml`/`jsonschema`（有 `usd-core` 时额外执行 `pxr` 用例）；完整采集与渲染需 Linux + **Isaac Sim 6.1 Python**（含 `pxr`、`mujoco >= 3.11`、`coacd`、`scipy`、`h5py`、`opencv-python`、`ffmpeg`）与支持 Vulkan/RTX 的 NVIDIA GPU。
- **新标定包与非对称夹爪**：若切换到更新的实测标定包（如存在真实左右指尖长度差），规划侧应以真实 `link7/link8` 网格指尖坐标构造指尖坐标系，不要篡改标定资产或写死标称 `0.1358 m` 偏移。
