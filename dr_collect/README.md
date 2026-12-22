# `1210qimai` 双臂 Piper 稳定版（干净 `v5.1` 轨迹规划 + `1209qimai` 冷启动渲染修复）

> **RoboRAS `dr_collect/` 说明**：本目录同时包含 posterior-guided 16-D 域随机化采样器 [`c2_dr.py`](./c2_dr.py) 与 `1210qimai` MuJoCo + Isaac Sim 6.1 数据采集主干（基于 `b1f4330`，夹爪范围统一为 `0.0–70.0 mm`）。仓库仅内置轻量纯 Python 运行时、标定 JSON 与 20° 腕支架几何资产（`mj_code/assets/wrist_mount_20deg_shipped.npz`）；运行完整 MuJoCo + Isaac Sim 6.1 采集前，请将外部 OpenUSD 场景网格（`scene/*.usdc`）与 RoboTwin 杂物贴图（`domain_assets/`）放到 `packages/rp121-calib1204/fast/package/`，或通过环境变量 `RP_PKG_DIR=/path/to/rp121-calib1204/fast/package` 指定（各文件 SHA-256 已固定在 `packages/rp121-calib1204/fast/package/release-manifest.json`）。

> **版本说明（详见 [1210qimai 更新说明](./2026-12-10-1210qimai.md)）**：本版本以 [`1207qimai-v5.1`](../../../2026-12-08/dual-arm/Qimai_20261208_004800_1207qimai_v5_1_patch/README.md) 为完整底座，**`mj_code/reach_g5/` 轨迹规划与冻结包 `packages/rp121-calib1204/fast/package/`（`370/370`）保持与 `v5.1` 逐字节一致**（完全不包含 `1208` 偏航/反腕、`entry_speed_scale` 动态降速与 `entry_precheck` / `placement_clearance`）；仅挑选合入 `1209qimai` 已验证无副作用的 3 项底座改进：① `render_isaac_r6_61.py` 修复冷启动第 1 条轨迹丢失双臂 `link3` 前臂（[`results/link3_cold_start_fix/`](./results/link3_cold_start_fix/)）并补齐 Windows 无窗标志；② `run_r6_mujoco.py` 保留 `close_hold` 超时失败诊断输出（不影响正常轨迹）；③ `usd_to_mjcf.py` 保留等价工具封装 `compute_active_sync_c0`。

| 提交信息 | 内容 |
| --- | --- |
| 提交人 | 严起麦（@Laplace） |
| 版本基线 | 2026-12-10（`1210qimai`：干净 `1207qimai-v5.1` 轨迹规划 + [`1209qimai`](../../../2026-12-09/dual-arm/Qimai_20261209_185200_1209qimai/README.md) 渲染/诊断修复） |
| 分支 / 机器人 / 任务 | `dual-arm` / Piper 双臂 / `bottle_in_basket` |
| 轨迹规划策略 | 唯一默认策略：完整沿用 `1207qimai-v5.1` 原生规划（`mj_code/reach_g5/` 零改动） |
| 继承的底座能力 | 完整保留 v4 动态 GPU 卡池、`v5` 的 `off` 双修与 `eval_manifest` 修复、`v5.1` 的 `.gitattributes` 规则、实时回读生效 USD 焦距、4 ms 硬门、以及 `1209qimai` 的 `link3` 冷启动渲染修复与 `close_hold` 超时诊断 |

## 数据清单

| 文件或批次 ID | 相对路径或共享存储地址 | 格式与版本 | 数量及单位 |
| --- | --- | --- | --- |
| v5.1 定点修补源码 | [`mj_code/render_isaac_r6_61.py`](./mj_code/render_isaac_r6_61.py) · [`mj_code/usd_to_mjcf.py`](./mj_code/usd_to_mjcf.py) · [`mj_code/run_r6_mujoco.py`](./mj_code/run_r6_mujoco.py) · [`mj_code/eval_manifest.py`](./mj_code/eval_manifest.py) | Python 3.10+ (LF) | 4 个核心模块 |
| 4 ms 审计与冻结保护 | [`run_collect_1207qimai.sh`](./run_collect_1207qimai.sh) · [`.gitattributes`](./.gitattributes) · [`mj_code/tests/test_v5_audit_fixes.py`](./mj_code/tests/test_v5_audit_fixes.py) | Bash / Git / UnitTest | 3 个文件 (`20/20` 通过) |
| 冻结资产与标定包（`370/370` 零差） | [`packages/rp121-calib1204/fast/package/`](./packages/rp121-calib1204/fast/package/) · [`mj_code/assets/sim2real_cal_profile.json`](./mj_code/assets/sim2real_cal_profile.json) | USD / JSON (`220e38d4...`) | 370 项严格匹配 |
| 同源留出报告与 v5 闭环摘要 | [`results/roboras_dist_20261207_holdout/`](./results/roboras_dist_20261207_holdout/) · [`results/smoke_1207qimai_v5_220e38d4/`](./results/smoke_1207qimai_v5_220e38d4/) | JSON (3 + 6 份) | 留出报告 + 14/2 集实采 |
| 上一版本 `v5` 归档参考 | [`Qimai_20261207_201300_1207qimai_v5_audit_fixes`](../../../2026-12-07/dual-arm/Qimai_20261207_201300_1207qimai_v5_audit_fixes/README.md) | `dual-arm@8d69b26` | 1 份历史归档 |

## 质量与核验

- **总量与有效量**：离线回归 `test_v5_audit_fixes.py + test_gpu_pool.py` 本机 **`20/20 OK`**（`7.036s`，覆盖 `370/370` manifest 校验、USD 逐集缩放内参实读及 `k2` 缺失/`imageSize=0` 报错、夹爪启用条件、4 ms 限速单次容差与 `{"plan": null}`/损坏 HDF5 隔离续审）；`bash -n run_collect_1207qimai.sh` 与 `release_contract.load_release()` 均通过，并已获 Codex 独立复核 **GO**。真机 `5090D-1` 闭环沿用 `v5` 实采证据（`on` 14 集 `14/29` 接受、`off` 2 集 `2/2` 接受，`errors: []`；`sample_metadata_summary.json` 生成于 `v5.1` 实时回读修复前）。
- **标定留出与负责人放行说明**：`results/roboras_dist_20261207_holdout/` 系同源重标档 `5fff4909` 的留出报告（运行参数与默认 `220e38d4` 一致），原始 `verification_report.json` 为 `passed: false`，`daily_check_decision` 自动判定为 `NEED_VISUAL_RECAL_OR_RESET` 且绿灯 `11/12`（`head_med=5.792 px`、`left_arm_iou=0.6993`、`right_arm_dt=8.346 px`、`right_wrist_dt_mean=7.876 px`，仅 `right_wrist_dt_max=14.0847 > 14.0 px` 未过绿灯，已由负责人严起麦复核确认并明确同意按 `220e38d4` 放行）。
- **关联代码或分析**：`1123RoboParty-InSpatio` `collaboration` 分支同源交接 `2026-12-08/data_collection/RoboParty/0030-yanqimai-1207qimai-v5-1-patch`（`collaboration@43085a3`）。
---

## 说明正文（1207qimai 完整使用手册）

> 本版本（`1207qimai`）把 **11/27 → 12/07** 的双臂 Piper 抓瓶 Sim2Real 几何/相机精调（**已发布 R2 `rp121-calib1204`**）、**RoboRAS 全量标定与物理域随机化（`roboras-full-dr/1`，含头/腕位姿与焦距、6 轴零偏、法兰 6-DOF、每臂双指共享夹爪斜率/零偏、A 层动力学与瓶子质量/惯量）**、**MuJoCo + Isaac Sim 6.1 回放数采全代码**、**开关灯光照对齐标准（80% Random + 10% 关灯 + 10% 开灯）**、以及**最新 Piper 自适应曝光白平衡真机部署策略**打成开箱即用整包。

---

## 一、数采光照标准与等比例缩放（必读）

标准 500 条训练集采用 **`400` Random 光照 + `50` 关灯 + `50` 开灯**（即 `80% / 10% / 10%`，对应 `--visual-dr mixed_1204`）。**如实际数采规模不同，直接按 `8 : 1 : 1` 同比例缩放即可**：

| 数据切片 / 场景分布 | 标准 500 训规模 | 若 250 训 | 若 1,000 训 | 10 条冒烟验证 | 说明 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Random 3D 光照（`dr3d`，80%） | **`400`** | `200` | `800` | `8` | 保留完整 3D 随机桌面/背景贴图、杂物和动态三灯光 |
| 关灯光照锚点（`lights_off_1204`，10%） | **`50`** | `25` | `100` | `1` | 关顶灯纯工位自然光（无花纹无杂物，加轻度抖动） |
| 开灯光照锚点（`lights_on_1204`，10%） | **`50`** | `25` | `100` | `1` | 开顶灯 + 双角灯白桌（无花纹无杂物，加轻度抖动） |
| **训练集总量（`--total-train`）** | **`500`** | **`250`** | **`1,000`** | **`10`** | 代码按槽位 `slot_idx % 10` 自动决定，不依赖总条数 |
| 评测 / 验证（`--eval` / `--val`） | `100` (`80/10/10`) / `50` (`40/5/5`) | 按 8:1:1 | 按 8:1:1 | 可设 `0` | 评测池（`evaluation`）贴图严格使用 `unseen` 池 |

> 默认不叠加 `sim2real_visual_cal.py` 的固定 `ISP` 滤镜（`RP_VISUAL_CAL_ISP=off`），仅开启 R2 几何/相机外参与实测内参（`RP_VISUAL_CAL=real_matched`、`RP_VISUAL_CAL_CAM=on`、`RP_WRIST_MOUNT_VISUAL=shipped`），防止混合光照下出现二次偏色或过曝。

---

## 二、包内目录结构

| 目录 / 文件 | 用途说明 |
| :--- | :--- |
| [`run_collect_1207qimai.sh`](./run_collect_1207qimai.sh) | **一键数采总入口**（自动重建 MJCF 缓存 + MuJoCo 规划 + Isaac 6.1 渲染 + 导出 + 80/10/10 审计） |
| [`packages/rp121-calib1204/fast/package/`](./packages/rp121-calib1204/fast/package/) | 自包含 `1204` 场景与 R2 已修标定包（发布清单含 `370` 项，`r6_abc_control.py` 已兼容 2 项线性夹爪系数） |
| [`mj_code/`](./mj_code/) | 生产级 MuJoCo + Isaac Sim 6.1 数采、渲染、`roboras_full_dr.py`、`roboras_export.py`、`pkg_override/hayfung_r6_dr.py`、`sim2real_visual_cal.py` 与 `sim2real_align_pipeline/` 重标管线 |
| [`deploy_and_lighting/`](./deploy_and_lighting/) | 开关灯仿真参数对齐说明 + **Piper 最新自适应曝光与软件白平衡部署策略** + 真实控制器代码与模板（[`piper_ref/`](./deploy_and_lighting/piper_ref/)） |
| [`docs/`](./docs/) | **2026-11-27 → 2026-12-07 完整 Debug 路线记录**（[`DEBUG_TIMELINE_1127_TO_1207.md`](./docs/DEBUG_TIMELINE_1127_TO_1207.md)）及 **RoboRAS 全量域随机化审计与逐项覆盖表**（[`ROBORAS_DR_AUDIT.md`](./docs/ROBORAS_DR_AUDIT.md) · [`ROBORAS_DR_COVERAGE.md`](./docs/ROBORAS_DR_COVERAGE.md) · [`ROBORAS_DR_LIVE_VERIFICATION.md`](./docs/ROBORAS_DR_LIVE_VERIFICATION.md)） |
| [`results/`](./results/) | `1206` 8 组消融总表、`R2` 标定留出验证报告与全景对照图、`RoboRAS 全量 DR` 实测证据、以及 `1207qimai` 10 条合入版冒烟实测报告与三视角拼图 |

---

## 三、外部运行先决条件与环境变量

运行需要 **Isaac Sim 6.1 Python 环境**。每张指定 GPU 须连续两次满足显存使用量 `<100 MiB`、利用率 `0%` 且无计算进程；W=2 表示每卡两条持久渲染通道。

- **必需软件**：`Isaac Sim 6.1.0.0`（带 Vulkan + RTX，支持无头渲染 `RaytracedLighting`）、`MuJoCo >= 3.11`（与 `coacd`、`scipy`、`h5py`、`opencv-python`、`pxr/usd-core` 同在同一 Python 环境）、`ffmpeg`（系统 `/usr/bin/ffmpeg` 或通过 `RP_FFMPEG` 指定，否则回落 `imageio_ffmpeg`）。
- **显卡要求**：NVIDIA RTX GPU（建议 24 GB+ 显存用于 Isaac 6.1 持久化渲染；无显示器无头服务器自动使用内置 `mj_code/nvidia_icd_egl.json`）。
- **核心可选环境变量**（`run_collect_1207qimai.sh` 已设好合理默认值）：
  - `PY=/path/to/isaacsim_6_1/bin/python`（建议通过 `--py` 或环境变量指定）
  - `RP_VISUAL_CAL=real_matched`、`RP_VISUAL_CAL_CAM=on`、`RP_VISUAL_CAL_ISP=off`、`RP_WRIST_MOUNT_VISUAL=shipped`
  - `RP_RGB_WARMUP_S=240`（首次冷启动着色器编译最长预热等待秒数）

---

## 四、一键跑通命令

> 所有命令均从本包根目录执行（无需手工修改代码里的任何路径）。

### 1. 10 条快速冒烟（8 随机 + 1 关灯 + 1 开灯）

```bash
PY=/path/to/isaacsim/python bash ./run_collect_1207qimai.sh \
  --out-dir /tmp/smoke_1207qimai_10ep \
  --gpus "0" \
  --total-train 10 --eval 0 --val 0 \
  --speed-profile medium \
  --visual-dr mixed_1204 \
  --space-preset 2b_boxxy_full_byaw180 \
  --table-height-dr off \
  --recovery-ratio 0.0
```

### 2. 标准 650 条全量数采（`500` 训 [400 Random + 50 关 + 50 开] + `100` 测 + `50` 验）

- **标准中速基准（`1.9 rad/s`）**：
  ```bash
  PY=/path/to/isaacsim/python bash ./run_collect_1207qimai.sh \
    --out-dir /path/to/datasets/piper_1207qimai_med19 \
    --gpus "0 1 2 3" \
    --total-train 500 --eval 100 --val 50 \
    --speed-profile medium \
    --visual-dr mixed_1204 \
    --space-preset 2b_boxxy_full_byaw180 \
    --table-height-dr off \
    --recovery-ratio 0.0
  ```
- **低速高成功率推荐档（`1.2 rad/s`，1206 8 组消融多指标第一）**：只需将 `--speed-profile medium` 改为 `--speed-profile slow`。
- **换比例/扩规模示例**（如 `1000` 训 + `100` 测 + `100` 验，仍自动按 8:1:1 分配 `800/100/100`）：仅改 `--total-train 1000 --eval 100 --val 100`。

### 3. 如需针对新真机台位重跑单程 Sim2Real 视觉标定

```bash
cd mj_code/sim2real_align_pipeline
# 先按 run_pipeline.sh --help 完成离线避障/FOV 预检，核对硬件配置并做 passive-snap。
# 真机启动三路相机并检查曝光后才允许使能；异常退出默认保持，不在半途断电。
python 1_capture_single_pass.py --hardware-config hardware_example.json --out-dir /tmp/real_cap
# GPU 工作站：仅用标定集求解（默认 --nominal-fingers left），再独立验证留出集。
PY=/path/to/isaacsim/python WORK=/data/align_run bash run_pipeline.sh --real-dir /data/real_cap
```

---

### 自动找空卡与跨机渲染

固定卡号的旧命令 `--gpus "0 1"` 仍走原单机流程。让程序随空卡上下线调整并发时，把卡号换成 `auto`。以下示例都在包根目录执行，`PY` 指向 Isaac Sim 6.1 Python：

```bash
export PY=/path/to/isaacsim/python
bash run_collect_1207qimai.sh --out-dir /data/roboras/piper_auto --gpus auto --max-gpus 2 --exclude-gpus 0,1
```

默认每卡一个 lane，连续两次显存占用 **<100 MiB**、利用率为 0 且无外部进程才准入。仅当允许与自己的进程共享时加 `--allow-own-stack`：所有 PID 都必须能确认属于当前 UID，默认至少空闲 12000 MiB、利用率不超过 50%。`--allowed-gpus` / `--exclude-gpus` 可用本机卡号或 UUID。显式 `--render-workers-per-gpu 2` 会在每张准入卡上启动两个 lane。

多机先启动一个 coordinator，再在获准使用的机器上启动 worker。下面两条在**不同机器**执行，`OUT` 指向同一份共享目录，采集参数一致。共享盘须支持跨主机文件锁与同目录原子 rename；各机器须能解析场景中相对引用的包资产。

```bash
# 机器 A：生产、晋级、导出和审计；去掉 --no-local-render 即同时参与渲染
OUT=/mnt/shared/yanqimai/piper_pool
bash run_collect_1207qimai.sh --out-dir "$OUT" --pool-mode coordinator --gpus auto --no-local-render

# 机器 B：只渲染；OUT 可以是同一目录在 B 上的另一个挂载路径
OUT=/mnt/shared/yanqimai/piper_pool
RP_RESTART_DESCRIPTOR_FATAL=1 bash run_collect_1207qimai.sh --out-dir "$OUT" --pool-mode worker --gpus auto
```

共享目录中的 `pool/committed/` 记录每集胜出的 GPU、worker 和 lease；`render/render_result.json` 汇总导出结果。Kit 缓存、日志和 GPU 锁默认在本机 `/tmp/rp1207_pool_*`，也可用 `--local-work-dir` 指定本机磁盘。中断后用原参数重新启动 coordinator 和 worker；不要删除共享票据。若整机掉电留下本地 GPU 锁，先确认对应 lane 已退出，再清理该卡的本地锁目录。

---

## 五、12/07 下午：24 集隔离复核

`5090-15` 同机 GPU 0、1，各 2 个渲染进程（W=2）。固定请求从 seed `820000000` 开始；按槽位重试至接受，没有挑选存档。配置：Piper、G5、medium、`mixed_1204`、RoboRAS 开、桌高 DR 关、recovery=0。

45 次物理尝试接受 24、拒绝 21（53.3%）；导出 train/eval/val 为 10/10/4。训练集随机/关灯/开灯为 8/1/1。24 集都有物理和渲染 DR 读回；全部 84,210 个物理 tick 重放的最大关节误差为 0 rad，16,914 个渲染视图的最大相机同步误差为 `2.33e-15`，动作上下文误差为 0。这是仿真采集验证，不计作策略或实机成功率。

两组直接验证（RoboRAS 开/关）中，左右夹爪耦合常数均为 0 m，左右 20° 支架均实际应用 6-DOF。左夹指可见 CAD 网格凸包到 MJCF STL 的最大顶点距离为 `0.069995 mm`（门槛 `0.1 mm`）；碰撞网格凸包到 STL 为 `3.29e-16 m`。两层 USD 的可见网格和碰撞网格对应顶点差均为 0。

[完整审计与拒绝原因](./results/smoke_24ep_1207qimai_v2/AUDIT_1207QIMAI.json) · [几何读回](./results/smoke_24ep_1207qimai_v2/geometry_verify.json) · [三视图联系表](./results/smoke_24ep_1207qimai_v2/smoke_24ep_1207qimai_contact.png) · [原始检查输出](./results/smoke_24ep_1207qimai_v2/final-checks.log)

## 六、此前 10 集与 R2 发布记录

| 核验项目 | 实测结果 | 证据位置 |
| :--- | :--- | :--- |
| RoboRAS 全量 DR 单元测试 | `6/6 OK`（边界/因果延迟/夹爪单位/投影读回全过） | [tests/test_roboras_full_dr.py](./mj_code/tests/test_roboras_full_dr.py) |
| 从零构建 MJCF 缓存 | 自动完成 `bin_deep`（64 凸包）、7 种瓶子与 23 种杂物缓存 | `smoke_10ep/_mjcf_cache` |
| 10 条合入版冒烟与分桶 | 22 次尝试，接受 10、拒绝 12（通过率 45.5%）；10 集均有 DR，随机/关灯/开灯为 8/1/1 | [AUDIT_1207QIMAI.json](./results/smoke_10ep_1207qimai/AUDIT_1207QIMAI.json) |
| 相机同步与标签一致性 | `camera_sync_max = 2.78e-15`，`max_ctx_err = 0.0`，`peak_cmd_vel = 1.887 rad/s` | [smoke_summary.json](./results/smoke_10ep_1207qimai/smoke_summary.json) |
| 开关灯像素亮度与溢出 | 开灯头视均值 `198.44`（溢出 `0.0%`），关灯 `120.46`（`0.0%`），目检无过曝无偏色 | [smoke_10ep_1207qimai_contact.png](./results/smoke_10ep_1207qimai/smoke_10ep_1207qimai_contact.png) |
| R2 头视角静态对齐 | 盲测整臂轮廓中位偏差 **`2.78–2.96 px`（`0.25–0.27 cm`）** | [verification_report.json](./results/r2_calibration/verification_report.json) |

R2 原自动验收 **15/17**：`table_edges`、`wrist_zero_occlusion` 未过。人工看图批准发布，保留原始 gate 值。见[发布记录](./results/r2_calibration/PUBLISH.md)。

12/07 下午版按 Piper 单电机对每臂共采一组夹指斜率和零偏，物理碰撞体与两层 USD 共用 R2 指模；完整回放进入物理接受条件。运行 `bash run_collect_1207qimai.sh --out-dir DIR --audit-only --py "$PY"` 可独立复核已采集目录。见[逐项修复和验证](./docs/DEBUG_TIMELINE_1127_TO_1207.md#1207-下午隔离修复)。
