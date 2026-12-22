# `1207qimai` 真机 Piper 部署策略说明（重点：自适应曝光 + 软件微调白平衡）

> 本文档整理并锁定 **2026-12-06 晚间最终上线 Piper 真机**的部署策略与离线配置，重点说明解决开关灯画面亮度与偏色问题的 **自适应有界曝光 + 同流冻结 AWB + 软件 LUT 微调白平衡（`bounded_exposure_freeze_awb` + `SoftwareWB`）**。
> 对应真实代码与模板已同步收录于 [`piper_ref/`](./piper_ref/)：
> - [`piper_ref/camera_color.py`](./piper_ref/camera_color.py)（真机控制器颜色锁源码）
> - [`piper_ref/d435-three-1206-bounded-exposure-swb-640x360.yaml`](./piper_ref/d435-three-1206-bounded-exposure-swb-640x360.yaml)（三相机参数模板）
> - [`piper_ref/PRE_DEPLOY_GATE_20261205.md`](./piper_ref/PRE_DEPLOY_GATE_20261205.md)（部署前强制门禁 0–6）

---

## 一、为什么把旧固定白平衡/固定曝光换成“按曝光自动调整的白平衡策略”

1. **旧版 `exposure=166 / gain=64 / white_balance=4600` 的问题**：
   - D435 在该配置下写入固定色温 `4600` 后，重开视频流仍会系统性偏红；且高曝光 `166` 在开灯白桌上大面积过曝，与 `12-04 / mixed_1204` 数采渲染脱节。
2. **第一版“固定 `exposure=101 / gain=0` + AWB 冻结”的局限**：
   - 仅用固定 `exposure=101` 时，如果室内顶灯/角灯更亮（白桌容易超过 `253` 高光截断）或关灯时过暗，单一曝光无法自适应现场照度，后续白平衡也容易被高光溢出的单通道截断带偏。
3. **最终定版方案（`bounded_exposure_freeze_awb` + `AdaptiveExposure` + `SoftwareWB`）**：
   - **先调曝光再锁 AWB，最后做保高光 RGB 微调**——全部在视频流**启动预热阶段**完成并锁定，策略推理循环内不再抖动，既对齐开关灯真实环境亮度，又彻底消除偏色与过曝。

---

## 二、核心工作流程（四步启动颜色锁）

以下逻辑与 `camera_color.py`（Piper 运行端）以及 `mj_code/sim2real_align_pipeline/1_capture_single_pass.py`（标定采集端）完全一致：

1. **关闭硬件自动曝光并设种子初值**：
   - 关闭 RealSense 自动曝光（`enable_auto_exposure = 0`），固定 `gain = 0`、初始 `exposure = 101`；打开硬件自动白平衡（`enable_auto_white_balance = 1`），丢弃前 `discard_frames = 30` 帧等待传感器稳定。
2. **有界二分搜索自适应曝光（`select_exposure`）**：
   - 检查 `dim_hold_threshold`：若种子帧亮度已低于暗场保持阈值且无高光溢出（`clip253_pct <= 0.5%`），判为关灯暗场 `dim_hold`，保留 `seed = 101` 不盲目拉爆噪点。
   - 否则在安全上下界 `[exposure_min, exposure_max]` 内最多二分搜索 `max_steps = 7` 次（每次等待 `settle_frames = 8` 帧）：优先把高光溢出比例控制在 `max_clip253_pct` 以内，同时逼近 `target_value ± tolerance`；若所有候选都存在轻度溢出，退回 `exposure_min`（`120` 为最高硬件上限检查）。
3. **同流稳定并冻结硬件 AWB**：
   - 设好选定的 `chosen_exposure` 后，同一视频流内等待 `stable_frames = 30` 帧让 AWB 收敛，随后关闭硬件 AWB（`enable_auto_white_balance = 0`）并丢弃 `post_lock_discard_frames = 5` 帧。**绝不再回写固定 `4600`**。
4. **软件 LUT 微调白平衡（`SoftwareWB.calibrate` + `apply_trim`）**：
   - 在冻结后的帧上统计中性参照像素均值（`r, g, b`）：
     - `cam_high` 用 `roi_neutral` 模式（取白桌左下净区 `white_roi = [0.05, 0.55, 0.35, 0.85]`）。
     - 左右腕相机用 `bright_neutral` 模式（自动筛出全图中较亮且三通道差 `<= 30`、不大于 `245` 的像素；若有效像素占比 `< 5%` 则跳过）。
   - 计算偏色度 `max(|r/g - 1|, |b/g - 1|)`：
     - 超过 `max_input_deviation = 0.15` 直接报错拦截（防止镜头被有色物体挡住后错误纠偏）。
     - 超过死区 `deadband = 0.02` 时，以绿通道 `g` 为基准算红蓝增益 `g/r`、`g/b`，严格钳位在 **`[min_gain=0.92, max_gain=1.08]`**。
     - 生成 `0..255` **软肩保护查找表**（从 `soft_shoulder_start = 230` 开始线性减弱增益，且 `< 255` 像素封顶 `254`），推理全程用单次 `cv2.LUT` 原生应用，不把白色高光拉死成平顶色块。

### 三相机实网配置参数总表（12-06 定稿模板）

| 相机 | 曝光范围 | 目标指标与目标值 | 暗场保持阈值 | 高光溢出上限 | 软件 WB 模式 | 通用参数（全部相机） |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `cam_high` | `40 ~ 105` | `roi_median = 215 ± 5` | `175.0` | `2.0%` | `roi_neutral` | `seed: exp=101, gain=0` |
| `cam_left_wrist` | `40 ~ 101` | `full_luma = 160 ± 6` | `120.0` | `1.5%` | `bright_neutral` | `gain ∈ [0.92, 1.08]` |
| `cam_right_wrist` | `45 ~ 118` | `full_luma = 138 ± 5` | `115.0` | `1.5%` | `bright_neutral` | `deadband=0.02, max_dev=0.15, shoulder=230` |

> 上表数值与 [`d435-three-1206-bounded-exposure-swb-640x360.yaml`](./piper_ref/d435-three-1206-bounded-exposure-swb-640x360.yaml) 及 `1_capture_single_pass.py` 完全一致。注意新台位使用模板时需替换三台 D435 的实际 `serial` 及日志路径。

---

## 三、其余核心真机部署合同（门禁 1–5 要点）

1. **三视角采集与图像预处理合同**：
   - 分辨率与格式：`d435_native`，`640×360` `YUYV` `60 fps`，`resize_mode: real_aligned_head`（`640×360 → 320×240 → 224×224` `INTER_AREA RGB`）。
   - 输入布局与相机顺序：`camera_keys: [cam_high, cam_left_wrist, cam_right_wrist]`，模型输入顺序 `[head_camera, left_camera, right_camera]`，张量格式 `BTVCHW [3, 224, 224]`。
2. **异步 `20 ms` 预取与 `MP-cond` 控制锚定**：
   - 预测与执行：`prediction.horizon: 32`（`dim: 14`），`execution.horizon: 16`，`action_period_ms: 60`（与 `medium` / `slow` `16.67 Hz` 同步；若未来更换控制周期必须同步校验 `dt`）。
   - 异步设置：`inference_prefetch_ticks: 2`（提前 2 个 `10 ms` tick 拍图预推）、`inference_submit_phase: before_execute`、`controller_interpolation: linear`、`command_history.receipt: async_boundary_anchor`、`runtime.model_state_source: sent_command`、`rtc.enabled: false`。
3. **EMA 权重与夹爪量纲裁剪**：
   - 推理必须加载 **`weights='model'`**（EMA 权重），`TD` 用 `intact_rp_ablation_td`，`MD` 用 `intact_rp_ablation_md`（均 `goal_free_inference: true`）。
   - `normalization.json` 第 `6, 13` 维为物理米制除以 `0.07`；adapter 必须在 `float64` 下裁剪到 `[clip_low, clip_high]`（`[0.0, 1.0]`）后还原 `[0.0, 70.0] mm`（兼容历史 `[8/70, 1.0]` 老模型）。
4. **`cam_high` 3 框可视化与运动速度对齐**：
   - Rerun 主视角必须标注 `Train L base`、`Train R base`、`Train basket center` 3 个范围框，防止真机摆位超出训练分布。
   - 中速（`1.9 rad/s`）模型直接跑真机测试滞后时，建议显式设 `--movej-speed 80`（80%–100% 范围），避免软件 `20%` 默认限速放大控制滞后；首次试探固定 `--max-trials 1`，确认操作员在急停旁并传入确认环境变量。

---

## 四、上机前自检门禁（必做）

上线真机前严格执行 [`piper_ref/PRE_DEPLOY_GATE_20261205.md`](./piper_ref/PRE_DEPLOY_GATE_20261205.md)：
- 离线验收必过项：`offline_gpu_vs_ws_max_diff == 0.0`、全套相关 `pytest` 0 失败、0 次未授权硬件调用；
- 门禁 6 只读检查脚本（对接入 `12-04` / `mixed_1204` 新光影的模型加 `--require-1204-wb`）必须输出 `RESULT: PASS (0 errors, 0 warnings)` 且活跃相机/控制进程为 0，方可运行：
  ```bash
  PIPER_OPERATOR_AT_ESTOP=CONFIRMED PIPER_THREEVIEW_MOVEJ_CONFIRM=CONFIRMED \
    ./examples/deploy/run_policy.sh --model <MODEL_ID_OR_ALIAS> --movej-speed 80 --max-trials 1
  ```
