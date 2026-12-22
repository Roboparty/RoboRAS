# Piper 真机部署前强制自检门禁（2026-12-05 定稿）

> **适用前提（必须先人工确认）**：本清单仅适用于**真机桌高、三路相机支架、双臂底座均未移动/未拆装**的情况。只要近期动过硬件位置、相机螺丝或重新回零，本门禁立即失效——**严禁跑策略，须先停机做静态三视角光学复验**。
>
> **执行铁律**：以下 **任一门禁不通过，必须立即发出 `BLOCK` 告警并终止执行，严禁开 CAN、使能机械臂或运行 `run_policy.sh`**。

---

## 门禁 0：运行环境洁净与三相机固定身份核验

1. **进程洁净**：Piper 机（`/opt/intact_piper`）上当前必须有 `0` 个正在运行的 `robot.deployment`、`run_policy`、`realsense`、`intact_server` 或 `codex exec` 进程。
2. **三相机序列号严禁错位**：核对模型关联 `config/cameras/profiles/*.yaml` 内三路设备序列号必须与本台 Piper 固定物理相机完全一致：
   - `cam_high`：`serial: '214523023652'`（对应几何 SDK `213522071673`）
   - `cam_left_wrist`：`serial: '401323026486'`
   - `cam_right_wrist`：`serial: '401323028203'`

---

## 门禁 1：Checkpoint 身份、代码适配器、EMA 与夹爪单位合同

核对目标模型 YAML（`config/models/<id>.yaml`）及其指向的 `manifest`（`config/checkpoints/*.yaml`）：

1. **SHA256 全量对账**：`weights_step_*.pt`、`normalization.json`、`effective_config.json`、`SHA256SUMS` 与磁盘实际文件 SHA256 一致，任何一项缺失或不一致立即 `BLOCK`。
2. **Adapter 与模型架构严格匹配**（严禁把 `TD` 当 `MD` 跑或反之）：
   - `MD`（`actor: mixer`）→ `adapter: intact_rp_ablation_md`（`goal_free_inference: true`, `goal_ready: false`）
   - `TD`（`actor: transformer`）→ `adapter: intact_rp_ablation_td`（`goal_free_inference: true`, `goal_ready: false`）
3. **EMA 权重开关**：`source/policy.py` 加载时必须显式读取 **`weights='model'`**（EMA 权重），严禁误加载裸 `raw` 权重或错用带 `connection=` 参数的旧版 goal-conditioned 接口。
4. **夹爪量纲与 `float64` 裁剪对齐**：
   - 检查训练 `normalization.json` 的第 `6`、`13` 维 `clip_low / clip_high`：新模型应为 `[0.0, 1.0]` 物理米制除以 `0.07` 的归一化区间（仅兼容历史 `1205–1211` 老模型的 `[8/70, 1.0]`）。
   - Adapter 必须先在 `float64` 下裁剪到训练区间 `[clip_low, clip_high]`，再乘以 `0.07 * 1000` 还原为真机 **`[0.0, 70.0] mm`**（`admission` 内 `robot_contract.safety.lower/upper` 第 `6, 13` 维为 `[0.0, 70.0]`）。

---

## 门禁 2：推理时序、异步 `20 ms` 预取与 `MP-cond` 锚定对齐

核对目标模型 YAML 与 `admission` YAML 的 `execution` / `prediction` / `runtime` / `command_history`：

1. **固定预测/执行/时钟参数**：
   - `prediction.horizon: 32`、`prediction.dim: 14`、`execution.horizon: 16`
   - `execution.action_period_ms: 60`（**严禁拿 `fast` 或非 60 ms 模型硬跑默认 `60 ms` 时钟而不核实原生 `dt`**；若未来引入新 `dt` 模型须显式校验一致）
   - `runtime.model_state_source: sent_command`
   - `rtc.enabled: false`
   - `source/policy.py` 必须实际调用 `mp.condition`（使用 `sent_command` 做 `MP-cond` 起点锚定）。
2. **新部署强制异步 `20 ms` 预取（除明确标记为历史同步基线的 `bottle-1205-04-md` 外）**：
   - `execution.inference_prefetch_ticks: 2`（提前 `2` 个 `10 ms` tick = `20 ms` 拍图并提交下块推理）
   - `execution.inference_submit_phase: before_execute`
   - `execution.controller_interpolation: linear`
   - `admission` 中 `command_history.receipt: async_boundary_anchor`
   - **告警阻断规则**：只要新部署模型仍出现 `inference_prefetch_ticks: 0` 或 `controller_interpolation: hold`（同步块边界停等约 `20 ms`），立即 `BLOCK`。

---

## 门禁 3：三视角顺序、缩放管线与相机白平衡/曝光合同（高频易踩坑）

核对 `config/models/<id>.yaml` 与 `config/cameras/profiles/*.yaml`：

1. **相机键顺序与预处理**：
   - `view.camera_keys`: `['cam_high', 'cam_left_wrist', 'cam_right_wrist']`
   - `view.model_camera_order`: `['head_camera', 'left_camera', 'right_camera']`
   - `view.input_layout: BTVCHW`、`image_shape: [3, 224, 224]`
   - `camera_mode: d435_native`、`640x360`、`pixel_format: YUYV`、`fps: 60`、`resize_mode: real_aligned_head`（`640x360 -> 224x224 INTER_AREA RGB`）。
2. **白平衡与曝光红线（⚠️ 重点拦截项）**：
   - **已知现网实况**：当前已部署的 `d435-three-ablation-1205-04-md-640x360.yaml` 等老配置里仍写着 **`startup_automatic_controls: {enabled: true, exposure: 166, gain: 64, white_balance: 4600}`、`startup_color_lock: {enabled: false}`**。
   - **12-04 标定与交接文档定稿已证实**：
     1) D435 必须等待 AWB 收敛后在同一视频流关闭 AWB。禁止写入固定色温：写 4600 会使画面偏红。
     2) 两种模式均关闭 startup_automatic_controls，启用 startup_color_lock，种子只允许 exposure=101、gain=0。fixed_exposure_freeze_awb 保持 101；bounded_exposure_freeze_awb 在启动时逐相机选曝光，暗室保持 101，冻结后最多做 ±8% 中性灰校色。rollout 中不再调参。
   - **阻断规则**：固定 50、旧 166/64/4600、超界配置均 BLOCK。锁后任一通道 ≥253 的像素超过全图 5% 时，降低现场灯光后重新准备相机。

---

## 门禁 4：Rerun 主视角 3 框范围与实测摆放/物体一致性

1. **必须带 `cam_high` 训练范围框**：`runtime.visualization.rerun.enabled: true` 且 `image_regions.cam_high` 必须包含 `Train L base`、`Train R base`、`Train basket center` 3 个框。
2. **严禁“宽框套窄框模型”或“拿错范围框”**：必须核对范围框注释中的训练集身份与当前模型一致：
   - 若部署 `04` 系列宽范围模型：浅筐中心允许世界坐标 `x ∈ [-8.0, +8.0] cm, y ∈ [-26.0, -12.0] cm`。
   - 若部署 `01` / `09` 等默认 `default` 范围模型：浅筐中心允许世界坐标 **`x ∈ [-5.5, +5.5] cm, y ∈ [-22.5, -16.0] cm`**（明显更窄，**绝对禁止直接复用 `04` 的框**）。
3. **测试物体检查**：确认桌面测试瓶为训练见过的标准高度塑料长瓶，不使用半瓶高的矮红可乐罐等超分布物体做主验证（或单独标明 OOD）。

---

## 门禁 5：真机速度档位、上机参数与离线零误差三件套

1. **速度匹配提示**：
   - `medium (1.9 rad/s)` 数据训出的模型，若命令行默认 `--movej-speed 20`（低速限幅）运行会导致真机大幅滞后；做对比测试时须确认 `--movej-speed` 按实验计划设置（消除滞后验证建议 `80~100`，首次试探仅 `--max-trials 1`）。
   - 若模型基于 `slow (1.2 rad/s)` 数据训练，须核对 `admission` 与实机 `movej` 速度档位匹配模型自身 `dt` 与速度曲线。
2. **离线三件套已过**（部署 review 目录下 `artifacts/reviews/<model_dir>/` 可查）：
   - `offline_gpu_vs_ws_max_diff == 0.0`
   - 完整 `pytest` 无失败通过（含异步边界 `MP-cond` 锚定单测）
   - 硬件调用审计明确记录 **`0` 次 CAN / 真实相机 / 真机运动调用**。
3. **安全确认环境变量**：`PIPER_OPERATOR_AT_ESTOP=CONFIRMED` 与 `PIPER_THREEVIEW_MOVEJ_CONFIRM=CONFIRMED` 仅在操作员手按急停开关旁就位、且以下一键脚本全部返回 **`PASS`** 后方可传入。

---

## 门禁 6：一键只读自检命令（部署前在 Piper 根目录直接执行）

在 `/opt/intact_piper` 下执行下面这条**零硬件触达、只读检查 YAML 与文件指纹**的命令（把 `<MODEL_ID_OR_ALIAS>` 换成要跑的模型，如 `bottle-1205-04-td`；若部署了 `12-04` 新光影训练模型，加 `--require-1204-wb`）：

```bash
cd /opt/intact_piper && .venv/bin/python - <<'PY' <MODEL_ID_OR_ALIAS>
import hashlib, pathlib, re, subprocess, sys, yaml

target = sys.argv[1]
require_1204_wb = "--require-1204-wb" in sys.argv[2:]
root = pathlib.Path("/opt/intact_piper")
errors, warns = [], []

# 0) Active deploy/camera processes
ps = subprocess.check_output(["ps", "-ef"], text=True)
active = [l for l in ps.splitlines() if re.search(r"robot\.deployment|run_policy|intact_server|codex exec", l) and "grep" not in l]
if active:
    errors.append(f"活跃进程冲突 ({len(active)}): " + active[0][:100])

# Locate model yaml by id or alias
m_path, m = None, None
for p in sorted((root / "config/models").glob("*.yaml")):
    d = yaml.safe_load(p.read_text())
    if isinstance(d, dict) and (d.get("id") == target or target in (d.get("aliases") or [])):
        m_path, m = p, d
        break
if not m:
    print(f"BLOCK: 未找到模型 {target}")
    raise SystemExit(2)

print(f"Checking model: {m['id']} ({m_path.name})")
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

# 1) Manifest & SHA256 & Adapter
mf_path = (m_path.parent / m["manifest"]).resolve()
adm_path = (m_path.parent / m["admission"]).resolve()
cam_path = (m_path.parent / m["profiles"]["camera"]).resolve()
for label, fp in [("manifest", mf_path), ("admission", adm_path), ("camera", cam_path)]:
    if not fp.is_file():
        errors.append(f"缺少 {label} 文件: {fp}")
if mf_path.is_file():
    mf = yaml.safe_load(mf_path.read_text())
    for key, skey in [("checkpoint", "checkpoint_sha256"), ("normalization", "normalization_sha256"), ("model_config", "model_config_sha256"), ("camera_calibration", "camera_calibration_sha256")]:
        fp = (mf_path.parent / mf[key]).resolve()
        if not fp.is_file():
            errors.append(f"缺少 {key}: {fp}")
        elif sha256(fp) != mf[skey]:
            errors.append(f"{key} SHA256 不匹配")
    adp = m.get("adapter", "")
    contract = mf.get("native_model_contract", "")
    if ("_td" in contract and "td" not in adp) or ("_md" in contract and "md" not in adp):
        errors.append(f"Adapter({adp}) 与 contract({contract}) 不匹配")

# 2) Async 20ms & MP-cond alignment
ex = m.get("execution", {})
if ex.get("horizon") != 16 or ex.get("action_period_ms") != 60:
    warns.append(f"非默认 execution horizon/period: {ex.get('horizon')} / {ex.get('action_period_ms')} ms (Fast模型请核对dt)")
if m.get("runtime", {}).get("model_state_source") != "sent_command":
    errors.append(f"model_state_source 必须为 sent_command，当前为 {m.get('runtime', {}).get('model_state_source')}")
if m.get("rtc", {}).get("enabled") is not False:
    errors.append("rtc.enabled 必须为 false")
if m.get("id") != "bottle-in-bin-1205-04-md-s50000-bb5fb45d":
    if ex.get("inference_prefetch_ticks") != 2 or ex.get("controller_interpolation") != "linear":
        errors.append(f"未开启 20ms 异步预取: prefetch={ex.get('inference_prefetch_ticks')}, interp={ex.get('controller_interpolation')}")
    if adm_path.is_file():
        adm = yaml.safe_load(adm_path.read_text())
        if adm.get("command_history", {}).get("receipt") != "async_boundary_anchor":
            errors.append("admission 缺少 command_history.receipt=async_boundary_anchor")

# 3) Camera serials & WB/Exposure trap
EXPECTED_SERIALS = {"cam_high": "214523023652", "cam_left_wrist": "401323026486", "cam_right_wrist": "401323028203"}
if cam_path.is_file():
    obs = yaml.safe_load(cam_path.read_text()).get("observation", {})
    cams = obs.get("cameras", {})
    for k, exp_s in EXPECTED_SERIALS.items():
        got_s = str((cams.get(k) or {}).get("serial", ""))
        if got_s != exp_s:
            errors.append(f"相机 {k} 序列号错误: got={got_s}, expect={exp_s}")
        ctrl = (cams.get(k) or {}).get("startup_automatic_controls") or {}
        if ctrl.get("enabled", False) and (ctrl.get("white_balance") == 4600 or ctrl.get("exposure") == 166):
            msg = f"{k} 仍启用旧自动参数 exposure={ctrl.get('exposure')}, wb={ctrl.get('white_balance')} (12-04已证实WB=4600偏红)"
            (errors if require_1204_wb else warns).append(msg)
        if require_1204_wb:
            lock = (cams.get(k) or {}).get("startup_color_lock") or {}
            seed = lock.get("automatic_seed") or {}
            if ctrl.get("enabled") is not False:
                errors.append(f"{k} 必须关闭 startup_automatic_controls (enabled=false)")
            from robot.controller.piper.observation_source import CameraStartupColorLockConfig
            if lock.get("enabled") is not True or lock.get("mode") not in {"fixed_exposure_freeze_awb", "bounded_exposure_freeze_awb"}:
                errors.append(f"{k} 必须启用同流 AWB 冻结")
            else:
                try:
                    CameraStartupColorLockConfig.from_mapping(lock)
                except (TypeError, ValueError) as exc:
                    errors.append(f"{k} invalid camera lock: {exc}")
            if seed.get("exposure") != 101 or seed.get("gain") != 0 or "white_balance" in seed:
                errors.append(f"{k} 曝光/增益须对齐12-04文档 exposure=101, gain=0 (当前={seed})")

# 4) Rerun cam_high 3 boxes
regs = (m.get("runtime", {}).get("visualization", {}).get("rerun", {}).get("image_regions", {}) or {}).get("cam_high", [])
labels = {r.get("label") for r in regs if isinstance(r, dict)}
if not {"Train L base", "Train R base", "Train basket center"}.issubset(labels):
    errors.append(f"cam_high 缺少 3 个训练范围框: 当前={sorted(labels)}")

for w in warns:
    print("WARN :", w)
for e in errors:
    print("BLOCK:", e)
if errors:
    print(f"RESULT: BLOCK ({len(errors)} errors, {len(warns)} warnings) — 禁止执行真机部署！")
    raise SystemExit(1)
print(f"RESULT: PASS (0 errors, {len(warns)} warnings) — 离线配置门禁通过。")
PY
```
