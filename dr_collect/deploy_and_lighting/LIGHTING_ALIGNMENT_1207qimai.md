# `1207qimai` 开关灯环境设置与光照对齐说明

> 本文档说明 `1207qimai` 数据采集中的 **80% 随机光照 + 10% 关灯光照 + 10% 开灯光照**（`mixed_1204`）精确参数、真机与仿真环境对齐规则，以及不同数采规模下的等比例缩放标准。

---

## 一、标准配比与等比例缩放规则

默认标准训练集配比为 **`400` Random 光照 + `50` 关灯 + `50` 开灯（总计 `500` 条，8:1:1）**，`eval` 与 `val` 同步保持相同的 **80% / 10% / 10%** 分布。若实际数采规模不同，按 **8:1:1 同比例缩放**即可：

| 数采阶段 | 标准 500 训规模 | 若 250 训规模 | 若 1,000 训规模 | 10 条冒烟验证 |
| :--- | :---: | :---: | :---: | :---: |
| Random 3D 光照（`dr3d`，80%） | `400` | `200` | `800` | `8` |
| 关灯环境锚点（`lights_off_1204`，10%） | `50` | `25` | `100` | `1` |
| 开灯环境锚点（`lights_on_1204`，10%） | `50` | `25` | `100` | `1` |
| **训练集合计** | **`500`** | **`250`** | **`1,000`** | **`10`** |
| 验证 / 测试（`val` / `eval`） | `40/5/5` / `80/10/10` | 按 8:1:1 | 按 8:1:1 | 按需设为 `0` |

### 分桶调度机制（确定性不偏斜）

`mj_code/pkg_override/hayfung_r6_dr.py` 中的 `_sample_1204_appearance()` 根据每条样本槽位索引 `slot_idx % 10` 做确定性分桶：

- `slot_idx % 10 == 0` → **`lights_on_1204`**（10% 开灯纯白桌锚点，关闭杂物、关闭花纹桌/墙贴图与动态 60 Hz 闪灯）
- `slot_idx % 10 == 1` → **`lights_off_1204`**（10% 关灯锚点，关闭杂物、关闭花纹桌/墙贴图与动态 60 Hz 闪灯）
- `slot_idx % 10 in 2..9` → **`dr3d`**（80% 保留完整 3D 随机桌面/背景贴图、杂物和动态 3 灯光随机化）

> 提示：只要样本按连续整数槽位 `0, 1, 2, ...` 生成，任何 `10` 的倍数规模都会自动严格落在 `80% / 10% / 10%`；若只需要 `50%` 干净开关灯对照，可通过 `--visual-dr mixed_1204_50` 切换为 `mod=4`（25% 开灯 + 25% 关灯 + 50% 随机）。

---

## 二、开灯环境设置对齐（`lights_on_1204` / `two-corner-dimmer-01`）

开灯分支用于匹配实验室吸顶灯与两侧角灯开启时的白桌高亮度环境（对应 `12-04 two-corner-dimmer-01` 标定并在 `12-06` 空桌 9 姿态开灯实拍验证）：

| 配置项 | 仿真冻结基准值 | 代码内轻度抖动（防过拟合单帧） | 代码位置 |
| :--- | :--- | :--- | :--- |
| 渲染管线 | Isaac Sim 6.1 `RaytracedLighting`（`rt_subframes=4`） | 固定 | `render_isaac_r6_61.py` |
| 主环境补光 `/World/RealAlignedLight` | `intensity=1150.0`（相对基线 `1000` 适配），`exposure=0.0`，开启阴影 | 强度 `× Uniform(0.90, 1.10)` | `hayfung_r6_dr.py:120,761-767` |
| 其余原场景灯光（含 `LunaCaptureFill`） | 全部设 `intensity=0.0` | 固定 | `hayfung_r6_dr.py:766` |
| 左后角强灯 `/World/Lights101Corner0` | `SphereLight`, 位置 `[-0.87598995, 0.08319721, 0.7542915]`, `intensity=280000`, `radius=0.06 m`, `normalize=false`, `exposure=0` | 强度 `× Uniform(0.90, 1.10)` | `hayfung_r6_dr.py:92-95,121,768-780` |
| 右后角强灯 `/World/Lights101Corner1` | `SphereLight`, 位置 `[0.78590861, 0.08319721, 0.7542915]`, `intensity=280000`, `radius=0.06 m`, `normalize=false`, `exposure=0` | 同左角灯同步乘同一系数 | `hayfung_r6_dr.py:92-95,768-780` |
| 色温轻微偏移 `light_color_tint` | 白光 `[1.0 + t, 1.0, 1.0 - t]` | `t ~ Uniform(-0.03, +0.03)` | `hayfung_r6_dr.py:113,123` |
| 桌面线性材质 `/Root/AnchorTable/Material` | 线性 RGB `[0.65, 0.60, 0.63]`, `roughness=0.8`, `metallic=0.0` | 三通道同步 `× Uniform(0.97, 1.03)` | `hayfung_r6_dr.py:124,782-789` |
| 灰挡板背景线性材质 `/Root/AnchorWall/Material` | 线性 RGB `[0.20, 0.22, 0.20]`, `roughness=0.8` | 固定 | `hayfung_r6_dr.py:125,790` |
| 蓝瓶外观颜色修正 | `excess = max(B - max(R, G), 0)`：混入红 `0.01×excess`、绿 `0.32×excess`，蓝缩放 `0.70`，`specular=0.02` | 固定（生成单集局部材质贴图 `appearance_textures/bottle_blue_*.png`） | `hayfung_r6_dr.py:126` |
| 桌面杂物与花纹贴图 | **全部关闭**（`clutter=0`, 无花纹桌/墙） | 固定 | `hayfung_r6_dr.py:255-257` |

> **线性 RGB 说明**：表中 `[0.65, 0.60, 0.63]` 与 `[0.20, 0.22, 0.20]` 均为 USD `UsdPreviewSurface.diffuseColor` 物理**线性空间**反射率，不是 8-bit sRGB 像素值。

---

## 三、关灯环境设置对齐（`lights_off_1204` / `neutral-fit-04`）

关灯分支用于匹配关闭室内强顶灯、仅保留工位原柔和环境光的偏中性暗桌环境（对应 `12-04 neutral-candidate-04`）：

| 配置项 | 仿真冻结基准值 | 代码内轻度抖动（防过拟合单帧） | 代码位置 |
| :--- | :--- | :--- | :--- |
| 全局原有灯光组（除 `LunaCaptureFill`） | 保留场景原灯光拓扑，全局曝光基准 **`0.0 EV`**，开启阴影 | `brightness_scale ~ Uniform(0.90, 1.10)`，`light_exposure_ev = log2(brightness_scale)` | `hayfung_r6_dr.py:131,142` |
| `/World/LunaCaptureFill` 补光 | 相对全局灯光再降 **`-3.0 EV`** | 同上基线叠 `-3.0 EV` | `hayfung_r6_dr.py:143` |
| 色温轻微偏移 `light_color_tint` | 中性白光 `[1.0 + t, 1.0, 1.0 - t]` | `t ~ Uniform(-0.03, +0.03)` | `hayfung_r6_dr.py:130,144` |
| 桌面线性材质 `/Root/AnchorTable/Material` | 中性灰线性 RGB **`0.53094`**（三通道同值），`roughness=0.8`, `metallic=0.0` | 乘以 `Uniform(0.97, 1.03)` | `hayfung_r6_dr.py:96,132,145` |
| 桌面杂物与花纹贴图 | **全部关闭** | 固定 | `hayfung_r6_dr.py:255-257` |

---

## 四、为何混合数采时必须关闭固定 `ISP`（`RP_VISUAL_CAL_ISP=off`）

`sim2real_visual_cal.py` 末尾的 `apply_realsense_isp()` 原本是针对早期纯 `dr3d` 或单次开灯标定拟合的一组**固定后处理增益/伽马**。当开启 `mixed_1204`（80% 随机 + 10% 关灯 + 10% 开灯）后：

1. 开灯/关灯锚点已经在 **USD 光源强度、线性桌面反射率和瓶身蓝通道颜色** 上直接对齐过真机物理外观；
2. 若再叠加全局固定 `ISP`，会把 `lights_on_1204`（已较亮的白桌）和 `lights_off_1204`（已压暗的中性桌）同时再拉一次亮度与色偏；
3. 因此 `1207qimai` 在 `render_isaac_r6_61.py` 中默认设置：
   - `RP_VISUAL_CAL=real_matched`（保留 `link3` 去银条、机械臂阳极黑材质与白色挡板微调、20°腕支架视觉）
   - `RP_VISUAL_CAL_CAM=on`（保留头相机 6-DOF 微调、实测腕内参与 `PackageRuntime` R2 标定绑定）
   - **`RP_VISUAL_CAL_ISP=off`**（关闭渲染后固定 ISP 滤镜，避免和 `mixed_1204` 双重叠加）
   - `RP_WRIST_MOUNT_VISUAL=shipped`（开启实发 20°腕支架）

> 注意：只有单独运行 `sim2real_align_pipeline/3_verify_holdout.py` 做静态开灯复验时，`sim2real_visual_cal.py` 本身仍保留 `RP_VISUAL_CAL_ISP` 默认为 `'on'`，保证离线空桌留出复验行为完全一致。

---

## 五、真机现场环境摆位与相机预热对齐清单

1. **物理硬件未动前提**：头相机 `cam_high` 支架、左右腕 20°支架、双臂底座位置与螺丝未松动，桌高与 `12-04` 标定时一致。
2. **开灯测试环境**：打开实验室常规顶灯及两侧角灯，保持桌面整洁白底，与 `lights_on_1204` 对应；避免在 `cam_high` 左下侧白桌区域放置高饱和有色大物体（真机自适应曝光与 `SoftwareWB` 的默认白平衡参考区域为归一化坐标 `x ∈ [0.05, 0.35], y ∈ [0.55, 0.85]`）。
3. **关灯测试环境**：关闭室内顶灯仅留柔和环境光，与 `lights_off_1204` 对应；由真机侧 `bounded_exposure_freeze_awb` 的 `dim_hold_threshold` 自动判定维持种子曝光不强行拉爆噪点。
4. **严格禁用旧 `exposure=166 / white_balance=4600`**：D435 写死 `WB=4600` 已确认在真机开视频流后持续偏红；部署侧必须使用配套的自适应曝光 + 冻结 AWB + 软件微调白平衡策略（见 [PIPER_DEPLOY_STRATEGY_1207qimai.md](./PIPER_DEPLOY_STRATEGY_1207qimai.md)）。
