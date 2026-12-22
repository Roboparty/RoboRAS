# 哪些域真的变了

`TN(σ,b)` 指零均值正态逐轴拒绝采样，截断到 ±b，不是裁剪。表中数据来自 5090-15：物理列取最终 1204 案例 a3；相机观测取先完成的真实 RTX 案例 a1（同 seed、同相机抽样，后续只改了法兰坐标约定）。最终两版采集状态单列于 [live.md](./ROBORAS_DR_LIVE_VERIFICATION.md)。下列行号对应 **Git 1127 包**；`full` 为 `mj_code/roboras_full_dr.py`，`compose` 为 `mj_code/reach_g5/compose_reach.py`，`HDR` 与 `CDR` 为所选冻结包代码。

| 区块 | 每集分布 / 生效条件 | 应用及验证位置 | 实际回读举例 |
|---|---|---|---|
| 头相机外参、焦距 | 平移 TN(2,5) mm；旋转向量 TN(0.2,0.5)°；焦距 U[0.99,1.01] | full:173,201,218,243；render_isaac_r6_61:207,373 | RTX 首帧相对标称平移 [1.228,0.233,−1.623] mm，角度 0.48468°，投影测得 1.00280925 |
| 左/右腕外参、焦距 | 焦距始终独立 U[0.99,1.01]；G2–G5 仅 CDR 的 `T_nom @ pose(d[10:16]) @ pose(b6)`；G1/未启用 CDR：平移 TN(3,9) mm、旋转向量 TN(1,3)° | CDR:87–105；full:92,173,218,243 | 左 RTX [1.516,−1.211,8.051] mm / 0.57940° / 0.99356358；右 [−1.516,−1.399,3.338] mm / 0.17886° / 1.00370302 |
| 每臂底座 6-DOF | 保留原 DR16，G1 nominal；G2/G4/G5：shift+chol(Σ)z，G3：shift+half_width·(2Φ(z)−1)。各侧、各组使用对应冻结配置 | CDR:64–102；compose:169,174；run_r6_mujoco 的 simulated base_link 对照 FK | G5 左底座抽样平移 [0.331,1.657,−3.406] mm；MuJoCo 和预期位置差 1.206e−8 m |
| J1..J6 编码器零点 | 新层 TN(0.002,0.005) rad；G2–G5 仅 J1/J6，J2–J5 归 DR16；G1/未启用 CDR 时六轴全采 | full:21,92,115；compose:173；run_r6_mujoco:208 | 左 J1/J6 +0.00015571/−0.00127840 rad；DR16 增量 J2–J5 [−0.002669,−0.004239,−0.000177,+0.010954] rad，另有最终零点读回 |
| 法兰每臂 6-DOF | 左各轴 U[−3,3] mm、右 U[−6,6] mm；两侧旋转向量各轴 U[−1,1]°；`F0_new = F0_nom @ delta` | full:115,278；usd_to_mjcf:463；run_r6_mujoco:354 | 左增量 [+1.266,+2.121,+2.563] mm；两侧 MuJoCo body 变换与 USD 逐元素相符，6026 个夹爪约束样本通过 |
| 夹爪单电机标定 | 每臂采一组 slope U[0.95,1.05]、零点 U[−1.5,1.5] mm；link7/8 和两个方向共享扰动，R2 全行程 q7+q8=0 | roboras_full_dr.sample / mapping；usd_to_mjcf | 12/07 下午版，seed 820000002：左 link7/8 同为 0.977685218，零偏同为 −0.297449 mm |
| 每臂每轴 A 动力学 | delay δ∈{−10,−5,0,5,10} ms、实际 max(0,nom+δ)；vmax × U[.95,1.05]、amax × U[.90,1.10]、两项 τ 各 × U[.80,1.20] | full:251,259；run_r6_mujoco:340；roboras_export:15 | 左 J1 实际 delay=0 s，vmax=3.113987 rad/s，amax=13.947167 rad/s²，τfast=0.0220601 s，τslow=0.0009496 s；左 J2 delay=+5 ms |
| 桌高 | 桌面/碰撞体/任务物体一致，默认 U[−30,0] mm | HDR.sample_r6_domain；compose:230 | 实际 −29.570313 mm，视觉桌面 z 从 +4.29147 变为 −25.27884 mm |
| 背景与桌纹理 | 按 seen/unseen 素材池分别采样，分别有 2% 概率保留干净外观 | HDR:190–198；compose:413 | seen/1054.png、seen/1055.png，应用材质见 meta.changes.visual_material_targets |
| 杂物 | 2% 无杂物，否则请求 10；有界重试、避开任务和通道 | HDR:198–216,496–533；compose:413 | 请求 10，shortfall=0，固定 2500 tick 沉降后验收 |
| 照明 | 初始每灯 RGB 各 U[0,1]；2% 动态，仿真时钟 60 Hz | HDR:217–256；render_isaac_r6_61.update_lighting | 首灯 [0.40121,0.86250,0.80230]；本种子 dynamic=false，未把 2% 分支算作本次实测 |
| 瓶/篮位置和朝向 | 保留分层 sample_layout、工作空间及可见性筛选；默认篮角分层边 [−15,−5,5,15]°，瓶额外 yaw ±5°；XY 分层边与约束见 meta.sampling_bounds | compose:89,259,301,366 | 瓶 0 XY [−0.2001,−0.1724] m / −125.37°；瓶 1 [+0.2676,−0.0709] m / −86.49° |
| 瓶摩擦 | 每集共享：μs ~ U[.95,1.32]；μd ~ U[.85,min(1.20,μs)]，舍入三位 | HDR:218–225；compose:413；usd_to_mjcf.build_case_mjcf | 1.178 / 1.155；两瓶材质绑定分别覆盖 36 / 32 个 collider。MuJoCo 滑动系数沿用原转换规则，并非两个独立 Coulomb μ |
| 各瓶质量/惯量 | SKU 独立 × U[.90,1.10]，质量与三项惯量用同一因子 | compose:320–330；usd_to_mjcf:566；full:278 | 倍率 1.090010/1.081759；MuJoCo 质量 0.6087707281/0.5971309543 kg。瓶 0 惯量 [0.0003257172,0.0025899336,0.0025935133] kg·m² |

**数据源。** [最终 1204 USD 与抽样](../results/roboras_full_dr_evidence/a3/roboras_dr.json)、[实际执行器/MuJoCo](../results/roboras_full_dr_evidence/a3/roboras_dr_readback.json)、[DR16、原生场景与限速](../results/roboras_full_dr_evidence/a3/meta.json)、[实际 RTX 投影、view](../results/roboras_full_dr_evidence/a1/roboras_dr_render_readback.json)、[首帧还原的局部位姿](../results/roboras_full_dr_evidence/a1/a1_rtx_pose.json)。腕部角度和平移剥离了实拍姿态下的支架挠度；不能用世界坐标里的两帧差替代。底座与 wrist 的协方差、偏置、顺序完整定义在对应包 `config/dr_main5_config.json`。

**范围。** 这是三视角采集的 `shake-calibration-dr/1` 标定分布、原 C2/G1–G5 与 intact 场景的组合。官方 `piper_domain_ext.extended_profile()` 明示为另一可选提案；没有叠加其 overview 相机、随机机身颜色、连杆质量和 B 层刚度等独立实验变量，也没有把 frozen A/B/C 改成另一控制器。

**应用顺序。** 先建立 sim2real 标称值。compose 让可见性检查读取最终头相机；用 package 自有 transform 操作，不向 cam_high 添加含 `dr` 的操作名。Isaac 以已合成的 USD 为权威，在建 render products 前核对外参和焦距；逐帧比较 CameraParams 投影、view 和 FK。MJCF 的资产缓存只提供标称模板；每集从 USD 读取 flange/slide/瓶惯量，再检查加载后的 MuJoCo model。冻结规划器读取同一 joint frame，不另加工具偏移。
