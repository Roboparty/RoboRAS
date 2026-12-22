# 5090-15 实测证据

固定 G5、seed 627401001、Piper 双臂、SKU 0/1、medium，单机同一种子。阶段未启动不记作退出 0。

| 案例 | compose | MuJoCo | Isaac 6.1 / GPU0 | HDF5 |
|---|---:|---:|---|---|
| a1 / 1204，首轮 | 0 | 0 | 0；235 帧，705 视图，2.22e−15 | 原始 HDF5 已打开，三项 DR attrs 齐全 |
| a3 / 1204，最终 | 0 | 0；3525 ticks，约束通过 | 等待 GPU0 独占 | 等待本案例渲染 |
| b3 / 1127，最终 | 0 | 0；3525 ticks，约束通过 | 等待 GPU0 独占 | 等待本案例渲染 |

[1204 最终物理日志](../results/roboras_full_dr_evidence/a3/physics.log) · [1127 最终物理日志](../results/roboras_full_dr_evidence/b3/physics.log) · [G1 回退物理日志](../results/roboras_full_dr_evidence/g1.physics.log) · [GPU0 占用](../results/roboras_full_dr_evidence/gpu_wait.txt) · [完整包 verify](../results/roboras_full_dr_evidence/collect-verify.txt)。

a1 是首轮法兰约定的真实完整样本，三路相机的测量算法还用当时保存的 RTX view 和物理 link6 姿态独立验证过。a2/b2 是中间版本，仅保留对照，不计最终样本。训练导出器另用 a1 的真实帧构建集成夹具：只在独立目录中用执行器实际参数填入早期版本遗漏的元数据；导出包含 234 个 14 维 label、235 个状态、标签协议 `bottle-in-basket-r6-ctx-end/2`，原始和输出 HDF5 校准 attrs 一致。夹具不计入实验样本。

恢复最终渲染无需重跑物理：GPU0 空闲后在 5090-15 执行 `bash /data/roboras/roboras_full_dr_1207/final_gpu.sh`。它依次执行两次真实渲染、导出和回放审计；每轮记录 GPU0 的前后快照，不启动驻留服务，不生成视频。
