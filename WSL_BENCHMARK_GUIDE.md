# WSL2 MACE Benchmark 指南

## 背景

在 Windows 原生 Trae 中，PowerShell 引号嵌套导致无法正确执行 WSL 内的 Python 命令。
因此切换到 WSL 内的 Trae 窗口执行 benchmark。

## 目标

比较同一个 MACE 模型在三种后端的推理速度和显存占用：
- PyTorch MACE (GPU)
- TensorFlow MACE (GPU)
- TensorFlow SavedModel (GPU)

## 环境

WSL2 Ubuntu-22.04，已安装：
- Python 3.10
- tensorflow[and-cuda]==2.21.0 (GPU 可用)
- torch 2.12.0+cu126 (GPU 可用)
- e3nn, mace-torch 0.3.16
- scipy, numpy

GPU: RTX 3060 Laptop 6GB VRAM

## 已知问题

### 1. mace-torch 0.3.16 API 变化

`MACE.__init__` 不再接受 `cutoff_type` 参数，新增了 `gate` 参数。
`interaction_cls_first` 和 `interaction_cls` 需要传类对象而不是字符串。

需要先查清楚 0.3.16 的 MACE 构造函数签名：
```python
from mace.modules.models import MACE
import inspect
print(inspect.signature(MACE.__init__))
```

然后找到 interaction class 的 lookup 方式：
```python
# mace-torch 内部通常有一个 lookup dict
from mace.modules import utils
# 或者在 models.py 里找 interaction_cls 的解析逻辑
```

### 2. checkpoint 格式

checkpoint 是 `.npz` + `.json` 格式（不依赖 torch.load）：
- `tf_mace/ref_data/checkpoint_state_dict.npz` — 权重
- `tf_mace/ref_data/checkpoint_config.json` — 模型配置

### 3. benchmark 脚本

已写好 `tf_mace/benchmark.py`，但 PyTorch 部分的模型构建需要修复。
修复后直接运行：
```bash
cd /mnt/e/Project/mace_tensorflow
python3 tf_mace/benchmark.py
```

## 需要修复的内容

### benchmark.py 中 build_pytorch_model() 函数

1. 查清 mace-torch 0.3.16 的 MACE 构造函数签名
2. 找到 interaction class 的正确导入和传参方式
3. 可能需要：
   ```python
   from mace.modules.interaction_blocks import RealAgnosticResidualInteractionBlock
   # 传类对象而非字符串
   interaction_cls_first=RealAgnosticResidualInteractionBlock,
   interaction_cls=RealAgnosticResidualInteractionBlock,
   ```
4. 删除 `cutoff_type='polynomial'` 参数
5. 添加 `gate='silu'` 参数（或其他默认值）

### 验证步骤

1. 先用 `_debug_pt.py` 测试 PT 模型能否正常加载和推理
2. 确认 PT 推理结果与 TF 推理结果数值对齐
3. 再运行完整 benchmark

## 测试体系

| N_atoms | 说明 |
|---:|---|
| 100 | 小体系 |
| 500 | 中体系 |
| 1000 | 中大体系 |
| 5000 | 大体系（可能 OOM） |
| 10000 | 超大体系（大概率 OOM） |

6GB VRAM + float64，估计 5000 atoms 可能是上限。

## 三种推理模式

1. `energy` — 仅能量
2. `energy_forces` — 能量 + 力
3. `energy_forces_stress` — 能量 + 力 + 应力

## 输出格式

| backend | N_atoms | N_edges | mode | peak_mem_GB | time_ms | atoms_per_s | edges_per_s | E_err | F_err | stress_err |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|

## 显存分析要点

如果 TF 显存高于 PT：
- GradientTape 是否保留计算图
- force/stress 是否重复 forward
- dtype 是否 float64（2x 内存 vs float32）
- SavedModel 是否多签名重复 tracing

如果 TF 显存低于 PT：
- 是否关闭了不必要的中间输出
- SavedModel 图优化是否生效
- 是否没有保留 autograd 额外缓存

## 临时文件（可删除）

- `tf_mace/_check_gpu.py`
- `tf_mace/_debug_pt.py`
- `tf_mace/_check_interaction.py`
- `tf_mace/_check_mace_api.py`
