# XC7K325T 微型 GPT 入门实验

**先验证一件事。** 输入“西安”后，取第二个字符“安”在第一层的 64 维归一化向量，送入一块 64×64 的 INT8 权重矩阵。硬件要给出和软件逐项相同的 64 个乘加结果。完成这一关，就能沿用同一方法验证 K、V 和输出投影。

包含一个可训练的字符模型、定点参考程序、权重镜像、逐层样例、一个 SystemVerilog 矩阵向量乘加模块和自检仿真。整机所需的 DDR3/MIG、AXI 主机、UDP、UART、缓存控制、其他运算模块和调度器仍需开发。未做 Vivado 实现或上板测试。

## 1　先在电脑上跑通

解压后在含有本文件的 K325T_Lab 目录打开终端。可先用 Python 3.10 以上版本和 NumPy 运行预训练样例。若系统用 python3 启动 Python，请相应替换命令。

```sh
python -m pip install numpy
python reference.py
python reference.py --prompt 春风 --steps 12 --trace spring.json
python check.py
```

第一条推理命令会输出“西安的清晨，城墙边传来一阵车铃声”。第二条会输出“春风轻轻吹，柳枝在河边摇晃。”并记录“风”这个位置的逐层结果。默认演示的中间结果已在 demo/trace.json 中。每次调用从空缓存开始，先逐字处理提示，再把预测字符送回模型。首版限制提示加续写最多 64 字，避免位置编码越界。

- corpus.txt 中的 8 句原创短文只用于调试。重复这些句子能验证数据通路。正式实验应另建训练集与独立测试集，并先确定可用词表。
- check.py 在同一段 64 字训练样本上，用整段因果掩码的浮点前向对比逐字更新 KV 的整数前向。随包权重实测 64 个位置的最大得分字符均一致，logit 平均绝对误差约 0.06065。这是两种实现的一致率，不能当作预测准确率。
- 阅读顺序建议从 reference.py 的 generate、step、linear、ln 开始，再对照 rtl/matvec64.sv 的 FETCH、MAC、SEND 三个状态。

## 2　用真实权重验算一行

示例的模型配置为 2 层、隐藏维度 64、2 个头、每头 32 维、上下文 64。自行选用 256 维前馈层、128 个字符槽位（启用 90 个）、学习式绝对位置编码、Pre-LN、无仿射参数的 LayerNorm、无偏置线性层、ReLU、独立输出矩阵。共 118784 个权重，INT8 镜像为 116 KiB。词表 ID 由 demo/layout.json 的 chars 字符串下标确定，换行也有 ID。

对第 0 行，第 j 个数取自 blocks.0.ln1，权重取自 blocks.0.q 的第 0 行。先将两个有符号字节相乘，再把 64 项累加到同一个 INT32 中。可在此目录用 Python 交互执行以下代码。

```python
import json
from pathlib import Path
import numpy as np
tr = json.loads(Path("demo/trace.json").read_text(encoding="utf-8"))
x = np.array(tr["blocks.0.ln1"], dtype=np.int32)
W = np.fromfile("demo/weights.bin", dtype=np.int8, offset=0x3000, count=4096)
acc = W.astype(np.int32).reshape(64, 64) @ x
print(acc[:4].tolist())
assert acc.tolist() == tr["blocks.0.q_acc"]
```

预期前四项为 `[-52038, 17822, -18934, 9002]`。如果第一个数就不对，先检查有符号乘法、矩阵是否转置、最低字节是否放第 0 个数。若每隔 32 项出错，优先检查 256 bit 数据的前后半行顺序。

### 定点约定

| 数据 | 表示 | 转换规则 |
|---|---|---|
| 权重 | INT8，逐张量对称 | 真实值约为整数乘以 2 的负 frac 次方，frac 见 layout.json。导出用最近偶数舍入 |
| 嵌入和残差 | INT16，8 位小数 | 两条支路同小数位，宽位相加后饱和 |
| LayerNorm | 输出 INT8，5 位小数 | 64 项求均值和方差，加入等效 2 的负 16 次方，再用整数平方根与除法 |
| Q、K、V、注意力合并输出、ReLU 输出 | INT8，4 位小数 | 整数缩放，限幅至 −127 到 127 |
| 线性层点积 | 有符号 INT32 | 乘积小数位为两个输入小数位之和。重新量化用最近舍入，半格远离 0 |
| 注意力 | 分头点积，减最大值后查表 | 只遍历位置 0 到 t，包含当前项。以 1/32 为步长查 exp.bin，先求加权和再除以权重和 |
| 字符输出 | 全部字符用同一尺度 | 对有效槽位的原始得分取 Argmax，同分取最小 ID。注意力内部仍计算 Softmax |

例如首层 Q 的权重有 9 位小数，输入有 5 位，输出保留 4 位，需舍入右移 10 位。第一项累加结果 −52038 对应量化值 −51。先对齐原始累加值，再检查移位。RTL 例程到原始累加值为止。

Python 使用 int64 保存中间结果以便检查。硬件注意对 LayerNorm 平方和、开方前左移、Softmax 表索引乘法等单独扩位，不能全程按 32 位截断。每层的 K/V 用独立缓存，INT8 满上下文有效数据占 2 层 × 2 类 × 64 位置 × 64 维 = 16384 字节。实际 BRAM 开销还受端口宽度与分组方式影响。

## 3　跑 RTL 自检

sim 目录已提供 6 组输入和答案。使用 Verilator 5 的环境可在项目根目录运行以下命令。

```sh
verilator --binary --timing --top-module tb rtl/matvec64.sv sim/tb.sv
./obj_dir/Vtb
```

在已加载 Vivado 环境的命令行里，也可尝试以下等效命令。此处实际验证使用 Verilator，未运行 xsim。运行目录需能直接找到 sim 子目录。

```sh
xvlog -sv rtl/matvec64.sv sim/tb.sv
xelab work.tb -s matvec_test
xsim matvec_test -runall
```

预期最后输出 `PASS: 384/384 signed INT32 outputs matched.`。测试覆盖真实 Q、零向量、两个有符号极值组合和两组随机数据，包含输入空拍和输出暂停。每个 256 bit 权重字放 32 个 INT8 值，最低字节为最先使用的值。每行需要两个权重字，8 路乘法器分 8 个计算周期累加。无停顿时 64 行共 704 周期（每行 2 拍取数、8 拍运算、1 拍交付，不含启动拍）。这仅是仿真周期数。

接口说明如下。

- 复位为同步低有效。空闲时 start 拉高一拍，锁存 512 bit 输入向量。
- 权重按行排列，w_valid 与 w_ready 同时为 1 时接受一个 256 bit 字。它是本地计算接口，前面还需接 BRAM 或 FIFO 和 AXI4 读取模块。
- y_valid 和 y_ready 同时为 1 时收下 y_row 对应的 y_data。最后一行被接收后 done 拉高一拍。
- 将输入宽度和行数参数化后可覆盖前馈层。64→256 可做 4 组输出行。256→64 需按行分成 4 段，累加四个部分和后再统一舍入。

## 4　换语料，训练和导出

```sh
python -m pip install torch
python train.py --out run --updates 320
python check.py --model run
python reference.py --model run --prompt 西安 --steps 14 --trace run/trace.json
python make_vectors.py --model run --prompt 西安
```

换语料时给 train.py、check.py 加上 `--corpus 文本文件路径`，给训练和推理指定词表内的提示词。语料须以 UTF-8 编码，至少 65 字，含换行至多 128 种字符。训练以循环取样方式生成人工示例，正式语料应明确文档边界。make_vectors.py 会重建 sim 下的三份测试数据。恢复默认样例可执行 `python make_vectors.py`。

权重按行连续写入 weights.bin。layout.json 记录每个张量的字节偏移、形状、量化小数位及整份镜像的 CRC32。exp.bin 为 385 项小端 UINT16 表。float.npz 仅供电脑对照。重新训练后还需把对应的量化小数位、有效词表长度和查找表同步到硬件，可由脚本生成 ROM 或随配置包上传。

## 5　接下来怎么上板

| 阶段 | 做什么 | 如何验收 |
|---|---|---|
| 板级基础 | 获取板卡型号、原理图、XDC、DDR3 颗粒与位宽、网口 PHY 及参考工程。先运行 MIG 示例、UDP 回环、串口回显 | 复位后 DDR 校准完成，固定花样和伪随机数据写回读一致，UDP 收发无误 |
| 权重上传 | PC 每包发 1024 字节数据，附上序号、字节偏移、长度和 CRC32。FPGA 做越界、校验、重复包处理和应答，电脑超时重发 | 故意丢包、重发和改变一个字节。DDR 写响应完成后回读整份镜像，CRC 与元数据一致才置就绪 |
| AXI4 读取 | 取 4 KiB 对齐的镜像基址。首层 Q 在基址加 0x3000。256 bit 接口可分 8 次连续的 16 拍 INCR 突发，每次地址加 512，ARLEN=15、ARSIZE=5、ARBURST=01 | 核对 128 拍数据和 sim/w.mem 前 128 行，只在握手成功时计数，检查 RRESP 和 RLAST，不跨 4 KiB 边界 |
| 单层验证 | 从 BRAM 供数，核对归一化、Q/K/V、两个头、注意力输出投影、两次残差、前馈层 | 用 trace.json 逐项定位首个偏差，特别测第 0、1、63 位置。第 0 位置只有自己，注意力输出必须等于该位置 V |
| 生成控制 | RTL 状态机串行复用计算单元，逐字处理提示，跑两层，输出 Argmax，自动反馈到下一个位置 | 电脑只做发包、字符与 ID 转换及显示。发完提示后不再参与选字，FPGA 连续输出指定个数的 ID |
| 优化与论文 | 用两个 4 KiB BRAM 区交替预取权重块，计算 A 同时填充 B。若跨时钟域，使用异步 FIFO。用 8 路和 16 路、单缓冲和双缓冲分别对照 | 同一模型与输入，记录实现后时序、LUT/FF/DSP/BRAM、DDR 有效带宽、首字延迟、后续字符平均延迟和每秒字符数。单列上传时间和串口时间 |

题目要求 UDP 上传权重，允许提示词和输出走 UART 或 UDP。建议先采用 PC 端字符到 ID 映射、串口传输 ID 的方式与导师确定演示接口。若要求开发板直接处理中文 UTF-8，另加多字节解码和字典映射。前期可以用内置权重跑仿真，最终要接通 DDR3 读取、缓存与预取。

### 资料

- [AMD Kintex-7 器件资源表](https://www.amd.com/en/products/adaptive-socs-and-fpgas/fpga/kintex-7.html)
- [AMD UG586，MIG 接口配置](https://docs.amd.com/r/en-US/ug586_7Series_MIS/AXI4-Slave-Interface-Parameters) 和 [字节地址与位宽](https://docs.amd.com/r/en-US/ug586_7Series_MIS/AXI-Addressing)
- [Arm AMBA AXI 协议，A3.4](https://developer.arm.com/documentation/ihi0022/h/)
- [Hugging Face 的 KV 缓存说明](https://huggingface.co/docs/transformers/main/cache_explanation)
- [I-BERT 的整数非线性计算方法](https://proceedings.mlr.press/v139/kim21d.html)。本实验使用自选查表和整数开方方案。
