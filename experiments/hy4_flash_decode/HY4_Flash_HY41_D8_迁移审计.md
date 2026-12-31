# HY4-Flash 与 HY4.1 D8 专用路径迁移审计

## 结论

HY4.1 的整套 D8 环境不能原样覆盖 HY4-Flash。当前 HY4-Flash 与 HY4.1 在 DFly 词表头、logit correction 权重和部分 checkpoint 命名上不同。可以迁移与词表头无关的窗口、Indexer、Engram 和通用投影优化，但必须按运行时 shape 和权重布局加守卫。

| 组件 | HY4.1 作用 | HY4-Flash 兼容性 | 处理 |
|---|---|---|---|
| D109 `corr109` | 独立 FP8 草稿词表头的 logit correction 融合 | 不兼容。它要求 `v=120832,d=3072,m=3072,r=128` 的独立 correction 权重，HY4-Flash DFly 没有独立草稿头，复用目标 BF16 head | 不迁移内核本体，保留当前 hidden correction 路径 |
| D111 / D128 `draft111` | 独立 FP8 草稿头的小矩阵 hipBLASLt 选优，D128 是 40 行变体 | 不直接命中。HY4-Flash 当前目标 head 是 `(120832,3072)`，不在 HY41 选优表中 | 只迁移选优框架，重新对 HY4-Flash 实际 shape 做 tune |
| D117 `weight117/index_fusion` | IndexPool 的 RoPE、FWHT、FP8 量化融合 | 可迁移。当前 HY4-Flash 已有 `indexpool_triton` 的 FWHT/量化，但 RoPE 与量化仍需核对是否同一调用链 | 复用现有实现，单独做 shape 对照 |
| D124 `op124` | SWA 512 窗口的逻辑索引与物理页索引生成 | 可迁移。当前已有 `swa_resident512` 和 `swa_compact_output`，功能等价且更严格地绑定 Core ABI | 不重复拷贝，补做端到端验证 |
| D125 `op125` | Engram lookup、RMSNorm 和 48 行特化 | 条件可迁移。当前 DP8 Engram 形状相同，但需要确认权重 dtype、ID layout 与 graph 地址稳定性 | 以独立 opt-in 分支验证，默认关闭 |
| `hy41_qnorm` | 1024 宽 Q latent 的归一化、量化双写 | 可能兼容，但要确认当前 Q 投影消费者是否接受第二份 FP8 输出 | 先做调用点 shape 审计，不直接替换 |
| `hy41_gate` | HY41 D 端 gated 投影量化 | 可能兼容 4096/8192/16384 宽度，但当前 HY4-Flash 已有自己的 gate/quant 路径 | 只在 trace 证明存在重复量化时接入 |
| `hy41_rope_kernel` | D 端 16/32/64 头 M-RoPE | 形状大体相同，当前 Flash MLA 有独立 Q/K 插入 ABI | 不能绕过现有 ABI，先比较算子和精度 |
| `d8mega` | EP8 W4A8 MLS 直接执行 | 可迁移，当前已经在 `d8peer_mls` 试验源中启用 | 继续按 EP8/容量 128/TopK16 约束测试 |

## 必须成套对齐的内容

1. custom op 注册和 fake 实现
2. checkpoint 权重映射与 dtype
3. graph capture 的固定 shape 和地址
4. DFly 接受率、草稿数和 token budget
5. DeepGEMM/FlashMLA 动态库版本
6. 环境变量与内核内部校验

因此，直接复制 `HY41_D109=1`、`HY41_D111=1` 或整个 HY41 目录不能让 HY4-Flash 自动获得同样收益，最常见结果是守卫不命中后回退，或者在预热校验阶段退出。

## 当前迁移进度

已在独立 `tp248` 工作区接入 HY41 的公共 D8 路径，包含 `hy41_ops`、QNorm、RoPE、gate、QKV 打包、Engram packed projection、DP8 graph policy、IndexPool fusion 相关模块，以及 DP8 运行时缺失的辅助模块。所有新增 Python 文件已通过 `compileall`。

当前还需要在本机完成 DP8 服务启动和端到端 A/B。服务第一次失败的原因是工作区仍使用旧的 TP2×DP4 `ep_dfly_graph.py`。替换为 S7 的 DP8×EP8 版本后，拓扑校验已经通过，剩余失败来自当前容器的 RCCL 初始化提示 `Attribute arch of node cpu not found`，这属于通信运行环境问题，和 D109/D111/D128 的权重兼容性无关。

## 对“整套 HY41 环境能否抄过来”的准确结论

可以把 HY41 作为 HY4-Flash D8 的迁移基线，目录、custom-op 注册、graph policy、QNorm/RoPE/gate、Engram、IndexPool 和 DP8 运行时都可以整体带过来，再用 HY4-Flash 的 shape 和权重守卫启用。D109/D111/D128 的专用 head kernel 需要保留为条件分支。HY4-Flash 没有 HY4.1 的独立 FP8 草稿词表头时，这三类 kernel 不应强行调用。它们的 shape 选优框架仍然有价值，后续可以对共享 BF16 head 的实际矩阵重新 tune。
