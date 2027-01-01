# HY4.1-Flash DP8/EP8 96 GiB A/B on pod2c2

- Host: `10.41.101.127` / pod2c2
- HCU: gfx938, 16 cards, 96 GiB per card
- Service: TP1 x DP8 x EP8, cards HCU0-7
- Model: `Hy4.1-flash-INT4-PerChannel`
- Xu v149 runtime: `core149/ep8d149`, DFly5, 5 draft positions
- Measurement: fake-P short prompt, 200 requests, C64, 1200 output tokens
- Required environment: `HIP_GRAPH_ACCUMULATE_DISPATCH=0`, `ROCBLAS_PRE_TRANSPOSE=0`, `NCCL_SOCKET_IFNAME==roce01`
- D76 was kept enabled and verified with `D76_READY ... verified=102 rows=102 FP32_BITS_OK`.

## Results

| candidate | MegaMoE decode grid | NUMA mapping for HCU0-7 | mean TPOT | P90 | P99 | successful |
|---|---:|---|---:|---:|---:|---:|
| baseline | 128 | all 0 | 8.7386 ms | 8.8752 ms | 8.9373 ms | 200/200 |
| candidate | 192 | all 0 | 8.6727 ms | 8.9819 ms | 9.0945 ms | 200/200 |
| candidate | 192 | 0,0,0,0,1,1,1,1 | 8.6752 ms | 8.9000 ms | 8.9831 ms | 200/200 |
| rejected | 256 | all 0 | 8.8247 ms | 8.9928 ms | 9.1058 ms | 200/200 |

The grid-192 result is the best observed mean, about 0.066 ms or 0.76% below grid-128 in this replay. The NUMA split is statistically indistinguishable from all-0 and is not retained. Grid-256 is rejected because it regressed by about 0.15 ms.

The result is a small runtime tuning gain. It does not meet the 6.67 ms target. The exact Xu v149 96 GiB historical reference remains 9.4612 ms at C64 on S7. The 127 replay is a fake-P D measurement and must not be compared with full-P TTFT.

## Reproduction

The candidate service script is kept outside the Git worktree at
`/model_copy2/xuwq/hy4.1-flash-int4/dp16ep16_latest/workspace127/align_v149_0101/pod-serve.py`.
It uses `DG_W4A8_MLS_DECODE_GRID=192` and eight `--numa-bind-nodes 0` entries. Start the same container and run:

```bash
python3 -u /workspace/short_bench.py 200 64 1200
```
