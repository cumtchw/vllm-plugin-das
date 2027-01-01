# HY4.1-Flash D alignment record on 127

This record fixes the comparison tuple before performance claims.

## Historical reference

- S7 v126, BW1101, 8 cards, 144 GiB/card, DP8+EP8, C16, 200 requests
  - mean TPOT 6.6208 ms
  - P99 TPOT 6.8760 ms
  - output throughput 2161.40 token/s
- S7 v149, pod2c1, BW1301_LC, 8 cards, 96 GiB/card, DP8+EP8, C64, 200 requests
  - mean TPOT 9.4612 ms
  - P99 TPOT 10.3748 ms
  - output throughput 5145.13 token/s

The 6.62 ms result is therefore not a DP16 result and was measured on 144 GiB BW1101 hardware. It cannot be used as the 96 GiB DP16 acceptance target.

## 127 reproduction tuple

- Image `sha256:0a4d23875dca8b802aabbedbf6132036f24bc5a84787b8e4a58149f7b31dc29d`
- DP8+EP8, TP1
- `ROCBLAS_PRE_TRANSPOSE=0`
- `NCCL_SOCKET_IFNAME==roce01`
- `HIP_GRAPH_ACCUMULATE_DISPATCH=0`
- DFly5, synthetic acceptance 4.4575
- 20 GiB KV cache per card on 96 GiB cards
- FULL_AND_PIECEWISE graph capture sizes from 1 through 128
- async scheduling enabled

The service reached eight application startup completions and emitted `D76_READY ... FP32_BITS_OK`. A full 200-request prefix-fill was intentionally stopped after the first long fill request because it was measuring P fill time, not D decode TPOT. No result from that incomplete run is valid.

## Known blockers

- `core149/ep8d149` requires the D76 plan generated for this runtime. Mixing an older D76 table or a different `ROCBLAS_PRE_TRANSPOSE` setting returns native status 5.
- A DP16 127 run with 30 GiB KV and 200 requests completed at 11.1883 ms mean TPOT at C64. This is a separate DP16 result and must not be compared to the S7 DP8 C16 value.
