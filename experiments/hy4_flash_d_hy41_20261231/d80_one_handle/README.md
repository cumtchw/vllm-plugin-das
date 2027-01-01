# HY4.1 Flash D80 one-handle adaptation

This change keeps Xu's D80 solution IDs and shape rules while reusing one rocBLAS handle per `(device, stream, dtype)`.
The previous per-shape handle creation allocated a large ROCBLAS workspace for every worker and failed on the 96 GiB gfx938 node during KV initialization. The one-handle implementation reconfigures the existing plan for each shape.

Validation on node 127, gfx938, 96 GiB/card, DP8+EP8, DFly5, synthetic acceptance 4.4575:

- C16 mean TPOT 7.859 ms
- C32 mean TPOT 7.781 ms
- C64 mean TPOT 7.747 ms
- all requests in the engineering rounds completed successfully

The result is an engineering smoke result with 8 requests per tier, not the 200-request customer submission result.
