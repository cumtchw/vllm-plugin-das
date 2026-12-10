# SPDX-License-Identifier: Apache-2.0
"""Explicit TP/DP trials using Core's prefill and decode compilation paths."""

import os


def native_pd_consumer_requested(config):
    transfer = config.kv_transfer_config
    return (transfer is not None
            and all(os.environ.get(name) == "1" for name in (
                "HCU_HY4_FLASH_EXPERIMENTAL_PD",
                "HCU_HY4_FLASH_EXPERIMENTAL_PARALLEL_PD",
                "HCU_HY4_FLASH_EXPERIMENTAL_PARALLEL_PD_GRAPH"))
            and transfer.kv_connector == "MooncakeConnector"
            and transfer.kv_connector_module_path is None
            and transfer.kv_role == "kv_consumer")


def native_pd_producer_requested(config):
    transfer = config.kv_transfer_config
    return (transfer is not None
            and all(os.environ.get(name) == "1" for name in (
                "HCU_HY4_FLASH_EXPERIMENTAL_PD",
                "HCU_HY4_FLASH_EXPERIMENTAL_PARALLEL_PD",
                "HCU_HY4_FLASH_EXPERIMENTAL_PARALLEL_PD_GRAPH",
                "HCU_HY4_FLASH_EXPERIMENTAL_TP_DP_PREFILL_GRAPH"))
            and transfer.kv_connector == "MooncakeConnector"
            and transfer.kv_connector_module_path is None
            and transfer.kv_role == "kv_producer")


def requested(config):
    value = (getattr(config, "additional_config", None) or {}).get(
        "hy4_flash_tp_dp_graph", False)
    if type(value) is not bool:
        raise ValueError("hy4_flash_tp_dp_graph must be a boolean")
    return value


def validate_config(config, *, breakable=False):
    model, parallel = config.model_config, config.parallel_config
    compilation = config.compilation_config
    priority = config.kernel_config.ir_op_priority
    mm = model.multimodal_config
    prefill = native_pd_producer_requested(config)
    if prefill:
        if (config.speculative_config is not None
                or parallel.enable_expert_parallel is not False
                or parallel.all2all_backend != "allgather_reducescatter"
                or any(type(getattr(parallel, name)) is not int
                       or getattr(parallel, name) != 1 for name in (
                           "pipeline_parallel_size", "prefill_context_parallel_size",
                           "decode_context_parallel_size"))
                or any(getattr(parallel, name, False) for name in (
                    "enable_dbo", "enable_eplb", "enable_elastic_ep",
                    "enable_fault_tolerance", "use_ubatching", "use_sequence_parallel_moe"))
                or any(type(getattr(config.scheduler_config, name)) is not int
                       or not 1 <= getattr(config.scheduler_config, name) <= 8192 for name in (
                           "max_num_batched_tokens", "max_num_scheduled_tokens"))):
            raise ValueError("TP/DP prefill Graph requires target-only native AgRs without EP/PP/CP and budgets <=8192")
    from .tp_dp_dfly_graph import enabled as dfly_enabled
    dfly = False if prefill else dfly_enabled(config)
    topology = (parallel.tensor_parallel_size, parallel.data_parallel_size)
    topology_allowed = topology in ((2, 2), (2, 4)) if prefill else topology == (4, 2)
    graph_modes = ("PIECEWISE", "FULL_AND_PIECEWISE") if prefill else ("FULL_AND_PIECEWISE",)
    if (not requested(config) or breakable
            or (getattr(config, "additional_config", None) or {}).get("hy4_flash_tp_dp") is not True
            or (not dfly and not topology_allowed)
            or parallel.data_parallel_size_local != parallel.data_parallel_size
            or model.enforce_eager is not False or not config.use_v2_model_runner
            or model.hf_text_config.model_type != "hy_v4_flash"
            or model.quantization != "compressed-tensors"
            or mm is None or mm.language_model_only is not True
            or config.kernel_config.moe_backend != "aiter"
            or config.cache_config.cache_dtype != "fp8_ds_mla"
            or config.cache_config.enable_prefix_caching is not True
            or (config.speculative_config is not None and not dfly)
            or (config.kv_transfer_config is not None
                and not (native_pd_consumer_requested(config) or prefill))
            or config.attention_config.hisparse_config is not None or config.lora_config is not None
            or compilation.mode.name != "VLLM_COMPILE"
            or compilation.cudagraph_mode.name not in graph_modes
            or compilation.cudagraph_mm_encoder
            or not priority.rms_norm or priority.rms_norm[0] != "native"
            or not priority.fused_add_rms_norm or priority.fused_add_rms_norm[0] != "native"):
        raise ValueError(
            "TP/DP Graph trial requires explicit topology, APC, native norms "
            "and AITER W4A8 with PIECEWISE/FULL_AND_PIECEWISE for prefill "
            "or FULL_AND_PIECEWISE for decode; native PD and DFly require "
            "separate opt-ins, and HiSparse remains unsupported")

