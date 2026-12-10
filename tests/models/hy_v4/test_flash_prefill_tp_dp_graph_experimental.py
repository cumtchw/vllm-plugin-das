"""Compose native PD and Graph admission without importing a device framework."""

from copy import deepcopy
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch


DIRECTORY = Path(__file__).resolve().parent
SOURCE = (DIRECTORY.parents[2] / 'adapter_extension/src/'
          'hcu_vllm_das/models/hy_v4_flash')
PACKAGE = '_flash_prefill_graph_test'
namespace = ModuleType(PACKAGE)
namespace.__path__ = [str(SOURCE)]
sys.modules[PACKAGE] = namespace


def load(name):
    spec = importlib.util.spec_from_file_location(PACKAGE + '.' + name, SOURCE / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


GRAPH, PD = load('tp_dp_graph'), load('pd_runtime')
fixture_spec = importlib.util.spec_from_file_location('prefill_graph_fixture',
    DIRECTORY / 'test_flash_parallel_pd_experimental.py')
FIXTURE = importlib.util.module_from_spec(fixture_spec)
fixture_spec.loader.exec_module(FIXTURE)
FLAGS = {
    'HCU_HY4_FLASH_EXPERIMENTAL_PD': '1',
    'HCU_HY4_FLASH_EXPERIMENTAL_PARALLEL_PD': '1',
    'HCU_HY4_FLASH_EXPERIMENTAL_PARALLEL_PD_GRAPH': '1',
    'HCU_HY4_FLASH_EXPERIMENTAL_TP_DP_PREFILL_GRAPH': '1',
}


def configuration(dp=4, graph_mode='PIECEWISE'):
    cfg = FIXTURE.configuration('tp_dp', 2, 1, dp)
    cfg.model_config.enforce_eager = False
    cfg.additional_config['hy4_flash_tp_dp_graph'] = True
    cfg.cache_config.enable_prefix_caching = True
    cfg.scheduler_config = NS(max_num_batched_tokens=8192, max_num_scheduled_tokens=8192)
    cfg.compilation_config = NS(mode=NS(name='VLLM_COMPILE'),
        cudagraph_mode=NS(name=graph_mode), cudagraph_mm_encoder=False)
    return cfg


class PrefillGraph(unittest.TestCase):
    def test_each_native_dp_rank_admits_without_config_mutation(self):
        with patch.dict(os.environ, FLAGS, clear=True):
            for graph_mode in ('PIECEWISE', 'FULL_AND_PIECEWISE'):
                for dp in (2, 4):
                    for rank in range(dp):
                        with self.subTest(mode=graph_mode, dp=dp, rank=rank):
                            cfg = configuration(dp, graph_mode)
                            cfg.parallel_config.data_parallel_rank = rank
                            before = deepcopy(cfg)
                            GRAPH.validate_config(cfg)
                            self.assertTrue(PD.experimental_pd_enabled(cfg))
                            self.assertEqual(cfg, before)

    def test_every_explicit_opt_in_is_required(self):
        for removed in FLAGS:
            with self.subTest(removed=removed), patch.dict(os.environ,
                    {key: value for key, value in FLAGS.items() if key != removed}, clear=True):
                cfg = configuration()
                with self.assertRaises(ValueError):
                    GRAPH.validate_config(cfg)
                if removed == 'HCU_HY4_FLASH_EXPERIMENTAL_PD':
                    self.assertFalse(PD.experimental_pd_enabled(cfg))
                else:
                    with self.assertRaises(ValueError):
                        PD.experimental_pd_enabled(cfg)

    def test_incompatible_execution_and_transport_are_rejected(self):
        mutations = (
            ('kv_transfer_config', 'kv_connector', 'NixlConnector'),
            ('kv_transfer_config', 'kv_connector_module_path', 'custom.connector'),
            ('kv_transfer_config', 'kv_role', 'kv_both'),
            ('parallel_config', 'tensor_parallel_size', 4),
            ('parallel_config', 'data_parallel_size', 3),
            ('parallel_config', 'data_parallel_size_local', 1),
            ('parallel_config', 'data_parallel_rank', 4),
            ('parallel_config', 'pipeline_parallel_size', 2),
            ('parallel_config', 'prefill_context_parallel_size', 8),
            ('parallel_config', 'decode_context_parallel_size', 2),
            ('parallel_config', 'enable_expert_parallel', True),
            ('parallel_config', 'all2all_backend', 'deepep_high_throughput'),
            ('parallel_config', 'enable_dbo', True),
            ('parallel_config', 'enable_eplb', True),
            ('parallel_config', 'use_sequence_parallel_moe', True),
            ('model_config', 'quantization', 'fp8'),
            ('model_config', 'multimodal_config', NS(language_model_only=False)),
            ('cache_config', 'cache_dtype', 'auto'),
            ('cache_config', 'enable_prefix_caching', False),
            ('kernel_config', 'moe_backend', 'deep_gemm'),
            ('attention_config', 'hisparse_config', NS()),
            ('scheduler_config', 'max_num_batched_tokens', 8193),
            ('scheduler_config', 'max_num_scheduled_tokens', 0),
            ('scheduler_config', 'max_num_scheduled_tokens', True),
            ('compilation_config', 'cudagraph_mode', NS(name='FULL')),
            ('compilation_config', 'mode', NS(name='NONE')),
            (None, 'lora_config', NS()),
            (None, 'speculative_config', NS(method='dfly')),
        )
        with patch.dict(os.environ, FLAGS, clear=True):
            for section, field, value in mutations:
                with self.subTest(section=section, field=field):
                    cfg = configuration()
                    setattr(getattr(cfg, section) if section else cfg, field, value)
                    with self.assertRaises(ValueError):
                        PD.experimental_pd_enabled(cfg)

    def test_graph_opt_in_and_breakable_boundaries_remain(self):
        with patch.dict(os.environ, FLAGS, clear=True):
            cfg = configuration()
            with self.assertRaises(ValueError):
                GRAPH.validate_config(cfg, breakable=True)
            cfg.additional_config['hy4_flash_tp_dp_graph'] = False
            with self.assertRaises(ValueError):
                PD.experimental_pd_enabled(cfg)

    def test_existing_target_only_consumer_does_not_need_prefill_flag(self):
        flags = {key: value for key, value in FLAGS.items() if 'PREFILL_GRAPH' not in key}
        with patch.dict(os.environ, flags, clear=True):
            cfg = configuration(2, 'FULL_AND_PIECEWISE')
            cfg.parallel_config.tensor_parallel_size = 4
            cfg.kv_transfer_config.kv_role = 'kv_consumer'
            before = deepcopy(cfg)
            GRAPH.validate_config(cfg)
            self.assertTrue(PD.experimental_pd_enabled(cfg))
            self.assertEqual(cfg, before)

    def test_consumer_still_requires_full_decode_graphs(self):
        with patch.dict(os.environ, FLAGS, clear=True):
            cfg = configuration(2, 'PIECEWISE')
            cfg.parallel_config.tensor_parallel_size = 4
            cfg.kv_transfer_config.kv_role = 'kv_consumer'
            with self.assertRaises(ValueError):
                GRAPH.validate_config(cfg)
            with self.assertRaises(ValueError):
                PD.experimental_pd_enabled(cfg)


if __name__ == '__main__':
    unittest.main()
