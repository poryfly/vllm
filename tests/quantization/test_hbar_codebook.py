# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
import unittest

import torch

from vllm.model_executor.layers.quantization import (
    QUANTIZATION_METHODS,
    get_quantization_config,
)
from vllm.model_executor.layers.quantization.hbar_codebook import (
    HbarCodebookConfig,
)


class HbarCodebookRegistrationTest(unittest.TestCase):
    def test_hbar_codebook_is_the_only_public_name(self):
        self.assertEqual(HbarCodebookConfig.get_name(), "hbar_codebook")
        self.assertIn("hbar_codebook", QUANTIZATION_METHODS)
        self.assertNotIn("native_codebook", QUANTIZATION_METHODS)

    def test_legacy_name_and_module_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Invalid quantization method"):
            get_quantization_config("native_codebook")
        self.assertIsNone(
            importlib.util.find_spec(
                "vllm.model_executor.layers.quantization.native_codebook"
            )
        )

    def test_custom_ops_use_only_hbar_codebook_names(self):
        self.assertIsNotNone(torch.ops.vllm.hbar_codebook_fused)
        self.assertIsNotNone(torch.ops.vllm.hbar_codebook_standalone)
        with self.assertRaises(AttributeError):
            getattr(torch.ops.vllm, "native_codebook_fused")
        with self.assertRaises(AttributeError):
            getattr(torch.ops.vllm, "native_codebook_standalone")


if __name__ == "__main__":
    unittest.main()
