"""Native Q4_K block quantizer of qwen4_exp_convert: decoded by gguf-py, it gives the weights back.

Needs numpy, llama.cpp's gguf-py on PYTHONPATH and libds4quants (make -C gguf-tools quants-shared).
"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import numpy as np
    import gguf
except ImportError:
    np = gguf = None
LIBRARY = Path(__file__).resolve().parents[1] / ("libds4quants.dylib" if sys.platform == "darwin" else "libds4quants.so")


@unittest.skipUnless(gguf is not None and LIBRARY.is_file(), "needs numpy, gguf-py and libds4quants")
class NativeQ4K(unittest.TestCase):
    def quantizer(self, threads):
        from qwen4_exp_convert import native_block_quantizer
        q = gguf.quants.Q4_K
        return native_block_quantizer(LIBRARY, int(gguf.GGMLQuantizationType.Q4_K), q.block_size, q.type_size, threads)

    def test_round_trip_and_threads(self):
        rng = np.random.default_rng(7)
        blocks = (rng.standard_normal((1031, 256)) * 0.02).astype(np.float32)
        blocks[5] = 0.0                                   # an all-zero block must survive
        blocks[6, ::2] *= 40.0                            # and one with a wide range
        packed = self.quantizer(5)(blocks)
        self.assertEqual(packed.shape, (1031, 144))
        self.assertEqual(packed.dtype, np.uint8)
        decoded = gguf.quants.Q4_K.dequantize_blocks(packed)
        error = np.sqrt(((decoded - blocks) ** 2).mean() / (blocks ** 2).mean())
        self.assertLess(error, 0.08)                      # 4-bit grid; an unrelated payload gives about 1.4
        self.assertTrue(np.all(decoded[5] == 0.0))
        # the split across threads does not change a byte
        self.assertTrue(np.array_equal(packed, self.quantizer(1)(blocks)))
        shuffled = packed[rng.permutation(len(packed))]
        wrong = gguf.quants.Q4_K.dequantize_blocks(shuffled)
        self.assertGreater(np.sqrt(((wrong - blocks) ** 2).mean() / (blocks ** 2).mean()), 0.5)

    def test_rejects_nonfinite(self):
        blocks = np.zeros((2, 256), dtype=np.float32)
        blocks[1, 3] = np.nan
        with self.assertRaises(ValueError):
            self.quantizer(2)(blocks)

    def test_rejects_wrong_geometry(self):
        from qwen4_exp_convert import native_block_quantizer
        with self.assertRaises(SystemExit):
            native_block_quantizer(LIBRARY, int(gguf.GGMLQuantizationType.Q4_K), 256, 143, 1)


@unittest.skipUnless(gguf is not None and LIBRARY.is_file(), "needs numpy, gguf-py and libds4quants")
class ExpertImatrix(unittest.TestCase):
    def test_weighted_quantization_follows_the_importance(self):
        from qwen4_exp_convert import native_expert_quantizer
        q = gguf.quants.Q4_K
        quantize = native_expert_quantizer(LIBRARY, int(gguf.GGMLQuantizationType.Q4_K), q.block_size, q.type_size, 3)
        rng = np.random.default_rng(11)
        experts = (rng.standard_normal((3, 40, 512)) * 0.02).astype(np.float32)
        experts[:, :, ::7] *= 12.0                        # a few large columns set the block scales
        importance = np.full(512, 1e-4, dtype="<f4")
        importance[1::7] = 50.0                           # the columns that matter are small ones
        plain = quantize(experts, [None, None, None])
        weighted = quantize(experts, [importance, None, importance])
        self.assertEqual(weighted.shape, (3, 40, 288))
        decode = lambda packed: q.dequantize_blocks(packed.reshape(-1, 144)).reshape(experts.shape)
        error = lambda packed, e: float((importance * (decode(packed)[e] - experts[e]) ** 2).sum())
        for e in (0, 2):
            self.assertLess(error(weighted, e), 0.8 * error(plain, e))
        # the expert without statistics is quantized exactly as without an imatrix
        self.assertTrue(np.array_equal(weighted[1], plain[1]))
        self.assertFalse(np.array_equal(weighted[0], plain[0]))
        with self.assertRaises(ValueError):
            quantize(experts, [importance, None])
        with self.assertRaises(ValueError):
            quantize(experts, [importance[:256].copy(), None, None])

    def test_load_expert_imatrix(self):
        import tempfile
        from qwen4_exp_convert import load_expert_imatrix
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "imatrix.gguf"
            writer = gguf.GGUFWriter(str(path), "imatrix")
            sums = np.arange(3 * 512, dtype=np.float32).reshape(3, 512) + 1.0
            writer.add_tensor("blk.0.ffn_gate_exps.weight.in_sum2", sums)
            writer.add_tensor("blk.0.ffn_gate_exps.weight.counts", np.array([[32.0, 4.0, 0.0]], dtype=np.float32))
            writer.add_tensor("blk.0.attn_q.weight.in_sum2", np.ones((1, 8), dtype=np.float32))
            writer.add_tensor("blk.0.attn_q.weight.counts", np.ones((1, 1), dtype=np.float32))
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            table, digest, found = load_expert_imatrix(path, 16)
            self.assertEqual(list(table), ["blk.0.ffn_gate_exps.weight"])
            rows = table["blk.0.ffn_gate_exps.weight"]
            self.assertTrue(np.allclose(rows[0], sums[0] / 32.0))
            self.assertIsNone(rows[1])                    # 4 samples: below the floor of 16
            self.assertIsNone(rows[2])                    # never routed
            self.assertEqual(found, {"tensors": 1, "weighted": 1, "unweighted": 2})
            self.assertEqual(len(digest), 64)
            self.assertIsNotNone(load_expert_imatrix(path, 1)[0]["blk.0.ffn_gate_exps.weight"][1])


if __name__ == "__main__":
    unittest.main()
