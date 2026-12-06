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


if __name__ == "__main__":
    unittest.main()
