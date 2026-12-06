#!/usr/bin/env python3
"""Convert a Qwen3.8-Flash-Next or Qwen4 (qwen4exp) HF checkpoint into a DS4 GGUF.

Wraps llama.cpp's conversion package, so the file keeps the upstream
`qwen4exp` schema, and adds the MTP block as the trailing blk.<n_layer>
(nextn.* tensors plus `qwen4exp.nextn_predict_layers`); --no-mtp leaves it
out for stock llama.cpp.  Norms, conv kernels, ssm_a, dt biases and the
routers and the GDN alpha/beta gates stay F32; the other tensor types follow the options below. N-grams
retain their original BF16 bytes at the end of the file for disk-only reads.

Needs a llama.cpp master checkout (--llama-cpp or $LLAMA_CPP) and a Python
with torch, safetensors and transformers.  The output is written to
<out>.incomplete and renamed when complete.

Q4_K experts: gguf-py releases that can read Q4_K but not write it get the
block quantizer of gguf-tools/quants.c (make -C gguf-tools quants-shared).
--imatrix takes a llama-imatrix GGUF computed on the same model and weights
the Q4_K quantization of each routed expert by its own input statistics;
experts seen fewer than --imatrix-min-count times, and tensors the file does
not cover (the MTP block), are quantized unweighted.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import hashlib
import json
import logging
import os
import re
import sys
from pathlib import Path


def source_repository(src: Path, given: str | None) -> str:
    """The repository recorded in the GGUF: never guess it for a checkpoint that is not Qwen3.8."""
    if given is None:
        try:
            archs = json.loads((src / "config.json").read_text()).get("architectures") or []
        except (OSError, ValueError):
            archs = []
        if not archs or not all(isinstance(a, str) and a.startswith("Qwen4Exp") for a in archs):
            sys.exit("--source-repository is required: this checkpoint is not Qwen/Qwen3.8-Flash-Next")
        given = "Qwen/Qwen3.8-Flash-Next"
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", given):
        sys.exit("--source-repository must be an owner/name Hugging Face id")
    return given


def native_block_quantizer(library: Path, qtype: int, block_size: int, type_size: int, threads: int):
    """quantize_blocks() for a gguf-py quant class, backed by libds4quants.

    Takes float32 blocks [n, block_size] and returns uint8 [n, type_size]. Blocks
    are independent, so they are split across threads (ctypes drops the GIL).
    """
    import numpy as np
    lib = _bind_quantizer(library)
    if not lib.ds4q_can_quantize(qtype) or lib.ds4q_row_size(qtype, block_size) != type_size:
        sys.exit(f"{library} does not quantize GGML type {qtype} in {type_size}-byte blocks")
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, threads))

    def quantize_blocks(blocks):
        src = np.ascontiguousarray(blocks, dtype="<f4").reshape(-1, block_size)
        if not np.all(np.isfinite(src)):
            raise ValueError("block quantization input contains NaN or infinity")
        n = src.shape[0]
        out = np.empty((n, type_size), dtype=np.uint8)

        def run(lo, hi):
            written = lib.ds4q_quantize_chunk(
                qtype, src[lo:hi].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out[lo:hi].ctypes.data_as(ctypes.c_void_p), 0, hi - lo, block_size, None)
            if written != (hi - lo) * type_size:
                raise ValueError(f"native quantizer wrote {written} bytes for {hi - lo} blocks")

        step = max(1, -(-n // max(1, threads)))
        list(pool.map(lambda lo: run(lo, min(n, lo + step)), range(0, n, step)))
        return out

    return quantize_blocks


def _bind_quantizer(library: Path):
    if not library.is_file():
        sys.exit(f"quantizer library not found: {library}; run make -C gguf-tools quants-shared")
    lib = ctypes.CDLL(os.fspath(library.resolve()))
    lib.ds4q_can_quantize.argtypes = [ctypes.c_int]
    lib.ds4q_can_quantize.restype = ctypes.c_bool
    lib.ds4q_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
    lib.ds4q_row_size.restype = ctypes.c_size_t
    lib.ds4q_quantize_chunk.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.c_void_p,
                                        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                                        ctypes.POINTER(ctypes.c_float)]
    lib.ds4q_quantize_chunk.restype = ctypes.c_size_t
    return lib


def load_expert_imatrix(path: Path, min_count: float):
    """Per-expert importance from a llama-imatrix GGUF.

    Returns ({tensor name: [weights or None per expert]}, sha256, counters).
    weights = in_sum2 / count, one float32 vector over the tensor's input
    columns; None where the expert has fewer than min_count samples.
    """
    import numpy as np
    import gguf
    reader = gguf.GGUFReader(os.fspath(path))
    tensors = {t.name: t for t in reader.tensors}
    table, weighted, fallback = {}, 0, 0
    for name, sums in tensors.items():
        if not name.endswith("_exps.weight.in_sum2"):
            continue
        base = name[:-len(".in_sum2")]
        counts = tensors.get(base + ".counts")
        if counts is None:
            sys.exit(f"{path}: {base} has no counts tensor")
        c = np.asarray(counts.data, dtype=np.float64).ravel()
        v = np.asarray(sums.data, dtype=np.float64).reshape(c.size, -1)
        if not np.all(np.isfinite(v)) or np.any(v < 0) or not np.all(np.isfinite(c)) or np.any(c < 0):
            sys.exit(f"{path}: {base} holds negative or non-finite statistics")
        rows = []
        for e in range(c.size):
            if c[e] >= max(1.0, min_count) and np.any(v[e] > 0):
                rows.append(np.ascontiguousarray(v[e] / c[e], dtype="<f4"))
                weighted += 1
            else:
                rows.append(None)
                fallback += 1
        table[base] = rows
    if not table:
        sys.exit(f"{path}: no routed-expert statistics (expected *_exps.weight.in_sum2 tensors)")
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return table, digest, {"tensors": len(table), "weighted": weighted, "unweighted": fallback}


def native_expert_quantizer(library: Path, qtype: int, block_size: int, type_size: int, threads: int):
    """Quantize a routed-expert tensor [experts, rows, columns] with one importance vector per expert."""
    import numpy as np
    lib = _bind_quantizer(library)
    if not lib.ds4q_can_quantize(qtype) or lib.ds4q_row_size(qtype, block_size) != type_size:
        sys.exit(f"{library} does not quantize GGML type {qtype} in {type_size}-byte blocks")
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, threads))

    def quantize(array, weights):
        src = np.ascontiguousarray(array, dtype="<f4")
        if src.ndim != 3 or src.shape[2] % block_size or len(weights) != src.shape[0]:
            raise ValueError(f"expert tensor {src.shape} does not match {len(weights)} importance vectors")
        if not np.all(np.isfinite(src)):
            raise ValueError("block quantization input contains NaN or infinity")
        n_expert, n_rows, n_cols = src.shape
        row_bytes = n_cols // block_size * type_size
        out = np.empty((n_expert, n_rows, row_bytes), dtype=np.uint8)

        def run(e):
            w = weights[e]
            if w is not None and (w.shape != (n_cols,) or w.dtype != np.dtype("<f4")):
                raise ValueError(f"importance vector of expert {e} is not {n_cols} float32 values")
            written = lib.ds4q_quantize_chunk(
                qtype, src[e].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out[e].ctypes.data_as(ctypes.c_void_p), 0, n_rows, n_cols,
                None if w is None else w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
            if written != n_rows * row_bytes:
                raise ValueError(f"native quantizer wrote {written} bytes for expert {e}")

        list(pool.map(run, range(n_expert)))
        return out

    return quantize


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="HF checkpoint directory")
    ap.add_argument("--out", required=True, help="output GGUF path")
    ap.add_argument("--source-revision", required=True, help="pinned HF checkpoint commit SHA")
    ap.add_argument("--source-repository", default=None,
                    help="HF repository of the checkpoint, recorded with the n-gram table "
                         "(default: Qwen/Qwen3.8-Flash-Next for a Qwen4Exp checkpoint, required otherwise)")
    ap.add_argument("--outtype", default="q8_0", choices=["q8_0", "f32"], help="type of the dense projections")
    ap.add_argument("--experts", default=None, choices=["q8_0", "mxfp4", "q4_k", "f32"],
                    help="routed expert type (default: follows --outtype)")
    ap.add_argument("--experts-down", default=None, choices=["q8_0", "mxfp4", "f32"],
                    help="down_exps type when --experts needs 256-wide rows (default: q8_0, or mxfp4 with --experts mxfp4)")
    ap.add_argument("--hc-type", default=None, choices=["f16", "f32", "q8_0"],
                    help="hyper-connection down/up/inject type (default: f16, or f32 with --outtype f32)")
    ap.add_argument("--indexer", default=None, choices=["bf16", "f16", "q8_0", "f32"],
                    help="QSA indexer q/k projection type (default: bf16 as released, f32 with --outtype f32)")
    ap.add_argument("--token-embd", default=None, choices=["bf16", "q8_0", "f32"],
                    help="token embedding type (default: follows --outtype; bf16 keeps the released rows)")
    ap.add_argument("--no-mtp", action="store_true", help="drop the MTP block (stock llama.cpp compatible)")
    ap.add_argument("--llama-cpp", default=os.environ.get("LLAMA_CPP", os.path.expanduser("~/repo/llama.cpp")),
                    help="llama.cpp checkout with conversion/qwen4exp.py (default: $LLAMA_CPP or ~/repo/llama.cpp)")
    ap.add_argument("--quant-library", default=str(Path(__file__).with_name(
                        "libds4quants.dylib" if sys.platform == "darwin" else "libds4quants.so")),
                    help="DS4 block quantizer, used for Q4_K when gguf-py cannot write it")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1, help="threads of the DS4 block quantizer")
    ap.add_argument("--imatrix", default=None,
                    help="llama-imatrix GGUF of this model: weights the Q4_K quantization of the routed experts")
    ap.add_argument("--imatrix-min-count", type=float, default=16.0,
                    help="experts with fewer samples in the imatrix are quantized unweighted")
    ap.add_argument("--dry-run", action="store_true", help="plan the tensor types without writing")
    ap.add_argument("--verbose", action="store_true", help="pass --verbose to the llama.cpp converter")
    args = ap.parse_args()

    if not os.path.exists(os.path.join(args.llama_cpp, "conversion", "qwen4exp.py")):
        sys.exit(f"{args.llama_cpp}/conversion/qwen4exp.py not found: point --llama-cpp at a llama.cpp master checkout")
    sys.path.insert(0, os.path.join(args.llama_cpp, "gguf-py"))
    sys.path.insert(0, args.llama_cpp)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    import numpy as np
    import torch
    import gguf
    from conversion.qwen4exp import Qwen4ExpTextModel

    Q = gguf.GGMLQuantizationType
    T = gguf.MODEL_TENSOR
    type_of = {"q8_0": Q.Q8_0, "mxfp4": Q.MXFP4, "q4_k": Q.Q4_K,
               "f16": Q.F16, "bf16": Q.BF16, "f32": Q.F32}
    all_f32 = args.outtype == "f32"
    experts_t = type_of[args.experts or args.outtype]
    experts_down_t = type_of[args.experts_down or ("mxfp4" if args.experts == "mxfp4" else args.outtype)]
    hc_t = type_of[args.hc_type or ("f32" if all_f32 else "f16")]
    indexer_t = type_of[args.indexer or ("f32" if all_f32 else "bf16")]
    token_embd_t = type_of[args.token_embd] if args.token_embd else None
    keep_mtp = not args.no_mtp

    # gguf-py reads Q4_K before it can write it: use the DS4 block quantizer then
    # (also in a dry run, so a missing library shows up before the real conversion)
    q4k = gguf.quants.Q4_K
    if Q.Q4_K in (experts_t, experts_down_t) and "quantize_blocks" not in vars(q4k):
        q4k.quantize_blocks = staticmethod(native_block_quantizer(
            Path(args.quant_library), int(Q.Q4_K), q4k.block_size, q4k.type_size, args.threads))

    # Importance-weighted Q4_K for the routed experts. The base converter calls
    # tensor_force_quant() and then gguf.quants.quantize() for the same tensor,
    # so the name noted in the first selects the statistics used by the second.
    imatrix, imatrix_sha, pending = {}, None, {"name": None}
    imatrix_used = {"weighted": 0, "unweighted": 0, "tensors": 0}
    if args.imatrix:
        if Q.Q4_K not in (experts_t, experts_down_t):
            sys.exit("--imatrix only applies to Q4_K experts")
        imatrix, imatrix_sha, found = load_expert_imatrix(Path(args.imatrix), args.imatrix_min_count)
        print(f"imatrix {args.imatrix}: {found['tensors']} expert tensors, {found['weighted']} experts weighted, "
              f"{found['unweighted']} below {args.imatrix_min_count:g} samples", flush=True)
        weighted_q4k = native_expert_quantizer(Path(args.quant_library), int(Q.Q4_K), q4k.block_size,
                                               q4k.type_size, args.threads)
        plain_quantize = gguf.quants.quantize

        def quantize(data, qtype):
            name, pending["name"] = pending["name"], None
            rows = imatrix.get(name) if qtype == Q.Q4_K else None
            if rows is None:
                return plain_quantize(data, qtype)
            if len(data.shape) != 3 or data.shape[0] != len(rows) or any(
                    w is not None and w.size != data.shape[2] for w in rows):
                sys.exit(f"--imatrix does not match {name}: tensor {tuple(data.shape)}, "
                         f"{len(rows)} experts in the imatrix")
            imatrix_used["tensors"] += 1
            imatrix_used["weighted"] += sum(w is not None for w in rows)
            imatrix_used["unweighted"] += sum(w is None for w in rows)
            fn = lambda array: weighted_q4k(array, rows)
            if isinstance(data, gguf.LazyNumpyTensor):
                to_bytes = lambda shape: (*shape[:-1], shape[-1] // q4k.block_size * q4k.type_size)
                return gguf.LazyNumpyTensor._wrap_fn(fn, meta_noop=(np.uint8, to_bytes))(data)
            return fn(data)

        gguf.quants.quantize = quantize

    # the upstream arch table lacks the nextn tensors; the mixin renames mtp.* onto them
    arch_list = gguf.MODEL_TENSORS[gguf.MODEL_ARCH.QWEN4EXP]
    for key in (T.NEXTN_EH_PROJ, T.NEXTN_ENORM, T.NEXTN_HNORM):
        if key not in arch_list:
            arch_list.append(key)

    class DS4Qwen4ExpModel(Qwen4ExpTextModel):
        model_arch = gguf.MODEL_ARCH.QWEN4EXP
        no_mtp = not keep_mtp
        supports_mtp_export = False
        _MIXER = "mtp.hyper_connection_mixer."
        # DS4 loads the two halves of each shared-input pair (hc down/inject, qkv/gate,
        # beta/alpha) as separate tensors; newer llama.cpp converters write them merged.
        _SHARED_INPUT_MERGES = ()

        def _place_ple_shard(self, data_torch, name):
            # Leave table payloads to the bounded, byte-preserving final packer.
            idx = int(name.rpartition(".shard_")[2].partition(".")[0])
            self._ple_shards[idx] = name
            width = int(data_torch.shape[-1])
            if self._ple_row_dim is not None and self._ple_row_dim != width:
                raise ValueError("Inconsistent n-gram row width")
            self._ple_row_dim = width
            return []

        @classmethod
        def filter_tensors(cls, item):
            name, gen = item
            if name.startswith("model." + cls._MIXER):
                name = name.replace("model.", "", 1)
            if name.startswith(cls._MIXER):
                if cls.no_mtp:
                    return None
                assert cls._original_block_count is not None
                return f"model.layers.{cls._original_block_count}.mtp_mixer.{name[len(cls._MIXER):]}", gen
            return super().filter_tensors((name, gen))

        def index_tensors(self, remote_hf_model_id=None):
            tensors = super().index_tensors(remote_hf_model_id=remote_hf_model_id)
            emb = tensors.pop("mtp.fc_embedding.weight", None)
            hid = tensors.pop("mtp.fc_hidden.weight", None)
            if keep_mtp and (emb is None) != (hid is None):
                raise SystemExit("mtp.fc_embedding.weight and mtp.fc_hidden.weight must both be present")
            if keep_mtp and emb is not None:
                assert self._original_block_count is not None
                # fc_embedding first: eh_proj multiplies concat(e, h)
                tensors[f"model.layers.{self._original_block_count}.eh_proj.weight"] = \
                    lambda: torch.cat([emb(), hid()], dim=1)
            return tensors

        def modify_tensors(self, data_torch, name, bid):
            if ".mtp_mixer." in name:
                assert bid is not None
                part = name.rsplit(".mtp_mixer.", 1)[1]
                out = {"hc_norm.weight": ("hc_head_norm", data_torch + 1),
                       "input_mix_weight_down.weight": ("hc_head_down", data_torch),
                       "input_mix_weight_up.weight": ("hc_head_up", data_torch)}[part]
                return [(f"blk.{bid}.nextn.{out[0]}.weight", out[1])]
            return super().modify_tensors(data_torch, name, bid)

        def set_gguf_parameters(self):
            # the MTP block keeps its QSA indexer, so it gets the same ratio as the trunk
            writer = self.gguf_writer
            if imatrix_sha:
                writer.add_string("quantize.imatrix.sha256", imatrix_sha)
                writer.add_string("quantize.imatrix.file", Path(args.imatrix).name)
            orig = writer.add_attention_compress_ratios
            ratio = self.hparams["indexer_compress_ratio"]

            def padded(values):
                orig(list(values) + [ratio] * (self.block_count - len(values)))
            writer.add_attention_compress_ratios = padded
            try:
                super().set_gguf_parameters()
            finally:
                writer.add_attention_compress_ratios = orig

        def tensor_force_quant(self, name, new_name, bid, n_dims):
            if n_dims <= 1 or new_name.endswith(("conv1d.weight", "ssm_a", "_norm.weight")):
                return Q.F32
            for key in (T.FFN_GATE_EXP, T.FFN_UP_EXP):
                if self.match_model_tensor_name(new_name, key, bid):
                    pending["name"] = new_name
                    return experts_t
            if self.match_model_tensor_name(new_name, T.FFN_DOWN_EXP, bid):
                pending["name"] = new_name
                # down_exps rows are moe_intermediate_size wide (640): no 256-block types
                if args.experts_down or (experts_t == Q.Q4_K and self.hparams["moe_intermediate_size"] % 256 != 0):
                    return experts_down_t
                return experts_t
            if ".nextn.hc_head_" in new_name or "hc_attn_" in new_name or "hc_ffn_" in new_name \
                    or new_name.startswith("output_hc_"):
                return hc_t
            if new_name.endswith((".indexer.q_proj.weight", ".indexer.k_proj.weight")):
                return indexer_t
            if self.match_model_tensor_name(new_name, T.FFN_GATE_INP, bid):
                return Q.F32
            # the GDN decay/write gates stay F32, as in the Qwen3.8 files DS4 already runs
            if new_name.endswith((".ssm_alpha.weight", ".ssm_beta.weight")):
                return Q.F32
            if token_embd_t is not None and new_name == "token_embd.weight":
                return token_embd_t
            if all_f32:
                return Q.F32
            return super().tensor_force_quant(name, new_name, bid, n_dims)

    ftype = gguf.LlamaFileType.ALL_F32 if all_f32 else gguf.LlamaFileType.MOSTLY_Q8_0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".main.incomplete")
    if out.exists() or tmp.exists() or Path(str(out) + ".incomplete").exists():
        sys.exit("Output already exists; inspect it or choose a new path")
    if not re.fullmatch('[0-9a-f]{40}', args.source_revision):
        sys.exit("--source-revision must be an immutable 40-character commit SHA")
    repository = source_repository(Path(args.src), args.source_repository)

    model = DS4Qwen4ExpModel(Path(args.src), ftype, tmp, use_temp_file=False, dry_run=args.dry_run)
    model.write()
    if args.imatrix:
        print(f"imatrix applied to {imatrix_used['tensors']} tensors: {imatrix_used['weighted']} experts weighted, "
              f"{imatrix_used['unweighted']} unweighted", flush=True)
        if not args.dry_run and imatrix_used["tensors"] == 0:
            sys.exit("--imatrix matched no tensor of this model")
    if args.dry_run:
        return
    from qwen4_native_ngrams import repack
    repack(tmp, Path(args.src), out, args.source_revision, repository)
    tmp.unlink()
    print(f"wrote {out} ({out.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
