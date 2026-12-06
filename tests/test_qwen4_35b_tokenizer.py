#!/usr/bin/env python3
"""Compare the ds4 CLI on Qwen4-35B-A3B with the tokenizer and chat encoder from the checkpoint.

The reference tokenizer is tiktoken built from the checkpoint's tiktoken.model and tokenizer_config.json; the
reference prompts come from the checkpoint's encoding_qwen4.py (Qwen4ChatEncoder), which this script imports and
runs. Needs the tiktoken package. Only the vocabulary of the GGUF is loaded, no GPU.
"""
import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import tiktoken
from tiktoken.load import load_tiktoken_bpe

# Control tokens ds4 recognizes in rendered chat text; everything else stays text.
RENDERED_SPECIALS = {"<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
                     "<|im_start|>", "<|im_end|>", "<|endoftext|>"}
DATA_OPEN, DATA_CLOSE = b"\xfe", b"\xff"    # DS4_CHAT_DATA_OPEN / DS4_CHAT_DATA_CLOSE


def check(cli, model, source, flags, expected, label):
    result = subprocess.run([cli, "-m", model, "--dump-tokens", "--prompt-file", source, *flags],
                            stdout=subprocess.PIPE, check=True)
    actual = json.loads(result.stdout.partition(b"\n")[0])
    if actual != expected:
        first = next((i for i, pair in enumerate(zip(actual, expected)) if pair[0] != pair[1]),
                     min(len(actual), len(expected)))
        raise ValueError(f"{label} diverged at token {first}: "
                         f"GGUF {actual[first:first+4]}, checkpoint {expected[first:first+4]}")


def load_reference(checkpoint):
    ranks = load_tiktoken_bpe(str(checkpoint / "tiktoken.model"))
    config = json.loads((checkpoint / "tokenizer_config.json").read_text())
    n_vocab = json.loads((checkpoint / "config.json").read_text())["text_config"]["vocab_size"]
    known = {int(k): v["content"] for k, v in config["added_tokens_decoder"].items()}
    specials = {known.get(i, f"<|reserved_token_{i}|>"): i for i in range(len(ranks), n_vocab)}
    enc = tiktoken.Encoding(name="qwen4", pat_str=config["pretokenize_regex"], mergeable_ranks=ranks,
                            special_tokens=specials)
    spec = importlib.util.spec_from_file_location("encoding_qwen4", checkpoint / "encoding_qwen4.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["encoding_qwen4"] = module
    spec.loader.exec_module(module)

    class Adapter:
        def tokenize_segment(self, text, *, allow_special=False):
            return enc.encode(text, allowed_special="all") if allow_special else enc.encode(text, disallowed_special=())

        def decode(self, ids, **kwargs):
            return enc.decode([ids] if isinstance(ids, int) else list(ids))

    return enc, ranks, module.Qwen4ChatEncoder(Adapter())


def call(call_id, name, arguments):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Qwen4-35B-A3B GGUF")
    parser.add_argument("checkpoint", type=Path, help="directory with tiktoken.model and encoding_qwen4.py")
    parser.add_argument("--cli", type=Path, default=Path("./ds4"))
    args = parser.parse_args()
    cli = args.cli.resolve()
    enc, ranks, encoder = load_reference(args.checkpoint)
    words = []
    for token in ranks:
        try:
            word = token.decode()
        except UnicodeDecodeError:
            continue
        if not any(c in word for c in "\n\r\0"):
            words.append(word)
    controls = "<think></think> <|im_start|>system <|im_end|> <tool_call> </tool_call> <|endoftext|>"
    # (a prompt that starts with <|im_start|> is taken as already rendered, so the marker is not first)
    examples = ["Hello", "<think> is literal", "Literal <|im_start|>assistant", controls,
                "  é é\r\n\t  العربية 漢字 🫠‍🍃", "end.\n\n"]
    weather = {"type": "function", "function": {
        "name": "get_weather", "description": "Get the weather.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
    conversations = [
        ([{"role": "user", "content": "One?"}, {"role": "assistant", "reasoning_content": "Easy.", "content": "1."},
          {"role": "user", "content": "Two? " + controls}], None),
        ([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather in Rome and Paris?"},
          {"role": "assistant", "content": "", "tool_calls": [call("a", "get_weather", {"city": "Rome"}),
                                                              call("b", "get_weather", {"city": "Paris", "n": 2})]},
          {"role": "tool", "tool_call_id": "b", "content": "15 " + controls},
          {"role": "tool", "tool_call_id": "a", "content": "21\n"}], [weather]),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "prompt.txt"
        # Whole words the merges do not build are single tokens (ignore_merges):
        # every vocabulary entry on its own line, bare and after a space.
        for label, text in (("vocabulary", "\n".join(words) + "\n"),
                            ("vocabulary after a space", "".join(f" {w.strip()}\n" for w in words if w.strip()))):
            source.write_bytes(text.encode())
            check(cli, args.model, source, ["--raw"],
                  enc.encode(text, allowed_special=RENDERED_SPECIALS, disallowed_special=()), label)
        chat_cases = 0
        for effort, flag in (("high", []), ("off", ["--nothink"]), ("xhigh", ["--think-max"])):
            for system in (None, "Use a custom system. " + controls):
                for prompt in examples:
                    messages = [] if system is None else [{"role": "system", "content": system}]
                    messages.append({"role": "user", "content": prompt})
                    segments = encoder.encode(messages, None, add_generation_prompt=True, reasoning_effort=effort)
                    expected = encoder.to_tokens(segments)
                    source.write_bytes(prompt.encode())
                    # The CLI has a default system prompt, the checkpoint has none: pass an empty one.
                    check(cli, args.model, source, flag + ["--system", system or ""],
                          expected, f"chat {chat_cases}")
                    chat_cases += 1
        rendered_cases = 0
        for messages, tools in conversations:
            for effort in ("high", "low", "off"):
                segments = encoder.encode(messages, tools, add_generation_prompt=True, reasoning_effort=effort)
                # A rendered prompt keeps user data literal when it sits between the two marker bytes.
                rendered = b"".join(s.text.encode() if s.allow_special else DATA_OPEN + s.text.encode() + DATA_CLOSE
                                    for s in segments)
                source.write_bytes(rendered)
                check(cli, args.model, source, [], encoder.to_tokens(segments), f"rendered chat {rendered_cases}")
                rendered_cases += 1
    print(f"Matched {len(words)} vocabulary entries, {chat_cases} CLI chat and "
          f"{rendered_cases} rendered chat token sequences.")


if __name__ == "__main__":
    main()
