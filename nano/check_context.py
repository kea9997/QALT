"""GPU integration check for a 256K MTP build. Run with both GPUs idle."""

from pathlib import Path

from bench import make_code_prompt
from engine import Engine


def main():
    model = Engine(mtp=True, fast=True, lib_path=Path(__file__).with_name("libnano-256k.so"))
    if model.context_length != 262144:
        raise ValueError("expected a 256K build")

    def run(tokens, cache=False):
        out, stats = model.generate(tokens, 128, mtp=True, force=True, prefix_cache=cache)
        if len(out) != 128:
            raise RuntimeError("short output")
        print(len(tokens), stats["cached_tokens"], round(stats["pp"], 2), round(stats["tg"], 2))
        return out, stats["cached_tokens"]

    short = make_code_prompt(model.tok, 4096)
    expected, _ = run(short)
    full = make_code_prompt(model.tok, model.context_length - 128)
    try:
        run(full + [4])
    except ValueError:
        pass
    else:
        raise RuntimeError("context overflow accepted")
    run(full)
    for hit in (0, len(short)):
        actual, cached = run(short, True)
        if actual != expected or cached != hit:
            raise RuntimeError("short decode or prefix cache changed after long decode")
    print("256K transition passed")


if __name__ == "__main__":
    main()
