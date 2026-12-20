"""Choose a supported pair without allocating GPU memory or stopping other users."""

import argparse
import csv
import subprocess
import sys


def select(cards):
    candidates = []
    for index, name, total, free, cap in cards:
        if (
            name.strip().removeprefix("NVIDIA ") == "GeForce RTX 3090"
            and cap.strip() == "8.6"
            and int(total) >= 24000
        ):
            candidates.append((int(free), int(index)))
    if len(candidates) < 2:
        raise ValueError(
            "Nano requires two 24 GB RTX 3090s (sm_86). No other GPUs were selected."
        )
    # GPU 1 carries more weights. Prefer the two least occupied cards.
    pair = sorted(candidates, reverse=True)[:2][::-1]
    return pair


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inspect", action="store_true")
    opt = ap.parse_args()
    fields = "index,name,memory.total,memory.free,compute_cap"
    info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
    )
    pair = select(csv.reader(info.splitlines(), skipinitialspace=True))
    for free, index in pair:
        print(f"GPU {index} · RTX 3090 · {free} MiB free", file=sys.stderr)
    if pair[0][0] < 23000 or pair[1][0] < 23500:
        if not opt.inspect:
            raise ValueError(
                "Insufficient free VRAM for the 128K profile. Close GPU workloads first."
            )
        print("Build only. GPU memory is currently in use.", file=sys.stderr)
    print(",".join(str(idx) for _, idx in pair))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        sys.exit(str(e))
