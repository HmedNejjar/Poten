"""Outer training entry point.

    python scripts/train.py --model qwen3_4b --exp pilot --run runs/pilot [key=value ...]
    python scripts/train.py ... --resume                 continue a run exactly
    python scripts/train.py ... --measure-memory         peak memory for K = 1, 2, 4, 8, then exit
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from poten import config  # noqa: E402
from poten.data import build_source  # noqa: E402
from poten.train import build_model, measure_peak_memory, train  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="qwen3_4b", help="name under configs/imported_models or a YAML path")
    parser.add_argument("--exp", default=None, help="name under configs/exp or a YAML path")
    parser.add_argument("--run", required=True, help="run folder for checkpoints and the log")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--measure-memory", action="store_true")
    parser.add_argument("overrides", nargs="*", help="key=value config overrides")
    args = parser.parse_args()

    cfg = config.load(args.model, args.exp, tuple(args.overrides))
    if args.measure_memory:
        model = build_model(cfg, args.device)
        source = build_source(cfg, model.base.config.vocab_size)
        n_added = sum(p.numel() for p in model.added_parameters().values())
        print(f"added parameters: {n_added / 1e6:.0f}M; AdamW state adds {8 * n_added / 1e9:.1f} GB on top")
        for K, gb in measure_peak_memory(model, source, cfg.train).items():
            print(f"K = {K}: " + ("out of memory" if gb is None else f"{gb:.1f} GB peak"))
        return
    train(cfg, args.run, resume=args.resume, device=args.device)


if __name__ == "__main__":
    main()
