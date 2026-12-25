"""8b: short-context cost on the first segment of each validation sequence.

    python scripts/eval_short.py --run runs/pilot [data.dir=...]       trained run (outer.pt)
    python scripts/eval_short.py --run runs/step0 --step0 [--model ...] [key=value ...]

Writes {run}/eval_short.json: short_gap = ppl / ppl_base - 1 on <= C tokens, where the
segmented and the full base are the same. On a trained run only data.* and memory.compile
may be overridden.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from poten.data import build_source  # noqa: E402
from poten.evals import SHORT_FILE, eval_short, load_run, load_step0, run_info, write_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="run folder: reads outer.pt, writes eval_short.json")
    parser.add_argument("--step0", action="store_true", help="evaluate the untrained model instead of outer.pt")
    parser.add_argument("--model", default="qwen3_4b", help="with --step0: name under configs/imported_models or a YAML path")
    parser.add_argument("--exp", default=None, help="with --step0: name under configs/exp or a YAML path")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("overrides", nargs="*", help="key=value config overrides")
    args = parser.parse_args()

    if args.step0:
        (model, cfg), step = load_step0(args.model, args.exp, tuple(args.overrides), args.device), 0
    else:
        model, cfg, step = load_run(args.run, tuple(args.overrides), args.device)
    source = build_source(cfg, model.base.config.vocab_size)
    n = cfg.train.val_sequences
    result = eval_short(model, source.validation(n), cfg.segment.C, source.validation_sources(n))
    path = Path(args.run) / SHORT_FILE
    write_json({**run_info(cfg, step), **result}, path)

    print(f"step {step}: loss {result['loss']:.4f}, base {result['base_loss']:.4f}, "
          f"short gap {result['short_gap']:+.4%}")
    for name, loss in result["loss_by_source"].items():
        print(f"  {name}: {loss:.4f}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
