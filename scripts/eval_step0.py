"""8a: step-0 parity and report on the validation sequences, against the segmented base.

    python scripts/eval_step0.py --run runs/step0 [--model qwen3_4b] [--exp ...] [key=value ...]

Writes {run}/eval_step0.json: the parity check (max logit difference with b = b_sink =
b_g = -inf and inner_lr = 0), then gap, boundary loss and h/sink mass for each initial
b = b_sink in eval.step0_b. Needs no training.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from poten.data import build_source  # noqa: E402
from poten.evals import STEP0_FILE, eval_step0, load_step0, run_info, write_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="qwen3_4b", help="name under configs/imported_models or a YAML path")
    parser.add_argument("--exp", default=None, help="name under configs/exp or a YAML path")
    parser.add_argument("--run", required=True, help="folder for eval_step0.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("overrides", nargs="*", help="key=value config overrides")
    args = parser.parse_args()

    model, cfg = load_step0(args.model, args.exp, tuple(args.overrides), args.device)
    source = build_source(cfg, model.base.config.vocab_size)
    n = cfg.train.val_sequences
    result = eval_step0(model, source.validation(n), cfg.segment.C, cfg.eval.step0_b,
                        source.validation_sources(n))
    path = Path(args.run) / STEP0_FILE
    write_json({**run_info(cfg, 0), **result}, path)

    parity = result["parity"]
    print(f"parity (b = b_sink = b_g = -inf, inner_lr = 0): max |logit diff| = "
          f"{parity['max_logit_diff']:.3g}, exact: {parity['exact']}, "
          f"within the 4B test's tolerance: {parity['within_tolerance']}")
    for b, report in result["by_b"].items():
        h, sink = report["mass"]["h"], report["mass"]["sink"]
        print(f"b = {b}: gap {report['gap']:+.4%}, boundary {report['boundary']['boundary']:.3f} "
              f"(rest {report['boundary']['rest']:.3f}), mean h mass {sum(h) / max(len(h), 1):.2e}, "
              f"mean sink mass {sum(sink) / len(sink):.2e}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
