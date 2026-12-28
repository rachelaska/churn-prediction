import argparse
import json
from pathlib import Path
from .core import demo_contracts, evaluate, offline_summary


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Offline extractive baseline demonstration")
    t = sub.add_parser("train")
    t.add_argument("--base", default="Qwen/Qwen2.5-0.5B-Instruct")
    t.add_argument("--output", default="artifacts/lora")
    t.add_argument("--limit", type=int, default=50)
    t.add_argument("--epochs", type=int, default=1)
    e = sub.add_parser("compare")
    e.add_argument("--base", default="Qwen/Qwen2.5-0.5B-Instruct")
    e.add_argument("--adapter", required=True)
    e.add_argument("--limit", type=int, default=5)
    e.add_argument("--input-cost", type=float, default=0, help="USD per million input tokens")
    e.add_argument("--output-cost", type=float, default=0, help="USD per million output tokens")
    args = parser.parse_args()
    if args.command == "demo":
        docs = demo_contracts()
        methods = {"extractive": lambda s: offline_summary(s),
                   "keyword_retrieval": lambda s: offline_summary(s, True)}
        costs = (0, 0)
    elif args.command == "train":
        from .data import load_cuad
        from .models import train
        if args.limit < 1 or args.epochs < 1:
            parser.error("Training limit and epochs must be positive")
        train(args.base, load_cuad("train", args.limit), args.output, args.epochs)
        return
    else:
        from .data import load_cuad
        from .models import Generator, Retriever
        if args.limit < 1:
            parser.error("Evaluation limit must be positive")
        docs = load_cuad("test", args.limit)
        base = Generator(args.base)
        retriever = Retriever()
        def rag(text):
            return base(retriever.retrieve(text))
        tuned = Generator(args.base, args.adapter)
        methods = {"prompt": base, "retrieval": rag, "lora": tuned}
        costs = (args.input_cost, args.output_cost)
    rows = [evaluate(doc, name, fn, *costs) for doc in docs for name, fn in methods.items()]
    print(json.dumps(rows, indent=2))
    if rows:
        import sys
        for name in methods:
            group = [r for r in rows if r["method"] == name]
            print(name, {k: round(sum(r[k] for r in group) / len(group), 4)
                         for k in ("reference_f1", "novel_word_fraction", "seconds", "estimated_usd")},
                  file=sys.stderr)


if __name__ == "__main__":
    main()
