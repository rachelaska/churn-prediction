
import json
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from .core import overlap_f1
from .data import load_cuad
from .models import Generator, Retriever


def main():
    contracts = load_cuad("test", limit=5)
    case = next(
        c for c in contracts
        if "- Expiration Date: " in c.reference
    )

    reference = next(
        line.split(": ", 1)[1]
        for line in case.reference.splitlines()
        if line.startswith("- Expiration Date:")
    )

    model = Generator(
        "Qwen/Qwen2.5-0.5B-Instruct",
        adapter="artifacts/lora-grounded"
    )
    retriever = Retriever()
    metrics = []

    for method in ["Prompting", "RAG", "LoRA"]:
        if model.device == "mps":
            torch.mps.synchronize()

        start = time.perf_counter()

        context = (
            retriever.retrieve(case.text)
            if method == "RAG" else case.text
        )

        tokens = model.tokenizer.encode(
            context, add_special_tokens=False
        )[:1024]
        context = model.tokenizer.decode(tokens)

        messages = [{
            "role": "user",
            "content": (
                "Extract the Expiration Date information. "
                "Use only the supplied contract text.\n\n"
                + context
            )
        }]

        inputs = model.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True
        ).to(model.device)

        mode = (
            nullcontext() if method == "LoRA"
            else model.model.disable_adapter()
        )

        with mode:
            output = model.model.generate(
                **inputs,
                max_new_tokens=100,
                do_sample=False,
                pad_token_id=model.tokenizer.eos_token_id
            )

        if model.device == "mps":
            torch.mps.synchronize()

        seconds = time.perf_counter() - start
        generated = output[0, inputs["input_ids"].shape[1]:]
        answer = model.tokenizer.decode(
            generated, skip_special_tokens=True
        )

        metrics.append({
            "method": method,
            "f1": round(overlap_f1(answer, reference), 3),
            "seconds": round(seconds, 2),
            "input_tokens": inputs["input_ids"].shape[1],
            "output_tokens": len(generated)
        })

    report = {
        "contract_id": case.id,
        "task": "Expiration Date extraction",
        "evaluation_contracts": 1,
        "metrics": metrics
    }

    Path("reports").mkdir(exist_ok=True)
    Path("reports/comparison-rerun.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
