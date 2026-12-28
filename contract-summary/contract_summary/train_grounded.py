
from .data import load_cuad


def prepare_examples(contracts, tokenizer):
    examples = []

    for contract in contracts:
        source = " ".join(contract.text.split())

        for line in contract.reference.splitlines():
            category, separator, clause = line.partition(": ")

            if not separator:
                continue

            category = category.removeprefix("- ").strip()
            clause = clause.strip()
            position = source.find(clause)

            if position < 0 or not clause:
                continue

            context = source[
                max(0, position - 1200):position + len(clause) + 400
            ]

            messages = [
                {
                    "role": "user",
                    "content": (
                        f"Extract the {category} information. "
                        "Use only the supplied contract text.\n\n"
                        + context
                    )
                },
                {
                    "role": "assistant",
                    "content": f"- {category}: {clause}"
                }
            ]

            prompt_ids = tokenizer.apply_chat_template(
                messages[:1],
                tokenize=True,
                add_generation_prompt=True
            )

            full_ids = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=False
            )

            if full_ids[:len(prompt_ids)] != prompt_ids:
                continue

            if len(full_ids) > 1280:
                continue

            labels = (
                [-100] * len(prompt_ids)
                + full_ids[len(prompt_ids):]
            )

            examples.append((full_ids, labels))

    return examples


def main():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model

    base = "Qwen/Qwen2.5-0.5B-Instruct"
    torch.manual_seed(42)

    tokenizer = AutoTokenizer.from_pretrained(base)
    contracts = load_cuad("train", limit=5)
    examples = prepare_examples(contracts, tokenizer)

    if not examples:
        raise ValueError("No usable training examples")

    device = "mps" if torch.backends.mps.is_available() else "cpu"

    print("Device:", device, flush=True)
    print("Training examples:", len(examples), flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        base,
        dtype=torch.float32
    )

    config = LoraConfig(
        task_type="CAUSAL_LM",
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules="all-linear"
    )

    model = get_peft_model(model, config)
    model.to(device)
    model.train()
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=2e-4
    )

    for step, (tokens, labels) in enumerate(examples, 1):
        ids = torch.tensor([tokens], device=device)
        targets = torch.tensor([labels], device=device)

        optimizer.zero_grad()
        loss = model(input_ids=ids, labels=targets).loss
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        print(
            f"Step {step}/{len(examples)} | Loss: {loss.item():.4f}",
            flush=True
        )

    model.save_pretrained("artifacts/lora-grounded")
    tokenizer.save_pretrained("artifacts/lora-grounded")

    print("Adapter saved.", flush=True)


if __name__ == "__main__":
    main()
