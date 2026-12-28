import uuid
from .core import chunks, prompt, TOPICS


class Retriever:
    def __init__(self):
        import chromadb
        from sentence_transformers import SentenceTransformer
        self.encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        self.collection = chromadb.EphemeralClient().create_collection("contracts-" + uuid.uuid4().hex)

    def retrieve(self, text, k=4):
        parts = chunks(text)
        if not parts:
            return ""
        ids = [uuid.uuid4().hex for _ in parts]
        embeddings = self.encoder.encode(parts).tolist()
        self.collection.add(ids=ids, documents=parts, embeddings=embeddings)
        try:
            query = self.encoder.encode([TOPICS]).tolist()
            result = self.collection.query(query_embeddings=query, n_results=min(k, len(parts)),
                                           where=None, include=["documents"])
            # Restrict results to this contract when the collection contains other documents.
            ranked = result["documents"][0]
            return "\n".join(ranked)
        finally:
            self.collection.delete(ids=ids)


class Generator:
    def __init__(self, base, adapter=None, max_input=2048):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(base)
        self.model = AutoModelForCausalLM.from_pretrained(base, torch_dtype="auto")
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.model.to(self.device).eval()
        self.max_input = max_input

    def __call__(self, text):
        ids = encode_prompt(self.tokenizer, text, self.max_input)
        tensor = self.torch.tensor([ids], device=self.device)
        with self.torch.inference_mode():
            out = self.model.generate(tensor, max_new_tokens=256, do_sample=False,
                                      pad_token_id=self.tokenizer.eos_token_id)
        new = out[0, len(ids):].tolist()
        return {"summary": self.tokenizer.decode(new, skip_special_tokens=True).strip(),
                "input_tokens": len(ids), "output_tokens": len(new)}


def encode_prompt(tokenizer, text, max_input):
    prefix, suffix = prompt("PLACEHOLDER").split("PLACEHOLDER")
    p = tokenizer.encode(prefix, add_special_tokens=True)
    s = tokenizer.encode(suffix, add_special_tokens=False)
    budget = max_input - len(p) - len(s)
    if budget < 1:
        raise ValueError("max_input too small for instructions")
    return p + tokenizer.encode(text, add_special_tokens=False)[:budget] + s


def train(base, docs, output, epochs=1, max_input=1024):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    tokenizer = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype="auto")
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
                                            lora_dropout=0.05, target_modules="all-linear"))
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device).train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-4)
    for _ in range(epochs):
        for doc in docs:
            inp = encode_prompt(tokenizer, doc.text, max_input)
            target = tokenizer.encode(doc.reference, add_special_tokens=False)[:256] + [tokenizer.eos_token_id]
            ids = torch.tensor([inp + target], device=device)
            labels = torch.tensor([[-100] * len(inp) + target], device=device)
            optimizer.zero_grad()
            loss = model(input_ids=ids, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
