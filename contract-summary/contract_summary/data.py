import hashlib
import json

from huggingface_hub import hf_hub_download
from .core import Contract
from .targets import make_target


def load_cuad(split, limit=20):
    if split not in ("train", "test"):
        raise ValueError("Split must be train or test")

    path = hf_hub_download(
        repo_id="theatticusproject/cuad",
        repo_type="dataset",
        filename="CUAD_v1/CUAD_v1.json"
    )

    with open(path, encoding="utf-8") as file:
        data = json.load(file)

    contracts = []

    for document in data["data"]:
        title = document["title"]

        digest = hashlib.sha256(title.encode()).hexdigest()
        bucket = int(digest[:8], 16) % 100
        document_split = "test" if bucket < 20 else "train"

        if document_split != split:
            continue

        text = "\n".join(
            p["context"] for p in document["paragraphs"]
        )

        reference = make_target(document)

        if not reference:
            continue

        contracts.append(Contract(title, text, reference))

        if limit and len(contracts) >= limit:
            break

    return contracts
