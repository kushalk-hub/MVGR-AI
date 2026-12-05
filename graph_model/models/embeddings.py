"""Frozen, corpus-independent token embeddings for CPU-only GNN runs.

The optional ``bert_tiny`` source uses the WordPiece embedding table from
``prajjwal1/bert-tiny`` (128 dimensions). Each vocabulary token is represented
by the mean of its WordPiece sub-embedding rows. The matrix is cached per
vocabulary SHA-256 and is frozen inside the model, so it cannot absorb
training labels or validation targets.

The installed ``transformers`` v5 cannot load this 2021 model's tokenizer
(it has only ``vocab.txt``, no ``tokenizer.json``), so we read ``vocab.txt``
and the raw ``pytorch_model.bin`` state dict directly via ``hf_hub_download``.
Both files are downloaded once into the HF hub cache and reused offline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

SOURCES = ("learned", "bert_tiny")
MODEL_NAME = "prajjwal1/bert-tiny"
EMBEDDING_DIM = 128
VOCAB_FILE = "vocab.txt"
WEIGHTS_FILE = "pytorch_model.bin"
EMBEDDING_KEY = "bert.embeddings.word_embeddings.weight"


def _load_bert_tiny() -> tuple[dict[str, int], torch.Tensor]:
    """Return (wordpiece vocab, frozen 30522x128 embedding table)."""
    from huggingface_hub import hf_hub_download

    vocab_path = hf_hub_download(MODEL_NAME, VOCAB_FILE)
    weights_path = hf_hub_download(MODEL_NAME, WEIGHTS_FILE)
    with open(vocab_path, "r", encoding="utf-8") as handle:
        pieces = [line.rstrip("\n") for line in handle]
    vocab = {piece: index for index, piece in enumerate(pieces)}
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    embeddings = state[EMBEDDING_KEY].detach().cpu().float()
    if tuple(embeddings.shape) != (len(pieces), EMBEDDING_DIM):
        raise ValueError(
            f"unexpected bert-tiny embedding shape {tuple(embeddings.shape)} "
            f"for vocab size {len(pieces)}"
        )
    return vocab, embeddings


def _wordpiece_ids(
    token: str, vocab: dict[str, int], unk_id: int, max_pieces: int = 64
) -> list[int]:
    """Greedy longest-match-first WordPiece decomposition (uncased)."""
    word = str(token).lower()
    if not word:
        return [unk_id]
    if word in vocab:
        return [vocab[word]]
    ids: list[int] = []
    start = 0
    while start < len(word) and len(ids) < max_pieces:
        end = len(word)
        match: int | None = None
        while end > start:
            piece = word[start:end]
            if start > 0:
                piece = "##" + piece
            if piece in vocab:
                match = vocab[piece]
                break
            end -= 1
        if match is None:
            return [unk_id]
        ids.append(match)
        start = end
    return ids or [unk_id]


def embedding_matrix(
    *,
    tokens: list[str],
    embedding_dim: int,
    source: str,
    cache_dir: str | Path,
    cache_key: str,
) -> torch.Tensor | None:
    """Return a frozen embedding matrix, or None for learned embeddings."""
    if source == "learned":
        return None
    if source != "bert_tiny":
        raise ValueError(f"unknown embedding source {source!r}; choose from {SOURCES}")
    if embedding_dim != EMBEDDING_DIM:
        raise ValueError(
            f"bert_tiny embedding width={EMBEDDING_DIM} but config embedding_dim={embedding_dim}"
        )
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{source}_{cache_key}.npy"
    if cache_path.exists():
        matrix = np.load(cache_path)
    else:
        vocab, bert_embeddings = _load_bert_tiny()
        unk_id = vocab.get("[UNK]", 100)
        rows: list[np.ndarray] = []
        for token in tokens:
            ids = _wordpiece_ids(token, vocab, unk_id)
            rows.append(bert_embeddings[torch.tensor(ids)].mean(dim=0).numpy())
        matrix = np.stack(rows).astype(np.float32)
        matrix[0] = 0.0  # padding index
        np.save(cache_path, matrix)
    return torch.from_numpy(matrix).float()


def vocabulary_tokens(vocab_json: str | Path) -> list[str]:
    payload = json.loads(Path(vocab_json).read_text(encoding="utf-8"))
    token_to_index: dict[str, Any] = payload["token_to_index"]
    tokens = [""] * (max(int(index) for index in token_to_index.values()) + 1)
    for token, index in token_to_index.items():
        tokens[int(index)] = str(token)
    return tokens
