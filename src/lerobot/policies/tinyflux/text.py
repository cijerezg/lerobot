"""Text input of tinyFLUX: Molmo's word embeddings, a table lookup with no language model pass."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open
from tokenizers import Tokenizer
from torch import Tensor, nn

TABLE_KEY = "model.transformer.wte.embedding"


class MolmoWords(nn.Module):
    def __init__(self, molmo_dir: str = "outputs/models/MolmoAct2", dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        root = Path(molmo_dir)
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        shard = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"][TABLE_KEY]
        with safe_open(str(root / shard), framework="pt") as f:
            self.register_buffer("table", f.get_tensor(TABLE_KEY).to(dtype), persistent=False)

    def forward(self, captions: list[str]) -> Tensor:
        """``(B, L, 2560)``, L = the longest caption; shorter ones end in zero vectors."""
        ids = [self.tokenizer.encode(c, add_special_tokens=False).ids for c in captions]
        out = self.table.new_zeros(len(ids), max(map(len, ids)), self.table.shape[1])
        for row, tokens in zip(out, ids, strict=True):
            row[: len(tokens)] = self.table[tokens]
        return out
