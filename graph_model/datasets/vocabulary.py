"""Token vocabulary fitted on TRAINING rows only.

The vocabulary is a learned preprocessing artifact: fitting it on validation or
test text would leak their token space into the model. One vocabulary is fitted
per (track, graph view) from that track's training sample IDs, then reused for
that track's validation split and saved with the checkpoint metadata.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

UNKNOWN_INDEX = 0


@dataclass
class TokenVocabulary:
    token_to_index: dict[str, int]
    min_count: int = 2
    max_size: int = 20000

    @property
    def size(self) -> int:
        return len(self.token_to_index) + 1  # 0 = unknown

    @property
    def sha256(self) -> str:
        payload = json.dumps(
            {"min_count": self.min_count, "max_size": self.max_size,
             "token_to_index": self.token_to_index},
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @classmethod
    def fit(
        cls,
        records: Iterable[dict[str, Any]],
        *,
        min_count: int = 2,
        max_size: int = 20000,
    ) -> "TokenVocabulary":
        counts: dict[str, int] = {}
        for record in records:
            for node in record["nodes"]:
                token = str(node["token"])
                counts[token] = counts.get(token, 0) + 1
        ordered = sorted(
            ((token, count) for token, count in counts.items() if count >= min_count),
            key=lambda item: (-item[1], item[0]),
        )[:max_size]
        return cls(
            token_to_index={token: index + 1 for index, (token, _) in enumerate(ordered)},
            min_count=min_count,
            max_size=max_size,
        )

    def encode(self, token: str) -> int:
        return self.token_to_index.get(str(token), UNKNOWN_INDEX)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "min_count": self.min_count,
                    "max_size": self.max_size,
                    "token_to_index": self.token_to_index,
                    "sha256": self.sha256,
                },
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "TokenVocabulary":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            token_to_index={str(k): int(v) for k, v in payload["token_to_index"].items()},
            min_count=int(payload["min_count"]),
            max_size=int(payload["max_size"]),
        )
