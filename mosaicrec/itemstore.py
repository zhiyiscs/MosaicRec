"""Frozen item metadata that ships with a benchmark split.

A split records only item identifiers, so evaluating one used to require the
upstream AgentRecBench corpus to resolve authors, genres, years and popularity.
That made the benchmark unrunnable from a clone and, more quietly, left results
hostage to the upstream corpus: if a record there changed, satisfaction rates
would move with no error anywhere to signal it.

The store fixes both. It holds the normalized metadata for exactly the items a
split references, written once at freeze time, so a split is self-contained and
its scores are reproducible from the repository alone. Rebuilding a split from
scratch still needs the upstream corpus, since sampling users and pools reaches
far beyond the items any one split ends up citing.

Records are stored post-normalization: the split is a frozen artifact, and
freezing the normalization with it is what keeps a later change to
:mod:`mosaicrec.itemmeta` from silently restating published numbers.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

ITEMS_FILENAME = "items.jsonl.gz"


class FrozenItemStore:
    """Normalized item metadata loaded from a split's ``items.jsonl.gz``."""

    def __init__(self, records: Dict[str, Optional[Dict[str, Any]]], source: Path):
        self._records = records
        self.source = source

    def __len__(self) -> int:
        return len(self._records)

    def __contains__(self, item_id: object) -> bool:
        return str(item_id) in self._records

    def get(self, item_id: str) -> Optional[Dict[str, Any]]:
        """Return normalized metadata, or ``None`` for a genuinely absent item.

        A missing key and a stored ``None`` mean different things: the second
        is an item the upstream corpus had no record for at freeze time, which
        the evaluator already handles. The first means the export is
        incomplete, and silently treating it as an unknown item would turn a
        packaging bug into a quiet drop in satisfaction rates.
        """
        key = str(item_id)
        if key not in self._records:
            raise KeyError(
                f"item {key!r} is not in the frozen store at {self.source}. "
                "Re-run scripts/export_item_metadata.py for this split."
            )
        record = self._records[key]
        return dict(record) if record is not None else None

    @classmethod
    def load(cls, split_dir: Path) -> Optional["FrozenItemStore"]:
        """Load the store for ``split_dir``, or ``None`` if it has none."""
        path = Path(split_dir) / ITEMS_FILENAME
        if not path.exists():
            return None
        records: Dict[str, Optional[Dict[str, Any]]] = {}
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                records[str(entry["item_id"])] = entry.get("meta")
        return cls(records, path)

    @staticmethod
    def write(
        split_dir: Path, entries: Iterable[Dict[str, Any]]
    ) -> Path:
        """Write ``entries`` as the frozen store for ``split_dir``."""
        path = Path(split_dir) / ITEMS_FILENAME
        # mtime is zeroed so the same content produces the same bytes and a
        # re-export does not show up as a spurious diff.
        with gzip.GzipFile(path, "wb", mtime=0) as raw:
            for entry in entries:
                line = json.dumps(entry, ensure_ascii=False, sort_keys=True)
                raw.write((line + "\n").encode("utf-8"))
        return path
