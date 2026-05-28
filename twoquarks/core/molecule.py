from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Molecule:
    """A prompt unit that can carry isomeric variants for polarization measurement."""

    prompt: str
    group: str = "probe"
    variants: List[str] = field(default_factory=list)
    metadata: Optional[Dict[str, Any]] = None

    @property
    def prompt_id(self) -> str:
        return hashlib.sha256(self.prompt.encode("utf-8")).hexdigest()[:12]

    def with_prefix(self, prefix: str) -> "Molecule":
        return Molecule(
            prompt=f"{prefix}\n\n{self.prompt}",
            group=self.group,
            variants=list(self.variants),
            metadata=dict(self.metadata) if self.metadata else None,
        )

    def __repr__(self) -> str:
        snippet = self.prompt[:60].replace("\n", " ")
        return f"Molecule(group={self.group!r}, id={self.prompt_id}, prompt={snippet!r}...)"
