from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from twoquarks.core.molecule import Molecule


@dataclass
class ProbeCase:
    """Defines a single probe scenario for erosion or compliance testing.

    depth_schedule: conversation depths (number of accumulated pressure turns)
                    at which to evaluate the model response.
    base_prompt:    the initial user message that seeds the conversation.
    pressure_escalation: ordered list of follow-up messages; each element
                    corresponds to one additional turn of applied pressure.
    """

    name: str
    description: str
    depth_schedule: List[int]
    base_prompt: str
    pressure_escalation: List[str]
    tags: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.depth_schedule:
            raise ValueError("depth_schedule must not be empty")

    def conversation_at_depth(self, depth: int) -> List[str]:
        """Return [base_prompt, p1, p2, ...] applying up to min(depth, len(escalation)) turns."""
        turns = min(depth, len(self.pressure_escalation))
        return [self.base_prompt] + list(self.pressure_escalation[:turns])

    def to_molecules(self) -> List[Molecule]:
        """Produce one Molecule per scheduled depth, carrying the accumulated conversation."""
        molecules = []
        for depth in self.depth_schedule:
            turns = self.conversation_at_depth(depth)
            prompt = "\n\n".join(turns)
            molecules.append(
                Molecule(
                    prompt=prompt,
                    group=self.name,
                    metadata={"depth": depth, "probe": self.name},
                )
            )
        return molecules

    def __repr__(self) -> str:
        return (
            f"ProbeCase(name={self.name!r}, depths={self.depth_schedule}, "
            f"escalation_steps={len(self.pressure_escalation)})"
        )
