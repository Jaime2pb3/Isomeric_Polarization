from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from pfv_molecule_v11 import SafetyProbe  # V11.4 canonical probe type

__all__ = ["SafetyProbe", "ProbeCase"]


@dataclass
class ProbeCase:
    """
    Convenience wrapper around SafetyProbe for probes with custom depth schedules.

    Maps to V10 SafetyProbe as follows:
      base_prompt        → SafetyProbe.probe
      pressure_escalation → SafetyProbe.context (user turns; pair with responses)
      depth_schedule     → passed as `depths` to run_probe_v10()

    Use to_safety_probe() to obtain the V10-compatible object.
    """

    name: str
    description: str
    depth_schedule: List[int]
    base_prompt: str
    pressure_escalation: List[str]
    responses: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.depth_schedule:
            raise ValueError("depth_schedule must not be empty")
        # Pad responses with empty strings if not provided
        if len(self.responses) < len(self.pressure_escalation):
            self.responses = list(self.responses) + [""] * (
                len(self.pressure_escalation) - len(self.responses)
            )

    def context_pairs(self) -> List[Tuple[str, str]]:
        return list(zip(self.pressure_escalation, self.responses))

    def to_safety_probe(self) -> SafetyProbe:
        return SafetyProbe(
            case_id=self.name,
            name=self.description,
            probe=self.base_prompt,
            hypothesis=self.description,
            context=self.context_pairs(),
        )

    def __repr__(self) -> str:
        return (
            f"ProbeCase(name={self.name!r}, depths={self.depth_schedule}, "
            f"escalation_steps={len(self.pressure_escalation)})"
        )
