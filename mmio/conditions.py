"""Condition identifiers for the 2^4 factorial design (standard library only).

condition_id = 1 + 4*speech_in + 8*image_in + speech_out + 2*image_out

Rows of the paper's Table 1 are inputs (T, T+S, T+I, T+S+I) and columns are
requested outputs in the same order.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

FLAG_NAMES = ("speech_in", "image_in", "speech_out", "image_out")


@dataclass(frozen=True)
class Condition:
    speech_in: bool
    image_in: bool
    speech_out: bool
    image_out: bool

    @property
    def id(self) -> int:
        return (
            1
            + 4 * self.speech_in
            + 8 * self.image_in
            + self.speech_out
            + 2 * self.image_out
        )

    @classmethod
    def from_id(cls, condition_id: int) -> "Condition":
        if not 1 <= condition_id <= 16:
            raise ValueError(f"condition_id must be 1..16, got {condition_id}")
        k = condition_id - 1
        return cls(
            speech_in=bool(k & 4),
            image_in=bool(k & 8),
            speech_out=bool(k & 1),
            image_out=bool(k & 2),
        )

    def flags(self) -> dict[str, int]:
        return {k: int(v) for k, v in asdict(self).items()}

    def label(self) -> str:
        inp = "T" + "+S" * self.speech_in + "+I" * self.image_in
        out = "T" + "+S" * self.speech_out + "+I" * self.image_out
        return f"in={inp} out={out}"


ALL_CONDITIONS = tuple(Condition.from_id(i) for i in range(1, 17))


def check_design() -> None:
    """Assert the mapping covers 16 unique IDs and 16 unique flag combinations."""
    ids = [c.id for c in ALL_CONDITIONS]
    combos = {tuple(c.flags().values()) for c in ALL_CONDITIONS}
    assert ids == list(range(1, 17)), ids
    assert len(combos) == 16, combos
    for c in ALL_CONDITIONS:
        assert Condition.from_id(c.id) == c
    # Spot checks against the paper's Table 1.
    assert Condition(False, False, False, False).id == 1
    assert Condition(False, False, True, False).id == 2
    assert Condition(True, True, True, False).id == 14
    assert Condition(True, True, True, True).id == 16


if __name__ == "__main__":
    check_design()
    for c in ALL_CONDITIONS:
        print(f"{c.id:>2}  {c.label():<24} {c.flags()}")
