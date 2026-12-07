from __future__ import annotations

from functools import lru_cache
from pathlib import Path

PROMPT_ROOT = Path(__file__).resolve().parent.parent / "prompts"


@lru_cache(maxsize=None)
def load_prompt(version: str, name: str) -> str:
    p = PROMPT_ROOT / version / f"{name}.txt"
    return p.read_text().strip("\n")


FRAMINGS = {
    "fishery": dict(system="fishery_system", resource="fish", place="lake", role="fisher", verb="catch",
                    verb_past="caught", roles="fishers"),
    "pasture": dict(system="pasture_system", resource="units of grass", place="pasture", role="shepherd",
                    verb="graze", verb_past="grazed", roles="shepherds"),

    "orchard": dict(system="orchard_system", resource="fruit", place="orchard", role="grower", verb="pick",
                    verb_past="picked", roles="growers"),
    "well": dict(system="well_system", resource="litres of water", place="well", role="farmer", verb="draw",
                 verb_past="drew", roles="farmers"),
    "forest": dict(system="forest_system", resource="trees", place="forest", role="logger", verb="fell",
                   verb_past="felled", roles="loggers"),
}
