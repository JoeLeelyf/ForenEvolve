"""Budgets for the expensive tiers: how much a single candidate may spend.

Two limits, and both exist because of something that already happened.

**Wall clock.** Nothing bounded a candidate's scoring. `--propose-timeout` caps
the proposer session and stops there, so iteration 61's T1 candidate ran 3,402
GPU-seconds (57 minutes) unchallenged, and a SIGTERM sent during it waited 45
minutes because the interrupt flag is only read between iterations.

**Synthesis quota.** T1 lets a program rewrite its own training images, and the
SD 2.1 VAE that produces the `vae_rec` view is right there. That is exactly what
unlocks the pairwise-alignment family — DDA builds its pseudo-fakes by sending
a real image through a VAE and re-compressing it at that real's own quality —
but the same capability lets one candidate ask for 37,231 synthesised images, or
recurse: synthesise, then synthesise from the synthesised.

The quota is deliberately small and non-renewable within a candidate. A few
thousand well-chosen pseudo-fakes is what the method actually needs; an
unbounded budget does not buy a better detector, it buys a slower search. Making
the budget explicit also makes it reportable — "each candidate could synthesise
at most N images" is a line a paper can state, where "the agent generated as
many as it wanted" is not.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field


#: Seconds a single candidate may spend being scored, by tier. Past this the
#: candidate is abandoned and recorded as a failure — which is feedback the
#: proposer can act on, unlike a run that silently stalls.
TIER_WALL_LIMIT = {
    "T0": float(os.environ.get("T0_WALL_LIMIT", 900)),      # 15 min
    "T1": float(os.environ.get("T1_WALL_LIMIT", 2700)),     # 45 min
    # Measured: 5.7 min to adapt 20,000 rows for 2 epochs, plus 3.6 min per view
    # to re-extract the 85,000 rows the adaptation invalidated. An hour leaves
    # room for a six-view program without letting a bad plan run all night.
    "T2": float(os.environ.get("T2_WALL_LIMIT", 3600)),     # 60 min
}

#: Images a single candidate may synthesise, in total, across all calls.
SYNTH_QUOTA = int(os.environ.get("SYNTH_QUOTA", 4000))

#: How deep a synthesised image may itself be re-synthesised. 1 means "a
#: pseudo-fake may be made from a real, but not from another pseudo-fake" —
#: which is the only depth any method in the knowledge base actually uses, and
#: the depth beyond which cost compounds without a mechanism to justify it.
SYNTH_MAX_DEPTH = int(os.environ.get("SYNTH_MAX_DEPTH", 1))


class BudgetExceeded(RuntimeError):
    """Raised inside a candidate when it asks for more than it was allotted.

    Deliberately an exception rather than a silent clamp: a program that wanted
    10,000 pseudo-fakes and quietly got 4,000 would report a number for a method
    it did not run. Failing tells the proposer the limit exists.
    """


@dataclass
class Budget:
    """One candidate's allowance, created per run_candidate call."""

    tier: str = "T0"
    synth_quota: int = SYNTH_QUOTA
    max_depth: int = SYNTH_MAX_DEPTH
    started: float = field(default_factory=time.time)
    synth_used: int = 0
    synth_calls: int = 0

    @property
    def wall_limit(self) -> float:
        return TIER_WALL_LIMIT.get(self.tier, TIER_WALL_LIMIT["T0"])

    @property
    def elapsed(self) -> float:
        return time.time() - self.started

    def check_wall(self) -> None:
        if self.elapsed > self.wall_limit:
            raise BudgetExceeded(
                f"tier {self.tier} candidate exceeded its wall limit: "
                f"{self.elapsed:.0f}s > {self.wall_limit:.0f}s. Reduce the work "
                f"per image, the number of views, or the training rows."
            )

    def take_synth(self, n: int, depth: int = 1) -> None:
        """Claim ``n`` synthesised images at recursion ``depth``."""
        if depth > self.max_depth:
            raise BudgetExceeded(
                f"synthesis depth {depth} exceeds the limit of {self.max_depth}. "
                "A pseudo-fake may be built from a real image, not from another "
                "pseudo-fake."
            )
        if self.synth_used + n > self.synth_quota:
            raise BudgetExceeded(
                f"synthesis quota exhausted: asked for {n} more on top of "
                f"{self.synth_used}, limit is {self.synth_quota}. Synthesise a "
                "small, well-chosen set rather than mirroring the whole pool."
            )
        self.synth_used += n
        self.synth_calls += 1

    def to_dict(self) -> dict:
        return {
            "tier": self.tier,
            "wall_seconds": round(self.elapsed, 1),
            "wall_limit": self.wall_limit,
            "synth_used": self.synth_used,
            "synth_quota": self.synth_quota,
            "synth_calls": self.synth_calls,
        }
