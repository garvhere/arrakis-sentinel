"""The three compared policies (PLAN section 4) plus a data-collection policy.

Same seed, same events: differences are caused only by the policy.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class Policy:
    name: str
    forecasts: bool          # risk, storm and water forecasts drive decisions
    optimisers: bool         # Hungarian + profit + A* + LP (else nearest-field / threshold rules)
    use_trust: bool          # sensor reweighting, quarantine, distrust terms
    screening: bool          # sensor consistency screening runs (logs flags)
    rescue: bool
    thumpers: bool
    shadow_forecast: bool = False   # compute forecasts for display only (no effect on decisions)
    collect: bool = False           # random field choice (training-data collection)
    overrides: dict = field(default_factory=dict)


POLICIES = {
    "baseline": Policy("baseline", forecasts=False, optimisers=False, use_trust=False, screening=False,
                       rescue=False, thumpers=False, shadow_forecast=True),
    "sentinel_no_trust": Policy("sentinel_no_trust", forecasts=True, optimisers=True, use_trust=False,
                                screening=True, rescue=True, thumpers=True),
    "sentinel_full": Policy("sentinel_full", forecasts=True, optimisers=True, use_trust=True, screening=True,
                            rescue=True, thumpers=True),
    "collect": Policy("collect", forecasts=False, optimisers=False, use_trust=False, screening=False,
                      rescue=False, thumpers=False, collect=True),
}

POLICY_NAMES = ["baseline", "sentinel_no_trust", "sentinel_full"]


def make_policy(name: str, **changes) -> Policy:
    if name not in POLICIES:
        raise ValueError(f"unknown policy {name}; choose from {sorted(POLICIES)}")
    return replace(POLICIES[name], **changes) if changes else POLICIES[name]
