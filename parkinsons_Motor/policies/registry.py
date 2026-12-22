"""Name -> policy factory, so scripts and tests can select policies by name."""

from __future__ import annotations

from collections.abc import Callable

from .base import FunctionPolicy, Policy
from .pid import PIDPolicy, TunedPIDPolicy
from .scripted import (
    HeuristicPolicy,
    constant_policy,
    no_dbs_policy,
    reference_policy,
    safety_aware_policy,
)

POLICY_FACTORIES: dict[str, Callable[[], Policy]] = {
    "no_dbs": lambda: FunctionPolicy("no_dbs", no_dbs_policy, description="Stimulation off."),
    "const_low": lambda: FunctionPolicy(
        "const_low", constant_policy(0.3, 0.08), description="0.3 mA, 0.08 ms."
    ),
    "const_mid": lambda: FunctionPolicy(
        "const_mid", constant_policy(0.8, 0.10), description="0.8 mA, 0.10 ms."
    ),
    "const_high": lambda: FunctionPolicy(
        "const_high", constant_policy(3.0, 0.20), description="3.0 mA, 0.20 ms."
    ),
    "safety_aware": lambda: FunctionPolicy(
        "safety_aware",
        safety_aware_policy,
        description="Per-task proportional rules with side-effect back-off.",
    ),
    "reference": lambda: FunctionPolicy(
        "reference",
        reference_policy,
        privileged=True,
        description="Oracle: uses the hidden ground-truth amplitude.",
    ),
    "heuristic": HeuristicPolicy,
    "pid": PIDPolicy,
    "pid_tuned": TunedPIDPolicy,
}


def list_policies() -> list[str]:
    return list(POLICY_FACTORIES)


def make_policy(name: str) -> Policy:
    """A fresh policy instance (stateful policies must not be shared between runs)."""
    try:
        factory = POLICY_FACTORIES[name]
    except KeyError:
        raise ValueError(f"Unknown policy {name!r}. Available: {list_policies()}") from None
    # Called outside the try: a KeyError raised by the factory itself is a bug in that
    # policy, not an unknown name, and must reach the caller unchanged.
    return factory()
