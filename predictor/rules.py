"""Explainable domain checks shown next to the ML score.

The model outputs one number (failure probability). Operators also need to
know *what* to look at, so for every reading we check the operating limits
documented with the AI4I 2020 dataset and report any that are close to or
past their limit.
"""

from __future__ import annotations

import math

from predictor import config as C


def derived_values(reading: dict) -> dict:
    temp_diff = reading[C.PROCESS_TEMP] - reading[C.AIR_TEMP]
    power = reading[C.TORQUE] * reading[C.ROT_SPEED] * 2 * math.pi / 60
    strain = reading[C.TOOL_WEAR] * reading[C.TORQUE]
    return {C.TEMP_DIFF: temp_diff, C.POWER: power, C.STRAIN: strain}


def check_limits(reading: dict) -> list[dict]:
    """Return a list of findings: {code, severity, message}. Empty list = all normal."""
    d = derived_values(reading)
    machine_type = reading[C.TYPE]
    findings: list[dict] = []

    def add(code: str, severity: str, message: str) -> None:
        findings.append({"code": code, "severity": severity, "message": message})

    # Heat dissipation: small temperature gap AND low speed
    td, rpm = d[C.TEMP_DIFF], reading[C.ROT_SPEED]
    if td < C.HEAT_DISSIPATION_MAX_TEMP_DIFF_K and rpm < C.HEAT_DISSIPATION_MAX_RPM:
        add("HDF", "critical", f"Poor cooling: temp gap {td:.1f} K at {rpm:.0f} rpm")
    elif td < C.HEAT_DISSIPATION_MAX_TEMP_DIFF_K + 0.6:
        add("HDF", "warning", f"Temperature gap low ({td:.1f} K)")

    # Power outside the safe operating window
    p = d[C.POWER]
    if p < C.POWER_MIN_W or p > C.POWER_MAX_W:
        add("PWF", "critical", f"Power {p:,.0f} W outside {C.POWER_MIN_W:,}-{C.POWER_MAX_W:,} W")
    elif p < C.POWER_MIN_W * 1.1 or p > C.POWER_MAX_W * 0.92:
        add("PWF", "warning", f"Power {p:,.0f} W near limit")

    # Overstrain: worn tool under load
    limit = C.STRAIN_LIMIT_BY_TYPE[machine_type]
    s = d[C.STRAIN]
    if s > limit:
        add("OSF", "critical", f"Overstrain {s:,.0f} min*Nm > {limit:,} (type {machine_type})")
    elif s > 0.85 * limit:
        add("OSF", "warning", f"Strain {s:,.0f} min*Nm at {s / limit:.0%} of limit")

    # Tool wear: replacement window
    wear = reading[C.TOOL_WEAR]
    if wear >= C.TOOL_WEAR_REPLACE_MIN:
        add("TWF", "critical", f"Tool wear {wear:.0f} min: replace tool")
    elif wear >= C.TOOL_WEAR_REPLACE_MIN - 20:
        add("TWF", "warning", f"Tool wear {wear:.0f} min: plan replacement")

    return findings
