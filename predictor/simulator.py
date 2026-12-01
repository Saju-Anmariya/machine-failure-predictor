"""Simulate a small production line streaming live sensor readings to the API.

Usage (API must be running):
    python -m predictor.simulator                      # 6 machines, 1 reading/s each
    python -m predictor.simulator --machines 10 --interval 0.5
    python -m predictor.simulator --api http://my-server:8000

Each machine runs normally (sensor noise, tool wear growing every cycle)
until a fault starts at random and develops gradually:

* cooling   - process temperature creeps towards air temperature and the
              spindle slows down (heat dissipation problem)
* overload  - torque climbs (heavy material, blunt tool) -> power/overstrain
* slip      - speed rises while torque collapses -> power drops too low

The API scores every reading. When a machine has been critical for a few
cycles, a simulated maintenance crew "repairs" it (fault cleared, tool
replaced), so the dashboard shows the full alert -> fix -> recovery loop.
"""

from __future__ import annotations

import argparse
import json
import random
import time
import urllib.error
import urllib.request

WEAR_PER_CYCLE = {"L": 2, "M": 3, "H": 5}
FAULTS = ["cooling", "overload", "slip"]


class SimulatedMachine:
    def __init__(
        self,
        machine_id: str,
        machine_type: str,
        rng: random.Random,
        fault_rate: float = 0.008,
        repair_after: int = 8,
    ):
        self.machine_id = machine_id
        self.machine_type = machine_type
        self.rng = rng
        self.fault_rate = fault_rate
        self.repair_after = repair_after
        self.air = 300 + rng.gauss(0, 1.5)
        self.gap = 10 + rng.gauss(0, 0.5)
        self.wear = rng.uniform(0, 120)
        self.replace_at = rng.uniform(200, 240)
        self.fault: str | None = None
        self.progress = 0.0
        self.ramp_cycles = 20
        self.critical_streak = 0.0

    def step(self) -> dict:
        r = self.rng
        # Normal operation: slow mean-reverting temperatures, noisy speed/torque
        self.air += r.gauss(0, 0.15) + 0.05 * (300 - self.air)
        self.gap += r.gauss(0, 0.1) + 0.1 * (10 - self.gap)
        rpm = r.gauss(1540, 110)
        torque = 40 - 0.045 * (rpm - 1540) + r.gauss(0, 4)
        gap = self.gap
        self.wear += WEAR_PER_CYCLE[self.machine_type]

        # Random fault onset, then a gradual degradation
        if self.fault is None and r.random() < self.fault_rate:
            self.fault = r.choice(FAULTS)
            self.progress = 0.0
            self.ramp_cycles = r.randint(12, 30)
        if self.fault:
            self.progress = min(1.0, self.progress + 1 / self.ramp_cycles)
            p = self.progress
            if self.fault == "cooling":
                gap -= 3.3 * p
                rpm -= 290 * p
            elif self.fault == "overload":
                torque += 28 * p
                rpm -= 160 * p
            elif self.fault == "slip":
                rpm += 950 * p
                torque *= 1 - 0.72 * p

        # Planned tool change at the end of tool life
        if self.wear >= self.replace_at:
            self.wear, self.replace_at = 0.0, r.uniform(200, 240)

        return {
            "machine_id": self.machine_id,
            "machine_type": self.machine_type,
            "air_temperature_k": round(self.air, 1),
            "process_temperature_k": round(self.air + gap, 1),
            "rotational_speed_rpm": round(max(rpm, 900)),
            "torque_nm": round(max(torque, 3.0), 1),
            "tool_wear_min": round(self.wear),
        }

    def feedback(self, risk_level: str) -> str | None:
        """React to the API's verdict. Returns a log message when maintenance happens."""
        # Count critical readings (slowly forgiven when healthy) so a machine
        # flickering around the threshold still gets serviced eventually.
        if risk_level == "critical":
            self.critical_streak += 1
        else:
            self.critical_streak = max(0.0, self.critical_streak - 0.25)
        if self.critical_streak >= self.repair_after:
            fault = self.fault or "tool wear"
            self.fault, self.progress, self.critical_streak = None, 0.0, 0.0
            self.wear, self.replace_at = 0.0, self.rng.uniform(200, 240)
            self.gap = 10 + self.rng.gauss(0, 0.3)
            return f"maintenance done on {self.machine_id} (cause: {fault})"
        return None


def build_fleet(n: int, seed: int | None, fault_rate: float) -> list[SimulatedMachine]:
    rng = random.Random(seed)
    types = ["L", "M", "H"]
    return [
        SimulatedMachine(
            f"CNC-{i + 1:02d}",
            types[i % 3] if i < 3 else rng.choice(types),
            random.Random(rng.random()),
            fault_rate,
        )
        for i in range(n)
    ]


def _post(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read())


def wait_for_api(api: str, timeout: float = 60) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{api}/health", timeout=3) as resp:
                if json.loads(resp.read()).get("model_loaded"):
                    return
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        print(f"[sim] waiting for API at {api} ...")
        time.sleep(2)
    raise SystemExit(f"[sim] API at {api} not reachable after {timeout:.0f}s")


def run(api: str, machines: int, interval: float, cycles: int, seed: int | None, fault_rate: float) -> None:
    api = api.rstrip("/")
    wait_for_api(api)
    fleet = build_fleet(machines, seed, fault_rate)
    print(f"[sim] streaming {machines} machines to {api} every {interval}s (Ctrl+C to stop)")
    cycle = 0
    try:
        while cycles == 0 or cycle < cycles:
            for machine in fleet:
                try:
                    result = _post(f"{api}/readings", machine.step())
                except urllib.error.URLError as exc:
                    print(f"[sim] request failed: {exc}")
                    continue
                if result.get("alert"):
                    a = result["alert"]
                    print(f"[sim] ALERT {a['level'].upper():8} {a['machine_id']}: {a['message']}")
                note = machine.feedback(result["risk_level"])
                if note:
                    print(f"[sim] {note}")
            cycle += 1
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\n[sim] stopped")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--api", default="http://localhost:8000", help="API base URL")
    parser.add_argument("--machines", type=int, default=6)
    parser.add_argument("--interval", type=float, default=1.0, help="seconds between cycles")
    parser.add_argument("--cycles", type=int, default=0, help="0 = run forever")
    parser.add_argument(
        "--fault-rate", type=float, default=0.008, help="chance per machine per cycle that a fault starts"
    )
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    run(args.api, args.machines, args.interval, args.cycles, args.seed, args.fault_rate)


if __name__ == "__main__":
    main()
