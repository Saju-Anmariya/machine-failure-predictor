"""In-memory store of live machine state and alerts.

Kept deliberately simple (one process, thread-safe dicts/deques). In a real
plant this would be a time-series database fed by a message broker such as
MQTT or Kafka - see "Next steps" in the README.
"""

from __future__ import annotations

import threading
from collections import deque
from datetime import datetime, timezone
from itertools import count

LEVEL_RANK = {"ok": 0, "warning": 1, "critical": 2}


class Monitor:
    OK_READINGS_TO_CLOSE = 5

    def __init__(self, history_size: int = 120, max_alerts: int = 200):
        self._lock = threading.Lock()
        self._machines: dict[str, dict] = {}
        self._history: dict[str, deque] = {}
        self._incidents: dict[str, dict] = {}
        self._alerts: deque = deque(maxlen=max_alerts)
        self._alert_ids = count(1)
        self._history_size = history_size
        self.readings_received = 0

    def record(
        self, machine_id: str, reading: dict, prediction: dict, timestamp: datetime | None = None
    ) -> dict | None:
        """Store a scored reading. Returns a new alert if the risk level went up."""
        ts = timestamp or datetime.now(timezone.utc)
        level = prediction["risk_level"]
        with self._lock:
            self.readings_received += 1
            self._machines[machine_id] = {
                "machine_id": machine_id,
                "machine_type": reading["type"],
                "last_seen": ts.isoformat(),
                "reading": reading,
                **prediction,
            }
            history = self._history.setdefault(machine_id, deque(maxlen=self._history_size))
            history.append({"t": ts.isoformat(), "p": prediction["failure_probability"]})

            # De-duplicate alerts per "incident": a machine hovering around the
            # threshold would otherwise flap ok -> critical -> ok and flood the
            # operator. We only alert when the level exceeds the highest level
            # already alerted in the current incident; an incident ends after
            # OK_READINGS_TO_CLOSE consecutive healthy readings.
            incident = self._incidents.setdefault(machine_id, {"level": "ok", "ok_streak": 0})
            if level == "ok":
                incident["ok_streak"] += 1
                if incident["ok_streak"] >= self.OK_READINGS_TO_CLOSE:
                    incident["level"] = "ok"
            else:
                incident["ok_streak"] = 0

            if LEVEL_RANK[level] > LEVEL_RANK[incident["level"]]:
                incident["level"] = level
                alert = {
                    "id": next(self._alert_ids),
                    "machine_id": machine_id,
                    "level": level,
                    "failure_probability": prediction["failure_probability"],
                    "message": _alert_message(level, prediction),
                    "timestamp": ts.isoformat(),
                    "acknowledged": False,
                }
                self._alerts.appendleft(alert)
                return alert
        return None

    def machines(self) -> list[dict]:
        with self._lock:
            return [
                {**state, "history": list(self._history[mid])}
                for mid, state in sorted(self._machines.items())
            ]

    def alerts(self, limit: int = 50, include_acknowledged: bool = True) -> list[dict]:
        with self._lock:
            items = [a for a in self._alerts if include_acknowledged or not a["acknowledged"]]
            return [dict(a) for a in items[:limit]]

    def acknowledge(self, alert_id: int) -> dict | None:
        with self._lock:
            for alert in self._alerts:
                if alert["id"] == alert_id:
                    alert["acknowledged"] = True
                    return dict(alert)
        return None

    def summary(self) -> dict:
        with self._lock:
            levels = [m["risk_level"] for m in self._machines.values()]
            return {
                "machines": len(levels),
                "ok": levels.count("ok"),
                "warning": levels.count("warning"),
                "critical": levels.count("critical"),
                "open_alerts": sum(1 for a in self._alerts if not a["acknowledged"]),
                "readings_received": self.readings_received,
            }

    def reset(self) -> None:
        with self._lock:
            self._machines.clear()
            self._history.clear()
            self._incidents.clear()
            self._alerts.clear()
            self.readings_received = 0


def _alert_message(level: str, prediction: dict) -> str:
    critical = [f["message"] for f in prediction["findings"] if f["severity"] == "critical"]
    warnings = [f["message"] for f in prediction["findings"] if f["severity"] == "warning"]
    detail = (critical or warnings or ["sensor pattern resembles past failures"])[0]
    prefix = "Failure likely" if level == "critical" else "Elevated failure risk"
    return f"{prefix} ({prediction['failure_probability']:.0%}): {detail}"
