"""Scheduled historical events and policy shocks with automatic reverts.

Supports modifying per-language rates (b, d, s, I) and pairwise matrices
(symmetric contact C, directional migration M) at exact calendar timestamps,
saving pre-event snapshots keyed by language name so dynamic branching never
invalidates a scheduled revert.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable


_VECTOR_ATTRS = {
    "b": "b",
    "d": "d",
    "s": "s",
    "I": "immigration",
}
_MATRIX_ATTRS = {
    "C": "C",
    "M": "M",
}
_TOL = 1e-9


@dataclass
class ScheduledEvent:
    """A timed parameter change that optionally reverts at ``end_year``.

    Attributes:
        name: Human-readable event label.
        start_year: Simulation year when the event activates.
        end_year: Optional simulation year when the event reverts automatically.
        target_param: One of ``"b"``, ``"d"``, ``"s"``, ``"C"``, ``"M"``, ``"I"``.
        target: ``None`` (all active languages for vector params), a language name/index
            or iterable thereof for vector params, or a ``(lang_i, lang_j)`` pair for
            matrix params ``"C"`` (symmetric) / ``"M"`` (directional ``i -> j``).
        mode: ``"set"``, ``"add"``, or ``"multiply"``.
        value: Magnitude applied according to ``mode``.
    """

    name: str
    start_year: float
    end_year: float | None = None
    target_param: str = "d"
    target: Any = None
    mode: str = "set"
    value: float = 0.0

    def __post_init__(self) -> None:
        if self.target_param not in _VECTOR_ATTRS and self.target_param not in _MATRIX_ATTRS:
            raise ValueError(
                f"Unsupported target_param={self.target_param!r}; "
                f"expected one of {sorted(set(_VECTOR_ATTRS) | set(_MATRIX_ATTRS))}."
            )
        if self.mode not in ("set", "add", "multiply"):
            raise ValueError(f"Unsupported mode={self.mode!r}; expected 'set', 'add', or 'multiply'.")
        if self.end_year is not None and self.end_year < self.start_year:
            raise ValueError(
                f"Event {self.name!r} has end_year={self.end_year} < start_year={self.start_year}."
            )


def _apply_mode(old_val: float, mode: str, value: float) -> float:
    if mode == "set":
        return float(value)
    if mode == "add":
        return float(old_val + value)
    if mode == "multiply":
        return float(old_val * value)
    raise ValueError(f"Unknown mode: {mode!r}")


def _resolve_lang_idx(sim: Any, ref: int | str) -> int:
    if isinstance(ref, (int,)):
        if not (0 <= ref < len(sim.names)):
            raise IndexError(f"Language index {ref} out of range for {sim.names}.")
        return int(ref)
    return sim.names.index(ref)


@dataclass
class _ActiveSnapshot:
    event: ScheduledEvent
    vector_saved: dict[str, float] = field(default_factory=dict)
    matrix_saved: dict[tuple[str, str], float] = field(default_factory=dict)


class EventScheduler:
    """Manages exact breakpoints, activations, and auto-reverts of scheduled events."""

    def __init__(self, events: Iterable[ScheduledEvent] | None = None) -> None:
        self.events: list[ScheduledEvent] = list(events) if events else []
        self._active: list[_ActiveSnapshot] = []
        self._applied_ids: set[int] = set()

    def add(self, event: ScheduledEvent) -> None:
        self.events.append(event)

    def reset(self) -> None:
        self._active.clear()
        self._applied_ids.clear()

    def get_breakpoints(self, t0: float, t1: float) -> list[float]:
        """Return sorted unique event start/end timestamps strictly inside ``(t0, t1]``."""
        pts: list[float] = []
        for ev in self.events:
            if t0 + _TOL < ev.start_year <= t1 + _TOL:
                pts.append(float(ev.start_year))
            if ev.end_year is not None and t0 + _TOL < ev.end_year <= t1 + _TOL:
                pts.append(float(ev.end_year))
        if not pts:
            return []
        pts.sort()
        deduped = [pts[0]]
        for p in pts[1:]:
            if abs(p - deduped[-1]) > _TOL:
                deduped.append(p)
        return deduped

    def _revert_snapshot(self, snap: _ActiveSnapshot, sim: Any) -> dict[str, Any]:
        ev = snap.event
        if ev.target_param in _VECTOR_ATTRS:
            arr = getattr(sim, _VECTOR_ATTRS[ev.target_param])
            restored: dict[str, float] = {}
            for name, old_val in snap.vector_saved.items():
                if name in sim.names:
                    idx = sim.names.index(name)
                    arr[idx] = float(old_val)
                    restored[name] = float(old_val)
            return {
                "year": float(ev.end_year if ev.end_year is not None else 0.0),
                "event": ev.name,
                "action": "revert",
                "param": ev.target_param,
                "restored": restored,
            }

        mat = getattr(sim, _MATRIX_ATTRS[ev.target_param])
        restored_pairs: dict[str, float] = {}
        for (n_i, n_j), old_val in snap.matrix_saved.items():
            if n_i in sim.names and n_j in sim.names:
                i = sim.names.index(n_i)
                j = sim.names.index(n_j)
                mat[i, j] = float(old_val)
                if ev.target_param == "C":
                    mat[j, i] = float(old_val)
                restored_pairs[f"{n_i}->{n_j}"] = float(old_val)
        return {
            "year": float(ev.end_year if ev.end_year is not None else 0.0),
            "event": ev.name,
            "action": "revert",
            "param": ev.target_param,
            "restored": restored_pairs,
        }

    def _apply_event(self, ev: ScheduledEvent, sim: Any, t: float) -> dict[str, Any]:
        snap = _ActiveSnapshot(event=ev)
        if ev.target_param in _VECTOR_ATTRS:
            arr = getattr(sim, _VECTOR_ATTRS[ev.target_param])
            if ev.target is None:
                idxs = [i for i in range(len(sim.names)) if not sim.extinct[i]]
            elif isinstance(ev.target, (str, int)):
                idxs = [_resolve_lang_idx(sim, ev.target)]
            else:
                idxs = [_resolve_lang_idx(sim, ref) for ref in ev.target]

            changes: dict[str, tuple[float, float]] = {}
            for idx in idxs:
                name = sim.names[idx]
                old_val = float(arr[idx])
                snap.vector_saved[name] = old_val
                new_val = _apply_mode(old_val, ev.mode, ev.value)
                if ev.target_param == "s":
                    new_val = float(min(1.0, max(0.0, new_val)))
                elif ev.target_param in ("b", "d"):
                    new_val = float(max(0.0, new_val))
                arr[idx] = new_val
                changes[name] = (old_val, new_val)

            if ev.end_year is not None:
                self._active.append(snap)
            return {
                "year": float(t),
                "event": ev.name,
                "action": "apply",
                "param": ev.target_param,
                "mode": ev.mode,
                "value": float(ev.value),
                "changes": changes,
            }

        mat = getattr(sim, _MATRIX_ATTRS[ev.target_param])
        if not isinstance(ev.target, (tuple, list)) or len(ev.target) != 2:
            raise ValueError(
                f"Matrix event {ev.name!r} for param {ev.target_param!r} requires target=(lang_i, lang_j)."
            )
        i = _resolve_lang_idx(sim, ev.target[0])
        j = _resolve_lang_idx(sim, ev.target[1])
        n_i, n_j = sim.names[i], sim.names[j]
        old_val = float(mat[i, j])
        snap.matrix_saved[(n_i, n_j)] = old_val
        new_val = max(0.0, _apply_mode(old_val, ev.mode, ev.value))
        mat[i, j] = new_val
        if ev.target_param == "C":
            mat[j, i] = new_val
        if ev.end_year is not None:
            self._active.append(snap)
        return {
            "year": float(t),
            "event": ev.name,
            "action": "apply",
            "param": ev.target_param,
            "mode": ev.mode,
            "value": float(ev.value),
            "pair": (n_i, n_j),
            "old_val": old_val,
            "new_val": new_val,
        }

    def apply_at(self, t: float, sim: Any) -> list[dict[str, Any]]:
        """Revert any events ending at ``t`` then apply any events starting at ``t``."""
        records: list[dict[str, Any]] = []

        # 1. Reverts first so back-to-back events at the same year hand off cleanly
        still_active: list[_ActiveSnapshot] = []
        for snap in self._active:
            if snap.event.end_year is not None and abs(snap.event.end_year - t) <= _TOL:
                rec = self._revert_snapshot(snap, sim)
                rec["year"] = float(t)
                records.append(rec)
            else:
                still_active.append(snap)
        self._active = still_active

        # 2. Activations (each event object triggers once)
        for ev in self.events:
            eid = id(ev)
            if eid in self._applied_ids:
                continue
            if abs(ev.start_year - t) <= _TOL:
                rec = self._apply_event(ev, sim, t)
                self._applied_ids.add(eid)
                records.append(rec)

        if records and hasattr(sim, "event_log"):
            sim.event_log.extend(records)
        return records
