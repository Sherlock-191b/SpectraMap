# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Undo and redo history for one 1D analysis session."""

from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import dataclass, fields
from datetime import datetime

from .one_d_models import OneDAnalysisState


def _copy_state(state: OneDAnalysisState) -> OneDAnalysisState:
    """Copy a state, sharing the raw dataset instead of duplicating it.

    The imported dataset is treated as read-only, so snapshots can point to
    the same arrays. Everything else (ROI, baseline, peaks, fits, comparison,
    processing steps) is deep-copied.
    """
    clone = copy(state)

    for item in fields(state):
        if item.name != "dataset":
            setattr(clone, item.name, deepcopy(getattr(state, item.name)))

    return clone


@dataclass
class OneDHistoryEntry:
    """One named snapshot of a 1D analysis state."""

    action_name: str
    state: OneDAnalysisState
    timestamp: datetime


class OneDHistoryManager:
    """Manage undo and redo snapshots for one 1D analysis session."""

    def __init__(self, maximum_states: int = 20):
        maximum_states = int(maximum_states)

        if maximum_states < 1:
            raise ValueError("maximum_states must be at least 1")

        self.maximum_states = maximum_states
        self._entries: list[OneDHistoryEntry] = []
        self._current_index = -1

    def push_state(self, state: OneDAnalysisState, action_name: str) -> None:
        """Store a copy of the state and discard obsolete redo states."""
        if state is None:
            raise ValueError("Cannot store an empty analysis state")

        action = str(action_name).strip()

        if not action:
            raise ValueError("History action name cannot be empty")

        if self._current_index < len(self._entries) - 1:
            self._entries = self._entries[: self._current_index + 1]

        self._entries.append(
            OneDHistoryEntry(
                action_name=action,
                state=_copy_state(state),
                timestamp=datetime.now(),
            )
        )

        if len(self._entries) > self.maximum_states:
            overflow = len(self._entries) - self.maximum_states
            self._entries = self._entries[overflow:]

        self._current_index = len(self._entries) - 1

    def clear(self) -> None:
        """Remove all analysis history states."""
        self._entries = []
        self._current_index = -1

    def can_undo(self) -> bool:
        """Return whether an earlier snapshot is available."""
        return self._current_index > 0

    def can_redo(self) -> bool:
        """Return whether a later snapshot is available."""
        return 0 <= self._current_index < len(self._entries) - 1

    def undo(self) -> OneDAnalysisState | None:
        """Move one snapshot back and return a safe copy of that state."""
        if not self.can_undo():
            return None

        self._current_index -= 1

        return _copy_state(self._entries[self._current_index].state)

    def redo(self) -> OneDAnalysisState | None:
        """Move one snapshot forward and return a safe copy of that state."""
        if not self.can_redo():
            return None

        self._current_index += 1

        return _copy_state(self._entries[self._current_index].state)

    def history_entries(self) -> list[dict[str, str | bool]]:
        """Return lightweight entries for the visible history panel."""
        return [
            {
                "action_name": entry.action_name,
                "timestamp": entry.timestamp.strftime("%H:%M:%S"),
                "active": index == self._current_index,
            }
            for index, entry in enumerate(self._entries)
        ]