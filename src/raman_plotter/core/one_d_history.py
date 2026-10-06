from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from .one_d_data_models import (
    OneDAnalysisState,
)


@dataclass
class OneDHistoryEntry:
    """Store one named snapshot of a 1D analysis state."""

    action_name: str
    state: OneDAnalysisState
    timestamp: datetime


class OneDHistoryManager:
    """Manage undo and redo snapshots for one 1D analysis session."""

    def __init__(
        self,
        maximum_states: int = 20,
    ):
        maximum_states = int(
            maximum_states
        )

        if maximum_states < 1:
            raise ValueError(
                "maximum_states must be at least 1"
            )

        self.maximum_states = maximum_states

        self._entries: list[
            OneDHistoryEntry
        ] = []

        self._current_index = -1

    def push_state(
        self,
        state: OneDAnalysisState,
        action_name: str,
    ) -> None:
        """Store a deep-copied state and discard obsolete redo states."""
        if state is None:
            raise ValueError(
                "Cannot store an empty analysis state"
            )

        action = str(
            action_name
        ).strip()

        if not action:
            raise ValueError(
                "History action name cannot be empty"
            )

        if self._current_index < (
            len(self._entries) - 1
        ):
            self._entries = self._entries[
                :self._current_index + 1
            ]

        self._entries.append(
            OneDHistoryEntry(
                action_name=action,
                state=deepcopy(state),
                timestamp=datetime.now(),
            )
        )

        if len(self._entries) > self.maximum_states:
            overflow = (
                len(self._entries)
                - self.maximum_states
            )

            self._entries = self._entries[
                overflow:
            ]

        self._current_index = (
            len(self._entries) - 1
        )

    def clear(self) -> None:
        """Remove all analysis history states."""
        self._entries = []

        self._current_index = -1

    def can_undo(self) -> bool:
        """Return whether an earlier snapshot is available."""
        return self._current_index > 0

    def can_redo(self) -> bool:
        """Return whether a later snapshot is available."""
        return (
            0
            <= self._current_index
            < len(self._entries) - 1
        )

    def undo(self):
        """Move one snapshot backward and return a safe state copy."""
        if not self.can_undo():
            return None

        self._current_index -= 1

        return deepcopy(
            self._entries[
                self._current_index
            ].state
        )

    def redo(self):
        """Move one snapshot forward and return a safe state copy."""
        if not self.can_redo():
            return None

        self._current_index += 1

        return deepcopy(
            self._entries[
                self._current_index
            ].state
        )

    def history_entries(
        self,
    ) -> list[dict[str, str | bool]]:
        """Return lightweight entries for the visible history panel."""
        return [
            {
                "action_name": entry.action_name,
                "timestamp": entry.timestamp.strftime(
                    "%H:%M:%S"
                ),
                "active": (
                    index == self._current_index
                ),
            }
            for index, entry in enumerate(
                self._entries
            )
        ]