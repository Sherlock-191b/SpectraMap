# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Undo and redo snapshots of the 1D analysis."""

import re

import pytest

from spectramap.core.one_d_history import OneDHistoryManager
from spectramap.core.one_d_models import OneDAnalysisState, OneDDataset


@pytest.fixture
def state():
    return OneDAnalysisState(dataset=OneDDataset.from_arrays([1, 2, 3], [1, 4, 9]))


@pytest.fixture
def history():
    return OneDHistoryManager()


class TestEmptyHistory:
    def test_nothing_to_undo_or_redo(self, history):
        assert not history.can_undo()
        assert not history.can_redo()
        assert history.undo() is None
        assert history.redo() is None
        assert history.history_entries() == []

    def test_one_snapshot_cannot_be_undone(self, history, state):
        history.push_state(state, "Import")

        assert not history.can_undo()


class TestUndoRedo:
    def test_undo_and_redo_walk_through_the_snapshots(self, history, state):
        state.add_processing_step("first")
        history.push_state(state, "First")
        state.add_processing_step("second")
        history.push_state(state, "Second")

        undone = history.undo()

        assert [step["action"] for step in undone.processing_steps] == ["first"]
        assert history.can_redo()

        redone = history.redo()

        assert [step["action"] for step in redone.processing_steps] == ["first", "second"]
        assert not history.can_redo()

    def test_a_new_push_after_undo_discards_the_redo_states(self, history, state):
        for name in ("A", "B", "C"):
            history.push_state(state, name)

        history.undo()
        history.undo()
        history.push_state(state, "D")

        assert [e["action_name"] for e in history.history_entries()] == ["A", "D"]
        assert not history.can_redo()

    def test_only_the_newest_states_are_kept(self, state):
        history = OneDHistoryManager(maximum_states=3)

        for name in "ABCDE":
            history.push_state(state, name)

        assert [e["action_name"] for e in history.history_entries()] == ["C", "D", "E"]

    def test_clear(self, history, state):
        history.push_state(state, "A")
        history.push_state(state, "B")

        history.clear()

        assert history.history_entries() == []
        assert not history.can_undo()


class TestSnapshotsAreIndependent:
    def test_later_changes_do_not_alter_stored_snapshots(self, history, state):
        state.roi.set_bounds(1.0, 2.0)
        history.push_state(state, "first")
        state.roi.set_bounds(0.0, 5.0)
        history.push_state(state, "second")

        assert history.undo().roi.normalized_bounds() == (1.0, 2.0)
        assert history.redo().roi.normalized_bounds() == (0.0, 5.0)

    def test_changing_a_restored_state_does_not_alter_history(self, history, state):
        state.roi.set_bounds(1.0, 2.0)
        history.push_state(state, "first")
        history.push_state(state, "second")

        restored = history.undo()
        restored.roi.clear()
        history.redo()

        assert history.undo().roi.normalized_bounds() == (1.0, 2.0)

    def test_the_raw_dataset_is_shared_not_copied(self, history, state):
        history.push_state(state, "first")
        history.push_state(state, "second")

        assert history.undo().dataset is state.dataset


class TestValidation:
    @pytest.mark.parametrize("bad", [0, -3])
    def test_maximum_states_must_be_positive(self, bad):
        with pytest.raises(ValueError):
            OneDHistoryManager(maximum_states=bad)

    def test_empty_state_is_rejected(self, history):
        with pytest.raises(ValueError):
            history.push_state(None, "Import")

    @pytest.mark.parametrize("name", ["", "   "])
    def test_empty_action_name_is_rejected(self, history, state, name):
        with pytest.raises(ValueError):
            history.push_state(state, name)

    def test_action_names_are_trimmed(self, history, state):
        history.push_state(state, "  Fit  ")

        assert history.history_entries()[0]["action_name"] == "Fit"


class TestHistoryEntries:
    def test_entries_are_lightweight_and_mark_the_current_one(self, history, state):
        history.push_state(state, "A")
        history.push_state(state, "B")

        entries = history.history_entries()

        assert [e["action_name"] for e in entries] == ["A", "B"]
        assert [e["active"] for e in entries] == [False, True]
        assert re.fullmatch(r"\d{2}:\d{2}:\d{2}", entries[0]["timestamp"])

    def test_the_active_marker_follows_undo(self, history, state):
        history.push_state(state, "A")
        history.push_state(state, "B")

        history.undo()

        assert [e["active"] for e in history.history_entries()] == [True, False]
