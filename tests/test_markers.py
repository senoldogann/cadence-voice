import itertools

import pytest

from cadence.locales import ENGLISH, TURKISH
from cadence.markers import BACKCHANNEL_FUNCTIONS, MarkerFunction, MarkerPicker


def test_backchannel_functions_are_a_subset_of_all_functions():
    assert set(BACKCHANNEL_FUNCTIONS) < set(MarkerFunction)
    assert MarkerFunction.THINKING not in BACKCHANNEL_FUNCTIONS


def test_picker_never_repeats_within_its_memory():
    picker = MarkerPicker(TURKISH.markers, seed=1, memory=3)
    picks = [picker.pick(MarkerFunction.CONTINUE) for _ in range(3)]
    assert len(set(picks)) == 3


def test_picker_never_repeats_back_to_back_even_with_a_tiny_pool():
    picker = MarkerPicker(dict.fromkeys(MarkerFunction, ("a", "b")), seed=3, memory=5)
    picks = [picker.pick(MarkerFunction.THINKING) for _ in range(30)]
    assert all(x != y for x, y in itertools.pairwise(picks))


def test_picker_with_a_single_phrase_still_works():
    picker = MarkerPicker(dict.fromkeys(MarkerFunction, ("only",)))
    assert [picker.pick(MarkerFunction.THINKING) for _ in range(3)] == ["only"] * 3


def test_picker_is_deterministic_for_a_seed():
    def sequence(seed):
        picker = MarkerPicker(ENGLISH.markers, seed=seed)
        return [picker.pick(MarkerFunction.THINKING) for _ in range(5)]

    assert sequence(7) == sequence(7)


def test_picker_only_returns_phrases_of_the_requested_function():
    picker = MarkerPicker(TURKISH.markers, seed=2)
    for function in MarkerFunction:
        assert picker.pick(function) in TURKISH.markers[function]


def test_picker_rejects_missing_functions():
    with pytest.raises(ValueError, match="no phrases"):
        MarkerPicker({MarkerFunction.CONTINUE: ("x",)})


def test_memory_is_capped_so_a_small_pool_does_not_become_a_fixed_cycle():
    phrases = TURKISH.markers[MarkerFunction.EMPATHY]  # four phrases
    picker = MarkerPicker(TURKISH.markers, seed=11)
    picks = [picker.pick(MarkerFunction.EMPATHY) for _ in range(200)]
    successors: dict[str, set[str]] = {p: set() for p in phrases}
    for before, after in itertools.pairwise(picks):
        successors[before].add(after)
    assert all(len(after) >= 2 for after in successors.values())
