import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from algolab.algorithms.searching import (
    binary_search,
    binary_search_steps,
    linear_search,
    linear_search_steps,
)

SEARCHERS = {
    "linear": (linear_search, linear_search_steps),
    "binary": (binary_search, binary_search_steps),
}

SORTED_CASES = [[], [1], [1, 3, 5, 7, 9], [1, 2, 2, 2, 3]]
TARGETS = [0, 1, 2, 5, 9, 10]

all_searchers = pytest.mark.parametrize("name", SEARCHERS)
all_cases = pytest.mark.parametrize("data", SORTED_CASES)
all_targets = pytest.mark.parametrize("target", TARGETS)


@all_searchers
@all_cases
@all_targets
def test_result_matches_membership(name, data, target):
    search, _ = SEARCHERS[name]
    index = search(data, target)

    if target in data:
        assert index != -1
        assert data[index] == target
    else:
        assert index == -1


@all_searchers
@all_cases
@all_targets
def test_steps_agree_with_plain_version(name, data, target):
    search, steps = SEARCHERS[name]
    index = search(data, target)
    last = list(steps(data, target))[-1]

    if index == -1:
        assert last.action == "not_found"
    else:
        assert last.action == "found"
        assert last.highlights == (index,)


def test_linear_search_returns_first_occurrence():
    assert linear_search([1, 2, 2, 3], 2) == 1


@pytest.mark.parametrize("size", [1, 2, 3, 10, 1000, 1024, 5000])
@pytest.mark.parametrize("target", [-1, 10**9])  # menor y mayor que todos
def test_binary_search_steps_are_logarithmic(size, target):
    steps = list(binary_search_steps(list(range(size)), target))

    assert len(steps) <= math.floor(math.log2(size)) + 2


@all_searchers
@given(st.lists(st.integers(-20, 20)).map(sorted), st.integers(-20, 20))
def test_property_search(name, data, target):
    search, _ = SEARCHERS[name]
    index = search(data, target)

    assert (index != -1) == (target in data)
    if index != -1:
        assert data[index] == target


@all_searchers
@given(st.lists(st.integers(-20, 20)).map(sorted), st.integers(-20, 20))
def test_property_steps_agree_with_plain_version(name, data, target):
    search, steps = SEARCHERS[name]
    index = search(data, target)
    last = list(steps(data, target))[-1]

    if index == -1:
        assert last.action == "not_found"
    else:
        assert last.action == "found"
        assert last.highlights == (index,)


def test_linear_search_works_on_unsorted_data():
    assert linear_search([9, 2, 7, 4], 7) == 2
    assert linear_search([9, 2, 7, 4], 5) == -1


@all_searchers
@all_cases
def test_search_does_not_mutate_input(name, data):
    search, steps = SEARCHERS[name]
    original = list(data)
    search(data, 2)
    list(steps(data, 2))
    assert data == original


@all_searchers
def test_works_with_strings(name):
    search, _ = SEARCHERS[name]
    assert search(["apple", "fig", "pear"], "fig") == 1
    assert search(["apple", "fig", "pear"], "kiwi") == -1
