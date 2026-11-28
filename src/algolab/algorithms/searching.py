"""Linear and binary search, with step-by-step tracing for the visualizer."""

from collections.abc import Iterator, Sequence

from algolab._types import Comparable
from algolab.tracing import Step


def linear_search[T](items: Sequence[T], target: T) -> int:
    """Return the index of the first occurrence of target, or -1.

    Complexity:
        Time: O(1) best case, O(n) average and worst case. Space: O(1).
    """
    for index, value in enumerate(items):
        if value == target:
            return index
    return -1


def linear_search_steps[T](items: Sequence[T], target: T) -> Iterator[Step]:
    """Same algorithm as `linear_search`, yielding a Step per comparison.

    The last Step is "found" (highlighting the index) or "not_found".

    Complexity:
        Time: O(n) to consume every step. Space: O(n) for the state snapshot,
        which is shared by all steps because the input is never modified.
    """
    state = tuple(items)
    for i, value in enumerate(state):
        yield Step("compare", state, (i,), f"Compare {value} with {target}")
        if value == target:
            yield Step("found", state, (i,), f"Found {target} at index {i}")
            return
    yield Step("not_found", state, (), f"{target} is not in the list")


def binary_search[T: Comparable](items: Sequence[T], target: T) -> int:
    """Return the index of an occurrence of target in a sorted sequence, or -1.

    The input MUST be sorted in ascending order; this is not validated, because
    checking would cost O(n) and defeat the purpose. With duplicates, any
    matching index may be returned.

    Complexity:
        Time: O(1) best case, O(log n) average and worst case. Space: O(1).
    """
    lo, hi = 0, len(items) - 1
    while lo <= hi:
        mid = lo + (hi - lo) // 2
        if items[mid] < target:
            lo = mid + 1
        elif target < items[mid]:
            hi = mid - 1
        else:
            return mid
    return -1


def binary_search_steps[T: Comparable](items: Sequence[T], target: T) -> Iterator[Step]:
    """Same algorithm as `binary_search`, yielding a Step per comparison.

    The input MUST be sorted in ascending order. The last Step is "found"
    (highlighting the index) or "not_found".

    Complexity:
        Time: O(n) to snapshot the input, then O(log n) steps.
        Space: O(n) for the state snapshot, shared by all steps.
    """
    state = tuple(items)
    lo, hi = 0, len(state) - 1
    while lo <= hi:
        mid = lo + (hi - lo) // 2
        yield Step(
            "compare", state, (mid,), f"Range [{lo}, {hi}]: compare {state[mid]} with {target}"
        )
        if state[mid] < target:
            lo = mid + 1
        elif target < state[mid]:
            hi = mid - 1
        else:
            yield Step("found", state, (mid,), f"Found {target} at index {mid}")
            return
    yield Step("not_found", state, (), f"{target} is not in the list")
