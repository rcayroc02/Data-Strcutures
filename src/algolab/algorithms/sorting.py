"""Comparison sorts implemented from scratch, each with a step-by-step tracer.

Every `*_steps` generator runs the same algorithm as its plain counterpart and
copies the whole list into each Step, so consuming all steps costs an extra
O(n) per step on top of the algorithm itself.
"""

from collections.abc import Generator, Iterator, Sequence

from algolab._types import Comparable
from algolab.tracing import Step


def _median_of_three[T: Comparable](a: T, b: T, c: T) -> T:
    """Return the median of three comparable values using only `<`."""
    if a < b:
        if b < c:
            return b
        return c if a < c else a
    if a < c:
        return a
    return c if b < c else b


def _sift_down_max[T: Comparable](data: list[T], index: int, end: int) -> None:
    """Restore the max-heap invariant for `index` within `data[:end]` using only `<`."""
    while True:
        left = 2 * index + 1
        if left >= end:
            break

        largest = left
        right = left + 1
        if right < end and data[largest] < data[right]:
            largest = right

        if data[index] < data[largest]:
            data[index], data[largest] = data[largest], data[index]
            index = largest
        else:
            break


# --- Sorting algorithms ---


def bubble_sort[T: Comparable](items: Sequence[T]) -> list[T]:
    """Sort a sequence using bubble sort.

    Args:
        items: Elements to sort. The input is not modified.

    Returns:
        A new sorted list.

    Complexity:
        Time: O(n) best case (already sorted, thanks to early exit),
        O(n^2) average and worst case.
        Space: O(1) extra, beyond the returned copy.
        Stable: yes.
    """
    data = list(items)
    for end in range(len(data) - 1, 0, -1):
        swapped = False
        for i in range(end):
            if data[i + 1] < data[i]:
                data[i], data[i + 1] = data[i + 1], data[i]
                swapped = True
        if not swapped:
            break
    return data


def insertion_sort[T: Comparable](items: Sequence[T]) -> list[T]:
    """Sort a sequence using insertion sort.

    Args:
        items: Elements to sort. The input is not modified.

    Returns:
        A new sorted list.

    Complexity:
        Time: O(n) best case (already sorted), O(n^2) average and worst case.
        Space: O(1) extra, beyond the returned copy.
        Stable: yes.
    """
    data = list(items)
    for i in range(1, len(data)):
        act = data[i]
        j = i
        while j > 0 and act < data[j - 1]:
            data[j] = data[j - 1]
            j -= 1
        data[j] = act
    return data


def selection_sort[T: Comparable](items: Sequence[T]) -> list[T]:
    """Sort a sequence using selection sort.

    Args:
        items: Elements to sort. The input is not modified.

    Returns:
        A new sorted list.

    Complexity:
        Time: O(n^2) in all cases.
        Space: O(1) extra, beyond the returned copy.
        Stable: no.
    """
    data = list(items)
    for i in range(len(data) - 1):
        min_idx = i
        for j in range(i + 1, len(data)):
            if data[j] < data[min_idx]:
                min_idx = j
        if min_idx != i:
            data[i], data[min_idx] = data[min_idx], data[i]
    return data


def merge_sort[T: Comparable](items: Sequence[T]) -> list[T]:
    """Sort a sequence using merge sort.

    Args:
        items: Elements to sort. The input is not modified.

    Returns:
        A new sorted list.

    Complexity:
        Time: O(n log n) in all cases.
        Space: O(n).
        Stable: yes.
    """
    data = list(items)
    if len(data) <= 1:
        return data

    mid = len(data) // 2
    left = merge_sort(data[:mid])
    right = merge_sort(data[mid:])

    result: list[T] = []
    i = j = 0
    while i < len(left) and j < len(right):
        if right[j] < left[i]:
            result.append(right[j])
            j += 1
        else:
            result.append(left[i])
            i += 1

    result.extend(left[i:])
    result.extend(right[j:])
    return result


def quick_sort[T: Comparable](items: Sequence[T]) -> list[T]:
    """Sort a sequence using quick sort (3-way partition, median-of-three pivot).

    Args:
        items: Elements to sort. The input is not modified.

    Returns:
        A new sorted list.

    Complexity:
        Time: O(n log n) average, O(n) with many duplicates, O(n^2) worst case.
        Space: O(log n) worst-case call stack (tail-call elimination),
        beyond the returned copy.
        Stable: no.
    """
    data = list(items)

    def _partition(lo: int, hi: int) -> tuple[int, int]:
        pivot = _median_of_three(data[lo], data[(lo + hi) // 2], data[hi])
        lt, i, gt = lo, lo, hi
        while i <= gt:
            if data[i] < pivot:
                if i != lt:
                    data[lt], data[i] = data[i], data[lt]
                lt += 1
                i += 1
            elif pivot < data[i]:
                if i != gt:
                    data[i], data[gt] = data[gt], data[i]
                gt -= 1
            else:
                i += 1
        return lt, gt

    def _sort(lo: int, hi: int) -> None:
        while lo < hi:
            lt, gt = _partition(lo, hi)
            if lt - lo < hi - gt:
                _sort(lo, lt - 1)
                lo = gt + 1
            else:
                _sort(gt + 1, hi)
                hi = lt - 1

    _sort(0, len(data) - 1)
    return data


def heap_sort[T: Comparable](items: Sequence[T]) -> list[T]:
    """Sort a sequence using in-place max-heap sort.

    Args:
        items: Elements to sort. The input is not modified.

    Returns:
        A new sorted list.

    Complexity:
        Time: O(n log n) in all cases.
        Space: O(1) extra, beyond the returned copy.
        Stable: no.
    """
    data = list(items)
    n = len(data)

    for index in range(n // 2 - 1, -1, -1):
        _sift_down_max(data, index, n)

    for end in range(n - 1, 0, -1):
        data[0], data[end] = data[end], data[0]
        _sift_down_max(data, 0, end)

    return data


# --- Step-by-step tracing ---


def bubble_sort_steps[T: Comparable](items: Sequence[T]) -> Iterator[Step]:
    """Same algorithm as `bubble_sort`, yielding a Step per comparison and swap.

    Complexity:
        Steps: O(n) best case, O(n^2) average and worst case.
        Time: O(n) per step for the state snapshot.
    """
    data = list(items)
    for end in range(len(data) - 1, 0, -1):
        swapped = False
        for i in range(end):
            yield Step("compare", tuple(data), (i, i + 1), f"Compare {data[i]} and {data[i + 1]}")
            if data[i + 1] < data[i]:
                data[i], data[i + 1] = data[i + 1], data[i]
                swapped = True
                yield Step("swap", tuple(data), (i, i + 1), "Swap them")
        if not swapped:
            break
    yield Step("done", tuple(data), (), "Sorted")


def insertion_sort_steps[T: Comparable](items: Sequence[T]) -> Iterator[Step]:
    """Same algorithm as `insertion_sort`, yielding a Step per comparison, shift, and insert.

    Complexity:
        Steps: O(n) best case, O(n^2) average and worst case.
        Time: O(n) per step for the state snapshot.
    """
    data = list(items)
    for i in range(1, len(data)):
        act = data[i]
        j = i
        while j > 0:
            yield Step("compare", tuple(data), (j - 1, j), f"Compare {data[j - 1]} and {act}")
            if act < data[j - 1]:
                data[j] = data[j - 1]
                yield Step("shift", tuple(data), (j - 1, j), f"Shift {data[j - 1]} right")
                j -= 1
            else:
                break
        if j != i:
            data[j] = act
            yield Step("insert", tuple(data), (j,), f"Insert {act} at index {j}")
    yield Step("done", tuple(data), (), "Sorted")


def selection_sort_steps[T: Comparable](items: Sequence[T]) -> Iterator[Step]:
    """Same algorithm as `selection_sort`, yielding a Step per comparison and swap.

    Complexity:
        Steps: O(n^2) in all cases.
        Time: O(n) per step for the state snapshot.
    """
    data = list(items)
    for i in range(len(data) - 1):
        min_idx = i
        for j in range(i + 1, len(data)):
            yield Step(
                "compare",
                tuple(data),
                (min_idx, j),
                f"Compare current min {data[min_idx]} and {data[j]}",
            )
            if data[j] < data[min_idx]:
                min_idx = j
        if min_idx != i:
            data[i], data[min_idx] = data[min_idx], data[i]
            yield Step("swap", tuple(data), (i, min_idx), f"Swap {data[min_idx]} and {data[i]}")
    yield Step("done", tuple(data), (), "Sorted")


def merge_sort_steps[T: Comparable](items: Sequence[T]) -> Iterator[Step]:
    """Same algorithm as `merge_sort`, yielding a Step per comparison and write.

    Unlike `merge_sort`, it merges in place over a single list (with temporary
    copies of each half), so every Step shows the whole array.

    Complexity:
        Steps: O(n log n) in all cases.
        Time: O(n) per step for the state snapshot. Space: O(n) working memory.
    """
    data = list(items)

    def _merge(lo: int, mid: int, hi: int) -> Iterator[Step]:
        left = data[lo:mid]
        right = data[mid:hi]
        i = j = 0
        k = lo

        while i < len(left) and j < len(right):
            yield Step(
                "compare", tuple(data), (lo + i, mid + j), f"Compare {left[i]} and {right[j]}"
            )
            if right[j] < left[i]:
                data[k] = right[j]
                j += 1
            else:
                data[k] = left[i]
                i += 1
            yield Step("write", tuple(data), (k,), f"Write {data[k]} at index {k}")
            k += 1

        while i < len(left):
            data[k] = left[i]
            yield Step("write", tuple(data), (k,), f"Write {data[k]} at index {k}")
            i += 1
            k += 1

        while j < len(right):
            data[k] = right[j]
            yield Step("write", tuple(data), (k,), f"Write {data[k]} at index {k}")
            j += 1
            k += 1

    def _sort(lo: int, hi: int) -> Iterator[Step]:
        if hi - lo <= 1:
            return
        mid = (lo + hi) // 2
        yield from _sort(lo, mid)
        yield from _sort(mid, hi)
        yield from _merge(lo, mid, hi)

    yield from _sort(0, len(data))
    yield Step("done", tuple(data), (), "Sorted")


def quick_sort_steps[T: Comparable](items: Sequence[T]) -> Iterator[Step]:
    """Same algorithm as `quick_sort`, yielding a Step per comparison and swap.

    Complexity:
        Steps: O(n log n) average, O(n^2) worst case.
        Time: O(n) per step for the state snapshot.
    """
    data = list(items)

    def _partition(lo: int, hi: int) -> Generator[Step, None, tuple[int, int]]:
        pivot = _median_of_three(data[lo], data[(lo + hi) // 2], data[hi])
        lt, i, gt = lo, lo, hi
        while i <= gt:
            yield Step("compare", tuple(data), (i,), f"Compare {data[i]} with pivot {pivot}")
            if data[i] < pivot:
                if i != lt:
                    data[lt], data[i] = data[i], data[lt]
                    yield Step("swap", tuple(data), (lt, i), f"Swap {data[i]} and {data[lt]}")
                lt += 1
                i += 1
            elif pivot < data[i]:
                if i != gt:
                    data[i], data[gt] = data[gt], data[i]
                    yield Step("swap", tuple(data), (i, gt), f"Swap {data[gt]} and {data[i]}")
                gt -= 1
            else:
                i += 1
        return lt, gt

    def _sort(lo: int, hi: int) -> Iterator[Step]:
        while lo < hi:
            lt, gt = yield from _partition(lo, hi)
            if lt - lo < hi - gt:
                yield from _sort(lo, lt - 1)
                lo = gt + 1
            else:
                yield from _sort(gt + 1, hi)
                hi = lt - 1

    yield from _sort(0, len(data) - 1)
    yield Step("done", tuple(data), (), "Sorted")


def heap_sort_steps[T: Comparable](items: Sequence[T]) -> Iterator[Step]:
    """Same algorithm as `heap_sort`, yielding a Step per comparison and swap.

    Complexity:
        Steps: O(n log n) in all cases.
        Time: O(n) per step for the state snapshot.
    """
    data = list(items)
    n = len(data)

    def _sift_down_steps(index: int, end: int, phase: str) -> Iterator[Step]:
        while True:
            left = 2 * index + 1
            if left >= end:
                break

            largest = left
            right = left + 1
            if right < end:
                yield Step(
                    "compare",
                    tuple(data),
                    (left, right),
                    f"{phase}: compare children {data[left]} and {data[right]}",
                )
                if data[largest] < data[right]:
                    largest = right

            yield Step(
                "compare",
                tuple(data),
                (index, largest),
                f"{phase}: compare parent {data[index]} and child {data[largest]}",
            )
            if data[index] < data[largest]:
                data[index], data[largest] = data[largest], data[index]
                yield Step(
                    "swap",
                    tuple(data),
                    (index, largest),
                    f"{phase}: swap {data[largest]} and {data[index]}",
                )
                index = largest
            else:
                break

    for index in range(n // 2 - 1, -1, -1):
        yield from _sift_down_steps(index, n, "Build heap")

    for end in range(n - 1, 0, -1):
        data[0], data[end] = data[end], data[0]
        yield Step(
            "swap",
            tuple(data),
            (0, end),
            f"Extract max: move {data[end]} to index {end}",
        )
        yield from _sift_down_steps(0, end, "Extract max")

    yield Step("done", tuple(data), (), "Sorted")
