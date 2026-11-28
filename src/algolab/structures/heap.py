"""Binary min-heap and a stable min-priority queue built on top of it."""

from collections.abc import Iterable, Iterator

from algolab._types import Comparable


class MinHeap[T: Comparable]:
    """Binary min-heap stored in a list.

    For a node at index i, its parent is at (i - 1) // 2 and its
    children are at 2 * i + 1 and 2 * i + 2. Comparisons use only ``<``
    so any type implementing ``__lt__`` is supported.

    Design note:
        ``decrease_key`` is intentionally omitted. Algorithms such as
        Dijkstra's should use lazy deletion: push a new entry with the
        updated priority and discard stale entries when they are popped.

    Complexity:
        push, pop: O(log n).
        peek, len, is_empty: O(1).
        Building from n items (heapify): O(n).
    """

    def __init__(self, items: Iterable[T] = ()) -> None:
        """Create a heap from items using bottom-up heapify.

        Args:
            items: Initial elements. Defaults to an empty heap.

        Time: O(n).
        """
        self._data: list[T] = list(items)
        self._heapify()

    def push(self, value: T) -> None:
        """Add value to the heap. Time: O(log n)."""
        self._data.append(value)
        self._sift_up(len(self._data) - 1)

    def pop(self) -> T:
        """Remove and return the smallest element.

        Raises:
            IndexError: If the heap is empty.

        Time: O(log n).
        """
        if not self._data:
            raise IndexError("pop from empty heap")
        if len(self._data) == 1:
            return self._data.pop()

        smallest = self._data[0]
        self._data[0] = self._data.pop()
        self._sift_down(0)
        return smallest

    def peek(self) -> T:
        """Return the smallest element without removing it.

        Raises:
            IndexError: If the heap is empty.

        Time: O(1).
        """
        if not self._data:
            raise IndexError("peek from empty heap")
        return self._data[0]

    def is_empty(self) -> bool:
        """Return True if the heap has no elements. Time: O(1)."""
        return not self._data

    def _heapify(self) -> None:
        """Restore the heap invariant in place from the bottom up. Time: O(n)."""
        for index in range(len(self._data) // 2 - 1, -1, -1):
            self._sift_down(index)

    def _sift_up(self, index: int) -> None:
        data = self._data
        while index > 0:
            parent = (index - 1) // 2
            if data[index] < data[parent]:
                data[index], data[parent] = data[parent], data[index]
                index = parent
            else:
                break

    def _sift_down(self, index: int) -> None:
        data = self._data
        size = len(data)
        while True:
            left = 2 * index + 1
            if left >= size:
                break

            smallest = left
            right = left + 1
            if right < size and data[right] < data[left]:
                smallest = right

            if data[smallest] < data[index]:
                data[index], data[smallest] = data[smallest], data[index]
                index = smallest
            else:
                break

    def __len__(self) -> int:
        """Return the number of elements in the heap. Time: O(1)."""
        return len(self._data)

    def __iter__(self) -> Iterator[T]:
        """Iterate over elements in internal heap order (not sorted).

        To consume elements in ascending order, call ``pop()`` repeatedly.

        Time: O(n) to iterate.
        """
        return iter(self._data)

    def __repr__(self) -> str:
        """Return the elements in internal heap order. Time: O(n)."""
        return f"MinHeap({self._data!r})"


class _Entry[P: Comparable, T]:
    """Heap entry: ordered by priority, then by insertion order."""

    __slots__ = ("order", "priority", "value")

    def __init__(self, priority: P, order: int, value: T) -> None:
        self.priority = priority
        self.order = order
        self.value = value

    def __lt__(self, other: "_Entry[P, T]") -> bool:
        if self.priority < other.priority:
            return True
        if other.priority < self.priority:
            return False
        return self.order < other.order


class PriorityQueue[P: Comparable, T]:
    """Min-priority queue backed by a MinHeap.

    The entry with the lowest priority comes out first. Entries with
    equal priority are returned in FIFO (insertion) order using a
    monotonically increasing counter, without ever comparing values.

    Complexity:
        push, pop: O(log n).
        peek, is_empty, len: O(1).
    """

    def __init__(self) -> None:
        """Create an empty priority queue. Time: O(1)."""
        self._heap: MinHeap[_Entry[P, T]] = MinHeap()
        self._counter = 0

    def push(self, priority: P, value: T) -> None:
        """Insert value with the given priority. Time: O(log n)."""
        self._heap.push(_Entry(priority, self._counter, value))
        self._counter += 1

    def pop(self) -> tuple[P, T]:
        """Remove and return ``(priority, value)`` with the lowest priority.

        Raises:
            IndexError: If the priority queue is empty.

        Time: O(log n).
        """
        if self.is_empty():
            raise IndexError("pop from empty priority queue")
        entry = self._heap.pop()
        return entry.priority, entry.value

    def peek(self) -> tuple[P, T]:
        """Return ``(priority, value)`` with the lowest priority without removing it.

        Raises:
            IndexError: If the priority queue is empty.

        Time: O(1).
        """
        if self.is_empty():
            raise IndexError("peek from empty priority queue")
        entry = self._heap.peek()
        return entry.priority, entry.value

    def is_empty(self) -> bool:
        """Return True if the priority queue has no entries. Time: O(1)."""
        return self._heap.is_empty()

    def __len__(self) -> int:
        """Return the number of entries in the priority queue. Time: O(1)."""
        return len(self._heap)
