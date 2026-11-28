"""Singly linked list with head and tail pointers."""

from collections.abc import Iterable, Iterator


class _Node[T]:
    """A single node of the list."""

    __slots__ = ("next_node", "value")

    def __init__(self, value: T, next_node: "_Node[T] | None" = None) -> None:
        self.value = value
        self.next_node = next_node


class LinkedList[T]:
    """Singly linked list with head and tail pointers.

    Complexity:
        prepend, append, pop_front, len: O(1).
        insert, remove, find, reverse, iteration: O(n).
    """

    def __init__(self, items: Iterable[T] = ()) -> None:
        """Create a list holding items in the same order.

        Args:
            items: Initial values. Defaults to an empty list.

        Time: O(n).
        """
        self._head: _Node[T] | None = None
        self._tail: _Node[T] | None = None
        self._size = 0
        for item in items:
            self.append(item)

    def prepend(self, value: T) -> None:
        """Add value at the beginning. Time: O(1)."""
        node = _Node(value, self._head)
        self._head = node
        if self._tail is None:
            self._tail = node
        self._size += 1

    def append(self, value: T) -> None:
        """Add value at the end. Time: O(1)."""
        node = _Node(value)
        if self._tail is None:
            self._head = self._tail = node
        else:
            self._tail.next_node = node
            self._tail = node
        self._size += 1

    def pop_front(self) -> T:
        """Remove and return the first value.

        Raises:
            IndexError: If the list is empty.

        Time: O(1).
        """
        if self._head is None:
            raise IndexError("pop from empty list")
        value = self._head.value
        self._head = self._head.next_node
        self._size -= 1
        if self._head is None:
            self._tail = None
        return value

    def insert(self, index: int, value: T) -> None:
        """Insert value so that it ends up at the given index.

        Args:
            index: Position from 0 to len(self), both inclusive.
            value: Value to insert.

        Raises:
            IndexError: If index is out of range. Negative indices are not supported.

        Time: O(n); O(1) at either end.
        """
        if index < 0 or index > self._size:
            raise IndexError(f"index {index} out of range")
        if index == 0:
            self.prepend(value)
            return
        if index == self._size:
            self.append(value)
            return

        prev = self._head
        for _ in range(index - 1):
            assert prev is not None
            prev = prev.next_node
        assert prev is not None
        prev.next_node = _Node(value, prev.next_node)
        self._size += 1

    def remove(self, value: T) -> None:
        """Remove the first occurrence of value.

        Raises:
            ValueError: If value is not in the list.

        Time: O(n).
        """
        prev: _Node[T] | None = None
        curr = self._head
        while curr is not None:
            if curr.value == value:
                if prev is None:
                    self._head = curr.next_node
                else:
                    prev.next_node = curr.next_node
                if curr is self._tail:
                    self._tail = prev
                self._size -= 1
                return
            prev = curr
            curr = curr.next_node
        raise ValueError(f"{value!r} not in list")

    def find(self, value: T) -> int:
        """Return the index of the first occurrence of value, or -1. Time: O(n)."""
        for index, item in enumerate(self):
            if item == value:
                return index
        return -1

    def reverse(self) -> None:
        """Reverse the list in place. Time: O(n)."""
        self._tail = self._head
        prev: _Node[T] | None = None
        curr = self._head
        while curr is not None:
            next_node = curr.next_node
            curr.next_node = prev
            prev = curr
            curr = next_node
        self._head = prev

    def __iter__(self) -> Iterator[T]:
        """Yield values from head to tail. Time: O(n) to iterate."""
        node = self._head
        while node is not None:
            yield node.value
            node = node.next_node

    def __len__(self) -> int:
        """Return the number of values in the list. Time: O(1)."""
        return self._size

    def __repr__(self) -> str:
        """Return the values in order, e.g. ``LinkedList([1, 2])``. Time: O(n)."""
        return f"LinkedList({list(self)!r})"
