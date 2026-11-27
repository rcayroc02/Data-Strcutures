from collections.abc import Iterator

from algolab.structures.linked_list import LinkedList


class Stack[T]:
    """LIFO stack backed by a linked list.

    The top of the stack is the head of the list, so every operation
    is O(1).

    Complexity:
        push, pop, peek, is_empty, len: O(1).
        Iteration: O(n), from the top of the stack to the bottom.
    """

    def __init__(self) -> None:
        self._items: LinkedList[T] = LinkedList()

    def push(self, value: T) -> None:
        """Place value on top of the stack. Time: O(1)."""
        self._items.prepend(value)

    def pop(self) -> T:
        """Remove and return the top element.

        Raises:
            IndexError: If the stack is empty.

        Time: O(1).
        """
        if self.is_empty():
            raise IndexError("pop from empty stack")
        return self._items.pop_front()

    def peek(self) -> T:
        """Return the top element without removing it.

        Raises:
            IndexError: If the stack is empty.

        Time: O(1).
        """
        if self.is_empty():
            raise IndexError("peek from empty stack")
        return next(iter(self._items))

    def is_empty(self) -> bool:
        """Return True if the stack has no elements. Time: O(1)."""
        return len(self._items) == 0

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[T]:
        """Iterate from the top of the stack to the bottom, without consuming it."""
        return iter(self._items)

    def __repr__(self) -> str:
        return f"Stack({list(self)!r})"
        


class Queue[T]:
    """FIFO queue backed by a linked list.

    Elements enter at the tail and leave from the head. Thanks to the
    list's tail pointer, both operations are O(1). A plain Python list
    would need O(n) for `pop(0)`, because it shifts every other element.

    Complexity:
        enqueue, dequeue, peek, is_empty, len: O(1).
        Iteration: O(n), from the front of the queue to the back.
    """

    def __init__(self) -> None:
        self._items: LinkedList[T] = LinkedList()

    def enqueue(self, value: T) -> None:
        """Add value at the back of the queue. Time: O(1)."""
        self._items.append(value)

    def dequeue(self) -> T:
        """Remove and return the element at the front.

        Raises:
            IndexError: If the queue is empty.

        Time: O(1).
        """
        if self.is_empty():
            raise IndexError("dequeue from empty queue")
        return self._items.pop_front()

    def peek(self) -> T:
        """Return the element at the front without removing it.

        Raises:
            IndexError: If the queue is empty.

        Time: O(1).
        """
        if self.is_empty():
            raise IndexError("peek from empty queue")
        return next(iter(self._items))

    def is_empty(self) -> bool:
        """Return True if the queue has no elements. Time: O(1)."""
        return len(self._items) == 0

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[T]:
        """Iterate from the front of the queue to the back, without consuming it."""
        return iter(self._items)

    def __repr__(self) -> str:
        return f"Queue({list(self)!r})"