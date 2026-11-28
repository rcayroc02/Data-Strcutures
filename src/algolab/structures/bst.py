"""Unbalanced binary search tree with iterative operations and traversals."""

from collections.abc import Iterable, Iterator

from algolab._types import Comparable
from algolab.structures.stack_queue import Queue, Stack


class _Node[T]:
    """A node of the tree."""

    __slots__ = ("left", "right", "value")

    def __init__(self, value: T) -> None:
        self.value = value
        self.left: _Node[T] | None = None
        self.right: _Node[T] | None = None


class BinarySearchTree[T: Comparable]:
    """Binary search tree without duplicates.

    Every method is iterative, so the tree works even when it degenerates
    into a chain (for example, after inserting sorted values) and a
    recursive version would hit Python's recursion limit.

    Only `<` is used to compare values: two values are considered equal
    when neither is smaller than the other.

    Do not modify the tree while iterating over it.

    Complexity (h is the height of the tree):
        insert, delete, contains, min, max, search_path: O(h).
        Traversals, height, edges, len of the output: O(n).
        len(tree) and is-empty checks: O(1).
        h is O(log n) for well-shaped trees and O(n) in the worst case
        (for example, after inserting sorted values).
    """

    def __init__(self, items: Iterable[T] = ()) -> None:
        """Create a tree, inserting items in order (duplicates are skipped).

        Args:
            items: Initial values. Defaults to an empty tree.

        Time: O(n * h) for n items.
        """
        self._root: _Node[T] | None = None
        self._size = 0
        for item in items:
            self.insert(item)

    # ------------------------------------------------------------------
    # Insertion, lookup and deletion
    # ------------------------------------------------------------------

    def insert(self, value: T) -> bool:
        """Add value. Return True if added, False if it was already present.

        Time: O(h).
        """
        if self._root is None:
            self._root = _Node(value)
            self._size += 1
            return True
        node = self._root
        while True:
            if value < node.value:
                if node.left is None:
                    node.left = _Node(value)
                    break
                node = node.left
            elif node.value < value:
                if node.right is None:
                    node.right = _Node(value)
                    break
                node = node.right
            else:
                return False
        self._size += 1
        return True

    def _find(self, value: T) -> _Node[T] | None:
        """Return the node holding value, or None. Time: O(h)."""
        node = self._root
        while node is not None:
            if value < node.value:
                node = node.left
            elif node.value < value:
                node = node.right
            else:
                return node
        return None

    def __contains__(self, value: T) -> bool:
        """Return True if value is in the tree. Time: O(h)."""
        return self._find(value) is not None

    def delete(self, value: T) -> None:
        """Remove value from the tree.

        A node with two children takes the value of its in-order successor
        (the minimum of its right subtree), and the successor node is removed.

        Raises:
            KeyError: If value is not in the tree. The tree is left untouched.

        Time: O(h).
        """
        parent: _Node[T] | None = None
        node = self._root
        while node is not None:
            if value < node.value:
                parent, node = node, node.left
            elif node.value < value:
                parent, node = node, node.right
            else:
                break
        if node is None:
            raise KeyError(value)

        if node.left is not None and node.right is not None:
            successor_parent = node
            successor = node.right
            while successor.left is not None:
                successor_parent = successor
                successor = successor.left
            node.value = successor.value
            # The successor has no left child: its right child takes its place.
            self._replace_child(successor_parent, successor, successor.right)
        else:
            child = node.left if node.left is not None else node.right
            self._replace_child(parent, node, child)
        self._size -= 1

    def _replace_child(self, parent: _Node[T] | None, old: _Node[T], new: _Node[T] | None) -> None:
        """Make `new` take the place of `old` under `parent` (or as the root)."""
        if parent is None:
            self._root = new
        elif parent.left is old:
            parent.left = new
        else:
            parent.right = new

    # ------------------------------------------------------------------
    # Shape and extremes
    # ------------------------------------------------------------------

    def min(self) -> T:
        """Return the smallest value.

        Raises:
            IndexError: If the tree is empty.

        Time: O(h).
        """
        if self._root is None:
            raise IndexError("min from empty tree")
        node = self._root
        while node.left is not None:
            node = node.left
        return node.value

    def max(self) -> T:
        """Return the largest value.

        Raises:
            IndexError: If the tree is empty.

        Time: O(h).
        """
        if self._root is None:
            raise IndexError("max from empty tree")
        node = self._root
        while node.right is not None:
            node = node.right
        return node.value

    def height(self) -> int:
        """Return the number of levels (empty tree: 0, single node: 1).

        Time: O(n). Space: O(w), where w is the maximum width of the tree.
        """
        if self._root is None:
            return 0
        levels = 0
        queue: Queue[_Node[T]] = Queue()
        queue.enqueue(self._root)
        while not queue.is_empty():
            levels += 1
            for _ in range(len(queue)):
                node = queue.dequeue()
                if node.left is not None:
                    queue.enqueue(node.left)
                if node.right is not None:
                    queue.enqueue(node.right)
        return levels

    def __len__(self) -> int:
        """Return the number of values in the tree. Time: O(1)."""
        return self._size

    # ------------------------------------------------------------------
    # Traversals
    # ------------------------------------------------------------------

    def inorder(self) -> Iterator[T]:
        """Yield values in ascending order (left, root, right).

        Time: O(n). Space: O(h) for the explicit stack.
        """
        stack: Stack[_Node[T]] = Stack()
        node = self._root
        while node is not None or not stack.is_empty():
            while node is not None:
                stack.push(node)
                node = node.left
            node = stack.pop()
            yield node.value
            node = node.right

    def preorder(self) -> Iterator[T]:
        """Yield values root first (root, left, right).

        Time: O(n). Space: O(h) for the explicit stack.
        """
        if self._root is None:
            return
        stack: Stack[_Node[T]] = Stack()
        stack.push(self._root)
        while not stack.is_empty():
            node = stack.pop()
            yield node.value
            # Push the right child first so the left one comes out first.
            if node.right is not None:
                stack.push(node.right)
            if node.left is not None:
                stack.push(node.left)

    def postorder(self) -> Iterator[T]:
        """Yield values root last (left, right, root).

        A node is visited only after its right subtree has been completed,
        which is tracked with the last node that was visited.

        Time: O(n). Space: O(h) for the explicit stack.
        """
        stack: Stack[_Node[T]] = Stack()
        node = self._root
        last: _Node[T] | None = None
        while node is not None or not stack.is_empty():
            while node is not None:
                stack.push(node)
                node = node.left
            top = stack.peek()
            if top.right is not None and top.right is not last:
                node = top.right
            else:
                yield top.value
                last = stack.pop()
                node = None

    def level_order(self) -> Iterator[T]:
        """Yield values level by level, left to right (breadth-first).

        Time: O(n). Space: O(w), where w is the maximum width of the tree.
        """
        if self._root is None:
            return
        queue: Queue[_Node[T]] = Queue()
        queue.enqueue(self._root)
        while not queue.is_empty():
            node = queue.dequeue()
            yield node.value
            if node.left is not None:
                queue.enqueue(node.left)
            if node.right is not None:
                queue.enqueue(node.right)

    def __iter__(self) -> Iterator[T]:
        """Iterate in ascending order (same as `inorder`)."""
        return self.inorder()

    # ------------------------------------------------------------------
    # Helpers for the visualizer
    # ------------------------------------------------------------------

    def search_path(self, value: T) -> list[T]:
        """Return the values visited while searching for value, from the root.

        If value is in the tree, it is the last element. Otherwise the last
        element is the node where the search left the tree. An empty tree
        gives an empty list.

        Time: O(h).
        """
        path: list[T] = []
        node = self._root
        while node is not None:
            path.append(node.value)
            if value < node.value:
                node = node.left
            elif node.value < value:
                node = node.right
            else:
                break
        return path

    def edges(self) -> Iterator[tuple[T, T]]:
        """Yield (parent, child) value pairs in level order, left child first.

        Time: O(n).
        """
        if self._root is None:
            return
        queue: Queue[_Node[T]] = Queue()
        queue.enqueue(self._root)
        while not queue.is_empty():
            node = queue.dequeue()
            if node.left is not None:
                yield (node.value, node.left.value)
                queue.enqueue(node.left)
            if node.right is not None:
                yield (node.value, node.right.value)
                queue.enqueue(node.right)

    def __repr__(self) -> str:
        """Return the values in ascending order, e.g. ``BinarySearchTree([1, 2])``. Time: O(n)."""
        return f"BinarySearchTree({list(self)!r})"
