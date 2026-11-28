import heapq

import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

from algolab.structures.heap import MinHeap, PriorityQueue


def assert_heap_property(heap: MinHeap[int]) -> None:
    data = heap._data
    for i in range(1, len(data)):
        parent = (i - 1) // 2
        assert not (data[i] < data[parent])


class OnlyLt:
    def __init__(self, key: int) -> None:
        self.key = key

    def __lt__(self, other: "OnlyLt") -> bool:
        return self.key < other.key


# =====================================================================
# MinHeap: casos fijos
# =====================================================================


def test_new_heap_is_empty():
    heap = MinHeap[int]()

    assert heap.is_empty()
    assert len(heap) == 0
    assert not heap
    assert list(heap) == []

    with pytest.raises(IndexError, match="empty"):
        heap.peek()
    with pytest.raises(IndexError, match="empty"):
        heap.pop()


def test_push_and_pop_return_ascending_order():
    heap = MinHeap[int]()
    for value in (5, 1, 4, 2, 3):
        heap.push(value)
        assert_heap_property(heap)

    assert [heap.pop() for _ in range(5)] == [1, 2, 3, 4, 5]
    assert heap.is_empty()


def test_peek_returns_min_without_removing():
    heap = MinHeap([3, 1, 2])

    assert heap.peek() == 1
    assert heap.peek() == 1
    assert len(heap) == 3


@pytest.mark.parametrize(
    "values",
    [
        [42],
        [1, 2, 3, 4, 5],
        [5, 4, 3, 2, 1],
        [3, 1, 2, 1, 3, 1],
        [-5, 0, -10, 4, -5, 2],
    ],
)
def test_heap_handles_edge_distributions(values):
    heap = MinHeap(values)
    assert_heap_property(heap)
    assert [heap.pop() for _ in range(len(values))] == sorted(values)


def test_heap_works_with_strings():
    heap = MinHeap(["pear", "apple", "banana"])

    assert [heap.pop() for _ in range(3)] == ["apple", "banana", "pear"]


def test_constructor_does_not_mutate_input_list():
    original = [4, 1, 3, 2]
    snapshot = list(original)

    heap = MinHeap(original)
    heap.pop()
    heap.push(0)

    assert original == snapshot


def test_failed_pop_does_not_change_state():
    heap = MinHeap[int]()

    with pytest.raises(IndexError, match="empty"):
        heap.pop()

    assert len(heap) == 0
    heap.push(7)
    assert heap.pop() == 7


def test_heap_iter_and_repr():
    heap = MinHeap([3, 1, 2])

    assert sorted(heap) == [1, 2, 3]
    assert repr(heap).startswith("MinHeap(")


def test_works_with_classes_that_only_define_lt():
    heap = MinHeap[OnlyLt]()
    for key in (3, 1, 2):
        heap.push(OnlyLt(key))

    assert [heap.pop().key for _ in range(3)] == [1, 2, 3]


def test_constructor_works_with_classes_that_only_define_lt():
    heap = MinHeap([OnlyLt(3), OnlyLt(1), OnlyLt(2), OnlyLt(0)])

    assert [heap.pop().key for _ in range(4)] == [0, 1, 2, 3]


# =====================================================================
# MinHeap: propiedades y máquina de estados
# =====================================================================


@given(st.lists(st.integers()))
def test_push_all_then_pop_all_is_sorted(items):
    heap = MinHeap[int]()
    for item in items:
        heap.push(item)
    assert_heap_property(heap)
    assert [heap.pop() for _ in range(len(items))] == sorted(items)


@given(st.lists(st.integers()))
def test_constructor_builds_a_valid_heap(items):
    heap = MinHeap(items)
    assert_heap_property(heap)
    assert len(heap) == len(items)
    assert [heap.pop() for _ in range(len(items))] == sorted(items)


class HeapMachine(RuleBasedStateMachine):
    def __init__(self):
        super().__init__()
        self.real = MinHeap[int]()
        self.model: list[int] = []

    @rule(value=st.integers(-5, 5))
    def push(self, value):
        self.real.push(value)
        heapq.heappush(self.model, value)

    @rule()
    def pop(self):
        if self.model:
            assert self.real.pop() == heapq.heappop(self.model)
        else:
            with pytest.raises(IndexError):
                self.real.pop()

    @rule()
    def peek(self):
        if self.model:
            assert self.real.peek() == self.model[0]
        else:
            with pytest.raises(IndexError):
                self.real.peek()

    @invariant()
    def valid_heap_and_same_size(self):
        assert_heap_property(self.real)
        assert len(self.real) == len(self.model)


TestHeapAgainstHeapq = HeapMachine.TestCase


# =====================================================================
# PriorityQueue
# =====================================================================


def test_new_priority_queue_is_empty():
    queue = PriorityQueue[int, str]()

    assert queue.is_empty()
    assert len(queue) == 0
    assert not queue

    with pytest.raises(IndexError, match="empty"):
        queue.peek()
    with pytest.raises(IndexError, match="empty"):
        queue.pop()


def test_priority_queue_orders_by_lowest_priority_first():
    queue = PriorityQueue[int, str]()
    queue.push(3, "low")
    queue.push(1, "high")
    queue.push(2, "mid")

    assert queue.peek() == (1, "high")
    assert len(queue) == 3
    assert [queue.pop() for _ in range(3)] == [(1, "high"), (2, "mid"), (3, "low")]
    assert queue.is_empty()


def test_equal_priorities_come_out_in_insertion_order_without_comparing_values():
    queue = PriorityQueue[int, dict]()
    queue.push(1, {"name": "first"})
    queue.push(1, {"name": "second"})
    queue.push(0, {"name": "urgent"})

    names = [queue.pop()[1]["name"] for _ in range(3)]
    assert names == ["urgent", "first", "second"]


def test_priority_queue_works_with_only_lt_priorities():
    queue = PriorityQueue[OnlyLt, str]()
    queue.push(OnlyLt(2), "b1")
    queue.push(OnlyLt(1), "a")
    queue.push(OnlyLt(2), "b2")

    assert [queue.pop()[1] for _ in range(3)] == ["a", "b1", "b2"]


@given(st.lists(st.integers(0, 3)))
def test_priority_queue_orders_by_priority_then_insertion(priorities):
    queue = PriorityQueue[int, int]()
    for order, priority in enumerate(priorities):
        queue.push(priority, order)

    popped = [queue.pop() for _ in priorities]
    # sorted() es estable: los empates conservan el orden de inserción.
    expected = sorted(
        ((priority, order) for order, priority in enumerate(priorities)),
        key=lambda pair: pair[0],
    )
    assert popped == expected


class PriorityQueueMachine(RuleBasedStateMachine):
    def __init__(self):
        super().__init__()
        self.real = PriorityQueue[int, int]()
        self.model: list[tuple[int, int]] = []  # (prioridad, orden de inserción)
        self.counter = 0

    @rule(priority=st.integers(0, 3))
    def push(self, priority):
        self.real.push(priority, self.counter)
        self.model.append((priority, self.counter))
        self.counter += 1

    @rule()
    def pop(self):
        if self.model:
            expected = min(self.model)
            self.model.remove(expected)
            assert self.real.pop() == expected
        else:
            with pytest.raises(IndexError):
                self.real.pop()

    @invariant()
    def same_size(self):
        assert len(self.real) == len(self.model)


TestPriorityQueueAgainstModel = PriorityQueueMachine.TestCase
