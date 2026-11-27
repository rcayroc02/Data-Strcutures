from collections import deque

import pytest
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

from algolab.structures.stack_queue import Queue, Stack

# =====================================================================
# Stack
# =====================================================================


def make_stack(*values: int) -> Stack[int]:
    stack: Stack[int] = Stack()
    for value in values:
        stack.push(value)
    return stack


def test_new_stack_is_empty():
    stack: Stack[int] = Stack()

    assert stack.is_empty()
    assert len(stack) == 0
    assert not stack
    assert list(stack) == []


def test_stack_is_lifo():
    stack = make_stack(1, 2, 3)

    assert [stack.pop(), stack.pop(), stack.pop()] == [3, 2, 1]


def test_stack_peek_returns_top_without_removing_it():
    stack = make_stack(1, 2)

    assert stack.peek() == 2
    assert stack.peek() == 2
    assert len(stack) == 2


def test_stack_pop_removes_and_returns_top():
    stack = make_stack(1, 2)

    assert stack.pop() == 2
    assert len(stack) == 1
    assert stack.peek() == 1


def test_stack_pop_on_empty_raises():
    stack: Stack[int] = Stack()

    with pytest.raises(IndexError, match="empty"):
        stack.pop()


def test_stack_peek_on_empty_raises():
    stack: Stack[int] = Stack()

    with pytest.raises(IndexError, match="empty"):
        stack.peek()


def test_failed_pop_does_not_change_the_stack():
    stack: Stack[int] = Stack()

    with pytest.raises(IndexError):
        stack.pop()

    assert len(stack) == 0
    stack.push(1)
    assert stack.pop() == 1


def test_stack_can_be_emptied_and_reused():
    stack = make_stack(1, 2)
    stack.pop()
    stack.pop()

    assert stack.is_empty()

    stack.push(3)
    assert stack.peek() == 3
    assert len(stack) == 1
    assert list(stack) == [3]


def test_stack_size_flags_are_consistent():
    stack: Stack[int] = Stack()
    assert stack.is_empty() and len(stack) == 0 and not stack

    stack.push(1)
    assert not stack.is_empty() and len(stack) == 1 and bool(stack)

    stack.pop()
    assert stack.is_empty() and len(stack) == 0 and not stack


def test_stack_iterates_from_top_to_bottom_without_consuming():
    stack = make_stack(1, 2, 3)

    assert list(stack) == [3, 2, 1]
    assert list(stack) == [3, 2, 1]
    assert len(stack) == 3


def test_stack_stores_none_and_falsy_values():
    stack = Stack[object]()
    for value in (None, 0, "", False):
        stack.push(value)

    assert len(stack) == 4
    assert [stack.pop() for _ in range(4)] == [False, "", 0, None]
    assert stack.is_empty()


def test_stack_works_with_strings():
    stack = Stack[str]()
    stack.push("a")
    stack.push("b")

    assert stack.pop() == "b"
    assert stack.pop() == "a"

def test_stack_repr():
    assert repr(Stack[int]()) == "Stack([])"
    assert repr(make_stack(1, 2, 3)) == "Stack([3, 2, 1])"

# =====================================================================
# Queue
# =====================================================================


def make_queue(*values: int) -> Queue[int]:
    queue: Queue[int] = Queue()
    for value in values:
        queue.enqueue(value)
    return queue


def test_new_queue_is_empty():
    queue: Queue[int] = Queue()

    assert queue.is_empty()
    assert len(queue) == 0
    assert not queue
    assert list(queue) == []


def test_queue_is_fifo():
    queue = make_queue(1, 2, 3)

    assert [queue.dequeue(), queue.dequeue(), queue.dequeue()] == [1, 2, 3]


def test_queue_peek_returns_front_without_removing_it():
    queue = make_queue(1, 2)

    assert queue.peek() == 1
    assert queue.peek() == 1
    assert len(queue) == 2


def test_queue_dequeue_removes_and_returns_front():
    queue = make_queue(1, 2)

    assert queue.dequeue() == 1
    assert len(queue) == 1
    assert queue.peek() == 2


def test_queue_dequeue_on_empty_raises():
    queue: Queue[int] = Queue()

    with pytest.raises(IndexError, match="empty"):
        queue.dequeue()


def test_queue_peek_on_empty_raises():
    queue: Queue[int] = Queue()

    with pytest.raises(IndexError, match="empty"):
        queue.peek()


def test_failed_dequeue_does_not_change_the_queue():
    queue: Queue[int] = Queue()

    with pytest.raises(IndexError):
        queue.dequeue()

    assert len(queue) == 0
    queue.enqueue(1)
    assert queue.dequeue() == 1


def test_queue_can_be_emptied_and_reused():
    queue = make_queue(1, 2)
    queue.dequeue()
    queue.dequeue()

    assert queue.is_empty()

    # Regresión del puntero tail: encolar tras vaciar debe seguir funcionando.
    queue.enqueue(3)
    queue.enqueue(4)
    assert list(queue) == [3, 4]
    assert queue.dequeue() == 3
    assert queue.dequeue() == 4


def test_queue_interleaved_operations_keep_fifo_order():
    queue = make_queue(1, 2)

    assert queue.dequeue() == 1
    queue.enqueue(3)
    assert queue.dequeue() == 2
    queue.enqueue(4)
    assert [queue.dequeue(), queue.dequeue()] == [3, 4]


def test_queue_size_flags_are_consistent():
    queue: Queue[int] = Queue()
    assert queue.is_empty() and len(queue) == 0 and not queue

    queue.enqueue(1)
    assert not queue.is_empty() and len(queue) == 1 and bool(queue)

    queue.dequeue()
    assert queue.is_empty() and len(queue) == 0 and not queue


def test_queue_iterates_from_front_to_back_without_consuming():
    queue = make_queue(1, 2, 3)

    assert list(queue) == [1, 2, 3]
    assert list(queue) == [1, 2, 3]
    assert len(queue) == 3


def test_queue_stores_none_and_falsy_values():
    queue = Queue[object]()
    for value in (None, 0, "", False):
        queue.enqueue(value)

    assert len(queue) == 4
    assert [queue.dequeue() for _ in range(4)] == [None, 0, "", False]
    assert queue.is_empty()


def test_queue_works_with_strings():
    queue = Queue[str]()
    queue.enqueue("a")
    queue.enqueue("b")

    assert queue.dequeue() == "a"
    assert queue.dequeue() == "b"



def test_queue_repr():
    assert repr(Queue[int]()) == "Queue([])"
    assert repr(make_queue(1, 2, 3)) == "Queue([1, 2, 3])"

# =====================================================================
# Comparación aleatoria contra las estructuras estándar (hypothesis)
# =====================================================================


class StackMachine(RuleBasedStateMachine):
    """Aplica operaciones aleatorias a Stack y a una list, y compara."""

    def __init__(self):
        super().__init__()
        self.real: Stack[int] = Stack()
        self.model: list[int] = []

    @rule(value=st.integers(-5, 5))
    def push(self, value):
        self.real.push(value)
        self.model.append(value)

    @rule()
    def pop(self):
        if self.model:
            assert self.real.pop() == self.model.pop()
        else:
            with pytest.raises(IndexError):
                self.real.pop()

    @rule()
    def peek(self):
        if self.model:
            assert self.real.peek() == self.model[-1]
        else:
            with pytest.raises(IndexError):
                self.real.peek()

    @invariant()
    def same_contents_and_size(self):
        # La pila itera del tope al fondo: es el inverso del modelo.
        assert list(self.real) == list(reversed(self.model))
        assert len(self.real) == len(self.model)
        assert self.real.is_empty() == (not self.model)

    


class QueueMachine(RuleBasedStateMachine):
    """Aplica operaciones aleatorias a Queue y a un deque, y compara."""

    def __init__(self):
        super().__init__()
        self.real: Queue[int] = Queue()
        self.model: deque[int] = deque()

    @rule(value=st.integers(-5, 5))
    def enqueue(self, value):
        self.real.enqueue(value)
        self.model.append(value)

    @rule()
    def dequeue(self):
        if self.model:
            assert self.real.dequeue() == self.model.popleft()
        else:
            with pytest.raises(IndexError):
                self.real.dequeue()

    @rule()
    def peek(self):
        if self.model:
            assert self.real.peek() == self.model[0]
        else:
            with pytest.raises(IndexError):
                self.real.peek()

    @invariant()
    def same_contents_and_size(self):
        assert list(self.real) == list(self.model)
        assert len(self.real) == len(self.model)
        assert self.real.is_empty() == (not self.model)

   


TestStackAgainstList = StackMachine.TestCase
TestQueueAgainstDeque = QueueMachine.TestCase
