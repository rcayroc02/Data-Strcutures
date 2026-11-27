import pytest
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

from algolab.structures.linked_list import LinkedList


def make(*values: int) -> LinkedList[int]:
    return LinkedList(values)


def test_new_list_is_empty():
    lst = LinkedList[int]()
    assert len(lst) == 0
    assert not lst
    assert list(lst) == []
    assert lst.find(1) == -1


def test_append_and_prepend_keep_order():
    lst = make(2)
    lst.append(3)
    lst.prepend(1)
    assert list(lst) == [1, 2, 3]


@pytest.mark.parametrize(
    ("index", "expected"),
    [(0, [9, 1, 2, 3]), (2, [1, 2, 9, 3]), (3, [1, 2, 3, 9])],
)
def test_insert_at_valid_positions(index, expected):
    lst = make(1, 2, 3)
    lst.insert(index, 9)
    assert list(lst) == expected


@pytest.mark.parametrize("index", [-1, 4])
def test_insert_out_of_range_raises_and_changes_nothing(index):
    lst = make(1, 2, 3)
    with pytest.raises(IndexError):
        lst.insert(index, 9)
    assert list(lst) == [1, 2, 3]
    assert len(lst) == 3


def test_remove_missing_value_raises_and_keeps_size():
    lst = make(1, 2)
    with pytest.raises(ValueError):
        lst.remove(99)
    assert len(lst) == 2


def test_remove_only_removes_first_occurrence():
    lst = make(1, 2, 1)
    lst.remove(1)
    assert list(lst) == [2, 1]


# ---------- Regresiones del puntero tail ----------


def test_append_after_removing_tail_goes_to_the_new_end():
    lst = make(1, 2, 3)
    lst.remove(3)
    lst.append(4)
    assert list(lst) == [1, 2, 4]


def test_append_after_emptying_with_remove():
    lst = make(1)
    lst.remove(1)
    lst.append(2)
    assert list(lst) == [2]
    assert len(lst) == 1


def test_append_after_emptying_with_pop_front():
    lst = make(1)
    assert lst.pop_front() == 1
    lst.append(2)
    assert list(lst) == [2]


def test_pop_front_on_empty_raises():
    with pytest.raises(IndexError):
        LinkedList[int]().pop_front()


def test_reverse():
    lst = make(1, 2, 3)
    lst.reverse()
    assert list(lst) == [3, 2, 1]


@pytest.mark.parametrize("values", [(), (1,)])
def test_reverse_trivial_lists(values):
    lst = make(*values)
    lst.reverse()
    assert list(lst) == list(values)


def test_reverse_then_append_goes_to_the_new_end():
    lst = make(1, 2, 3)
    lst.reverse()
    lst.append(0)
    assert list(lst) == [3, 2, 1, 0]


def test_can_store_none_and_falsy_values():
    lst = LinkedList([None, 0, ""])
    assert lst.find(None) == 0
    assert 0 in lst
    assert "" in lst
    assert len(lst) == 3


def test_repr():
    assert repr(make(1, 2, 3)) == "LinkedList([1, 2, 3])"


class LinkedListMachine(RuleBasedStateMachine):
    def __init__(self):
        super().__init__()
        self.real = LinkedList[int]()
        self.model: list[int] = []

    @rule(value=st.integers(-5, 5))
    def append(self, value):
        self.real.append(value)
        self.model.append(value)

    @rule(value=st.integers(-5, 5))
    def prepend(self, value):
        self.real.prepend(value)
        self.model.insert(0, value)

    @rule(index=st.integers(-1, 8), value=st.integers(-5, 5))
    def insert(self, index, value):
        if 0 <= index <= len(self.model):
            self.real.insert(index, value)
            self.model.insert(index, value)
        else:
            with pytest.raises(IndexError):
                self.real.insert(index, value)

    @rule(value=st.integers(-5, 5))
    def remove(self, value):
        if value in self.model:
            self.real.remove(value)
            self.model.remove(value)
        else:
            with pytest.raises(ValueError):
                self.real.remove(value)

    @rule()
    def pop_front(self):
        if self.model:
            assert self.real.pop_front() == self.model.pop(0)
        else:
            with pytest.raises(IndexError):
                self.real.pop_front()

    @rule()
    def reverse(self):
        self.real.reverse()
        self.model.reverse()

    @invariant()
    def same_contents_and_size(self):
        assert list(self.real) == self.model
        assert len(self.real) == len(self.model)


TestLinkedListAgainstList = LinkedListMachine.TestCase
