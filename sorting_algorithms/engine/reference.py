"""Independent reference counters for tests; shares no code with engine/traces.py."""


class _Counted:
    """Wrapper whose comparisons increment a shared counter."""

    __slots__ = ("value", "box")

    def __init__(self, value, box):
        self.value = value
        self.box = box

    def __lt__(self, other):
        self.box[0] += 1
        return self.value < other.value

    def __gt__(self, other):
        self.box[0] += 1
        return self.value > other.value


def _textbook_bubble(items):
    """Textbook bubble sort on wrapped items; returns the sorted list."""
    arr = list(items)
    n = len(arr)
    for i in range(n - 1):
        swapped = False
        for j in range(n - i - 1):
            if arr[j] > arr[j + 1]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
                swapped = True
        if not swapped:
            break
    return arr


def reference_counts(values: list[int]) -> dict:
    """Return independent comparison totals for bubble and quicksort on ``values``.

    Keys: ``bubble`` and ``quick`` (comparison totals only).
    """
    box = [0]
    wrapped = [_Counted(v, box) for v in values]
    _textbook_bubble(wrapped)
    bubble_total = box[0]

    box2 = [0]
    wrapped2 = [_Counted(v, box2) for v in values]
    _lomuto_counted(wrapped2, 0, len(wrapped2) - 1)
    quick_total = box2[0]
    return {"bubble": bubble_total, "quick": quick_total}


def _lomuto_counted(arr, lo, hi):
    """In-place Lomuto quicksort (last element as pivot) on wrapped items.

    Each element of a sub-list is compared with the pivot exactly once, the same rule the
    traced quicksort uses, so the totals must agree. Sorts ``arr`` in place.
    """
    if hi - lo < 1:
        return
    pivot = arr[hi]
    store = lo
    for j in range(lo, hi):
        if arr[j] < pivot:
            arr[store], arr[j] = arr[j], arr[store]
            store += 1
    arr[store], arr[hi] = arr[hi], arr[store]
    _lomuto_counted(arr, lo, store - 1)
    _lomuto_counted(arr, store + 1, hi)


def closed_form_sorted(n: int) -> dict:
    """Closed-form counts on a sorted (or all-equal for bubble) list of length n."""
    return {"bubble": max(n - 1, 0), "quick": n * (n - 1) // 2}
