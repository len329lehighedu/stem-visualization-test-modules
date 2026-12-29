"""Instrumented bubble sort and Lomuto quicksort that record one step per element comparison.

Counting rules (fixed): only element-vs-element comparisons count. Bubble sort pass i
compares adjacent pairs over a shrinking range and stops after a pass with no swaps.
Quicksort uses the last element as pivot (Lomuto), compares every other element of a
sub-list to the pivot once, and processes sub-lists of length >= 2 with an explicit stack.
"""


def trace_bubble(values: list[int]) -> list[dict]:
    """Trace bubble sort on a copy of ``values``.

    Each record holds: ``pair`` (indices compared, or None for the initial record),
    ``swapped`` (bool), ``count`` (cumulative comparisons), ``state`` (list after the step).
    The last record has the fully sorted list and the total count.
    """
    arr = list(values)
    n = len(arr)
    count = 0
    records = [{"pair": None, "swapped": False, "count": 0, "state": list(arr)}]
    for i in range(n - 1):
        swapped_any = False
        for j in range(n - i - 1):
            count += 1
            swap = arr[j] > arr[j + 1]
            if swap:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
                swapped_any = True
            records.append({"pair": (j, j + 1), "swapped": swap, "count": count, "state": list(arr)})
        if not swapped_any:
            break
    return records


def trace_quicksort(values: list[int]) -> list[dict]:
    """Trace Lomuto quicksort (last element as pivot) on a copy of ``values``.

    Each record holds: ``pivot`` (index of pivot in the current partition), ``pair``
    (index compared to pivot, or None), ``swapped`` (bool), ``bounds`` (lo, hi inclusive
    of the sub-list being partitioned), ``count`` (cumulative comparisons), ``state``.
    The last record carries the sorted list and total count.
    """
    arr = list(values)
    count = 0
    records = [{"pivot": None, "pair": None, "swapped": False, "bounds": None,
                "count": 0, "state": list(arr)}]
    stack = [(0, len(arr) - 1)] if len(arr) >= 2 else []
    while stack:
        lo, hi = stack.pop()
        if hi - lo < 1:
            continue
        pivot_idx = hi
        pivot = arr[hi]
        store = lo
        for j in range(lo, hi):
            count += 1
            swap = arr[j] < pivot
            if swap:
                arr[store], arr[j] = arr[j], arr[store]
                store += 1
            records.append({"pivot": pivot_idx, "pair": (j, pivot_idx), "swapped": swap,
                            "bounds": (lo, hi), "count": count, "state": list(arr)})
        arr[store], arr[hi] = arr[hi], arr[store]
        records.append({"pivot": store, "pair": None, "swapped": True,
                        "bounds": (lo, hi), "count": count, "state": list(arr)})
        # Push right first so the left sub-list is processed first.
        if store + 1 < hi:
            stack.append((store + 1, hi))
        if lo < store - 1:
            stack.append((lo, store - 1))
        if store - 1 >= lo + 1 or store + 1 <= hi - 1:
            pass
    return records
