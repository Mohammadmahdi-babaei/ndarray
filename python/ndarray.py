import random
import time


class NDArray:
    """
    N-dimensional array backed by a single contiguous 1D list.
    Uses precomputed strides for Theta(N) assign and read access.

    Supports both row-major (C-order, default) and column-major (Fortran-order)
    memory layouts.

    Note:
        default_value is stored by reference across all cells ([default_value] * size).
        Use immutable defaults (e.g., 0, 0.0, None, "") to avoid shared mutable state.
    """

    VALID_LAYOUTS = ("row_major", "column_major")

    def __init__(self, shape, default_value=0, layout="row_major"):
        self._shape = self._validate_shape(shape)
        if layout not in self.VALID_LAYOUTS:
            raise ValueError(
                f"Invalid layout '{layout}'. Expected one of {self.VALID_LAYOUTS}."
            )
        self._layout = layout
        self._strides = self._compute_strides(self._shape, self._layout)

        total_size = 1
        for dim in self._shape:
            total_size *= dim
        self._size = total_size
        self._data = [default_value] * self._size

    @staticmethod
    def _validate_shape(shape):
        if not isinstance(shape, (list, tuple)) or len(shape) == 0:
            raise ValueError("Shape must be a non-empty list or tuple of positive integers.")

        validated = []
        for dim in shape:
            if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
                raise ValueError(
                    f"Each dimension must be a positive integer; got {dim!r}."
                )
            validated.append(dim)
        return tuple(validated)

    @staticmethod
    def _compute_strides(shape, layout):
        n = len(shape)
        strides = [1] * n
        if layout == "row_major":
            # S_k = prod_{j=k+1}^{N-1} d_j
            for k in range(n - 2, -1, -1):
                strides[k] = strides[k + 1] * shape[k + 1]
        else:
            # S_k = prod_{j=0}^{k-1} d_j
            for k in range(1, n):
                strides[k] = strides[k - 1] * shape[k - 1]
        return tuple(strides)

    @property
    def shape(self):
        return self._shape

    @property
    def strides(self):
        return self._strides

    @property
    def ndim(self):
        return len(self._shape)

    @property
    def size(self):
        return self._size

    @property
    def layout(self):
        return self._layout

    def _validate_indices(self, indices):
        if not isinstance(indices, (list, tuple)):
            raise TypeError("Indices must be a list or tuple of integers.")
        if len(indices) != len(self._shape):
            raise IndexError(
                f"Expected {len(self._shape)} indices for {len(self._shape)}D array, "
                f"got {len(indices)}."
            )
        for axis, (idx, dim) in enumerate(zip(indices, self._shape)):
            if isinstance(idx, bool) or not isinstance(idx, int):
                raise TypeError(
                    f"Index at axis {axis} must be an integer; got {idx!r}."
                )
            if idx < 0 or idx >= dim:
                raise IndexError(
                    f"Index {idx} is out of bounds for axis {axis} with size {dim}."
                )

    def flat_index(self, indices):
        """
        Map an N-dimensional coordinate to a 1D offset using precomputed strides.
        Time: Theta(N), Auxiliary Space: Theta(1).
        """
        self._validate_indices(indices)
        offset = 0
        for idx, stride in zip(indices, self._strides):
            offset += idx * stride
        return offset

    def flat_index_naive(self, indices):
        """
        Naive index mapping that recomputes dimension products on every call.
        Included as a Theta(N^2) baseline for benchmarking against precomputed strides.
        """
        self._validate_indices(indices)
        n = len(self._shape)
        offset = 0
        if self._layout == "row_major":
            for k in range(n):
                product = 1
                for j in range(k + 1, n):
                    product *= self._shape[j]
                offset += indices[k] * product
        else:
            for k in range(n):
                product = 1
                for j in range(k):
                    product *= self._shape[j]
                offset += indices[k] * product
        return offset

    def assign(self, indices, value):
        """
        Assign a value to the cell at the given N-dimensional indices.
        Time: Theta(N), Auxiliary Space: Theta(1).
        """
        offset = self.flat_index(indices)
        self._data[offset] = value

    def read(self, indices):
        """
        Read and return the value stored at the given N-dimensional indices.
        Time: Theta(N), Auxiliary Space: Theta(1).
        """
        offset = self.flat_index(indices)
        return self._data[offset]

    def __repr__(self):
        return (
            f"NDArray(shape={self._shape}, strides={self._strides}, "
            f"size={self._size}, layout='{self._layout}')"
        )


def run_tests():
    """Verify correctness across 1D-6D arrays, both layouts, randomized cycles, and edge cases."""
    print("=== Correctness Verification ===")

    # 1. 1D array basic assign, read, and default value
    a1 = NDArray((5,), default_value=0)
    a1.assign((0,), 11)
    a1.assign((4,), 99)
    ok = (a1.read((0,)) == 11 and a1.read((2,)) == 0 and a1.read((4,)) == 99)
    print(f"[{'PASS' if ok else 'FAIL'}] 1D Array (5,): assign, read, and default value")

    # 2. 2D Row-Major vs. Column-Major flat offsets
    a2_row = NDArray((3, 4), layout="row_major")
    a2_col = NDArray((3, 4), layout="column_major")
    ok_row = all(a2_row.flat_index((r, c)) == r * 4 + c for r in range(3) for c in range(4))
    ok_col = all(a2_col.flat_index((r, c)) == c * 3 + r for r in range(3) for c in range(4))
    print(
        f"[{'PASS' if (ok_row and ok_col) else 'FAIL'}] "
        f"2D Array (3, 4): row-major & column-major offset formulas"
    )

    # 3. 3D array full fill, read, and overwrite isolation
    a3 = NDArray((2, 3, 4))
    for i in range(2):
        for j in range(3):
            for k in range(4):
                a3.assign((i, j, k), i * 100 + j * 10 + k)
    a3.assign((1, 2, 3), -777)
    ok = True
    for i in range(2):
        for j in range(3):
            for k in range(4):
                expected = -777 if (i, j, k) == (1, 2, 3) else (i * 100 + j * 10 + k)
                if a3.read((i, j, k)) != expected:
                    ok = False
    print(f"[{'PASS' if ok else 'FAIL'}] 3D Array (2, 3, 4): full write/read & overwrite isolation")

    # 4. 4D bijectivity check (all M coordinates map uniquely to 0..M-1 in both layouts)
    ok_bij = True
    for layout in ("row_major", "column_major"):
        a4 = NDArray((2, 3, 2, 3), layout=layout)
        seen_offsets = set()
        for i0 in range(2):
            for i1 in range(3):
                for i2 in range(2):
                    for i3 in range(3):
                        coord = (i0, i1, i2, i3)
                        off = a4.flat_index(coord)
                        seen_offsets.add(off)
                        if off != a4.flat_index_naive(coord):
                            ok_bij = False
        if seen_offsets != set(range(a4.size)):
            ok_bij = False
    print(f"[{'PASS' if ok_bij else 'FAIL'}] 4D Array (2, 3, 2, 3): bijectivity & stride vs naive (both layouts)")

    # 5. Singleton dimension & None value support
    a_single = NDArray((3, 1, 4), default_value=None)
    a_single.assign((2, 0, 3), 55)
    ok_single = (
        a_single.size == 12
        and a_single.read((0, 0, 0)) is None
        and a_single.read((2, 0, 3)) == 55
    )
    a_single.assign((2, 0, 3), None)
    ok_single = ok_single and (a_single.read((2, 0, 3)) is None)
    print(f"[{'PASS' if ok_single else 'FAIL'}] Singleton Dimension (3, 1, 4) & None storage")

    # 6. Randomized cross-check against dict ground truth (600 cycles = 1,200 assign/read accesses)
    rng = random.Random(42)
    shapes = [(7,), (4, 5), (3, 4, 3), (2, 3, 2, 4), (2, 2, 3, 2, 2), (2, 2, 2, 2, 2, 2)]
    cycles = 0
    mismatches = 0
    for shape in shapes:
        for layout in ("row_major", "column_major"):
            arr = NDArray(shape, default_value=0, layout=layout)
            truth = {}
            for _ in range(50):
                coord = tuple(rng.randrange(d) for d in shape)
                val = rng.randint(-1000, 1000)
                if arr.flat_index(coord) != arr.flat_index_naive(coord):
                    mismatches += 1
                arr.assign(coord, val)
                truth[coord] = val
                cycles += 1

                probe = tuple(rng.randrange(d) for d in shape)
                if arr.read(probe) != truth.get(probe, 0):
                    mismatches += 1
            for coord, expected in truth.items():
                if arr.read(coord) != expected:
                    mismatches += 1
    print(
        f"[{'PASS' if mismatches == 0 else 'FAIL'}] "
        f"Random cross-check vs dict: {cycles} cycles ({cycles * 2} assign/read accesses, 1D-6D), {mismatches} mismatches"
    )

    # 7. Invalid construction & access edge cases
    invalid_shapes = [
        ("Empty Shape", []),
        ("Zero Dimension", (3, 0, 2)),
        ("Negative Dimension", (3, -2)),
        ("Boolean Dimension", (3, True)),
        ("Float Dimension", (3, 2.5)),
    ]
    for name, shp in invalid_shapes:
        try:
            NDArray(shp)
            print(f"[FAIL] {name}: expected ValueError")
        except ValueError:
            print(f"[PASS] {name}: raised ValueError as expected")

    try:
        NDArray((2, 2), layout="diagonal")
        print("[FAIL] Invalid Layout: expected ValueError")
    except ValueError:
        print("[PASS] Invalid Layout: raised ValueError as expected")

    sample = NDArray((3, 4, 5))
    invalid_accesses = [
        ("Too Few Indices", (1, 2), IndexError),
        ("Too Many Indices", (1, 2, 3, 0), IndexError),
        ("Negative Index", (-1, 0, 0), IndexError),
        ("Out-of-Bounds Index", (0, 4, 0), IndexError),
        ("Boolean Index", (0, True, 0), TypeError),
        ("Float Index", (0, 1.0, 0), TypeError),
    ]
    for name, idx, exc_type in invalid_accesses:
        raised_assign = False
        raised_read = False
        try:
            sample.assign(idx, 5)
        except exc_type:
            raised_assign = True
        try:
            sample.read(idx)
        except exc_type:
            raised_read = True
        ok = raised_assign and raised_read
        print(
            f"[{'PASS' if ok else 'FAIL'}] {name}: "
            f"raised {exc_type.__name__} in both assign and read"
        )


def _best_time_us(fn, coords, repeats):
    """Best wall-clock latency (microseconds per call) across repeated batches."""
    best = float("inf")
    count = len(coords)
    for _ in range(repeats):
        start = time.perf_counter()
        acc = 0
        for c in coords:
            acc += fn(c)
        elapsed_us = (time.perf_counter() - start) * 1_000_000 / count
        if acc < 0:
            raise AssertionError("Unreachable")
        best = min(best, elapsed_us)
    return best


def run_benchmark():
    """
    Compare index-mapping latency of flat_index Theta(N) vs. flat_index_naive Theta(N^2)
    across dimensions N = 2..18 on shape (2, 2, ..., 2).
    """
    print("\n=== Empirical Index-Mapping Latency Benchmark (Python: flat_index) ===")
    print(
        f"{'N':>3} | {'Shape Size':>10} | {'Stride O(N) (us)':>16} | "
        f"{'Naive O(N^2) (us)':>17} | {'Speedup':>8}"
    )
    print("-" * 66)

    rng = random.Random(123)
    dims_list = [2, 4, 6, 8, 10, 12, 14, 16, 18]
    sample_ops = 5000
    repeats = 11

    for n in dims_list:
        shape = (2,) * n
        arr = NDArray(shape, default_value=0)
        coords = [tuple(rng.randint(0, 1) for _ in range(n)) for _ in range(sample_ops)]

        stride_us = _best_time_us(arr.flat_index, coords, repeats)
        naive_us = _best_time_us(arr.flat_index_naive, coords, repeats)
        speedup = naive_us / stride_us if stride_us > 0 else 0.0

        print(
            f"{n:>3} | {arr.size:>10,} | {stride_us:>16.4f} | "
            f"{naive_us:>17.4f} | {speedup:>7.2f}x"
        )


if __name__ == "__main__":
    run_tests()
    run_benchmark()
