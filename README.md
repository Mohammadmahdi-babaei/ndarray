# NDArray: Contiguous N-Dimensional Array Implementation

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=flat-square&logo=python&logoColor=white)
![Java](https://img.shields.io/badge/Java-11%2B-ED8B00?style=flat-square&logo=openjdk&logoColor=white)
![Access Time](https://img.shields.io/badge/assign_%2F_read-%CE%98(N)-0284C7?style=flat-square)
![Space Complexity](https://img.shields.io/badge/Space-%CE%98(%E2%88%8F_d%E1%B5%A2_%2B_N)-1D4ED8?style=flat-square)
![Memory Layout](https://img.shields.io/badge/Layouts-Row--Major_%7C_Column--Major-7C3AED?style=flat-square)
![Status](https://img.shields.io/badge/Status-Verified-0F766E?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-475569?style=flat-square)

---

## Abstract

This repository provides clean, student-friendly implementations of an arbitrary-rank **N-dimensional array (`NDArray`)** in both **Python** and **Java**, centered on its two primary element-access methods: **`assign`** and **`read`**. Instead of deeply nested arrays, all $M = \prod_{k=0}^{N-1} d_k$ elements are stored in a single contiguous 1D buffer and addressed via **precomputed stride vectors** in $\Theta(N)$ time and $\Theta(1)$ auxiliary space. Both **Row-Major (C-order)** and **Column-Major (Fortran-order)** memory layouts are supported, verified across 600 randomized test cycles (1,200 `assign`/`read` accesses), and benchmarked against naive $\Theta(N^2)$ index recomputation.

---

## Repository Architecture

```text
ndarray/
├── assets/
│   └── benchmark_chart.png  # Empirical Python & Java index-mapping latency visualization
├── java/
│   └── NDArray.java         # Generic NDArray<T> (assign/read), test suite, and microbenchmark (Java)
├── python/
│   └── ndarray.py           # NDArray class (assign/read), test suite, and microbenchmark (Python)
├── .gitignore               # Excludes compiled bytecode (__pycache__, *.class) and local IDE metadata
├── LICENSE                  # MIT License
└── README.md                # Mathematical formulation, complexity analysis, benchmarks, and usage guide
```

---

## Mathematical Foundation

Let $A$ be an $N$-dimensional array with shape $D = (d_0, d_1, \dots, d_{N-1})$, where $N \ge 1$ and each dimension $d_k \in \mathbb{Z}^+$. The total number of addressable cells is:

$$M = \prod_{k=0}^{N-1} d_k$$

Because physical memory is linear, `NDArray` stores all elements in a single 1D buffer of length $M$ and defines a one-to-one mapping (**bijection**) from any valid coordinate $\mathbf{i} = (i_0, i_1, \dots, i_{N-1})$ (where $0 \le i_k < d_k$) to a flat offset $p \in \{0, 1, \dots, M - 1\}$.

### 1. Row-Major Order (C-Order, Default)

The last axis ($k = N - 1$) varies fastest in memory:

$$\text{offset}_{\text{row}}(\mathbf{i}) = \sum_{k=0}^{N-1} i_k \cdot S_k, \qquad S_k = \prod_{j=k+1}^{N-1} d_j \quad (S_{N-1} = 1)$$

The stride vector $S = (S_0, S_1, \dots, S_{N-1})$ is precomputed once during initialization in a single backward pass:

$$S_{N-1} = 1, \qquad S_k = S_{k+1} \cdot d_{k+1} \quad \text{for } k = N - 2, \dots, 0$$

### 2. Column-Major Order (Fortran-Order, Optional)

The first axis ($k = 0$) varies fastest in memory:

$$\text{offset}_{\text{col}}(\mathbf{i}) = \sum_{k=0}^{N-1} i_k \cdot S_k, \qquad S_k = \prod_{j=0}^{k-1} d_j \quad (S_0 = 1)$$

The stride vector is precomputed in a single forward pass:

$$S_0 = 1, \qquad S_k = S_{k-1} \cdot d_{k-1} \quad \text{for } k = 1, \dots, N - 1$$

### 3. Concrete Worked Example: Shape $(2, 3, 4)$

For a 3D array with shape $D = (2, 3, 4)$ ($M = 24$ elements):

- **Row-Major strides:** $S = (3 \times 4,\ 4,\ 1) = (12, 4, 1)$
  - Coordinate $(1, 2, 3)$ maps to $1(12) + 2(4) + 3(1) = 23$.
  - Coordinate $(0, 0, 1)$ maps to $1$ (adjacent to $(0, 0, 0)$).
- **Column-Major strides:** $S = (1,\ 2,\ 2 \times 3) = (1, 2, 6)$
  - Coordinate $(1, 2, 3)$ maps to $1(1) + 2(2) + 3(6) = 23$.
  - Coordinate $(1, 0, 0)$ maps to $1$ (adjacent to $(0, 0, 0)$).

---

## Complexity Analysis

### 1. Operation-by-Operation Bounds

Let $N$ be the number of dimensions (rank) and $M = \prod_{k=0}^{N-1} d_k$ be the total number of elements.

| Operation | Time Complexity | Auxiliary Space | Explanation |
| :--- | :---: | :---: | :--- |
| **Initialization** (`NDArray(shape)`) | $\Theta(M + N)$ | $\Theta(M + N)$ | Validates $N$ dimensions, computes $N$ strides, and allocates/initializes the $M$-element 1D buffer |
| **`assign(indices, value)`** | $\Theta(N)$ | $\Theta(1)$ | Validates $N$ bounds, computes $\sum_{k=0}^{N-1} i_k S_k$, and writes in $O(1)$ |
| **`read(indices)`** | $\Theta(N)$ | $\Theta(1)$ | Validates $N$ bounds, computes $\sum_{k=0}^{N-1} i_k S_k$, and reads in $O(1)$ |
| **Naive Indexing** (`flat_index_naive`) | $\Theta(N^2)$ | $\Theta(1)$ | Recomputes $\prod_{j=k+1}^{N-1} d_j$ inside every lookup (included strictly as a benchmark baseline) |

### 2. Why Precomputed Strides Beat Naive Indexing: $\Theta(N)$ vs. $\Theta(N^2)$

Without precomputed strides, computing $\sum_{k=0}^{N-1} i_k \prod_{j=k+1}^{N-1} d_j$ directly inside every `assign` or `read` requires:

$$\sum_{k=0}^{N-1} (N - 1 - k) = \frac{N(N - 1)}{2} = \Theta(N^2) \text{ multiplications per access}$$

Precomputing the $N$-element stride array $S$ once during construction reduces every subsequent `assign` and `read` to $N$ multiply-adds—achieving **$\Theta(N)$** access time with only $\Theta(N)$ extra metadata space.

> **Design Note (Strides vs. Nested Arrays):** Compared to nested arrays (`Object[][][]...`), a single flat 1D buffer works uniformly for arbitrary rank $N$ without hard-coded nesting depth, avoids per-subarray object headers and pointer chasing, and unifies Row-Major and Column-Major layouts under one loop.

---

## Empirical Microbenchmarks & Visualization

![Empirical Index-Mapping Latency Microbenchmark (Python & Java)](assets/benchmark_chart.png)

### Methodology & Scope

- **What is measured:** Both benchmarks intentionally time the **index-mapping methods (`flat_index` / `flatIndex` vs. `flat_index_naive` / `flatIndexNaive`)** rather than full `assign`/`read` calls. This isolates the pure $\Theta(N)$ vs. $\Theta(N^2)$ coordinate-mapping cost without mixing in 1D buffer memory access (`_data[offset]`), which adds an $O(1)$ operation that may incur L2/L3 cache misses at large array sizes.
- **Test shape & timing method:** Non-degenerate $N$-dimensional arrays of shape $(\underbrace{2, 2, \dots, 2}_{N})$ for $N = 2$ through $N = 18$ (up to $2^{18} = 262,144$ elements). Reporting the **minimum (best-of-repeats)** wall-clock latency reduces one-sided OS scheduling noise.
- **Caveat:** These are informal wall-clock microbenchmarks (not JMH), and absolute latencies depend on CPU architecture, runtime version, and background load. In Java, a warm-up loop over $N \in \{4, 8, 12\}$ is run beforehand to trigger JIT compilation and reduce cold-start overhead, though exact JIT compilation behavior can still vary across runs and JVMs.

### 1. Measured Index-Mapping Latency (Python 3 — `flat_index`, Best of 11 Repeats, 5,000 Lookups/Batch)

| Dimensions ($N$) | Shape Size ($2^N$) | Precomputed Strides $\Theta(N)$ ($\mu\text{s}$) | Naive Products $\Theta(N^2)$ ($\mu\text{s}$) | Speedup |
| :---: | ---: | ---: | ---: | :---: |
| 2 | 4 | `2.2370` | `2.5116` | `1.12x` |
| 4 | 16 | `3.1788` | `4.5607` | `1.43x` |
| 6 | 64 | `4.3585` | `7.5736` | `1.74x` |
| 8 | 256 | `5.7296` | `10.5474` | `1.84x` |
| 10 | 1,024 | `5.6676` | `12.7918` | `2.26x` |
| 12 | 4,096 | `7.6029` | `16.3552` | `2.15x` |
| 14 | 16,384 | `7.1556` | `18.8725` | `2.64x` |
| 16 | 65,536 | `7.8319` | `26.9285` | `3.44x` |
| 18 | 262,144 | `9.0101` | `29.4897` | `3.27x` |

### 2. Measured Index-Mapping Latency (Java / OpenJDK 17 — `flatIndex`, Best of 15 Repeats After Warm-Up, 20,000 Lookups/Batch)

| Dimensions ($N$) | Shape Size ($2^N$) | Precomputed Strides $\Theta(N)$ ($\text{ns}$) | Naive Products $\Theta(N^2)$ ($\text{ns}$) | Speedup |
| :---: | ---: | ---: | ---: | :---: |
| 2 | 4 | `12.33` | `18.11` | `1.47x` |
| 4 | 16 | `12.80` | `33.11` | `2.59x` |
| 6 | 64 | `24.76` | `43.02` | `1.74x` |
| 8 | 256 | `31.73` | `66.91` | `2.11x` |
| 10 | 1,024 | `35.45` | `82.67` | `2.33x` |
| 12 | 4,096 | `18.92` | `80.47` | `4.25x` |
| 14 | 16,384 | `32.64` | `140.70` | `4.31x` |
| 16 | 65,536 | `35.17` | `168.04` | `4.78x` |
| 18 | 262,144 | `39.36` | `204.12` | `5.19x` |

> **Empirical Observation:** Across both languages, the precomputed-stride latency grows linearly with $N$ (~`0.42 μs/dim` in Python and ~`1.5 ns/dim` in Java), whereas naive recomputation grows quadratically—reaching a **3.27x speedup** in Python (`29.49 μs` vs. `9.01 μs`) and a **5.19x speedup** in Java (`204.12 ns` vs. `39.36 ns`) at $N = 18$. Asymptotically, the **speedup ratio grows linearly ($\Theta(N)$)** while the **absolute latency gap widens quadratically ($\Theta(N^2)$)** as $N$ increases.

---

## Implementation Highlights & Design Notes

Both Python (`NDArray`) and Java (`NDArray<T>`) implementations share clean, symmetric APIs:

- **Focused Core API:** `assign(indices, value)` and `read(indices)` operate on any positive rank $N \ge 1$ using consistent coordinate sequences (`tuple`/`list` in Python, `int[]` in Java).
- **Generic Storage:** Python stores arbitrary values natively; Java provides generic `NDArray<T>` backed by a contiguous `Object[]` array.
- **Mutable Default Value Behavior:** Initialization fills the flat buffer by reference (`[default_value] * size` in Python and `Arrays.fill` in Java). Use immutable defaults (`0`, `0.0`, `""`, `None`/`null`) so cells do not share references to a single mutable object.
- **Strict Validation:**
  - Rejects empty shapes, `null` shapes/indices/layouts (Java), zero or negative dimensions, and integer capacity overflows (`> Integer.MAX_VALUE` in Java).
  - Rejects wrong index lengths, out-of-bounds indices, and **negative indices in Python** (preventing unintended wrap-around).
  - Rejects `bool` and non-integer dimensions or indices in Python.

---

## Verification Suite

Both scripts execute an identical automated test suite:

| Test Category | Scope | Validation Objective |
| :--- | :--- | :--- |
| 1D Basic Operations | Shape `(5,)` | `assign`, `read`, boundary indices, default value preservation |
| 2D Layout Verification | Shape `(3, 4)` | Exact match with `r * 4 + c` (Row-Major) and `c * 3 + r` (Column-Major) |
| 3D Full Fill & Overwrite | Shape `(2, 3, 4)` | Full 24-cell write/read and overwrite isolation |
| 4D Bijectivity Check | Shape `(2, 3, 2, 3)` | Unique coverage of $\{0, \dots, 35\}$ and Stride = Naive in both layouts |
| Singleton Dimension & `None`/`null` | Shape `(3, 1, 4)` | Dimension of size $1$, `None`/`null` cell storage, and generic `String` support (Java) |
| Random Cross-Check | 1D–6D, both layouts | 600 seeded random test cycles (1,200 `assign`/`read` accesses + final verification pass) vs. `dict`/`HashMap` |
| Construction Edge Cases | Invalid shapes & layouts | Empty, zero, negative, `null`, overflow (Java), `bool`/`float` (Python), invalid layout |
| Access Edge Cases | Invalid `assign` & `read` | Too few/many indices, negative index, out-of-bounds index, `null` / `bool` / `float` index |

### Sample Verification Output (Python)

```text
=== Correctness Verification ===
[PASS] 1D Array (5,): assign, read, and default value
[PASS] 2D Array (3, 4): row-major & column-major offset formulas
[PASS] 3D Array (2, 3, 4): full write/read & overwrite isolation
[PASS] 4D Array (2, 3, 2, 3): bijectivity & stride vs naive (both layouts)
[PASS] Singleton Dimension (3, 1, 4) & None storage
[PASS] Random cross-check vs dict: 600 cycles (1200 assign/read accesses, 1D-6D), 0 mismatches
[PASS] Empty Shape: raised ValueError as expected
[PASS] Zero Dimension: raised ValueError as expected
[PASS] Negative Dimension: raised ValueError as expected
[PASS] Boolean Dimension: raised ValueError as expected
[PASS] Float Dimension: raised ValueError as expected
[PASS] Invalid Layout: raised ValueError as expected
[PASS] Too Few Indices: raised IndexError in both assign and read
[PASS] Too Many Indices: raised IndexError in both assign and read
[PASS] Negative Index: raised IndexError in both assign and read
[PASS] Out-of-Bounds Index: raised IndexError in both assign and read
[PASS] Boolean Index: raised TypeError in both assign and read
[PASS] Float Index: raised TypeError in both assign and read
```

---

## Execution & Reproducibility

### Prerequisites

- **Python:** Version 3.8 or higher
- **Java:** JDK 11 or higher (verified on OpenJDK 17)

### Clone the Repository

```bash
git clone https://github.com/Mohammadmahdi-babaei/ndarray.git
cd ndarray
```

### Run Python Implementation

```bash
python python/ndarray.py
```

### Compile and Run Java Implementation

```bash
javac java/NDArray.java
java -cp java NDArray
```

### Quick Usage Example (run from repository root)

```python
from python.ndarray import NDArray

arr = NDArray((2, 3, 4), default_value=0)
arr.assign((1, 2, 3), 42)
print(arr.read((1, 2, 3)))  # 42
```

```java
NDArray<Integer> arr = new NDArray<>(new int[]{2, 3, 4}, NDArray.Layout.ROW_MAJOR, 0);
arr.assign(new int[]{1, 2, 3}, 42);
System.out.println(arr.read(new int[]{1, 2, 3})); // 42
```

---

## License

Released under the [MIT License](LICENSE).

---

## Author

**Mohammadmahdi Babaei**
- GitHub: [@Mohammadmahdi-babaei](https://github.com/Mohammadmahdi-babaei)
- LinkedIn: [mohammadmahdi-babaie](https://www.linkedin.com/in/mohammadmahdi-babaie-7b2a4b3a8)
