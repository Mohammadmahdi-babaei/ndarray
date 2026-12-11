import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Random;
import java.util.Set;

/**
 * N-dimensional array backed by a single contiguous 1D Object array.
 * Uses precomputed strides for Theta(N) assign and read access.
 *
 * Supports both ROW_MAJOR (C-order, default) and COLUMN_MAJOR (Fortran-order) layouts.
 *
 * Note: defaultValue is assigned by reference via Arrays.fill. Use immutable defaults
 * (e.g., Integer, Double, String, or null) to avoid shared mutable state across cells.
 */
public class NDArray<T> {

    public enum Layout {
        ROW_MAJOR,
        COLUMN_MAJOR
    }

    /** Prevents dead-code elimination during microbenchmark loops. */
    private static volatile long sink;

    private final int[] shape;
    private final int[] strides;
    private final int size;
    private final Layout layout;
    private final Object[] data;

    public NDArray(int[] shape) {
        this(shape, Layout.ROW_MAJOR, null);
    }

    public NDArray(int[] shape, Layout layout, T defaultValue) {
        if (shape == null || shape.length == 0) {
            throw new IllegalArgumentException("Shape must be non-null and non-empty.");
        }
        if (layout == null) {
            throw new IllegalArgumentException("Layout must not be null.");
        }

        int n = shape.length;
        this.shape = new int[n];
        long total = 1L;
        for (int i = 0; i < n; i++) {
            if (shape[i] <= 0) {
                throw new IllegalArgumentException(
                    "Each dimension must be a positive integer; got " + shape[i] + " at axis " + i + "."
                );
            }
            this.shape[i] = shape[i];
            total *= shape[i];
            if (total > Integer.MAX_VALUE) {
                throw new IllegalArgumentException(
                    "Total array size exceeds maximum supported capacity (Integer.MAX_VALUE)."
                );
            }
        }

        this.layout = layout;
        this.size = (int) total;
        this.strides = computeStrides(this.shape, this.layout);
        this.data = new Object[this.size];
        if (defaultValue != null) {
            Arrays.fill(this.data, defaultValue);
        }
    }

    private static int[] computeStrides(int[] shape, Layout layout) {
        int n = shape.length;
        int[] strides = new int[n];
        if (layout == Layout.ROW_MAJOR) {
            // S_k = prod_{j=k+1}^{N-1} d_j
            strides[n - 1] = 1;
            for (int k = n - 2; k >= 0; k--) {
                strides[k] = strides[k + 1] * shape[k + 1];
            }
        } else {
            // S_k = prod_{j=0}^{k-1} d_j
            strides[0] = 1;
            for (int k = 1; k < n; k++) {
                strides[k] = strides[k - 1] * shape[k - 1];
            }
        }
        return strides;
    }

    public int[] getShape() {
        return shape.clone();
    }

    public int[] getStrides() {
        return strides.clone();
    }

    public int ndim() {
        return shape.length;
    }

    public int size() {
        return size;
    }

    public Layout getLayout() {
        return layout;
    }

    private void validateIndices(int[] indices) {
        if (indices == null) {
            throw new IllegalArgumentException("Indices array must not be null.");
        }
        if (indices.length != shape.length) {
            throw new IndexOutOfBoundsException(
                "Expected " + shape.length + " indices for " + shape.length
                + "D array, got " + indices.length + "."
            );
        }
        for (int axis = 0; axis < shape.length; axis++) {
            int idx = indices[axis];
            if (idx < 0 || idx >= shape[axis]) {
                throw new IndexOutOfBoundsException(
                    "Index " + idx + " is out of bounds for axis " + axis
                    + " with size " + shape[axis] + "."
                );
            }
        }
    }

    /**
     * Map an N-dimensional coordinate to a 1D offset using precomputed strides.
     * Time: Theta(N), Auxiliary Space: Theta(1).
     */
    public int flatIndex(int[] indices) {
        validateIndices(indices);
        int offset = 0;
        for (int k = 0; k < shape.length; k++) {
            offset += indices[k] * strides[k];
        }
        return offset;
    }

    /**
     * Naive index mapping that recomputes dimension products on every call.
     * Included as a Theta(N^2) baseline for benchmarking against precomputed strides.
     */
    public int flatIndexNaive(int[] indices) {
        validateIndices(indices);
        int n = shape.length;
        int offset = 0;
        if (layout == Layout.ROW_MAJOR) {
            for (int k = 0; k < n; k++) {
                int product = 1;
                for (int j = k + 1; j < n; j++) {
                    product *= shape[j];
                }
                offset += indices[k] * product;
            }
        } else {
            for (int k = 0; k < n; k++) {
                int product = 1;
                for (int j = 0; j < k; j++) {
                    product *= shape[j];
                }
                offset += indices[k] * product;
            }
        }
        return offset;
    }

    /**
     * Assign a value to the cell at the given N-dimensional indices.
     * Time: Theta(N), Auxiliary Space: Theta(1).
     */
    public void assign(int[] indices, T value) {
        int offset = flatIndex(indices);
        data[offset] = value;
    }

    /**
     * Read and return the value stored at the given N-dimensional indices.
     * Time: Theta(N), Auxiliary Space: Theta(1).
     */
    @SuppressWarnings("unchecked")
    public T read(int[] indices) {
        int offset = flatIndex(indices);
        return (T) data[offset];
    }

    @Override
    public String toString() {
        return "NDArray(shape=" + Arrays.toString(shape)
             + ", strides=" + Arrays.toString(strides)
             + ", size=" + size + ", layout=" + layout + ")";
    }

    public static void runTests() {
        System.out.println("=== Correctness Verification ===");

        // 1. 1D array basic assign, read, and default value
        NDArray<Integer> a1 = new NDArray<>(new int[]{5}, Layout.ROW_MAJOR, 0);
        a1.assign(new int[]{0}, 11);
        a1.assign(new int[]{4}, 99);
        boolean ok1 = (a1.read(new int[]{0}) == 11
                    && a1.read(new int[]{2}) == 0
                    && a1.read(new int[]{4}) == 99);
        System.out.printf("[%s] 1D Array (5): assign, read, and default value%n", ok1 ? "PASS" : "FAIL");

        // 2. 2D Row-Major vs. Column-Major flat offsets
        NDArray<Integer> a2Row = new NDArray<>(new int[]{3, 4}, Layout.ROW_MAJOR, 0);
        NDArray<Integer> a2Col = new NDArray<>(new int[]{3, 4}, Layout.COLUMN_MAJOR, 0);
        boolean ok2 = true;
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 4; c++) {
                int[] coord = new int[]{r, c};
                if (a2Row.flatIndex(coord) != r * 4 + c) ok2 = false;
                if (a2Col.flatIndex(coord) != c * 3 + r) ok2 = false;
            }
        }
        System.out.printf("[%s] 2D Array (3, 4): row-major & column-major offset formulas%n", ok2 ? "PASS" : "FAIL");

        // 3. 3D array full fill, read, and overwrite isolation
        NDArray<Integer> a3 = new NDArray<>(new int[]{2, 3, 4}, Layout.ROW_MAJOR, 0);
        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 3; j++) {
                for (int k = 0; k < 4; k++) {
                    a3.assign(new int[]{i, j, k}, i * 100 + j * 10 + k);
                }
            }
        }
        a3.assign(new int[]{1, 2, 3}, -777);
        boolean ok3 = true;
        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 3; j++) {
                for (int k = 0; k < 4; k++) {
                    int expected = (i == 1 && j == 2 && k == 3) ? -777 : (i * 100 + j * 10 + k);
                    if (a3.read(new int[]{i, j, k}) != expected) ok3 = false;
                }
            }
        }
        System.out.printf("[%s] 3D Array (2, 3, 4): full write/read & overwrite isolation%n", ok3 ? "PASS" : "FAIL");

        // 4. 4D bijectivity check (all M coordinates map uniquely to 0..M-1 in both layouts)
        boolean ok4 = true;
        for (Layout layout : Layout.values()) {
            NDArray<Integer> a4 = new NDArray<>(new int[]{2, 3, 2, 3}, layout, 0);
            Set<Integer> seen = new HashSet<>();
            for (int i0 = 0; i0 < 2; i0++) {
                for (int i1 = 0; i1 < 3; i1++) {
                    for (int i2 = 0; i2 < 2; i2++) {
                        for (int i3 = 0; i3 < 3; i3++) {
                            int[] coord = new int[]{i0, i1, i2, i3};
                            int off = a4.flatIndex(coord);
                            seen.add(off);
                            if (off != a4.flatIndexNaive(coord)) {
                                ok4 = false;
                            }
                        }
                    }
                }
            }
            if (seen.size() != a4.size()) ok4 = false;
        }
        System.out.printf("[%s] 4D Array (2, 3, 2, 3): bijectivity & stride vs naive (both layouts)%n", ok4 ? "PASS" : "FAIL");

        // 5. Singleton dimension, null storage & generic String support
        NDArray<String> aSingle = new NDArray<>(new int[]{3, 1, 4});
        aSingle.assign(new int[]{2, 0, 3}, "ok");
        boolean ok5 = aSingle.size() == 12
                && aSingle.read(new int[]{0, 0, 0}) == null
                && "ok".equals(aSingle.read(new int[]{2, 0, 3}));
        aSingle.assign(new int[]{2, 0, 3}, null);
        ok5 = ok5 && aSingle.read(new int[]{2, 0, 3}) == null;
        System.out.printf("[%s] Singleton Dimension (3, 1, 4), null & generic String storage%n", ok5 ? "PASS" : "FAIL");

        // 6. Randomized cross-check against HashMap ground truth (600 cycles = 1,200 assign/read accesses)
        Random rng = new Random(42);
        int[][] shapes = {
            {7}, {4, 5}, {3, 4, 3}, {2, 3, 2, 4}, {2, 2, 3, 2, 2}, {2, 2, 2, 2, 2, 2}
        };
        int cycles = 0;
        int mismatches = 0;
        for (int[] shape : shapes) {
            for (Layout layout : Layout.values()) {
                NDArray<Integer> arr = new NDArray<>(shape, layout, 0);
                Map<String, int[]> writtenCoords = new HashMap<>();
                Map<String, Integer> truth = new HashMap<>();
                for (int t = 0; t < 50; t++) {
                    int[] coord = new int[shape.length];
                    for (int k = 0; k < shape.length; k++) {
                        coord[k] = rng.nextInt(shape[k]);
                    }
                    int val = rng.nextInt(2001) - 1000;
                    if (arr.flatIndex(coord) != arr.flatIndexNaive(coord)) {
                        mismatches++;
                    }
                    arr.assign(coord, val);
                    String key = Arrays.toString(coord);
                    writtenCoords.put(key, coord);
                    truth.put(key, val);
                    cycles++;

                    int[] probe = new int[shape.length];
                    for (int k = 0; k < shape.length; k++) {
                        probe[k] = rng.nextInt(shape[k]);
                    }
                    int expected = truth.getOrDefault(Arrays.toString(probe), 0);
                    if (arr.read(probe) != expected) {
                        mismatches++;
                    }
                }
                for (Map.Entry<String, Integer> entry : truth.entrySet()) {
                    if (!arr.read(writtenCoords.get(entry.getKey())).equals(entry.getValue())) {
                        mismatches++;
                    }
                }
            }
        }
        System.out.printf(
            "[%s] Random cross-check vs HashMap: %d cycles (%d assign/read accesses, 1D-6D), %d mismatches%n",
            mismatches == 0 ? "PASS" : "FAIL", cycles, cycles * 2, mismatches
        );

        // 7. Invalid construction & access edge cases
        int[][] invalidShapes = {
            null, {}, {3, 0, 2}, {3, -2}, {100_000, 100_000}
        };
        String[] invalidShapeNames = {
            "Null Shape", "Empty Shape", "Zero Dimension", "Negative Dimension", "Size Overflow"
        };
        for (int i = 0; i < invalidShapes.length; i++) {
            try {
                new NDArray<Integer>(invalidShapes[i], Layout.ROW_MAJOR, 0);
                System.out.println("[FAIL] " + invalidShapeNames[i] + ": expected IllegalArgumentException");
            } catch (IllegalArgumentException e) {
                System.out.println("[PASS] " + invalidShapeNames[i] + ": raised IllegalArgumentException as expected");
            }
        }

        try {
            new NDArray<Integer>(new int[]{2, 2}, null, 0);
            System.out.println("[FAIL] Null Layout: expected IllegalArgumentException");
        } catch (IllegalArgumentException e) {
            System.out.println("[PASS] Null Layout: raised IllegalArgumentException as expected");
        }

        NDArray<Integer> sample = new NDArray<>(new int[]{3, 4, 5}, Layout.ROW_MAJOR, 0);
        int[][] badIndices = {
            {1, 2}, {1, 2, 3, 0}, {-1, 0, 0}, {0, 4, 0}
        };
        String[] badIndexNames = {
            "Too Few Indices", "Too Many Indices", "Negative Index", "Out-of-Bounds Index"
        };
        for (int i = 0; i < badIndices.length; i++) {
            boolean raisedAssign = false;
            boolean raisedRead = false;
            try { sample.assign(badIndices[i], 5); } catch (IndexOutOfBoundsException e) { raisedAssign = true; }
            try { sample.read(badIndices[i]); } catch (IndexOutOfBoundsException e) { raisedRead = true; }
            System.out.printf("[%s] %s: raised IndexOutOfBoundsException in both assign and read%n",
                    (raisedAssign && raisedRead) ? "PASS" : "FAIL", badIndexNames[i]);
        }

        boolean nullAssign = false;
        boolean nullRead = false;
        try { sample.assign(null, 5); } catch (IllegalArgumentException e) { nullAssign = true; }
        try { sample.read(null); } catch (IllegalArgumentException e) { nullRead = true; }
        System.out.printf("[%s] Null Indices: raised IllegalArgumentException in both assign and read%n",
                (nullAssign && nullRead) ? "PASS" : "FAIL");
    }

    private static double bestTimeNs(NDArray<Integer> arr, int[][] coords, boolean useStride, int repeats) {
        double best = Double.MAX_VALUE;
        int count = coords.length;
        for (int r = 0; r < repeats; r++) {
            long acc = 0;
            long start = System.nanoTime();
            if (useStride) {
                for (int i = 0; i < count; i++) {
                    acc += arr.flatIndex(coords[i]);
                }
            } else {
                for (int i = 0; i < count; i++) {
                    acc += arr.flatIndexNaive(coords[i]);
                }
            }
            long elapsedNs = System.nanoTime() - start;
            sink = acc;
            best = Math.min(best, (double) elapsedNs / count);
        }
        return best;
    }

    public static void runBenchmark() {
        int[] dimsList = {2, 4, 6, 8, 10, 12, 14, 16, 18};
        Random rng = new Random(123);

        // Simple warm-up loop to trigger JIT compilation and reduce cold-start overhead
        int[] warmSizes = {4, 8, 12};
        for (int wn : warmSizes) {
            int[] warmShape = new int[wn];
            Arrays.fill(warmShape, 2);
            NDArray<Integer> warmArr = new NDArray<>(warmShape, Layout.ROW_MAJOR, 0);
            int[][] warmCoords = new int[5000][wn];
            for (int i = 0; i < warmCoords.length; i++) {
                for (int k = 0; k < wn; k++) {
                    warmCoords[i][k] = rng.nextInt(2);
                }
            }
            for (int w = 0; w < 100; w++) {
                bestTimeNs(warmArr, warmCoords, true, 1);
                bestTimeNs(warmArr, warmCoords, false, 1);
            }
        }

        System.out.println("\n=== Empirical Index-Mapping Latency Benchmark (Java: flatIndex) ===");
        System.out.printf("%3s | %10s | %16s | %17s | %8s%n",
                "N", "Shape Size", "Stride O(N) (ns)", "Naive O(N^2) (ns)", "Speedup");
        System.out.println("------------------------------------------------------------------");

        int sampleOps = 20_000;
        int repeats = 15;

        for (int n : dimsList) {
            int[] shape = new int[n];
            Arrays.fill(shape, 2);
            NDArray<Integer> arr = new NDArray<>(shape, Layout.ROW_MAJOR, 0);

            int[][] coords = new int[sampleOps][n];
            for (int i = 0; i < sampleOps; i++) {
                for (int k = 0; k < n; k++) {
                    coords[i][k] = rng.nextInt(2);
                }
            }

            double strideNs = bestTimeNs(arr, coords, true, repeats);
            double naiveNs = bestTimeNs(arr, coords, false, repeats);
            double speedup = (strideNs > 0.0) ? (naiveNs / strideNs) : 0.0;

            System.out.printf("%3d | %,10d | %16.2f | %17.2f | %7.2fx%n",
                    n, arr.size(), strideNs, naiveNs, speedup);
        }
    }

    public static void main(String[] args) {
        runTests();
        runBenchmark();
    }
}
