import math
import hashlib
import time
import random
import string
import json
from typing import List, Dict, Tuple, Optional


class StandardBloomFilter:
    """
    Standard Bloom Filter implementation.

    Uses k independent hash functions to map elements to m-bit array.
    Provides O(1) insertion and lookup with O(log(1/p)) bits per element
    for false positive probability p.
    """

    def __init__(self, n: int, fp_prob: float):
        """
        Initialize Standard Bloom Filter.

        Args:
            n: Expected number of items to be stored
            fp_prob: Desired false positive probability (e.g., 0.05 for 5%)
        """
        self.n = n
        self.fp_prob = fp_prob
        self.m = self.get_size(n, fp_prob)  # Bit array size
        self.k = self.get_hash_count(self.m, n)  # Number of hash functions
        self.bit_array = [0] * self.m
        self.items_added = 0

    @staticmethod
    def get_size(n: int, fp_prob: float) -> int:
        """
        Calculate optimal bit array size.
        Formula: m = -(n * ln(p)) / (ln(2)^2)
        """
        return int(-(n * math.log(fp_prob)) / (math.log(2)**2))

    @staticmethod
    def get_hash_count(m: int, n: int) -> int:
        """
        Calculate optimal number of hash functions.
        Formula: k = (m/n) * ln(2)
        """
        return int((m/n) * math.log(2))

    def _hash(self, item: str, seed: int) -> int:
        """Generate hash value using MD5 with seed."""
        h = hashlib.md5(f"{item}{seed}".encode()).digest()
        return int.from_bytes(h, 'big') % self.m

    def add(self, item: str) -> None:
        """Add item to filter."""
        for i in range(self.k):
            idx = self._hash(item, i)
            self.bit_array[idx] = 1
        self.items_added += 1

    def contains(self, item: str) -> bool:
        """Check if item might be in filter."""
        for i in range(self.k):
            idx = self._hash(item, i)
            if self.bit_array[idx] == 0:
                return False
        return True

    def get_occupancy(self) -> float:
        """Get fraction of bits set to 1."""
        return sum(self.bit_array) / self.m


class PowerOfTwoBloomFilter:
    """
    Bloom Filter using Power of Two Choices.

    Uses two independent groups of hash functions (G and H).
    For each insertion, chooses group with fewer set bits to reduce
    overall array saturation and false positive rate.
    """

    def __init__(self, n: int, fp_prob: float):
        """Initialize Power-of-Two-Choices Bloom Filter."""
        self.n = n
        self.fp_prob = fp_prob
        self.m = StandardBloomFilter.get_size(n, fp_prob)
        self.k = StandardBloomFilter.get_hash_count(self.m, n)
        self.bit_array = [0] * self.m
        self.items_added = 0

    def _hash_group1(self, item: str, seed: int) -> int:
        """Hash function group 1."""
        h = hashlib.md5(f"g1_{item}{seed}".encode()).digest()
        return int.from_bytes(h, 'big') % self.m

    def _hash_group2(self, item: str, seed: int) -> int:
        """Hash function group 2."""
        h = hashlib.md5(f"g2_{item}{seed}".encode()).digest()
        return int.from_bytes(h, 'big') % self.m

    def add(self, item: str) -> None:
        """Add item by choosing group with fewer set bits."""
        group1_indices = [self._hash_group1(item, i) for i in range(self.k)]
        group2_indices = [self._hash_group2(item, i) for i in range(self.k)]

        count1 = sum(self.bit_array[idx] for idx in group1_indices)
        count2 = sum(self.bit_array[idx] for idx in group2_indices)

        # Choose group with fewer set bits
        if count1 <= count2:
            for idx in group1_indices:
                self.bit_array[idx] = 1
        else:
            for idx in group2_indices:
                self.bit_array[idx] = 1

        self.items_added += 1

    def contains(self, item: str) -> bool:
        """Check if item is in filter (positive if either group matches)."""
        group1_indices = [self._hash_group1(item, i) for i in range(self.k)]
        group2_indices = [self._hash_group2(item, i) for i in range(self.k)]

        group1_match = all(self.bit_array[idx] == 1 for idx in group1_indices)
        group2_match = all(self.bit_array[idx] == 1 for idx in group2_indices)

        return group1_match or group2_match

    def get_occupancy(self) -> float:
        """Get fraction of bits set to 1."""
        return sum(self.bit_array) / self.m


class CrossCheckBloomFilter:
    """
    Bloom Filter with Cross-Checking Architecture.

    Uses main filter plus multiple cross-checking filters.
    A positive result is only returned if main filter AND all
    cross-checking filters agree, dramatically reducing false positives.
    """

    def __init__(self, n: int, fp_prob: float):
        """Initialize Cross-Checking Bloom Filter."""
        self.n = n
        self.fp_prob = fp_prob

        # Main filter sized for 50% target FP
        self.main_m = StandardBloomFilter.get_size(n, fp_prob * 0.5)
        self.main_k = StandardBloomFilter.get_hash_count(self.main_m, n)
        self.main_filter = [0] * self.main_m

        # Two cross-checking filters
        self.check_m = StandardBloomFilter.get_size(n, fp_prob * 0.5)
        self.check_k = StandardBloomFilter.get_hash_count(self.check_m, n)
        self.check_filters = [[0] * self.check_m for _ in range(2)]
        self.items_added = 0

        # For compatibility with benchmarking
        self.m = self.main_m + (self.check_m * 2)

    def _main_hash(self, item: str, seed: int) -> int:
        """Hash for main filter."""
        h = hashlib.md5(f"main_{item}{seed}".encode()).digest()
        return int.from_bytes(h, 'big') % self.main_m

    def _check_hash(self, check_id: int, item: str, seed: int) -> int:
        """Hash for cross-checking filters."""
        h = hashlib.md5(f"check{check_id}_{item}{seed}".encode()).digest()
        return int.from_bytes(h, 'big') % self.check_m

    def add(self, item: str) -> None:
        """Add item to all filters."""
        # Add to main filter
        for i in range(self.main_k):
            idx = self._main_hash(item, i)
            self.main_filter[idx] = 1

        # Add to cross-checking filters
        for check_id in range(2):
            for i in range(self.check_k):
                idx = self._check_hash(check_id, item, i)
                self.check_filters[check_id][idx] = 1

        self.items_added += 1

    def contains(self, item: str) -> bool:
        """Check if item is in filter with cross-checking."""
        # Check main filter first
        main_match = all(self.main_filter[self._main_hash(item, i)] == 1 
                        for i in range(self.main_k))

        if not main_match:
            return False

        # If main filter says yes, cross-check
        for check_id in range(2):
            check_match = all(self.check_filters[check_id][self._check_hash(check_id, item, i)] == 1 
                            for i in range(self.check_k))
            if not check_match:
                # Cross-check says no, so it's a false positive
                return False

        return True

    def get_occupancy(self) -> float:
        """Get total occupancy."""
        main_occ = sum(self.main_filter) / self.main_m
        check_occ = sum(sum(cf) for cf in self.check_filters) / (self.check_m * 2)
        return (main_occ + check_occ) / 2


class AdaptiveBloomFilter:
    """
    Bloom Filter with Adaptive Hash Count.

    Dynamically adjusts the number of hash functions based on
    observed array occupancy to maintain optimal false positive rates
    as the filter fills.
    """

    def __init__(self, n: int, fp_prob: float, initial_k_factor: float = 1.0):
        """Initialize Adaptive Bloom Filter."""
        self.n = n
        self.fp_prob = fp_prob
        self.m = StandardBloomFilter.get_size(n, fp_prob)
        self.base_k = StandardBloomFilter.get_hash_count(self.m, n)
        self.k = self.base_k
        self.k_factor = initial_k_factor
        self.bit_array = [0] * self.m
        self.items_added = 0
        self.occupancy_history = []

    def _hash(self, item: str, seed: int) -> int:
        """Generate hash value."""
        h = hashlib.md5(f"{item}{seed}".encode()).digest()
        return int.from_bytes(h, 'big') % self.m

    def _adapt_k(self) -> None:
        """Adapt k based on current occupancy."""
        occupancy = sum(self.bit_array) / self.m
        self.occupancy_history.append(occupancy)

        # If occupancy > 0.5, increase k to reduce false positives
        if occupancy > 0.5 and len(self.occupancy_history) > 10:
            self.k = int(self.base_k * 1.2)
        else:
            self.k = self.base_k

    def add(self, item: str) -> None:
        """Add item and adapt k."""
        for i in range(self.k):
            idx = self._hash(item, i)
            self.bit_array[idx] = 1
        self.items_added += 1

        # Adapt every 100 insertions
        if self.items_added % 100 == 0:
            self._adapt_k()

    def contains(self, item: str) -> bool:
        """Check if item is in filter."""
        for i in range(self.k):
            idx = self._hash(item, i)
            if self.bit_array[idx] == 0:
                return False
        return True

    def get_occupancy(self) -> float:
        """Get fraction of bits set to 1."""
        return sum(self.bit_array) / self.m


# ============================================================================
# BENCHMARKING AND TESTING
# ============================================================================

def generate_test_data(size: int, pattern: str = 'random') -> List[str]:
    """
    Generate test data with different patterns.

    Args:
        size: Number of items to generate
        pattern: 'random', 'sequential', 'repeated', or 'skewed' (Zipfian)
    """
    data = []

    if pattern == 'random':
        for i in range(size):
            data.append(''.join(random.choices(string.ascii_letters, k=10)))
    elif pattern == 'sequential':
        for i in range(size):
            data.append(f"item_{i}")
    elif pattern == 'repeated':
        base_items = [f"item_{i}" for i in range(size // 2)]
        data = base_items * 2
    elif pattern == 'skewed':
        for i in range(size):
            rank = int(random.paretovariate(1.5))
            if rank >= size // 10:
                rank = random.randint(0, size // 10)
            data.append(f"item_{rank}")

    return data


def benchmark_filter(filter_class, n: int, fp_prob: float,
                    test_items: List[str], non_items: List[str],
                    name: str) -> Dict:
    """
    Benchmark a filter variant.

    Args:
        filter_class: Filter class to benchmark
        n: Expected number of items
        fp_prob: Target false positive probability
        test_items: Items to add to filter
        non_items: Items to test for false positives
        name: Name of filter variant

    Returns:
        Dictionary with benchmark results
    """
    start_time = time.time()

    # Add items
    f = filter_class(n, fp_prob)
    for item in test_items:
        f.add(item)

    add_time = time.time() - start_time

    # Test for false positives
    start_time = time.time()
    false_positives = 0
    for item in non_items:
        if f.contains(item):
            false_positives += 1

    query_time = time.time() - start_time

    # Calculate metrics
    total_memory = f.m * 1 / 8  # bits to bytes
    actual_fp_rate = false_positives / len(non_items) if non_items else 0

    return {
        'name': name,
        'add_time': add_time,
        'query_time': query_time,
        'memory_kb': total_memory / 1024,
        'false_positives': false_positives,
        'fp_rate': actual_fp_rate,
        'occupancy': f.get_occupancy() if hasattr(f, 'get_occupancy') else 'N/A'
    }


def run_full_benchmarks():
    """Run complete benchmarking suite and generate reports."""

    print("=" * 80)
    print("BLOOM FILTER OPTIMIZATION - COMPLETE BENCHMARKING SUITE")
    print("=" * 80)

    # Configuration
    n_items = 10000
    expected_fp_prob = 0.05
    num_negatives = 2000

    # Filter variants
    filters = [
        (StandardBloomFilter, "Standard Bloom Filter"),
        (PowerOfTwoBloomFilter, "Power of Two Bloom Filter"),
        (CrossCheckBloomFilter, "Cross-Checking Bloom Filter"),
        (AdaptiveBloomFilter, "Adaptive Bloom Filter"),
    ]

    # Generate data
    print("\nGenerating test datasets...")
    positive_items = generate_test_data(n_items, 'random')
    negative_items = generate_test_data(num_negatives, 'random')
    print(f"✓ Generated {len(positive_items)} positive items")
    print(f"✓ Generated {len(negative_items)} negative items")

    # Run benchmarks
    print("\n" + "=" * 80)
    print("BASIC BENCHMARKING (10,000 items)")
    print("=" * 80)

    results = []
    for filter_class, filter_name in filters:
        print(f"\nTesting: {filter_name}...")
        result = benchmark_filter(filter_class, n_items, expected_fp_prob,
                                 positive_items, negative_items, filter_name)
        results.append(result)

        print(f"  ✓ Add Time: {result['add_time']*1000:.2f} ms")
        print(f"  ✓ Query Time: {result['query_time']*1000:.2f} ms")
        print(f"  ✓ Memory: {result['memory_kb']:.2f} KB")
        print(f"  ✓ False Positives: {result['false_positives']} ({result['fp_rate']*100:.4f}%)")

    # Save results
    with open('benchmark_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 80)
    print("✓ Benchmarking Complete!")
    print("=" * 80)


if __name__ == "__main__":
    run_full_benchmarks()