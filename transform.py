#!/usr/bin/env python3
"""Data transformation toolkit."""

def normalize(data, min_val=0, max_val=1):
    lo, hi = min(data), max(data)
    if lo == hi: return [min_val] * len(data)
    return [min_val + (x - lo) / (hi - lo) * (max_val - min_val) for x in data]

def z_score(data):
    mean = sum(data) / len(data)
    std = (sum((x - mean)**2 for x in data) / len(data)) ** 0.5
    if std == 0: return [0.0] * len(data)
    return [(x - mean) / std for x in data]

def pivot(rows, key_col, value_col, agg=sum):
    groups = {}
    for row in rows:
        k = row[key_col]
        groups.setdefault(k, []).append(row[value_col])
    return {k: agg(vs) for k, vs in groups.items()}

def unpivot(data, id_cols, value_cols, var_name="variable", val_name="value"):
    result = []
    for row in data:
        base = {c: row[c] for c in id_cols}
        for vc in value_cols:
            result.append({**base, var_name: vc, val_name: row[vc]})
    return result

def transpose_dict(data):
    keys = list(data[0].keys())
    return {k: [row[k] for row in data] for k in keys}

def bin_data(data, num_bins=10):
    lo, hi = min(data), max(data)
    width = (hi - lo) / num_bins if hi > lo else 1
    bins = [0] * num_bins
    for x in data:
        idx = min(int((x - lo) / width), num_bins - 1)
        bins[idx] += 1
    edges = [lo + i * width for i in range(num_bins + 1)]
    return list(zip(edges[:-1], edges[1:], bins))

if __name__ == "__main__":
    data = [10, 20, 30, 40, 50]
    print(f"Normalized: {normalize(data)}")
    print(f"Z-scores: {z_score(data)}")

def test():
    # Normalize
    assert normalize([0, 50, 100]) == [0, 0.5, 1.0]
    assert normalize([5, 5, 5]) == [0, 0, 0]
    assert normalize([0, 100], 0, 10) == [0, 10]
    # Z-score
    zs = z_score([10, 20, 30])
    assert abs(sum(zs)) < 1e-10  # mean = 0
    # Pivot
    rows = [{"cat": "A", "val": 1}, {"cat": "A", "val": 2}, {"cat": "B", "val": 3}]
    p = pivot(rows, "cat", "val")
    assert p["A"] == 3 and p["B"] == 3
    # Unpivot
    data = [{"id": 1, "x": 10, "y": 20}]
    u = unpivot(data, ["id"], ["x", "y"])
    assert len(u) == 2
    assert u[0]["variable"] == "x" and u[0]["value"] == 10
    # Transpose
    t = transpose_dict([{"a": 1, "b": 2}, {"a": 3, "b": 4}])
    assert t["a"] == [1, 3]
    # Bin
    bins = bin_data([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], num_bins=5)
    assert len(bins) == 5
    assert sum(b[2] for b in bins) == 10
    print("  transform: ALL TESTS PASSED")
