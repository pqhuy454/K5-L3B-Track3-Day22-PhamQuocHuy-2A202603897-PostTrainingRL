"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k phải là int")
    if not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n")
    if n - c < k:
        return 1.0
    return 1 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if not all(isinstance(data, dict) for data in (a, b, families)):
        raise ValueError("a, b, families phải là dict")
    if not a or set(a) != set(b) or set(a) != set(families):
        raise ValueError("Ba dict phải cùng tập ID và không rỗng")
    if not all(_nonempty_str(key) for key in a) or not all(_nonempty_str(v) for v in families.values()):
        raise ValueError("ID và tên họ phải là str khác rỗng")
    if not all(_is_number(v) for data in (a, b) for v in data.values()):
        raise ValueError("a và b phải chứa số hữu hạn")
    if not _is_int(iters) or iters <= 0 or not _is_int(seed):
        raise ValueError("iters phải là int dương, seed phải là int")
    by_family = {}
    for task_id in sorted(a):
        by_family.setdefault(families[task_id], []).append(a[task_id] - b[task_id])
    groups = [by_family[name] for name in sorted(by_family)]
    total = sum(len(group) for group in groups)
    estimate = math.fsum(delta for group in groups for delta in group) / total
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        drawn = []
        for group in groups:
            size = len(group)
            drawn.extend(group[rng.randrange(size)] for _ in range(size))
        means.append(math.fsum(drawn) / total)
    means.sort()
    lo = means[min(max(math.ceil(0.025 * iters) - 1, 0), iters - 1)]
    hi = means[min(max(math.ceil(0.975 * iters) - 1, 0), iters - 1)]
    return estimate, lo, hi


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if (not isinstance(k_list, (list, tuple)) or not all(_is_int(k) and k > 0 for k in k_list)
            or len(set(k_list)) != len(k_list)):
        raise ValueError("k_list phải là dãy int dương duy nhất")
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    if not rows:
        return {}
    pairs = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"Dòng {index} không phải dict")
        for key in ("checkpoint", "family", "id"):
            if not _nonempty_str(row.get(key)):
                raise ValueError(f"Dòng {index}: {key} phải là str khác rỗng")
        for key in ("sample_idx", "length"):
            if not _is_int(row.get(key)) or row[key] < 0:
                raise ValueError(f"Dòng {index}: {key} phải là int không âm")
        for key in ("greedy", "formatted", "truncated"):
            if type(row.get(key)) is not bool:
                raise ValueError(f"Dòng {index}: {key} phải là bool")
        if type(row.get("correct")) is not int or row["correct"] not in (0, 1):
            raise ValueError(f"Dòng {index}: correct phải là int 0 hoặc 1")
        pair = pairs.setdefault((row["checkpoint"], row["id"]),
                                {"family": row["family"], "idx": set(), "n": 0, "c": 0, "greedy": 0})
        if pair["family"] != row["family"]:
            raise ValueError(f"Dòng {index}: id {row['id']!r} có nhiều họ")
        if row["sample_idx"] in pair["idx"]:
            raise ValueError(f"Dòng {index}: sample_idx bị trùng")
        pair["idx"].add(row["sample_idx"])
        if row["greedy"]:
            pair["greedy"] += 1
        else:
            pair["n"] += 1
            pair["c"] += row["correct"]
    for (checkpoint, task_id), pair in pairs.items():
        if pair["greedy"] != 1 or pair["n"] < 1:
            raise ValueError(f"{checkpoint}/{task_id} cần đúng một greedy và ít nhất một mẫu thường")
        if any(k > pair["n"] for k in k_list):
            raise ValueError(f"{checkpoint}/{task_id} có ít mẫu thường hơn k")

    def aggregate(checkpoint, subset):
        ids = sorted({row["id"] for row in subset})
        stats = {}
        for k in k_list:
            stats[f"pass_at_{k}"] = math.fsum(
                pass_at_k(pairs[checkpoint, i]["n"], pairs[checkpoint, i]["c"], k) for i in ids) / len(ids)
        greedy = [row["correct"] for row in subset if row["greedy"]]
        stats["greedy_accuracy"] = math.fsum(greedy) / len(greedy)
        stats["format_rate"] = math.fsum(float(row["formatted"]) for row in subset) / len(subset)
        stats["truncation_rate"] = math.fsum(float(row["truncated"]) for row in subset) / len(subset)
        stats["mean_length"] = math.fsum(row["length"] for row in subset) / len(subset)
        return stats

    result = {}
    for checkpoint in sorted({row["checkpoint"] for row in rows}):
        subset = [row for row in rows if row["checkpoint"] == checkpoint]
        summary = aggregate(checkpoint, subset)
        summary["by_family"] = {
            family: aggregate(checkpoint, [row for row in subset if row["family"] == family])
            for family in sorted({row["family"] for row in subset})
        }
        result[checkpoint] = summary
    return result
