"""Split tasks and calibrate offline group sampling."""

import json
import math

from rlvr.prompting import prompt_hash

_DIGITS = "0123456789"
_SPACES = " \t\r\n"
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)
    if not isinstance(expr, str):
        raise TypeError("expr phải là str")
    text = expr
    pos = 0

    def peek():
        nonlocal pos
        while pos < len(text) and text[pos] in _SPACES:
            pos += 1
        return text[pos] if pos < len(text) else ""

    def literal():
        nonlocal pos
        start = pos
        if text[pos] == "-":
            pos += 1
        digits = pos
        while pos < len(text) and text[pos] in _DIGITS:
            pos += 1
        if pos == digits:
            raise ValueError(f"Biểu thức sai cú pháp: {expr!r}")
        return str(int(text[start:pos]))

    def combine(op, left, right):
        if op in "+*":
            left, right = sorted((left, right))
        return "(" + left + op + right + ")"

    def factor():
        nonlocal pos
        ch = peek()
        if ch == "(":
            pos += 1
            inner = parse_expr()
            if peek() != ")":
                raise ValueError(f"Thiếu ngoặc đóng: {expr!r}")
            pos += 1
            return inner
        if ch == "-" or (ch != "" and ch in _DIGITS):
            return literal()
        raise ValueError(f"Biểu thức sai cú pháp: {expr!r}")

    def parse_term():
        nonlocal pos
        node = factor()
        while peek() == "*":
            pos += 1
            node = combine("*", node, factor())
        return node

    def parse_expr():
        nonlocal pos
        node = parse_term()
        while peek() in ("+", "-"):
            op = text[pos]
            pos += 1
            node = combine(op, node, parse_term())
        return node

    try:
        result = parse_expr()
    except RecursionError as exc:
        raise ValueError("Biểu thức lồng quá sâu") from exc
    if peek() != "":
        raise ValueError(f"Ký tự thừa trong biểu thức: {expr!r}")
    return result


def _check_row(row, index):
    if not isinstance(row, dict):
        raise ValueError(f"Dòng {index} không phải dict")
    for key in ("id", "family"):
        if not isinstance(row.get(key), str) or not row[key]:
            raise ValueError(f"Dòng {index}: {key} phải là str khác rỗng")
    if not isinstance(row.get("expr"), str):
        raise ValueError(f"Dòng {index}: expr phải là str")
    if not isinstance(row.get("prompt"), list):
        raise ValueError(f"Dòng {index}: prompt phải là list")
    if row.get("split") not in _SPLIT_PRIORITY:
        raise ValueError(f"Dòng {index}: split không hợp lệ")


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là danh sách")
    heldout = set(heldout_families)
    keyed = []
    for index, row in enumerate(rows):
        _check_row(row, index)
        if row["family"] not in heldout and row["split"] == "heldout":
            raise ValueError(f"Dòng {index}: họ {row['family']!r} không được ở heldout")
        try:
            canonical = json.dumps(row, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Dòng {index}: không serialize được") from exc
        keyed.append((row["id"], _SPLIT_PRIORITY[row["split"]], canonical, row))
    keyed.sort(key=lambda item: item[:3])

    result = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids, seen_prompts, seen_fps = set(), set(), set()
    for task_id, _, _, row in keyed:
        digest = prompt_hash(row["prompt"])
        fingerprint = expr_fingerprint(row["expr"])
        if task_id in seen_ids or digest in seen_prompts or fingerprint in seen_fps:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(digest)
        seen_fps.add(fingerprint)
        target = "heldout" if row["family"] in heldout else row["split"]
        result[target].append(dict(row))
    return result


def _check_G(G):
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1")


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    if isinstance(p, bool) or not isinstance(p, (int, float)):
        raise ValueError("p phải là số")
    if not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p phải nằm trong [0, 1]")
    _check_G(G)
    if G == 1:
        return 1.0
    return float(p ** G + (1 - p) ** G)


def _passrate_map(passrates):
    if not isinstance(passrates, (list, tuple)):
        raise ValueError("passrates phải là danh sách")
    table = {}
    for index, row in enumerate(passrates):
        if not isinstance(row, dict):
            raise ValueError(f"Dòng {index} không phải dict")
        for key in ("id", "family"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"Dòng {index}: {key} phải là str khác rỗng")
        if not _is_int(row.get("c")) or not 0 <= row["c"] <= 8:
            raise ValueError(f"Dòng {index}: c phải là int trong [0, 8]")
        if "n" in row and (not _is_int(row["n"]) or row["n"] != 8):
            raise ValueError(f"Dòng {index}: n phải bằng 8")
        if row["id"] in table:
            raise ValueError(f"ID trùng: {row['id']}")
        table[row["id"]] = row
    return table


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    if not _is_int(n) or n < 0:
        raise ValueError("n phải là int không âm")
    if not _is_int(lo) or not _is_int(hi) or not 0 <= lo <= hi <= 8:
        raise ValueError("Cần 0 <= lo <= hi <= 8")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool")
    table = _passrate_map(passrates)
    eligible = sorted((row for row in table.values() if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} bài đủ điều kiện, cần {n}")
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    queues = {}
    for row in eligible:
        queues.setdefault(row["family"], []).append(row["id"])
    families = sorted(queues)
    cursor = {family: 0 for family in families}
    picked = []
    while len(picked) < n:
        for family in families:
            if len(picked) == n:
                break
            if cursor[family] < len(queues[family]):
                picked.append(queues[family][cursor[family]])
                cursor[family] += 1
    return picked


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    table = _passrate_map(passrates)
    _check_G(G)
    if not isinstance(ids, (list, tuple)):
        raise ValueError("ids phải là danh sách")
    if len(set(ids)) != len(ids):
        raise ValueError("ids có phần tử lặp")
    probs = []
    for task_id in ids:
        if not isinstance(task_id, str) or task_id not in table:
            raise ValueError(f"Thiếu ID trong passrates: {task_id!r}")
        probs.append(zero_std_prob(table[task_id]["c"] / 8, G))
    return math.fsum(probs) / len(probs) if probs else 0.0
