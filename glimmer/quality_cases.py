"""Deterministic, synthetic, held-out-from-the-prompt tasks for Glimmer."""

import random
from dataclasses import dataclass

SIZES = {"quick": 50, "standard": 100, "full": 500, "competitive": 500}
GROUPS = ("math", "code", "long", "tool", "json", "dialog")
LENGTHS = [4] * 60 + [8] * 24 + [16] * 10 + [32] * 3 + [64] * 2 + [128]


@dataclass
class Case:
    key: str
    messages: list
    expected: object
    cap: int
    tools: list | None = None
    target: int = 0

    @property
    def group(self):
        return self.key.split("-")[0]


def user(t):
    return {"role": "user", "content": t}


def arithmetic(i, r):
    a, b, c = r.randint(21, 92), r.randint(3, 17), r.randint(2, 9)
    tasks = [
        (
            f"{a} boxes each have {b} red and {c} blue pens. How many pens in total?",
            a * (b + c),
        ),
        (
            f"{a}명과 {b}명을 차 한 대당 {c}명씩 태우려면 차는 최소 몇 대인가?",
            (a + b + c - 1) // c,
        ),
        (f"Return the remainder of {a} times {b} divided by {c}.", a * b % c),
        (
            f"정가 {a * 100}원 상품을 {b}% 할인한 금액으로 {c}개 구입하면 총 얼마인가?",
            a * (100 - b) * c,
        ),
        (f"Count multiples of {c} from {b} to {a} inclusive.", a // c - (b - 1) // c),
        (f"두 정수의 합은 {a + b}, 차는 {a - b}다. 두 정수의 곱은?", a * b),
        (
            f"A train runs at {60 + b * 6} km/h for {c * 10} minutes. Distance in km?",
            (10 + b) * c,
        ),
        (
            f"{a}일 후가 월요일이라면 오늘로부터 {a + b}일 후는 무슨 요일인가? 월요일은 1이고 일요일은 7이다.",
            b % 7 + 1,
        ),
        (f"The mean of {a}, {b}, x is {a + c}. Find x.", 3 * (a + c) - a - b),
        (
            f"가로 {a}, 세로 {b}인 직사각형에서 가로와 세로를 각각 {c}씩 늘리면 넓이가 얼마나 늘어나는가?",
            c * (a + b + c),
        ),
        (
            f"How many unordered pairs can be chosen from {b + c} distinct items?",
            (b + c) * (b + c - 1) // 2,
        ),
        (
            f"매일 {b}개를 받고 {c}개를 쓴다. 처음에 {a + c * 10}개였다면 10일 후 개수는?",
            a + b * 10,
        ),
        (
            f"Two taps fill {a} and {b} litres per minute. A drain removes {c} per minute. Net gain after {b} minutes?",
            (a + b - c) * b,
        ),
        (f"등차수열 첫 항 {b}, 공차 {c}, 항의 개수 {a}. 마지막 항은?", b + c * (a - 1)),
        (
            f"How many minutes from {b - 2:02}:45 until {b + c - 2:02}:20 on the same day?",
            60 * c - 25,
        ),
        (f"정수 x에 대해 {b}x + {c} = {b * a + c} 이면 x는?", a),
        (f"Smallest integer strictly above {a} divisible by {b}?", (a // b + 1) * b),
        (f"어떤 수의 {c}%가 {a * c}이다. 그 수의 {b}%는?", a * b),
        (
            f"Compute the sum of the first {b} terms of an arithmetic series starting at {a} with step {c}.",
            b * (2 * a + (b - 1) * c) // 2,
        ),
        (f"정수 {a}, {b}, {c}, {a + b}, {a + c + b}의 중앙값은?", a),
    ]
    t, v = tasks[i % len(tasks)]
    return [user(t + " Return just the integer, no unit or explanation.")], v


def coding(i, r):
    n = r.randint(3, 30) * 5 + i // 20
    tasks = [
        (f"absolute difference between x and y plus {n}", lambda x, y: abs(x - y) + n),
        (f"larger of x and y minus {n}", lambda x, y: max(x, y) - n),
        (
            f"clamp x+y to the inclusive range [-{n}, {n}]",
            lambda x, y: min(n, max(-n, x + y)),
        ),
        (
            f"remainder of x minus y modulo {n}, always nonnegative",
            lambda x, y: (x - y) % n,
        ),
        (f"square of the sum of x and y, then add {n}", lambda x, y: (x + y) ** 2 + n),
        (f"x times {n} if x is odd, otherwise y", lambda x, y: x * n if x % 2 else y),
        (
            f"distance from x to {n} plus distance from y to {n}",
            lambda x, y: abs(x - n) + abs(y - n),
        ),
        (f"ceiling of (x+y) divided by {n}", lambda x, y: -(-(x + y) // n)),
        (
            f"smaller of the two absolute values multiplied by {n}",
            lambda x, y: min(abs(x), abs(y)) * n,
        ),
        (
            f"1 when both inputs are strictly greater than {n}, otherwise 0",
            lambda x, y: int(min(x, y) > n),
        ),
        (
            f"sum of positive inputs only plus {n}",
            lambda x, y: max(0, x) + max(0, y) + n,
        ),
        (f"largest multiple of {n} at most x+y", lambda x, y: (x + y) // n * n),
        (f"median of x, y and {n}", lambda x, y: sorted((x, y, n))[1]),
        (
            f"unsigned last decimal digit of the product of x, y and {n + 1}",
            lambda x, y: abs(x * y * (n + 1)) % 10,
        ),
        (f"x-y if x exceeds {n}, else y-x", lambda x, y: x - y if x > n else y - x),
        (
            f"amount by which the absolute difference exceeds {n}, with minimum 0",
            lambda x, y: max(0, abs(x - y) - n),
        ),
        (
            f"1 if x and y have the same remainder modulo {n}, else 0",
            lambda x, y: int(x % n == y % n),
        ),
        (
            f"product of x plus {n} and y minus {n}, i.e. two factors",
            lambda x, y: (x + n) * (y - n),
        ),
        (f"absolute difference between x times {n} and y", lambda x, y: abs(x * n - y)),
        (
            f"floor of the sum of the squares of x and y divided by {n}",
            lambda x, y: (x * x + y * y) // n,
        ),
    ]
    task, fn = tasks[i % len(tasks)]
    inputs = [
        (0, 0),
        (-1, 1),
        (1, -1),
        (-8, -9),
        (n, n),
        (n + 1, n + 2),
        (n - 1, n + 1),
        (2 * n, n),
        (-n, -n - 1),
        (n + 3, 3),
    ]
    inputs.extend((r.randint(-300, 300), r.randint(-300, 300)) for _ in range(10))
    prompt = (
        "Write only Python code for def f(x, y): with one return expression. "
        "Inputs are signed integers. Return an integer, not a bool. Compute the "
        + task
        + ". Use only integer literals, x, y, + - * // % **, comparisons, and/or/not, "
        "conditional expressions, abs, min, max, int. No imports, assignments or comments."
    )
    return [user(prompt)], [[x, y, fn(x, y)] for x, y in inputs]


def lookup(i, r):
    target = LENGTHS[i] * 1024
    width = target // 14 + 30
    base = 100000 + i * 8900
    col = ("stock", "rating", "quota", "level", "score")[i % 5]
    pos = (0.04, 0.24, 0.5, 0.74, 0.94)[(i // 2) % 5]
    index = int((target - 256) / 14 * pos)
    value = r.randrange(10000, 99999)
    miss = i % 13 == 12
    key = base + index if not miss else base + width + 3
    records = []
    for j in range(width):
        v = value if j == index else r.randrange(10000, 99999)
        records.append(f"item {base + j} | {col} {v} | zone {r.randint(10, 99)}\n")
    query = (
        f"Return only the {col} of item {key}."
        if i % 2 == 0
        else f"item {key}의 {col} 값만 숫자로 답해 줘."
    )
    return (
        [
            user(
                "Inventory records\n"
                + "".join(records)
                + "\n"
                + query
                + " If absent return MISSING."
            )
        ],
        ("MISSING" if miss else str(value)),
        target,
    )


def function_call(i, r):
    key = f"R{r.randint(10000, 99999)}"
    z = r.choice(["Rome", "Paris", "Busan", "Seoul", "Tokyo"])
    n = 3 * (i // 10) + r.randint(2, 4)
    t = bool(i // 10 % 2)
    rows = [
        (
            "lookup_order",
            "Look up an order by its ID",
            {"order_id": key},
            f"Look up order {key}.",
        ),
        (
            "get_weather",
            "Fetch a weather forecast",
            {"city": z, "days": i // 10 + 1},
            f"{z}의 {i // 10 + 1}일간 날씨를 조회해 줘.",
        ),
        (
            "find_books",
            "Search books by title with result limit",
            {"title": f"Orbit {key}", "limit": n},
            f"Find up to {n} books with title 'Orbit {key}'.",
        ),
        (
            "convert_distance",
            "Convert kilometers to miles",
            {"kilometers": n},
            f"{n}킬로미터를 마일로 변환해 줘.",
        ),
        (
            "filter_stock",
            "List stock in a warehouse including or excluding empty shelves",
            {"warehouse": key, "include_empty": t},
            f"List stock at {key}. {'Include' if t else 'Exclude'} empty shelves.",
        ),
        (
            "track_parcel",
            "Track a parcel by shipping number",
            {"tracking": key},
            f"배송 번호 {key}의 택배 위치를 조회해 줘.",
        ),
        (
            "train_times",
            "Find trains departing a city after a certain hour",
            {"origin": z, "hour": i // 10 + 8},
            f"Find trains from {z} after {i // 10 + 8}:00.",
        ),
        (
            "read_sensor",
            "Read a sensor in a specified unit",
            {"sensor_id": key, "unit": "C" if t else "F"},
            f"{key} 센서 온도를 {'섭씨(C)' if t else '화씨(F)'}로 읽어 줘.",
        ),
        (
            "check_rooms",
            "Check availability by city, number of nights and guest count",
            {"city": z, "nights": n, "guests": n % 4 + 1},
            f"Check rooms in {z} for {n} nights, {n % 4 + 1} guests.",
        ),
        (
            "query_invoice",
            "Look up an invoice by number",
            {"invoice_no": key},
            f"청구서 번호 {key}를 조회해 줘.",
        ),
    ]
    idx = i % len(rows)
    name, _, args, text = rows[idx]
    pool = [idx] + r.sample([j for j in range(len(rows)) if j != idx], 3)
    r.shuffle(pool)
    tools = []
    for j in pool:
        fn, desc, params, _ = rows[j]
        props = {
            k: {"type": {str: "string", int: "integer", bool: "boolean"}[type(v)]}
            for k, v in params.items()
        }
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": fn,
                    "description": desc,
                    "parameters": {
                        "type": "object",
                        "properties": props,
                        "required": list(props),
                        "additionalProperties": False,
                    },
                },
            }
        )
    return (
        [user(text + " Use exactly one appropriate tool now, without any text.")],
        [name, args],
        tools,
    )


def structured(i, r):
    a, b, c = r.sample(range(10, 90), 3)
    key = f"Z{r.randint(100, 999)}"
    tasks = [
        (
            f"Record {key} has {a} units. Keys id (string), units (integer).",
            {"id": key, "units": a},
        ),
        (
            f"IDs {a}, {b}, {c}. Key ids with an ascending integer array.",
            {"ids": sorted([a, b, c])},
        ),
        (
            f"Order {key} has {a} paid and {b} unpaid items. Use order and counts (paid, unpaid) as a nested object.",
            {"order": key, "counts": {"paid": a, "unpaid": b}},
        ),
        (
            f"Keys code (string) and active (boolean). {key} is {'active' if a > b else 'inactive'}.",
            {"code": key, "active": a > b},
        ),
        (
            f"Key name is {key}. Set missing phone to null.",
            {"name": key, "phone": None},
        ),
        (
            f"Keys min and max of the integers {a}, {b}, {c}.",
            {"min": min(a, b, c), "max": max(a, b, c)},
        ),
        (
            f"Key stock is an array of objects with keys id and qty. In order: {key} has {b}, {key}X has {c}.",
            {"stock": [{"id": key, "qty": b}, {"id": key + "X", "qty": c}]},
        ),
        (
            f"Product {key} costs {a} per item for {b} items. Return keys sku and total.",
            {"sku": key, "total": a * b},
        ),
        (
            f"Key values contains the integers greater than {b} in original order from [{a}, {b}, {c}].",
            {"values": [v for v in (a, b, c) if v > b]},
        ),
        (
            f"Key point is an object with integer fields x={a} and y={-b}. Key label is {key}.",
            {"point": {"x": a, "y": -b}, "label": key},
        ),
    ]
    text, expected = tasks[i % 10]
    return [
        user(
            text + " Reply with the exact JSON object only, no other keys, no Markdown."
        )
    ], expected


def dialog(i, r):
    a, b, c = r.sample(range(10000, 99000), 3)
    req, answer = [
        ("What is the current red code?", c),
        ("What was the original red code?", a),
        ("What is the blue code now?", b),
        ("지금 빨간색 코드는?", c),
        ("맨 처음 설정했던 빨간색 코드는?", a),
    ][i % 5]
    return [
        user(f"Ticket {i // 2}. Remember red={a}, blue={b}."),
        {"role": "assistant", "content": "Saved both codes."},
        user(f"Change only red to {c}. Keep the other code."),
        {"role": "assistant", "content": "Red updated."},
        user(req + " Reply with digits only."),
    ], str(answer)


def cases(mode="full", seed=1512):
    """Smaller runs are exact prefixes. Each block of ten covers all six groups."""
    for k in range(SIZES[mode] // 10):
        for name in GROUPS:
            for i in range(2 * k, 2 * k + 2) if name in GROUPS[:4] else [k]:
                key = f"{name}-{i + 1:03d}"
                r = random.Random(f"{seed}-{key}")
                if name == "long":
                    messages, expected, target = lookup(i, r)
                    yield Case(key, messages, expected, 192, target=target)
                elif name == "tool":
                    messages, expected, tools = function_call(i, r)
                    yield Case(key, messages, expected, 320, tools)
                else:
                    fn = {
                        "math": arithmetic,
                        "code": coding,
                        "json": structured,
                        "dialog": dialog,
                    }[name]
                    yield Case(key, *fn(i, r), 384 if name == "code" else 256)
