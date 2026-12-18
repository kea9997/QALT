"""Benchmark Exact or compare Fast and Turbo on a dedicated QALT server.

This clears the server's KV cache and changes its policy between requests.
Use a private snapshot namespace. No model downloads or external API calls.
"""
import argparse
import ast
import json
import re
import time
import urllib.error
import urllib.request

MODEL = "deepseek-v4.1-flash-1214-iq2-xxs"
SPEED_CASES = ("numbers", "code", "math", "ko")
CASES = {
    "ko": "한국의 사계절 특징과 각 계절별 대표적인 음식, 문화 행사를 구체적이고 자연스러운 한국어로 길게 설명해줘.",
    "math": "Solve step by step: Find the sum of all integers n from 1 to 100 such that n^2 + 3n + 2 is divisible by 6. Show all modular arithmetic cases clearly.",
    "code": "Write a clean, well-documented Python LRU cache with TTL expiration and thread safety using RLock, plus a comprehensive pytest test suite.",
    "numbers": "List the numbers from 1 to 200 in order, formatted as '1: 1, 2: 4, 3: 9, ...' showing each integer and its square.",
    "facts": "조선 세종대왕이 훈민정음을 창제한 연도와 반포한 연도, 그리고 자음의 상형 원리를 정확하고 간결하게 한국어로 설명해줘.",
    "prefill": (
        "In modern Mixture-of-Experts language models, sparse routing activates only a small subset of feed-forward "
        "experts per token while storing hundreds of gigabytes of weights across VRAM, pinned host memory, and NVMe storage. "
        "Careful scheduling overlaps PCIe and disk transfers with Tensor Core attention and quantized matrix multiplication. "
    ) * 82 + "\n\nRemember the verification code COBALT-7392. Reply in one sentence confirming the code.",
}

QUALITY_CASES = {
    "sort": ("Sort these integers in ascending order, preserving duplicates. Return only a JSON array. "
             "14, -3, 0, 11, 4, -12, 8, 4, 7, 1, 19, -6, 22, 10, 18, 12"),
    "extract": ("아래 기록의 도시별 기온을 주어진 순서대로 JSON 배열로만 답해. 각 항목의 키는 city와 temp야. "
                "서울은 2도, 부산은 9도, 대전은 영하 1도, 광주는 6도, 춘천은 영하 7도."),
    "trace": ("Return only the final Python list printed, no explanation.\n"
              "a = list(range(14))\na[2:7] = [21, -4, 17]\na.reverse()\nprint(a)"),
    "logic": ("All owls are birds. Some birds can swim. Does this imply some owls can swim? "
              "Explain in one short sentence, then end with YES or NO on its own line."),
}

MERGE = ("Write just one Python function merge_ranges(items) that returns a sorted list of merged closed "
         "intervals as tuples. Accept unsorted pairs, merge touching endpoints, handle empty input, and do "
         "not mutate the original. Use only the standard library.")
FOLLOW = "위 함수에 [(5,9),(1,4),(3,6),(12,12)]를 넣으면 반환값이 뭐야? 결과만 한 줄로 알려줘."

# Keep answer keys outside the request. The free-form facts answer still
# needs review, since naming the two years says nothing about its anatomy.
AUDIT_CASES = {
    "initials": ("훈민정음 초성의 기본자 다섯 개를 각각 호환 자모 한 글자로 JSON 배열에 담아. "
                 "가획자와 이체자를 제외해. 설명은 생략해.", ["ㄱ", "ㄴ", "ㅁ", "ㅅ", "ㅇ"]),
    "anatomy": ("훈민정음에서 ㄱ, ㄴ, ㅁ, ㅅ, ㅇ이 본뜬 발음 기관을 순서대로 번호로만 답해. "
                "1 입, 2 목구멍, 3 혀뿌리가 목구멍을 막는 모습, 4 이, 5 혀가 윗잇몸에 닿는 모습. "
                "정수 5개의 JSON 배열만 출력해.", [3, 5, 1, 4, 2]),
    "eviction": ("A capacity-2 least-recently-used cache removes expired entries before eviction. "
                 "At t=0 insert A (no expiry), then B (TTL 1). At t=2 insert C (no expiry). "
                 "List the live keys in oldest-to-newest order as a JSON array of strings only.", ["A", "C"]),
    "trace2": ("다음 Python 코드가 출력할 리스트만 알려줘.\na = list(range(10))\n"
               "a[1:4] = [11, 12]\nprint(a[::-1])", [9, 8, 7, 6, 5, 4, 12, 11, 0]),
    "negatives": ("Return exactly one JSON array containing all negative integers from "
                  "[7,-1,8,0,-3,-1,2,9,-5] in original order including duplicates.", [-1, -3, -1, -5]),
    "price": ("제품 가격은 8000원이다. 먼저 15%를 할인하고, 할인된 가격에 배송비 2500원을 한 번 더한다. "
              "결제 총액을 쉼표 없이 숫자만 답해줘.", 9300),
}


def audit_check(label, answer):
    try:
        value = json.loads(answer)
    except (ValueError, RecursionError):
        return False
    expected = AUDIT_CASES[label][1]
    if label == "initials":
        return (isinstance(value, list) and all(isinstance(x, str) for x in value)
                and sorted(value) == sorted(expected))
    return json.dumps(value) == json.dumps(expected)


def read_chat(response, started):
    """Measure time to visible text. Never evaluate generated code."""
    reason, content = [], []
    first = done = finish = stats = usage = None
    limited = None
    for line in response:
        if line.strip() == b"data: [DONE]":
            done = time.monotonic() - started
            break
        if not line.startswith(b"data: "):
            continue
        event = json.loads(line[6:])
        if "error" in event:
            raise RuntimeError(event["error"])
        if "usage" in event:
            stats, usage = event["metrics"], event["usage"]
            limited = event.get("thinking_limited")
            if "expert_io" in event:
                stats["expert_io"] = event["expert_io"]
        for choice in event.get("choices", []):
            finish = choice.get("finish_reason") or finish
            delta = choice["delta"]
            if delta.get("reasoning_content"):
                reason.append(delta["reasoning_content"])
            if delta.get("content"):
                if first is None:
                    first = time.monotonic() - started
                content.append(delta["content"])
    if not (done and finish and stats and usage):
        raise RuntimeError("incomplete chat stream")
    answer = "".join(content)
    msg = dict(role="assistant", content=answer)
    if reason:
        msg["reasoning_content"] = "".join(reason)
    return msg, dict(answer=answer, finish=finish, n=usage["completion_tokens"],
                     content_s=first, wall_s=done, thinking_limited=limited, **stats)


def quality_check(label, answer):
    text = re.sub(r"^```(?:json|python)?\s*|\s*```$", "", answer.strip())
    if label == "logic":
        return bool(text and text.splitlines()[-1].strip().upper() == "NO")
    try:
        value = json.loads(text)
    except ValueError:
        return False
    if label == "sort":
        return value == sorted([14, -3, 0, 11, 4, -12, 8, 4, 7, 1, 19, -6, 22, 10, 18, 12])
    if label == "trace":
        a = list(range(14))
        a[2:7] = [21, -4, 17]
        return value == a[::-1]
    if label == "extract":
        return value == [dict(city=k, temp=v) for k, v in
                         zip(["서울", "부산", "대전", "광주", "춘천"], [2, 9, -1, 6, -7])]
    raise ValueError(label)


def checks(label, answer, finish=None):
    # These are diagnostic signals, not a substitute for reading the output.
    result = {"nonempty": bool(answer.strip())}
    if label in AUDIT_CASES:
        result["correct"] = audit_check(label, answer)
    if label in QUALITY_CASES:
        result["correct"] = quality_check(label, answer)
    if label == "prefill":
        result["recall"] = "COBALT-7392" in answer
    if label == "facts":
        result["years"] = "1443" in answer and "1446" in answer
    if label == "math":
        total = sum(i for i in range(1, 101) if (i*i + 3*i + 2) % 6 == 0)
        result["contains_sum"] = bool(re.search(rf"(?<!\d){total}(?!\d)", answer.replace(",", "")))
    if label == "code":
        result["has_class_and_lock"] = "class " in answer and "RLock" in answer
    if label == "follow":
        result["correct"] = "".join(answer.split()) == "[(1,9),(12,12)]"
    if label in ("merge", "code"):
        blocks = re.findall(r"```(?:py|python)?[ \t]*\n(.*?)\n```", answer, re.S)
        try:
            trees = [ast.parse(b) for b in (blocks or [answer])]
            # A complete class followed by a truncated test block isn't
            # a completed answer even if the first fenced block parses.
            result["parseable"] = bool(answer.count("```") % 2 == 0 and all(tree.body for tree in trees))
            result["stopped_with_parsed_code"] = result["parseable"] and finish == "stop"
            if label == "code":
                result["test_count"] = sum(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                                           and node.name.startswith("test_")
                                           for tree in trees for node in ast.walk(tree))
            if label == "merge":
                result["defined"] = any(isinstance(n, ast.FunctionDef) and n.name == "merge_ranges"
                                        for tree in trees for n in tree.body)
        except (ValueError, SyntaxError, RecursionError):
            result["parseable"] = False
    if label in ("ko", "facts"):
        result["korean"] = len(re.findall("[가-힣]", answer)) > len(re.findall("[一-龥]", answer))
    if label == "numbers":
        # An answer may quote the question's example before starting its list.
        starts = list(re.finditer(r"(?m)^\s*(?:-\s*)?1:\s*1\b", answer))
        listing = answer[starts[-1].start():] if starts else answer
        if finish == "length":
            # A partially generated final integer is not a completed field.
            listing, trimmed = re.subn(r"\d+:\s*\d+\Z", "", listing)
            result["unconfirmed_tail"] = bool(trimmed)
        pairs = re.findall(r"(\d+):\s*(\d+)(?=,|\s|$)", listing)
        result["pairs"] = len(pairs)
        result["squares"] = bool(pairs) and all(
            int(i) == k and int(v) == k*k for k, (i, v) in enumerate(pairs, 1))
        result["complete"] = result["squares"] and len(pairs) == 200
    return result


def throughput(rows):
    count = sum(row["n"] - 1 for row in rows)
    elapsed = sum((row["n"] - 1) / row["decode_tok_s"] for row in rows)
    return count / elapsed


def bench(port, rounds, limit, mode, suite="paired"):
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def api(path, data=None):
        body = None if data is None else json.dumps(data).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/{path}", body,
                                     {"Content-Type": "application/json"})
        # A control response can reach the client just before the previous
        # handler releases the decoder gate. Never replay a generation.
        for attempt in range(6):
            try:
                with http.open(req, timeout=180) as response:
                    return json.load(response)
            except urllib.error.HTTPError as exc:
                if (exc.code != 409 or path not in ("api/config", "api/reset-kv")
                        or attempt == 5):
                    raise
                exc.close()
                time.sleep(.05 * (attempt+1))

    initial = api("health")
    fixed = suite.split("-", 1)[0] if suite.startswith(("exact", "adaptive")) else None
    if fixed:
        suite = suite.replace(fixed, "fixed", 1)
    if fixed:
        if (not initial["loaded"] or initial["model"] != MODEL or initial["tc_prefill"]
                or initial["preset"] != fixed or initial["prefill_mode"] != "full"):
            raise RuntimeError("Start the dedicated 1214 server with the requested preset and full prefill")
    elif not initial["loaded"] or initial["model"] != MODEL or not initial["tc_prefill"]:
        raise RuntimeError("Start the dedicated 1214 server with --tc-prefill --prefill-vram-only")

    def run(label, prompt, preset, n):
        # In matched mode exercise Turbo's resolver against an explicit Fast
        # tier. These fixtures have fixed, verified lengths and an empty KV.
        tier = mode
        if mode == "matched":
            tier = "auto" if preset == "turbo" else ("vram-only" if label == "prefill" else "full")
        if fixed:
            tier = "full"
        else:
            api("api/config", {"preset": preset, "prefill_mode": tier})
        api("api/reset-kv", {})
        res = api("v1/chat/completions", dict(model=MODEL, max_tokens=n, temperature=0,
                  top_p=1, reasoning_effort="none", messages=[dict(role="user", content=prompt)]))
        ch = res["choices"][0]
        answer = ch["message"]["content"] or ""
        timing = res["timings"]
        health = api("health")
        assert health["preset"] == preset and health["prefill_mode"] == tier
        if tier == "auto":
            assert timing["effective_prefill"] == ("vram-only" if label == "prefill" else "full")
        assert res["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
        assert timing["decode_tok_s"] > 0 and timing["prefill_tok_s"] > 0
        row = dict(case=label, preset=preset, mode=tier, finish=ch["finish_reason"],
                   checks=checks(label, answer, ch["finish_reason"]),
                   prompt=res["usage"]["prompt_tokens"], n=res["usage"]["completion_tokens"],
                   answer=answer, **timing)
        if "expert_io" in res:
            row["expert_io"] = res["expert_io"]
        print(json.dumps(row, ensure_ascii=False), flush=True)
        return row

    try:
        if suite == "audit":
            prompts = {**QUALITY_CASES, **{k: v[0] for k, v in AUDIT_CASES.items()}, "facts": CASES["facts"]}
            for i, (label, prompt) in enumerate(prompts.items()):
                for preset in (("exact", "turbo") if i % 2 else ("turbo", "exact")):
                    run(label, prompt, preset, 512 if label == "facts" else 192)
            return
        if suite in ("chat", "interactive", "fixed-chat", "fixed-quality", "fixed-reuse", "fixed-code"):
            if not fixed:
                api("api/config", {"preset": "turbo", "prefill_mode": "auto"})
            history = []
            labels = (("sort", "trace", "extract", "logic", "merge", "follow", "facts", "code")
                      if suite == "chat" else tuple(AUDIT_CASES))
            if suite == "fixed-reuse":
                labels = ("merge", "follow")
            elif suite == "fixed-quality":
                labels = (*QUALITY_CASES, *AUDIT_CASES)
            elif suite == "fixed-code":
                labels = ("code",)
            elif fixed:
                labels = ("trace", "logic", "merge", "follow")
            for label in labels:
                if label != "follow":
                    api("api/reset-kv", {})
                    history = []
                prompt = (AUDIT_CASES[label][0] if label in AUDIT_CASES else
                          {**QUALITY_CASES, **CASES, "merge": MERGE, "follow": FOLLOW}[label])
                history.append(dict(role="user", content=prompt))
                body = dict(model=MODEL, messages=history, max_tokens=8192, temperature=.6,
                            top_p=.95, reasoning_effort="low", stream=True, stream_options={"include_usage": True})
                if suite == "fixed-reuse":
                    body["temperature"] = 0
                req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                        json.dumps(body).encode(), {"Content-Type": "application/json", "X-QALT-Client": "web"})
                started = time.monotonic()
                with http.open(req, timeout=240) as response:
                    msg, row = read_chat(response, started)
                if fixed and row["thinking_limited"]:
                    raise RuntimeError("Reasoning was interrupted")
                history.append(msg)
                health = api("health")
                if fixed and (health["preset"] != fixed or health["prefill_mode"] != "full"):
                    raise RuntimeError("Server settings changed during the test")
                print(json.dumps(dict(case=label, preset=health["preset"], checks=checks(label, row["answer"],
                                 row["finish"]), **row), ensure_ascii=False), flush=True)
                if suite == "fixed-reuse":
                    assert row["finish"] == "stop" and not row["thinking_limited"]
                    if label == "merge":
                        prompt_len = row["new_tokens"]
                        assert row["n"] > 128, "need to wrap the live KV ring"
                        continue
                    # Replay the identical serialized request with empty KV.
                    api("api/reset-kv", {})
                    started = time.monotonic()
                    with http.open(req, timeout=240) as response:
                        cold_msg, cold = read_chat(response, started)
                    print(json.dumps(dict(case="cold_follow", **cold), ensure_ascii=False), flush=True)
                    assert row["cached_tokens"] == prompt_len - 1 and cold["cached_tokens"] == 0
                    assert row["new_tokens"] + row["cached_tokens"] == cold["new_tokens"]
                    assert cold_msg == msg and cold["n"] == row["n"] and cold["finish"] == "stop"
                    assert not cold["thinking_limited"] and checks(label, msg["content"])["correct"]
            return
        if suite in ("speed", "fixed"):
            preset = fixed or "turbo"
            run("warmup", "한국어로 반갑게 인사해줘.", preset, 32)
            rows = []
            for r in range(rounds):
                labels = SPEED_CASES if r % 2 == 0 else SPEED_CASES[::-1]
                for label in labels:
                    rows.append(run(label, CASES[label], preset, limit))
            print(json.dumps(dict(rounds=rounds, decode_tok_s=throughput(rows),
                                  code_tok_s=throughput([x for x in rows if x["case"] == "code"]),
                                  all_at_limit=all(row["n"] == limit for row in rows))))
            if fixed:
                for label, prompt in QUALITY_CASES.items():
                    run(label, prompt, preset, 192)
                for label, (prompt, _) in AUDIT_CASES.items():
                    run(label, prompt, preset, 192)
            return
        if suite == "quality":
            for i, (label, prompt) in enumerate(QUALITY_CASES.items()):
                for preset in (("fast", "turbo") if i % 2 else ("turbo", "fast")):
                    run(label, prompt, preset, 192)
            run("numbers", CASES["numbers"], "turbo", 1800)
            return
        for preset in ("fast", "turbo"):
            run("warmup", "안녕, 한 줄로 인사해줘.", preset, 32)
        for r in range(rounds):
            for i, (label, prompt) in enumerate(CASES.items()):
                order = ("fast", "turbo")
                for preset in (order[::-1] if (i + r) % 2 else order):
                    run(label, prompt, preset, {"facts": 512, "prefill": 64}.get(label, limit))
    finally:
        if not fixed:
            api("api/config", {k: initial[k] for k in ("preset", "prefill_mode")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--suite", choices=["paired", "speed", "quality", "chat", "audit", "interactive",
                                            "exact", "exact-chat", "exact-quality", "exact-reuse", "exact-code",
                                            "adaptive", "adaptive-chat", "adaptive-quality", "adaptive-code"],
                        default="paired", help="audit pairs Exact/Turbo, interactive streams its extra cases at low effort")
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--prefill-mode", choices=["matched", "vram-only", "cap16", "zero-ssd", "full"],
                        default="matched", help="matched uses full on short cases and VRAM only for 5108 tokens")
    args = parser.parse_args()
    if args.rounds < 1 or args.tokens < 2:
        parser.error("Need at least one round and two tokens")
    bench(args.port, args.rounds, args.tokens, args.prefill_mode, args.suite)
