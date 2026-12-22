"""Frozen evaluation prompts for one-user Muse inference. No model output is used as input."""

CHAT = """냉장고에 달걀, 대파, 두부만 있어. 십 분 안에 만들 저녁 한 가지와 순서를 알려 줘.
퇴사하는 동료에게 쓸 짧고 따뜻한 카드 문구 세 개를 골라 줘.
두 달 뒤 첫 전시를 열 친구에게 줄 부담 없는 선물 다섯 가지를 이유와 함께 추천해 줘.
하루에 20분씩 일본어 듣기 공부를 하려는데 첫 일주일 계획을 짜 줘.
집에서 키우는 바질이 창문 쪽으로만 자라. 무엇부터 확인하면 좋을까?
Explain why a ceramic mug feels colder than a wooden spoon in the same kitchen.
회의가 30분밖에 없을 때 다섯 명이 공평하게 의견을 낼 수 있는 진행 순서를 알려 줘.
자전거와 지하철 통근의 장단점을 편도 6km 기준으로 짧게 비교해 줘.
Give me three ways to make a museum visit engaging for a curious nine-year-old.
친구가 빌려 간 책을 기분 상하지 않게 돌려달라고 할 메시지를 두 가지 말투로 써 줘.
고양이 사진을 스마트폰으로 찍을 때 역광을 활용하는 요령이 궁금해.
재택근무를 마친 뒤 일 생각을 끊기 위한 15분 루틴을 만들어 줘.
여름에 신발장 냄새를 줄이는 일상적인 관리법을 설명해 줘.
I keep buying notebooks I never use. Suggest a two-week experiment to break that habit.
독서모임 첫날 낯선 사람끼리 이야기하기 좋은 질문 여섯 개를 제안해 줘.
초보 캠핑 가족의 짐을 줄이려면 어떤 물건을 대여하는 게 좋을까?
공연장에서 앙코르가 왜 생겼는지 쉽게 설명해 줘.
한 달 동안 매일 한 장씩 사진을 찍으려 해. 첫 열흘 주제를 정해 줘.
Describe a low-cost way to organize loose cables under a shared desk.
작은 카페에 텀블러 사용을 권하는 안내문을 반말 없이 세 문장으로 써 줘.""".splitlines()

CODE = """Python으로 정수 스트림의 이동 평균을 내는 클래스를 작성해 줘. 창이 덜 찼을 때도 동작해야 해.
Write a TypeScript function that makes a discriminated union exhaustive using never. Include a tiny example.
PostgreSQL에서 orders(id, customer_id, created_at, amount)로 고객별 마지막 두 주문을 조회하는 SQL을 써 줘.
Implement a Rust iterator over adjacent pairs in a slice, including empty slices. Show a test.
자바스크립트에서 resize 이벤트용 debounce를 구현하고 취소 기능을 넣어 줘.
Write a Go function to count words in a UTF-8 text reader and propagate scanner errors.
파이썬에서 중첩된 딕셔너리를 점으로 구분한 경로로 평탄화해 줘. 빈 딕셔너리도 남겨 줘.
Use CSS grid to make a gallery with a variable number of equally sized columns and an accessible caption.
Create a Kotlin extension to rotate an immutable list by a signed offset with two tests.
C++17로 문자열의 괄호 짝을 검사하는 함수를 작성해 줘. 소괄호와 대괄호를 구분해 줘.
Implement a tiny CSV row encoder in Python without the csv module. Escape quotes, commas and newlines.
TypeScript로 배열의 원소 하나를 다른 인덱스로 옮기는 불변 함수를 만들어 줘.
Show a minimal React hook for the previous value of a prop, with an example that displays changes.
SQLite의 recursive CTE로 1부터 31까지 날짜 번호를 생성하고 주말을 표시하는 예시를 줘.
Implement a Java record for a 2D vector with dot product and normalization. Address zero length.
파이썬 비동기 함수에서 동시 작업 수를 3개로 제한하는 코드를 작성해 줘. 결과 순서는 보장해 줘.
Write a C function for binary search returning the first index at least as large as a given value.
Swift에서 Codable로 날짜가 누락될 수 있는 JSON 이벤트를 읽는 예제를 작성해 줘.
Explain and fix this Python bug with tests. def f(x, items=[]): items.append(x); return items
Write a TypeScript predicate that narrows unknown to an object with a string name and a numeric score.""".splitlines()

WRITE = """달에서 처음으로 눈을 본 우편배달부의 일기를 250자 정도로 써 줘.
매일 한 칸씩 작아지는 아파트에서 사는 두 자매의 이야기를 대화로 시작해 줘.
Write a four-stanza poem about a cracked blue plate. Avoid the word broken.
새벽 어시장을 배경으로 냄새와 소리만으로 장면을 묘사해 줘.
색깔을 모으는 도둑이 처음 흰색을 발견하는 어린이 동화를 들려줘.
무대에 의자 하나만 두고 할 수 있는 1인극 대본의 도입부를 써 줘.
Invent five names for a floating botanical garden and give each a one-line origin myth.
어느 날부터 모든 사람이 거꾸로 걷는 도시의 첫 뉴스 방송을 써 줘.
낡은 피아노 조율사가 마지막 일을 마치며 남긴 편지를 써 줘.
Write a noir opening set in a laundromat. The only witness is a missing sock.
오백 년 뒤에 발견될 타임캡슐에 넣을 시를 한국어 자유시로 써 줘.
첫 비행을 앞둔 종이비행기가 바람에게 건네는 독백을 만들어 줘.
안개 속 등대 불빛이 매일 다른 단어를 보내는 이야기의 반전을 세 가지 제안해 줘.
Describe the last day of a tiny neighborhood cinema from the projector's point of view.
잠을 대여하는 가게를 소재로 블랙코미디 예고편을 써 줘.
삼국시대에 엘리베이터가 있었다면 생겼을 해프닝을 짧은 콩트로 써 줘.
꿈속에서만 운영되는 식당의 메뉴 네 가지와 손님들의 후기를 써 줘.
Write twelve lines of dialogue between the wind and a stubborn kite, with no narration.
시간을 수리하는 기술자의 작업실을 촉감 중심으로 묘사해 줘.
도시 전체가 하루 동안 음악으로만 대화하게 되는 소설의 첫 세 문단을 써 줘.""".splitlines()

TASK = """한 상자에 18개씩 든 펜 7상자를 9명에게 똑같이 나누면 한 명당 몇 개인가? 숫자만 답해 줘.
Sort tulip, aster, iris, pine by length then alphabetically. Output a JSON array only.
회의록을 결정 사항과 담당자로 분리해 줘. 수연은 화요일까지 시안을 보내고 준은 금요일에 사진을 교체한다. 예산은 보류했다.
Translate into natural Korean twice, once casual and once formal. I might be ten minutes late, so please start without me.
기차가 08시 47분에 출발해서 2시간 38분 후에 도착한다. 도착 시각만 HH:MM 형식으로 답해 줘.
A cube is painted on every side then cut into 27 equal cubes. How many have exactly two painted faces? Briefly explain.
문장 속 장소와 시간을 JSON으로 추출해 줘. 다음 목요일 오후 세 시 시청 동문 앞에서 만나요.
25개 중 7개가 파란 공이다. 한 번 뽑을 때 파란 공일 확률을 백분율로 숫자만 답해 줘.
Rewrite this in plain English in under 20 words. The implementation of the proposal is contingent upon approval by the committee.
A는 B보다 늦게, C보다 일찍 왔다. D는 B보다 일찍 왔다. 도착 순서를 쉼표로 구분해 줘.
금요일부터 100일 후 무슨 요일인지 요일만 써 줘.
Convert 2 hours 15 minutes to seconds. Give only the integer.
다음 제품 평을 장점과 단점으로 나눠 요약해 줘. 충전이 금방 끝나고 가볍지만 손잡이가 작고 표시등이 눈부시다.
Find the median and mean of 2, 9, 7, 4, 13. Give a short explanation.
두 정수의 합은 47이고 차는 9다. 큰 수만 적어 줘.
Translate into English for a formal invoice. 입금 확인 후 영업일 기준 이틀 안에 발송합니다.
교실 의자 53개를 8개씩 한 줄로 놓으면 최소 몇 줄 필요한가? 숫자만 답해 줘.
Which is the odd one out among basalt, granite, oak, marble? Answer with just the word.
다음 문장을 공손한 업무 메일로 바꿔 줘. 파일이 누락됐으니 다시 보내 주세요. 가능하면 오늘 중으로요.
A tank starts with 70 liters. Every hour it loses 6 and gains 2. After 8 hours how many liters remain? Return only digits.""".splitlines()

ANSWERS = {
    1: "14",
    5: "11:25",
    8: "28",
    11: "일요일",
    12: "8100",
    15: "28",
    17: "7",
    18: "oak",
    20: "38",
}


def long_case(i):
    """Ten document styles at two lengths, with independent content and questions."""
    kind = (i - 1) // 2
    size = 4096 if i % 2 else 16384
    subject, field = [
        ("orchard", "humidity"),
        ("theater", "seats"),
        ("telescope", "exposure"),
        ("reservoir", "volume"),
        ("studio", "duration"),
        ("station", "wind"),
        ("warehouse", "capacity"),
        ("greenhouse", "temperature"),
        ("trail", "distance"),
        ("gallery", "visitors"),
    ][kind]
    labels = ["amber", "blue", "cedar", "dawn", "elm", "fjord", "green", "hill"]
    # With this tokenizer, four of the subject names use one fewer token.
    count = (size - 200) // (20 if kind in (4, 5, 6, 9) else 21)
    target = (i * 37 + 13) % (count - 2) + 1
    start = 10000 + i * 1000
    lines = []
    for j in range(count):
        value = (11239 * j + 733 * i) % 80000 + 10000
        if j == target:
            answer = str(value)
        label = labels[(j * 7 + i) % len(labels)]
        lines.append(
            f"{subject} {start + j} | section {label} | {field} {value} | cycle {j % 19} | state {'closed' if j % 5 == 0 else 'open'}"
        )
    key = start + target
    if kind < 5:
        q = (
            f"Return only the {field} number of {subject} {key}."
            if i % 2
            else f"위 자료의 {subject} {key}에 해당하는 {field} 값만 숫자로 답해 줘."
        )
    else:
        answer = None
        q = [
            (
                "Write a Python generator to read the rows and skip closed stations.",
                "TypeScript로 구역별 wind 최댓값을 구하는 코드를 작성해 줘.",
            ),
            (
                "이 자료에 맞는 SQL 테이블과 구역별 평균을 조회하는 쿼리를 작성해 줘.",
                "Give a Python data class and a parser for these warehouse records.",
            ),
            (
                "Explain the schema and summarize the first three records in Korean.",
                "이 자료를 인계받는 분석가를 위한 필드 설명과 품질 점검표를 작성해 줘.",
            ),
            (
                "Convert the final four records to a JSON array with named fields.",
                "첫 다섯 행의 위치 번호와 거리만 마크다운 표로 바꿔 줘.",
            ),
            (
                "Suggest three charts a museum curator could build with these records and name the axes.",
                "위 기록에서 열린 전시관 집계에 필요한 절차를 한국어로 단계별로 설명해 줘.",
            ),
        ][kind - 5][(i - 1) % 2]
    return ("long" + str(i).zfill(2), "\n".join(lines + [q]), answer, 192)


def requests():
    """Round robin. Reserve every fifth case of each category for validation."""
    for i in range(1, 21):
        for name, group, limit in (
            ("chat", CHAT, 192),
            ("code", CODE, 256),
            ("write", WRITE, 256),
            ("task", TASK, 192),
        ):
            yield (
                f"{name}{i:02d}",
                group[i - 1],
                ANSWERS.get(i) if name == "task" else None,
                limit,
            )
        yield long_case(i)


def extended():
    """Two fixed examples per category with enough room for longer answers."""
    selected = {
        "chat01",
        "chat02",
        "code01",
        "code02",
        "write01",
        "write02",
        "task06",
        "task13",
        "long13",
        "long18",
    }
    for name, text, check, _ in requests():
        if name in selected:
            yield name, text, check, 768
