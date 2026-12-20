// Generated from nano/compare/{llama,qalt,mtp}.json. Columns are prefill and decode in tok/s.
window.results = {
  "512": [
    [
      1396.82,
      82.12
    ],
    [
      2383.27,
      138.96
    ],
    [
      2381.71,
      157.27
    ]
  ],
  "4096": [
    [
      1579.06,
      78.38
    ],
    [
      3283.29,
      128.66
    ],
    [
      3120.45,
      169.27
    ]
  ],
  "16384": [
    [
      1557.12,
      76.82
    ],
    [
      3402.53,
      125.26
    ],
    [
      3266.96,
      144.68
    ]
  ],
  "130944": [
    [
      1209.55,
      67.77
    ],
    [
      2831.33,
      107.77
    ],
    [
      2794.47,
      145.3
    ]
  ]
};

// From nano-256k.json. Previous and updated builds, each [prefill, decode].
window.nano256 = {
  "512": [[2276.4, 168.8], [2651.5, 168.3]],
  "4096": [[3997.3, 183.5], [4057.2, 183.2]],
  "16384": [[4127.8, 169.6], [4159.0, 169.2]],
  "32768": [[3976.1, 168.5], [3946.9, 168.1]],
  "262016": [[2777.8, 126.0], [2620.0, 125.4]]
};
// Completed requests in prompt order, with decode in tok/s.
window.nanoTasks = [
  ["Merge sorted lists", "정렬 목록 병합", 207.7],
  ["Explain GPU splits", "GPU 분할 설명", 175.3],
  ["Powers in JSON", "거듭제곱 JSON", 215.9],
  ["Book dataclass", "데이터 클래스", 200.8],
  ["CSV multiples", "배수 CSV", 219.3],
  ["FastAPI startup", "FastAPI 진단", 179.8],
  ["Pytest suite", "pytest 작성", 194.4],
  ["Dates in JSON", "날짜 JSON", 212.4],
  ["Flatten a dict", "중첩 사전", 201.2],
  ["CSV aggregation", "CSV 집계", 178.6],
  ["Review plan", "코드 검토 계획", 187.2],
  ["Streaming diagnosis", "스트리밍 진단", 172.2]
];
