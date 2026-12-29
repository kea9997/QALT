"use strict";
const get = id => document.getElementById(id);
const repo = "https://github.com/kea9997/QALT";
const docs = repo + "/blob/main/";
const starts = {
  glimmer: {
    shell:"POWERSHELL",commands:".\\qalt-install.cmd",
    note:["Windows · Python 3.13 x64 with py · CUDA 13 driver · 24 GB VRAM. Leave 25 GB free. Double-click qalt-install.cmd in an extracted source kit, or run the commands above. Review model terms before downloading 19.3 GB.",
          "Windows · 64비트 Python 3.13과 py · CUDA 13 드라이버 · VRAM 24GB. 디스크 25GB를 확보하세요. 압축을 푼 뒤 qalt-install.cmd를 더블클릭하거나 위 명령을 실행하세요. 모델 19.3GB 다운로드 전 약관을 확인하세요."],
    url:["docs/GLOBAL.md","README_KO.md"]
  },
  int4: {
    shell:"BASH",commands:"export MODEL=/path/to/INT4\nexport ASSISTANT=/path/to/INT4-assistant\nexport QALT_API_KEY=\"$(python -c 'import secrets; print(secrets.token_urlsafe(32))')\"\nbash glimmer/build.sh\npython -m glimmer.launch",
    note:["Linux · CUDA 13.2 and PyTorch required. Set both weight paths before running. QALT selects available RTX 3090 cards. Pass --device 0 to use only one.",
          "리눅스 · CUDA 13.2와 PyTorch가 필요합니다. 두 가중치 경로를 지정하세요. 사용 가능한 RTX 3090을 자동 선택합니다. 한 장만 쓰려면 --device 0을 붙이세요."],
    url:["docs/GLOBAL.md","README_KO.md"]
  },
  nano: {
    shell:"BASH", commands:"mkdir -p models\n# Download both GGUF files into models/ first.\npython3 nano/prepare_mtp.py\nQALT_NANO_CONTEXT=262144 bash nano/start.sh",
    note:["Linux · CUDA 13.2 · Python 3.11+. Save both GGUF files in QALT/models/ before preparing MTP. The last command selects the experimental 256K build. Omit QALT_NANO_CONTEXT for 128K.", "리눅스 · CUDA 13.2 · Python 3.11 이상. MTP 준비 전에 GGUF 두 개를 QALT/models/에 저장하세요. 마지막 명령은 실험용 256K 빌드를 선택합니다. QALT_NANO_CONTEXT를 생략하면 기본값은 128K입니다."],
    url:["nano/README.md#reproduce-the-benchmark-model","nano/README.md#reproduce-the-benchmark-model"]
  },
  windows: {
    shell:"DEVELOPER POWERSHELL",commands:".\\setup.ps1 -Build\n.\\qalt.cmd doctor",
    note:["Use an x64 MSVC shell with CUDA 13, Rust and Python 3.12. This builds the engine and checks your system. See the guide for model files.",
          "CUDA 13, Rust, Python 3.12를 준비하고 MSVC x64 개발자 PowerShell에서 빌드와 환경 점검을 실행하세요. 모델 준비 방법은 아래 안내를 참고하세요."],
    url:["REFERENCE.md#quick-start","REFERENCE_KO.md#빠른-시작"]
  },
  deepseek: {
    shell:"BASH",commands:"python3 src/install_1214.py",
    note:["Zen 3 compatible CPU · 128 GB RAM tested · CUDA 13.2. This installs acceleration assets. Follow the guide to prepare the seven model shards and stage the engine.",
          "Zen 3 호환 CPU · RAM 128GB 실측 · CUDA 13.2. 위 명령은 가속 파일을 설치합니다. 아래 안내에 따라 모델 파일 7개를 준비하고 엔진을 빌드하세요."],
    url:["docs/LINUX_MULTIGPU.md","docs/LINUX_MULTIGPU.md"]
  }
};
let ko = Number(new URL(location.href).searchParams.get("lang")==="ko");
const query = new URL(location.href).searchParams;
let metric = query.get("metric")==="prefill"?0:1;
if (Object.hasOwn(window.results,query.get("tokens"))) get("length").value=query.get("tokens");
// Links shared before the 256K build carry only the legacy token count.
const suite = get("suite");
const group = get("group");
const prefix = get("prefix");
const workload = get("workload");
if ([...workload.options].some(o=>o.value===query.get("workload"))) workload.value=query.get("workload");
if ([...prefix.options].some(o=>o.value===query.get("count"))) prefix.value=query.get("count");
if ([...group.options].some(o=>o.value===query.get("group"))) group.value=query.get("group");
if ([...suite.options].some(o=>o.value===query.get("suite"))) suite.value=query.get("suite");
else if (Object.hasOwn(window.results,query.get("tokens"))) suite.value="legacy";
let target=["parity","v270","v250","v240"].includes(suite.value)?(/Win/.test(navigator.platform)?"glimmer":"int4"):["v180","concise","glimmer"].includes(suite.value)?"glimmer":"nano";
const words = document.querySelectorAll("[data-ko]");
words.forEach(el=>el.dataset.en=el.textContent);
function tabs(id,attr,selected){
  get(id).querySelectorAll("button").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset[attr]===String(selected))));
}
function guide(){
  const item=starts[target];
  tabs("pick","target",target);
  get("commands").textContent="git clone "+repo+".git\ncd QALT\n"+item.commands;
  get("shell").textContent=item.shell;
  get("note").textContent=item.note[ko];
  get("guide").href=docs+item.url[ko];
  get("copy").textContent=ko?"복사":"Copy";
}
function bars(labels,values,digits=1){
  get("bars").replaceChildren(...values.map((v,i)=>{
    const row=document.createElement("div");
    row.className="row";
    if (v===Math.max(...values)) row.classList.add("peak");
    row.innerHTML="<b></b><div class='track'><i></i></div><output></output>";
    row.querySelector("b").textContent=labels[i];
    row.querySelector("i").style.width=(100*v/Math.max(...values))+"%";
    row.querySelector("output").textContent=v.toLocaleString("en-US",{maximumFractionDigits:digits,minimumFractionDigits:digits})+" tok/s";
    return row;
  }));
}
function chart(){
  const tasks=suite.value==="tasks", legacy=suite.value==="legacy";
  get("bars").classList.toggle("current",!legacy);
  const text=(id,en,kr)=>{ get(id).textContent=ko?kr:en; };
  get("legacyPrompt").hidden=!legacy;
  const concise=suite.value==="concise";
  const glimmer=concise||suite.value==="glimmer";
  get("csv").href=concise?"glimmer-v170.csv":"glimmer-100.csv";
  get("groupLabel").hidden=get("csv").hidden=!glimmer;
  get("metric").parentElement.hidden=tasks||glimmer;
  get("method").href=docs+(legacy?"docs/NANO_COMPARE.md":"docs/NANO_256K.md");
  tabs("metric","m",metric);
  get("permalink").hidden=true;
  get("share").textContent=ko?"이 그래프 링크 복사":"Copy chart link";
  const update=suite.value==="v180";
  get("prefixLabel").hidden=!update;
  get("workloadLabel").hidden=!["v240","v250","v270"].includes(suite.value);
  const currentSuite=suite.value==="v270";
  workload.querySelector('[value="edit"]').hidden=!currentSuite;
  if(!currentSuite && workload.value==="edit") workload.value="total";
  workload.querySelector('[value="total"]').textContent=currentSuite?(ko?"전체 18건":"All 18 requests"):(ko?"전체 14건":"All 14 requests");
  if(currentSuite){
    get("metric").parentElement.hidden=true;
    get("method").href=repo+"/blob/v2.7.0/docs/Glimmer-2.7.md";
    const [base,current,gain]={
      total:[150.28,160.67,6.92], uneven:[188.72,217.57,15.28],
      equal:[236.62,255.98,8.18], "long-first":[52.63,55.14,4.77],
      refill:[86.23,93.00,7.85], edit:[360.90,363.27,0.66]
    }[workload.value];
    bars(["Basalt 0.11.0","QALT 2.7"],[base,current],2);
    text("protocol","RTX 5090 Laptop · Glimmer 30B NVFP4 · Up to four slots","RTX 5090 Laptop · Glimmer 30B NVFP4 · 최대 4슬롯");
    text("difference","Queue throughput was "+gain.toFixed(2)+"% higher than Basalt.","전체 대기열 처리량이 Basalt보다 "+gain.toFixed(2)+"% 높았습니다.");
    text("sample","Median of six timed passes, including queueing and prefill.","예열 후 6회 중앙값입니다. 대기와 입력 처리를 포함합니다.");
    text("fine","QALT had lower median first-token latency in 17 of 18 requests and finished sooner in 14. Edits were within measurement variation. Basalt used local pipes. QALT ran in process.","18건 중 첫 토큰은 17건, 완료 시간은 14건에서 더 빨랐습니다. 코드 편집은 편차 범위였습니다. Basalt는 로컬 파이프, QALT는 프로세스 내부에서 측정했습니다.");
    return;
  }
  if(suite.value==="v250"){
    get("metric").parentElement.hidden=true;
    get("method").href=repo+"/blob/v2.5.0/docs/Glimmer-2.5.md#packed-attention-and-four-slot-retest";
    // Medians from glimmer-2.5-packed-4slots.jsonl, with warm-up excluded.
    const [base,current,gain]={
      total:[115.32,121.80,5.63],
      uneven:[190.64,220.58,15.71],
      equal:[234.34,250.90,7.07],
      "long-first":[53.18,53.60,0.78],
      refill:[86.81,94.55,8.91]
    }[workload.value];
    bars(["Basalt 0.11.0","QALT 2.5"],[base,current],2);
    text("protocol","RTX 5090 Laptop · Glimmer 30B NVFP4 · Four-slot limit",
         "RTX 5090 Laptop · Glimmer 30B NVFP4 · 최대 4슬롯");
    text("difference","QALT delivered "+gain.toFixed(2)+"% higher queue throughput than Basalt.",
         "QALT의 전체 대기열 처리량이 Basalt보다 "+gain.toFixed(2)+"% 높았습니다.");
    text("sample","Median of three runs after warm-up, including queue time, prefill and generation.",
         "예열 후 3회 중앙값입니다. 대기, 입력 처리, 생성을 모두 포함합니다.");
    text("fine","Across all 42 individual timings, QALT delivered the first token sooner 41 times and finished sooner 38 times. Basalt used native pipes and QALT ran in process.",
         "전체 42회 측정 중 QALT가 첫 토큰은 41회, 완료는 38회 빨랐습니다. Basalt는 파이프 통신을 포함했고 QALT는 프로세스 내부에서 측정했습니다.");
    return;
  }
  if(suite.value==="v240"){
    get("metric").parentElement.hidden=true;
    get("method").href=repo+"/blob/v2.4.0/docs/Glimmer-2.4.md";
    // Generated tokens / complete wall time. Totals use full trial medians.
    const [b2,q2,b4,q4,g2,g4]={
      total:[98.13,109.94,114.06,124.01,12.04,8.73],
      uneven:[144.00,164.02,189.37,226.91,13.90,19.82],
      equal:[161.51,200.00,235.07,256.76,23.83,9.23],
      "long-first":[52.72,55.09,52.59,55.15,4.51,4.86],
      refill:[76.21,84.72,86.52,91.93,11.17,6.26]
    }[workload.value];
    const slot=ko?"슬롯":" slots";
    bars(["Basalt · 2"+slot,"QALT · 2"+slot,"Basalt · 4"+slot,"QALT · 4"+slot],[b2,q2,b4,q4],2);
    text("protocol","RTX 5090 Laptop · Glimmer 30B NVFP4 · throughput by slot limit",
         "RTX 5090 Laptop · Glimmer 30B NVFP4 · 동시 요청 상한별 처리량");
    text("difference","QALT throughput rose "+g2+"% over Basalt with two slots and "+g4+"% with four.",
         "Basalt 대비 QALT 처리량은 2슬롯에서 "+g2+"%, 4슬롯에서 "+g4+"% 높았습니다.");
    text("sample","Median of three timed runs after warm-up. Includes queueing, prefill and generation.",
         "예열 후 3회 중앙값입니다. 대기, 입력 처리, 생성을 모두 포함합니다.");
    text("fine","Identical inputs and output counts. Basalt ran over pipes and QALT ran in process. In a separate KO DFlash 2 API check, 100/100 replies finished and 19/19 graded answers matched.",
         "입력과 출력량을 맞췄습니다. Basalt는 파이프 통신을 포함했고 QALT는 프로세스 내부에서 측정했습니다. 별도 KO DFlash 2 API 검사에서는 100건 모두 답변을 마쳤고 채점한 19건 모두 정답이었습니다.");
    return;
  }
  if(suite.value==="parity"){
    get("method").href=docs+(ko?"REFERENCE_KO.md#rtx-3090과-rtx-5090-laptop-비교":"glimmer/README.md#rtx-3090-vs-rtx-5090-laptop");
    if(metric===0){
      text("protocol","One RTX 3090 24 GB · Glimmer 1.5 30B INT4 QAT + KO-DFlash2 · before and after SM86 INT8 Tensor Core prefill",
           "RTX 3090 24GB 한 장 · Glimmer 1.5 30B INT4 QAT + KO-DFlash2 · SM86 INT8 Tensor Core 프리필 적용 전후");
      bars(ko?["4K · 적용 전","4K · INT8","16K · 적용 전","16K · INT8"]:["4K · Before","4K · INT8","16K · Before","16K · INT8"],
           [1785.5,2899.8,1735.6,2779.6]);
      text("difference","Prefill throughput rose 62.4% at 4K and 60.2% at 16K. The RTX 3090 reached the high end of the RTX 5090 Laptop’s 4K range (2,400–2,850+ tok/s) and matched its speed at 16K.",
           "프리필 처리량이 4K에서 62.4%, 16K에서 60.2% 늘었습니다. RTX 3090은 4K에서 RTX 5090 Laptop의 실측 범위(2,400–2,850+ tok/s) 상단에 도달했고 16K에서도 동등한 속도를 냈습니다.");
      text("sample","The default QALT_SM86_INT8_PREFILL=all keeps attention in layers 0..3 in exact FP16, following G16’s bf16-first approach. Set QALT_SM86_INT8_PREFILL=mlp for MLP only or QALT_SM86_INT8_PREFILL=0 to disable INT8 prefill.",
           "기본값 QALT_SM86_INT8_PREFILL=all은 G16의 bf16-first와 같은 방식으로 첫 네 레이어(0..3)의 어텐션을 FP16으로 유지합니다. QALT_SM86_INT8_PREFILL=mlp는 MLP에만 INT8을 적용하고 QALT_SM86_INT8_PREFILL=0은 INT8 프리필을 끕니다.");
      text("fine","On-demand vision used 0.0 MiB of permanent VRAM and took 1.06 s end to end (305.3 tok/s decode). KO-DFlash2 (--assistant ko) sped up Korean prose by 8.8% with 768/768 identical tokens. Warm Sleep woke in 1.44 s and HostPrefix restored 1,990/2,006 tokens in 19.5 ms.",
           "온디맨드 비전의 상주 VRAM은 0.0 MiB였고 이미지 인코딩부터 답변까지 1.06초가 걸렸습니다(생성 305.3 tok/s). KO-DFlash2(--assistant ko)로 한국어 산문 생성이 8.8% 빨라졌고 768토큰이 모두 일치했습니다. 웜 슬립 복귀는 1.44초, HostPrefix의 KV 복원은 19.5 ms(1,990/2,006토큰)가 걸렸습니다.");
      return;
    }
    text("protocol","Glimmer 1.5 30B · fresh100 · same 100 prompts · low effort · T=0 · pooled decode",
         "Glimmer 1.5 30B · fresh100 · 동일한 프롬프트 100개 · low · T=0 · 종합 생성 속도");
    bars(["RTX 3090","RTX 5090 Laptop"],[189.20,169.09],2);
    text("difference","The RTX 3090 decoded 11.9% faster. Both GPUs passed 19/19 exact checks (100%). On the RTX 3090, 98/100 prompts stopped naturally.",
         "RTX 3090의 생성 속도가 11.9% 빨랐습니다. 두 GPU 모두 정답 일치 검사 19건을 모두 통과했고(100%) RTX 3090에서는 100건 중 98건이 자연 종료됐습니다.");
    text("sample","With KO-DFlash2 and INT8 prefill on the RTX 3090, total runtime fell from 199.92 s to 149.88 s, saving 50.0 s. Peak readings were 62°C, 68% fan speed and 299 W.",
         "RTX 3090에서 KO-DFlash2와 INT8 프리필을 사용하자 전체 실행 시간이 199.92초에서 149.88초로 50.0초 줄었습니다. 최고 온도는 62°C, 최대 팬 속도는 68%, 최대 소비 전력은 299W였습니다.");
    text("fine","In the v1.9.2 six-case test, the RTX 3090 reached 198.89 tok/s in auto (97.2% of the Laptop’s 204.59 tok/s), including 393.4 tok/s on tool and 218.8 tok/s on ko_think. With drafting off it reached 49.17 tok/s vs 41.32 tok/s (+19.0%).",
         "v1.9.2의 6개 사례에서 RTX 3090의 auto 생성 속도는 198.89 tok/s로 Laptop(204.59 tok/s)의 97.2%였습니다. tool은 393.4 tok/s, ko_think는 218.8 tok/s였습니다. off에서는 49.17 tok/s로 Laptop(41.32 tok/s)보다 19.0% 빨랐습니다.");
    return;
  }
  if(update){
    // Cumulative counts in fresh100 order, matching glimmer-v180.csv.
    const groups={
      10:[161.55,166.41,12.36,11.85,9,3,9],
      20:[151.52,163.60,25.80,23.51,19,5,17],
      30:[158.61,166.02,36.67,34.74,29,8,27],
      40:[164.38,169.99,48.45,46.45,38,11,36],
      50:[166.11,170.50,59.31,57.35,48,13,46],
      60:[164.74,169.59,70.64,68.03,57,15,55],
      70:[167.84,172.70,81.77,79.07,67,15,65],
      80:[166.83,170.65,95.20,92.04,76,16,74],
      90:[166.96,170.23,107.96,104.59,85,18,83],
      100:[165.56,169.09,119.83,116.06,95,19,91]
    };
    const n=Number(prefix.value);
    const [before,after,oldTime,newTime,oldStops,graded,same]=groups[n];
    get("csv").hidden=false;
    get("csv").href="glimmer-v180.csv";
    get("metric").parentElement.hidden=true;
    get("method").href=docs+"docs/G16.md#glimmer-v180-results";
    text("protocol","Glimmer 30B · RTX 5090 Laptop · pooled decode including reasoning",
         "Glimmer 30B · RTX 5090 Laptop · 추론을 포함한 종합 디코드");
    bars(ko?["기존 지시","새 지시"]:["Previous","Updated"],[before,after],2);
    text("difference",`Natural stops: ${oldStops}/${n} → ${n}/${n}. Total time: ${oldTime.toFixed(2)} → ${newTime.toFixed(2)} s.`,
         `자연 종료 ${oldStops}/${n} → ${n}/${n} · 총 시간 ${oldTime.toFixed(2)}초 → ${newTime.toFixed(2)}초`);
    text("sample",`First ${n} requests · ${graded}/${graded} exact checks in both runs · ${same} identical token sequences`,
         `처음 ${n}건 누적 · 두 설정 모두 정답 ${graded}/${graded} · ${same}건의 출력 토큰 일치`);
    text("fine",`Dec 23, 2026 · One interleaved run, same decoder and caps. System instructions changed for ${n-same} requests. Speed includes changes in answer length and content.`,
         `2026년 12월 23일 · 같은 디코더와 출력 한도로 교차 측정 1회. ${n-same}건의 시스템 지시가 달라져 답변 길이와 내용도 속도에 영향을 줬습니다.`);
    return;
  }
  if(concise){
    // v1.6 and v1.7 decode, total time, prior stops, requests, styled requests.
    const groups = {
      all:[117.65,163.65,206.94,119.20,28,100,78], chat:[98.65,127.79,39.92,18.38,0,20,20],
      code:[153.41,253.25,34.28,14.71,1,20,20], write:[82.85,112.29,62.72,24.14,0,20,19],
      task:[204.14,231.34,13.99,9.84,16,20,9], long:[155.16,164.03,56.03,52.14,11,20,10],
      "4k":[156.30,185.16,14.73,12.00,5,10,5], "16k":[154.11,149.66,41.31,40.14,6,10,5],
      holdout:[110.46,177.77,42.11,21.49,6,20,15]
    };
    const [prior,current,oldTime,newTime,stops,n,styled]=groups[group.value];
    text("protocol","Glimmer 30B · RTX 5090 Laptop · pooled decode including reasoning",
         "Glimmer 30B · RTX 5090 Laptop · 추론 토큰을 포함한 전체 생성 속도");
    bars(["v1.6.0","v1.7.0"],[prior,current],2);
    text("difference",`Natural stops rose from ${stops}/${n} to ${n}/${n}. Total time fell from ${oldTime.toFixed(2)} to ${newTime.toFixed(2)} seconds.`,
         `자연 종료가 ${stops}/${n}건에서 ${n}/${n}건으로 늘었습니다. 총 소요 시간은 ${oldTime.toFixed(2)}초에서 ${newTime.toFixed(2)}초로 줄었습니다.`);
    text("sample",`Same user messages · revised system instructions on ${styled}/${n} requests · 192 or 256 tokens · one warm run per build`,
         `같은 사용자 질문 · ${n}건 중 ${styled}건에서 시스템 지시문 변경 · 192 또는 256토큰 한도 · 예열 후 버전별 1회`);
    text("fine","Across all 100 requests, v1.7.0 passed 19/19 exact checks. Output fell from 19,138 to 11,950 tokens. Median time to first token rose from 59.4 to 78.9 ms. Natural stops do not measure correctness.",
         "전체 100건 중 정답을 채점한 19건이 모두 맞았습니다. 생성 토큰은 19,138개에서 11,950개로 줄고 첫 토큰 지연 중앙값은 59.4ms에서 78.9ms로 늘었습니다. 자연 종료는 정답 여부와 별개입니다.");
    get("method").href=docs+"docs/G16.md#glimmer-v170-results";
    return;
  }
  if(glimmer){
    const groups = {
      all:[97.52,117.65,92,95,100], chat:[86.43,98.65,17,17,20],
      code:[129.59,153.41,19,19,20], write:[68.20,82.85,20,20,20],
      task:[165.46,204.14,20,19,20], long:[115.41,155.16,16,20,20],
      "4k":[125.29,156.30,8,10,10], "16k":[107.50,154.11,8,10,10],
      holdout:[93.08,110.46,18,18,20]
    };
    const [base,current,decode,total,n]=groups[get("group").value];
    const gain=((current/base-1)*100).toFixed(1);
    text("protocol","Glimmer 1.5 30B NVFP4 · RTX 5090 Laptop 24 GB · pooled decode including reasoning",
         "Glimmer 1.5 30B NVFP4 · RTX 5090 Laptop 24GB · 추론 토큰을 포함한 전체 생성 속도");
    bars(["Basalt v0.10.0","QALT v1.6.0"],[base,current],2);
    text("difference",`QALT gained ${gain}% in pooled decode. It decoded faster on ${decode}/${n} prompts and finished sooner on ${total}/${n}.`,
         `QALT의 전체 생성 속도가 ${gain}% 높았습니다. ${n}개 중 ${decode}개에서 생성이 빨랐고 ${total}개에서 먼저 끝났습니다.`);
    text("sample","Same weights and prompts · one run after warm-up · greedy · no prompt reuse · 192 or 256 output tokens",
         "동일 가중치와 입력 · 예열 후 1회 · 그리디 생성 · 입력 캐시 미사용 · 출력 한도 192 또는 256토큰");
    text("fine","Across all 100 prompts each engine hit the cap 72 times. QALT had 10 empty replies and passed 18/19 exact checks. Basalt had 7 empty replies and passed 19/19.",
         "전체 100개에서 두 엔진 모두 72회 한도에 도달했습니다. 본문이 없는 답변은 QALT 10개, Basalt 7개였고 정답 검사는 각각 18/19, 19/19였습니다.");
    get("method").href=docs+"docs/G16.md#streaming-nvfp4-mlp-weights";
    return;
  }
  if(legacy){
    text("protocol","v1.4.0 · 128K window · identical prompt IDs · 128 forced output tokens",
         "v1.4.0 · 128K 문맥 · 동일한 입력 토큰 · 128토큰 강제 생성");
    text("fine","The local llama.cpp reference used standard CUDA kernels. QALT + MTP uses a separate draft head.",
         "로컬 llama.cpp는 기본 CUDA 커널을 사용했습니다. QALT + MTP는 별도의 초안 모델을 사용합니다.");
    return legacyChart();
  }
  if(tasks){
    text("protocol","Decode speed for each completed request, in prompt order.",
         "12개 요청의 생성 속도를 입력 순서로 표시합니다.");
    bars(window.nanoTasks.map(row=>row[ko]),window.nanoTasks.map(row=>row[2]));
    text("difference","Mean decode rose from 191.8 to 195.4 tok/s (+1.9%). Six requests exceeded 200 tok/s.",
         "평균 생성 속도는 191.8에서 195.4 tok/s로 1.9% 올랐습니다. 6개 요청이 200 tok/s를 넘었습니다.");
    text("sample","47–74 input tokens · 251–761 output tokens · one completion per task and build",
         "입력 47~74토큰 · 출력 251~761토큰 · 빌드별로 각 요청을 한 번씩 끝까지 생성");
    text("fine","The mean weights all 12 requests equally. Pooling tokens and decode time gives 193.0 tok/s. All outputs matched the previous build token for token.",
         "각 요청에 같은 가중치를 적용했습니다. 전체 토큰 수를 전체 생성 시간으로 나눈 값은 193.0 tok/s입니다. 모든 응답이 이전 빌드와 토큰 단위로 일치했습니다.");
    return;
  }
  const lengths=Object.keys(window.nano256);
  bars(lengths.map(n=>Number(n).toLocaleString("en-US")+(ko?"토큰":" tokens")),
       lengths.map(n=>window.nano256[n][1][metric]));
  text("protocol","CUDA source · 256K window · 128 forced output tokens · no prompt reuse",
       "CUDA 소스 코드 · 256K 문맥 · 128토큰 강제 생성 · 입력 캐시 미사용");
  text("difference",metric?"At 16K, Nano generated 169.2 tok/s. With 262,016 input tokens, it generated 125.4 tok/s.":"Prefill peaked at 4,159 tok/s on the 16K prompt. At full capacity it fell 5.7% from the earlier 2,777.8 tok/s.",
       metric?"16K 입력에서 169.2 tok/s, 262,016토큰 입력에서 125.4 tok/s로 생성했습니다.":"프리필은 16K 입력에서 4,159 tok/s로 가장 빨랐습니다. 문맥을 모두 채우면 이전 2,777.8 tok/s보다 5.7% 낮았습니다.");
  text("sample","Median of three runs at 4K and two at 16K. One run at each other length.",
       "4K는 3회, 16K는 2회 중앙값입니다. 나머지 길이는 한 번씩 측정했습니다.");
  text("fine","The last run filled all 262,144 positions. The 195.4 tok/s average comes from the separate 12-request benchmark.",
       "마지막 시험은 입력과 출력으로 262,144토큰을 모두 사용했습니다. 평균 195.4 tok/s는 별도의 요청 12개에서 측정한 값입니다.");
}
function legacyChart(){
  const n=get("length").value;
  const values = window.results[n].map(pair=>pair[metric]);
  bars(["llama.cpp", "QALT", "QALT + MTP"],values,2);
  const delta=100*(values[2]/values[1]-1);
  const rate=Math.abs(delta).toFixed(1)+"%";
  const label=metric?(ko?"생성":"decode"):(ko?"프리필":"prefill");
  get("difference").textContent=ko
    ? "같은 입력에서 QALT의 MTP를 켜면 "+label+" 속도가 "+rate+(delta>=0?" 올랐습니다.":" 낮아졌습니다.")
    : "With MTP enabled, QALT’s "+label+" rate "+(delta>=0?"rose":"fell")+" by "+rate+" on this prompt.";
  get("sample").textContent=n==="130944"?(ko?"엔진별 1회 측정 · 입력 캐시 미사용":"One run per engine · no prompt reuse"):(ko?"엔진별 3회 측정 중앙값 · 입력 캐시 미사용":"Median of three runs per engine · no prompt reuse");
}
function render(){
  document.documentElement.lang=ko?"ko":"en";
  words.forEach(el=>el.textContent=ko?el.dataset.ko:el.dataset.en);
  get("lang").textContent=ko?"English":"한국어";
  document.querySelector("[data-doc]").href=ko?docs+"README_KO.md":repo+"#readme";
  document.querySelector(".version").href=repo+"/releases/tag/v2.9.0";
  guide(); chart();
}
get("lang").onclick=()=>{
  ko=1-ko;
  const url=new URL(location.href);
  if(ko)url.searchParams.set("lang","ko"); else url.searchParams.delete("lang");
  history.replaceState(null,"",url);render();
};
get("share").onclick=async()=>{
  const url=new URL(location.pathname,location.origin);
  url.searchParams.set("suite",suite.value);
  if(suite.value==="legacy") url.searchParams.set("tokens",get("length").value);
  if(["v240","v250","v270"].includes(suite.value)) url.searchParams.set("workload",workload.value);
  else if(suite.value==="v180") url.searchParams.set("count",prefix.value);
  else if(["concise","glimmer"].includes(suite.value)) url.searchParams.set("group",group.value);
  else if(suite.value!=="tasks") url.searchParams.set("metric",metric?"decode":"prefill");
  if(ko) url.searchParams.set("lang","ko");
  url.hash="results";
  try {
    await navigator.clipboard.writeText(url.href);
    get("share").textContent=ko?"링크 복사됨":"Link copied";
  } catch {
    const field=get("permalink");
    field.value=url.href;field.hidden=false;field.select();
  }
};
suite.onchange=group.onchange=prefix.onchange=workload.onchange=chart;
get("length").onchange=chart;
document.querySelectorAll("[data-m]").forEach(el=>el.onclick=()=>{metric=Number(el.dataset.m);chart()});
document.querySelectorAll("[data-target]").forEach(el=>el.onclick=()=>{target=el.dataset.target;guide()});
get("copy").onclick=async()=>{
  try{
    await navigator.clipboard.writeText(get("commands").textContent);
    get("copy").textContent=ko?"복사됨":"Copied";
  }catch{
    const range=document.createRange();
    range.selectNodeContents(get("commands"));
    getSelection().removeAllRanges();getSelection().addRange(range);
    get("copy").textContent=ko?"직접 복사":"Select & copy";
  }
};
render();
