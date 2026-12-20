"use strict";
const get = id => document.getElementById(id);
const repo = "https://github.com/kea9997/QALT";
const docs = repo + "/blob/main/";
const starts = {
  nano: {
    shell:"BASH", commands:"bash nano/start.sh",
    note:["Linux x86-64 · CUDA 13.2 · Python 3.11+. Before the last command, put the target IQ3_XXS GGUF and mtp.gguf in models/ or set NANO_MODEL_PATH and NANO_MTP_PATH.",
          "리눅스 x86-64 · CUDA 13.2 · Python 3.11 이상. 마지막 명령 실행 전에 models/에 IQ3_XXS GGUF와 mtp.gguf를 넣거나 NANO_MODEL_PATH와 NANO_MTP_PATH를 지정하세요."],
    url:["nano/README.md#build-and-run","nano/README.md#build-and-run"]
  },
  windows: {
    shell:"DEVELOPER POWERSHELL",commands:".\\setup.ps1 -Build\n.\\qalt.cmd doctor",
    note:["Use an x64 MSVC shell with CUDA 13, Rust and Python 3.12. This builds the engine and checks your system. See the guide for model files.",
          "CUDA 13, Rust, Python 3.12를 준비하고 MSVC x64 개발자 PowerShell에서 빌드와 환경 점검을 실행하세요. 모델 준비 방법은 아래 안내를 참고하세요."],
    url:["README.md#quick-start","README_KO.md#빠른-시작"]
  },
  deepseek: {
    shell:"BASH",commands:"python3 src/install_1214.py",
    note:["Zen 3 compatible CPU · 128 GB RAM tested · CUDA 13.2. This installs acceleration assets. Follow the guide to prepare the seven model shards and stage the engine.",
          "Zen 3 호환 CPU · RAM 128GB 실측 · CUDA 13.2. 위 명령은 가속 파일을 설치합니다. 아래 안내에 따라 모델 파일 7개를 준비하고 엔진을 빌드하세요."],
    url:["docs/LINUX_MULTIGPU.md","docs/LINUX_MULTIGPU.md"]
  }
};
let ko = Number(new URL(location.href).searchParams.get("lang")==="ko");
let target = "nano", metric = 1;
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
function chart(){
  const n=get("length").value;
  const values = window.results[n].map(pair=>pair[metric]);
  const labels=["llama.cpp", "QALT", "QALT + MTP"];
  tabs("metric","m",metric);
  get("bars").replaceChildren(...values.map((v,i)=>{
    const row=document.createElement("div");
    row.className="row";
    row.innerHTML="<b></b><div class='track'><i></i></div><output></output>";
    row.querySelector("b").textContent=labels[i];
    row.querySelector("i").style.width=(100*v/Math.max(...values))+"%";
    row.querySelector("output").textContent=v.toLocaleString("en-US",{maximumFractionDigits:2,minimumFractionDigits:2})+" tok/s";
    return row;
  }));
  get("sample").textContent=n==="130944"?(ko?"엔진별 1회 측정 · 입력 캐시 미사용":"One run per engine · no prompt reuse"):(ko?"엔진별 3회 측정 중앙값 · 입력 캐시 미사용":"Median of three runs per engine · no prompt reuse");
}
function render(){
  document.documentElement.lang=ko?"ko":"en";
  words.forEach(el=>el.textContent=ko?el.dataset.ko:el.dataset.en);
  get("lang").textContent=ko?"English":"한국어";
  document.querySelector("[data-doc]").href=ko?docs+"README_KO.md":repo+"#readme";
  guide(); chart();
}
get("lang").onclick=()=>{
  ko=1-ko;
  const url=new URL(location.href);
  if(ko)url.searchParams.set("lang","ko"); else url.searchParams.delete("lang");
  history.replaceState(null,"",url);render();
};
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
