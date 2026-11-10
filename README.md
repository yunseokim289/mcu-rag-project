# 🦾 MCU Agentic RAG: 마블 세계관 질의응답 시스템과 소형 LLM 한계 분석

> 위키백과 MCU 문서를 근거로 답하는 **LangGraph 기반 Agentic RAG** 시스템을 만들고,
> **1.7B 소형 LLM에서 RAG가 어디서, 왜 실패하는지** 실제 실행 결과로 분석한 프로젝트

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/🤗_Transformers-≥4.56-FFD21E)
![LangChain](https://img.shields.io/badge/LangChain_Core-1.2.31-1C3C3C?logo=langchain&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.0.7-1C3C3C)
![Colab](https://img.shields.io/badge/Google_Colab-T4_GPU-F9AB00?logo=googlecolab&logoColor=white)

<!-- 저장소를 올린 뒤 아래 링크의 <USERNAME>/<REPO>를 바꾸면 Colab에서 바로 열 수 있습니다. -->
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<USERNAME>/<REPO>/blob/main/MCU_RAG_project.ipynb)

---

## 📌 프로젝트 개요

| 항목 | 내용 |
|---|---|
| **문제** | MCU는 수십 편의 작품이 설정을 공유하고 코믹스와 영화 설정이 섞여 있어 정확한 답을 찾기 어렵다. 소형 LLM에게 물으면 그럴듯한 오답(환각)을 낸다. |
| **목표** | 위키백과 근거 기반 답변, 출처 제시, 근거가 없으면 답변 보류, 질문 유형에 따라 검색·재검색·중단을 스스로 판단 |
| **지식 베이스** | 한국어 위키백과 MCU 핵심 문서 6개 (22,726자 → 청크 40개) |
| **대상 사용자** | MCU 입문 팬, 설정을 확인하려는 팬, 팬 창작 사용자 |
| **결론** | 검색 단계는 대체로 잘 작동했지만(정답 청크 top-2 적중 3/4), **병목은 1.7B LLM의 생성·판단 단계**였다. 출처가 붙은 환각은 오히려 더 위험하다. |

> 언어모델의 이해 기말 과제(Type A: 응용 시스템 보고서형). 7개 항목 전체 보고서는 [`MCU_RAG_project.ipynb`](./MCU_RAG_project.ipynb) 맨 아래에 있습니다.

---

## ⚙️ 주요 기능

- **위키백과 크롤러**: MediaWiki API로 평문 본문 수집. 요청 제한(429)이 걸리면 대기 시간을 늘려 가며 재시도하고, 재현을 위해 실행 시점 본문을 스냅샷으로 저장
- **섹션 우선 청킹**: `== 섹션 ==` 경계를 우선 분할 기준으로 쓰고, 청크마다 `[문서 제목]`을 붙여 여러 문서가 섞여도 출처가 구분됨
- **로컬 밀집 검색**: `multilingual-e5-small`(`query:` / `passage:` 접두어) + `InMemoryVectorStore`
- **근거 기반 생성**: 문장마다 `[위키백과: 문서 제목]` 인용과 출처 URL 목록 출력
- **Agentic RAG**: LangGraph로 Route → Retrieve → Grade → Rewrite → Generate / Stop 분기
- **규칙 기반 안전장치**: MCU 고유명사가 있는 사실 질문은 무조건 검색, 다른 세계관(DC 등) 질문은 근거 없음(NONE) 처리

---

## 🏗️ 파이프라인 구조

### 색인 (Indexing)

```
위키백과 API ─► 문서 6개 + 메타데이터(제목·URL·page_id·수집 시각) ─► wiki_snapshots/*.txt
                 │
                 ▼
         섹션 우선 청킹 (900자 / 겹침 150자) + "[문서 제목]" 접두어
                 ▼
         E5 임베딩 (mean pooling, L2 정규화) ─► InMemoryVectorStore (청크 40개)
```

### Agentic RAG (LangGraph)

```mermaid
flowchart TD
    S([START]) --> R{route<br/>SEARCH / DIRECT}
    R -- DIRECT --> D[direct<br/>검색 없이 답변] --> E([END])
    R -- SEARCH --> RT[retrieve<br/>1회차 k=1 · 2회차 k=2]
    RT --> G{grade<br/>COMPLETE / PARTIAL / NONE}
    G -- COMPLETE --> GEN[generate<br/>근거 기반 답변 + 출처]
    G -- "PARTIAL (1회차)" --> RW[rewrite<br/>검색어 재작성]
    RW --> RT
    G -- "PARTIAL (2회차)" --> GEN
    G -- NONE --> ST[stop<br/>답변 보류]
    GEN --> E
    ST --> E
```

| 파라미터 | 값 | 의도 |
|---|---|---|
| `FIRST_K` / `RETRY_K` | 1 / 2 | 작게 시작해 부족하면 재검색하는 흐름이 드러나게 함 |
| `MAX_ATTEMPTS` | 2 | 무한 루프 방지 (`recursion_limit=12`) |
| Route·Grade 출력 | 16 tokens | 한 단어 판정 |
| 최종 답변 | 220 tokens | greedy decoding, `enable_thinking=False` |

---

## 🧰 기술 스택

| 구분 | 사용 기술 |
|---|---|
| 언어 / 런타임 | Python, PyTorch 2.x, Google Colab (Tesla T4) |
| 생성 LLM | [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B) (fp16, 로컬 실행) |
| 임베딩 | [`intfloat/multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small) |
| RAG 구성 | LangChain Core (`ChatPromptTemplate`, `RunnableLambda`, `InMemoryVectorStore`), LangChain Text Splitters |
| 에이전트 | LangGraph (`StateGraph`, 조건부 엣지) |
| 데이터 | 한국어 위키백과 MediaWiki API |

---

## 📊 핵심 실험 결과

### 1) Baseline vs 프롬프트 vs RAG vs Agentic RAG

질문: *"MCU에서 타노스가 모으려 한 인피니티 스톤은 몇 개이고, 각각 어떤 스톤이야?"*
정답: **6개**(스페이스·마인드·리얼리티·파워·타임·소울)

| 방식 | 답변 요약 | 판정 |
|---|---|---|
| **Baseline** (LLM 단독) | "**1개**이며, 그 스톤은 **인피니티 스톤**" | ❌ 환각 |
| **안전 프롬프트** ("추측 금지") | 답변은 보류했지만 "MCU(**미스터트롯스** 영화 시리즈)"라고 지어냄 | △ 보류 성공, 새 환각 |
| **RAG k=1** | "**1개**로 묘사된다" | ❌ Baseline과 같은 오답 |
| **RAG k=3** | 6개 ✅, 하지만 스톤을 만든 존재들(이터니티·엔트로피·데스)의 이름을 스톤 이름으로 나열 | ❌ |
| **RAG k=5** | 6개 ✅, 마인드·타임 ✅, 나머지는 "**드래곤 스톤**" 등 지어냄 | △ 2/6 |
| **Agentic RAG** (Q2: "총 몇 개야?") | "총 **1개**입니다" | ❌ |

### 2) 검색 품질 (생성 없이 검색만)

| 질문 | 정답 청크 순위 | 결과 |
|---|---|---|
| 어벤져스: 엔드게임의 감독은? | 1위 (`D02-000`, 루소 형제) | ✅ |
| MCU의 첫 번째 영화는? | 2위 (`D05-000`, 아이언맨) | ✅ |
| 타노스가 우주 생명의 절반을 없앤 사건은? | 2위 (`D01-001`, 인피니티 워 줄거리) | ✅ |
| 인피니티 스톤의 종류는? | 일부만 (소울 스톤 청크) | △ |

> 유사도 점수가 **0.845~0.888**로 좁게 몰려 있어 점수만으로 정답 청크와 노이즈를 구분하기 어렵다.

### 3) Agentic RAG 실행 경로

| # | 유형 | 기대 경로 | 실제 실행 경로 | 최종 답변 | 판정 |
|---|---|---|---|---|---|
| Q1 | 창작 | `DIRECT` | `route:DIRECT → direct` | 아이언맨답지 않은 평범한 대사 | ✅ 경로 |
| Q2 | 단일 검색 | `SEARCH → COMPLETE → generate` | `SEARCH → retrieve:D03-004 → COMPLETE → generate` | "총 **1개**" | ❌ 사실 |
| Q3 | 멀티홉 | `SEARCH → PARTIAL → rewrite → retrieve → generate` | `SEARCH → retrieve:D02-002 → COMPLETE → generate` | 감독은 "**브래드 피트**" | ❌ 경로·사실 |
| Q4 | 다른 세계관 | `SEARCH → NONE → stop` | `route:DIRECT → direct` | "본명은 **바트맨**" | ❌ 차단 실패 |

**요약:** 경로 일치 **1/4**, 사실 질문 정답 **0/3**, 재검색(rewrite) 실행 **0회**

---

## 🔍 실패 사례 분석 (Error Analysis)

### ① k 값에 따른 환각: k를 바꾸면 틀리는 방식만 달라진다

| k | 실패 유형 | 원인 |
|---|---|---|
| 1 | **사전 지식으로 되돌아감** | 근거가 부족하자 Baseline과 같은 "1개"를 반복 |
| 3 | **관계를 잘못 읽음** | "이터니티, 엔트로피, 인피니티, 데스**에 의해 만들어졌다**"에서 만든 존재를 스톤으로 착각 |
| 5 | **빈칸 채우기** | 정답 2개가 들어오자 6칸을 맞추려고 없는 스톤을 지어냄 |

➡️ 스톤 6종이 `=== 소제목 ===` 단위로 **여러 청크에 흩어져** 있다. k만 조절해서는 해결되지 않고, 청킹 단위·리랭킹·"일부만 안다"고 답하는 능력이 함께 필요하다.

### ② "브래드 피트" 해프닝: Grader 과신으로 이어진 실패

```
① 검색   두 질문이 합쳐진 문장 그대로 k=1 검색 → D02-002 (감독 정보 없음)
② 판정   Grader가 COMPLETE 판정 → 재검색 기회 사라짐
③ 생성   근거에 없는 이름을 지어냄 → "감독은 브래드 피트" + [위키백과: 어벤져스: 엔드게임]
```

- 감독만 따로 검색했을 때는 정답 청크(`D02-000`, 루소 형제)가 **1위**였다. 문제는 검색기가 아니라 **질문을 나누지 않은 것과 Grader의 과신**이다.
- 틀린 사실에 **출처가 붙어 있어** 출처 없는 환각보다 사용자가 믿기 쉽다.

### ③ 라우터 안전장치 결함: 다른 세계관 차단 실패

```python
# 범위 밖(DC 등) 질문을 막는 규칙이 grade 노드에만 있었음
def n_grade(state):
    if mentions_any(question, OUT_OF_SCOPE_KEYWORDS) and not mentions_any(question, MCU_KEYWORDS):
        grade = "NONE"   # ← route가 DIRECT를 고르면 이 노드에 아예 도달하지 않음
```

LLM 라우터가 배트맨 질문을 `DIRECT`로 보내면서 안전장치를 건너뛰었고, 모델이 "바트맨"이라고 지어냈다.
**모델 한계가 아니라 그래프 설계 결함**이다. 범위 밖 질문 검사는 `route` 단계에서 먼저 해야 한다.

---

## 🚧 한계점 및 향후 개선 방안

### 한계
- **모델 크기**: 1.7B 모델은 "모르면 모른다고 하라"는 지시를 자주 어기고, 다단계 판정(Grade)을 제대로 하지 못한다.
- **데이터 범위**: 문서 6개뿐이고, 평문 추출 과정에서 **표(영화 목록·출연 배우)가 빠졌다.** (MCU 본문서는 545자)
- **평가 규모**: 평가 질문 4개와 보조 질문을 사람이 직접 판정했다.

### 개선 로드맵

| 우선순위 | 개선안 | 해결하는 실패 |
|---|---|---|
| 🔴 즉시 | 범위 밖 질문을 **route 단계에서 바로 STOP** | ③ 바트맨 |
| 🔴 즉시 | **고유명사 검증**: 답변 속 인명이 검색 청크에 없으면 답변 보류 | ② 브래드 피트 |
| 🟠 단기 | **질문 분해**(multi-hop decomposition) 후 하위 질문별 검색 | ② 멀티홉 |
| 🟠 단기 | **항목별 Grade**, `FIRST_K`를 1에서 3으로 상향 | Grader 과신 |
| 🟠 단기 | **리랭킹**(cross-encoder, 예: `bge-reranker-v2-m3`), BM25 + dense **하이브리드 검색** | ① 노이즈, 좁은 점수 분포 |
| 🟢 중기 | HTML 파싱으로 **표 수집**, 문서 확대, 목록 정보는 한 청크로 유지 | ① 정보 분산 |
| 🟢 중기 | Qwen3-8B(4bit) 또는 **Grade만 큰 모델**에 맡기는 혼합 구성 | 생성·판단 한계 |
| 🟢 중기 | 정답이 있는 평가셋 30~50문항, 정확도·faithfulness 자동 측정 | 평가 규모 |

---

## 🚀 실행 방법

### Google Colab (권장)

1. 상단 **Open in Colab** 배지를 누르거나 `MCU_RAG_project.ipynb`를 Colab에 업로드
2. **런타임 → 런타임 유형 변경 → T4 GPU** 선택
3. **런타임 → 모두 실행** (첫 실행 시 모델 다운로드 포함 약 3~5분)

### 로컬 실행

```bash
git clone https://github.com/<USERNAME>/<REPO>.git
cd <REPO>

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install "transformers>=4.56" "accelerate>=1.10" "requests>=2.32" \
            "langchain-core==1.2.31" "langchain-text-splitters==1.1.0" "langgraph==1.0.7" \
            torch jupyter

jupyter notebook MCU_RAG_project.ipynb
```

스크립트로 실행하면서 직접 질문을 입력할 수도 있습니다.

```bash
python mcu_rag_pipeline.py --chat
```

> 💡 GPU가 없어도 동작하지만 생성 속도가 크게 느려집니다. Colab에서 `langchain` 버전 충돌 pip 경고가 나올 수 있지만, 이 프로젝트는 `langchain` 본 패키지를 쓰지 않아 실행에는 영향이 없습니다.

### 질문 바꿔 보기

```python
result = run_agentic_rag("어벤져스: 인피니티 워의 감독은 누구야?")
print(result["answer"])   # 실행 경로(trace)는 자동 출력됨
```

수집 문서는 `WIKI_PAGE_TITLES` 리스트에서 바꿀 수 있습니다.

---

## 📁 프로젝트 구조

```
.
├── MCU_RAG_project.ipynb   # 메인 노트북: Part 1~8 실행 코드·출력 + 기말 보고서(7개 항목)
├── mcu_rag_pipeline.py     # 같은 파이프라인의 스크립트 버전 (--chat 대화 모드)
├── wiki_snapshots/         # 실행 시 생성되는 위키백과 본문 스냅샷
└── README.md
```

---

## 📝 참고

- 수업 Week 10 RAG 실습(2026년 한국시리즈 RAG) 구조를 바탕으로 도메인과 문서 구성, Agentic 로직을 확장했습니다.
- 실험 데이터: [한국어 위키백과](https://ko.wikipedia.org/) (CC BY-SA 4.0), 2026-11-10 수집 기준
- 모델: Qwen3 (Apache 2.0), multilingual-e5-small (MIT)
