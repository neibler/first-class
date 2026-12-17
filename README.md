# ✈️ FIRST CLASS

**강화학습 AI가 ETF 15개를 운용하고, 초보 투자자도 "왜 그렇게 굴렸는지" 이해할 수 있게 보여 주는 로보어드바이저 대시보드**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Stable-Baselines3](https://img.shields.io/badge/RL-PPO%20(Stable--Baselines3)-6E4C9F)
![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C?logo=langchain&logoColor=white)
![Claude](https://img.shields.io/badge/Claude%20API-D97757?logo=anthropic&logoColor=white)
![Docker](https://img.shields.io/badge/Docker%20Compose-2496ED?logo=docker&logoColor=white)
[![CI](https://github.com/neibler/first-class/actions/workflows/ci.yml/badge.svg)](https://github.com/neibler/first-class/actions/workflows/ci.yml)

> 공개 배포 주소는 없습니다. 아래 [실행 방법](#실행-방법)으로 로컬 Docker에서 실행합니다.

![포트폴리오 화면](docs/images/portfolio.png)

---

## 프로젝트 개요

| 항목 | 내용 |
| --- | --- |
| 과정 | 서강대학교 산학 캡스톤 |
| 기간 | 2026-09-23 ~ 2026-12-16 |
| 인원 | 5명 |
| 주제 | 에이전틱 RAG 및 강화학습 기반 통합 자율 로보어드바이저 |

**개발 배경**
AI가 포트폴리오를 추천해도 초보 투자자는 "TLT가 뭔데 이만큼 넣었지?", "금리가 오르면 어떻게 되지?" 같은 의문이 남습니다.
FIRST CLASS는 강화학습 AI가 주식·채권·금·원자재·부동산 ETF 15개와 현금의 비중을 정해 운용하고,
**그 결과와 이유를 쉬운 말로 보여 주는 설명 가능한 로보어드바이저**를 목표로 했습니다.
과거 데이터로 돌려 본 교육용 모의 운용이며 실제 주문은 나가지 않습니다.

**모의 운용 결과** (2025-12-31 ~ 2026-09-30, FINAL2026 PPO)

| | AI 포트폴리오 | S&P500 매수 후 보유 |
| --- | --- | --- |
| 누적 수익률 | +6.87% | +12.4% |
| 최대 하락폭(MDD) | −1.83% | −8.88% |
| 변동성(연환산) | 4.69% | 13.17% |

수익은 시장보다 낮았지만 훨씬 덜 흔들린 방어형 결과이며, 화면도 이 사실을 그대로 보여 줍니다.

---

## 주요 기능

| 화면 | 기능 |
| --- | --- |
| **포트폴리오** | 기간 누적 수익률 카드, 비행기가 수익률 선을 따라 나는 인터랙티브 차트(▷ 비행 경로 재생), 보유 ETF 도넛 차트, 핵심 지표 |
| **ETF 분석** | ETF를 골라 AI가 왜 그 비중을 정했는지(SHAP), 가격 흐름, 다른 자산과 같이 움직이는지 확인. 자세히 보기에서 RSI·MACD, 결정일별 판단 근거, 관계 지도 |
| **운용 리포트** | AI가 언제·왜 사고팔았는지, S&P500 대비 위험(MDD·변동성·VaR·CVaR), 다른 전략과의 성과 비교, ANOVA 검증 화면(현재 모델 기준 결과 준비 중), 백테스트 계좌를 이어서 계산한 **AI의 다음 계획** |
| **AI 도우미** | 질문과 기준일을 넣으면 뉴스 DB에서 근거를 찾아 출처와 위험 태그를 붙여 답변. 진행 단계를 실시간으로 표시 |
| **초보자용 화면** | 결론을 먼저 쉬운 말로, 어려운 용어는 마우스를 올리면 뜻·좋은 방향·예시 표시, 국내 앱과 같은 색(빨강 = 이익, 파랑 = 손실), 글씨 크게·다크 모드 |

<table>
  <tr>
    <td><img src="docs/images/etf-analysis.png" alt="ETF 분석 화면"></td>
    <td><img src="docs/images/report.png" alt="운용 리포트 화면"></td>
  </tr>
  <tr>
    <td align="center">ETF 분석</td>
    <td align="center">운용 리포트</td>
  </tr>
  <tr>
    <td colspan="2"><img src="docs/images/ai-assistant.png" alt="AI 도우미 화면"></td>
  </tr>
  <tr>
    <td colspan="2" align="center">AI 도우미</td>
  </tr>
</table>

---

## 기술 스택

| 구분 | 기술 |
| --- | --- |
| 프론트엔드 | Streamlit, Altair(Vega-Lite), 커스텀 컴포넌트(HTML·CSS·JavaScript) |
| 백엔드 | FastAPI, Pydantic, httpx |
| AI·분석 | PPO(Stable-Baselines3, PyTorch), SHAP, ANOVA·Tukey HSD(SciPy·statsmodels), LangGraph, Claude API |
| 데이터 | pandas·NumPy, Parquet·CSV, ChromaDB(뉴스 벡터 DB), diskcache(답변 캐시) |
| 인프라 | Docker Compose, GitHub Actions(CI: Black·flake8·pytest·Docker smoke) |
| 협업 | GitHub(이슈·PR), CodeRabbit(코드 리뷰), Notion |

---

## 시스템 아키텍처

```mermaid
flowchart LR
    U[사용자 브라우저] --> D[Streamlit 대시보드<br/>:8501]
    D -- HTTP --> A[FastAPI 서버<br/>:8000]

    subgraph API[FastAPI]
        I[투자 AI<br/>/backtest /optimize /next-plan]
        P[성능 분석<br/>/performance/*]
        N[인사이트<br/>/risk /rebalancing /assets]
        R[리서치<br/>/research /research/stream]
    end
    A --- I & P & N & R

    I --> M[(학습된 PPO 모델<br/>백테스트 기록)]
    P --> S[(SHAP·ANOVA 결과)]
    N --> M
    R --> G[LangGraph 에이전트]
    G --> C[(ChromaDB 뉴스 DB)]
    G --> L[Claude API]
    R --> K[(답변 캐시)]
```

- **화면은 계산하지 않습니다.** Streamlit은 모델을 직접 불러오지 않고 FastAPI가 계산한 값만 HTTP로 받아 보여 줍니다.
- **투자 AI:** 매일 ETF별 수익률·RSI·MACD, 경제 지표 13개, 뉴스 위험 점수, 현재 계좌 상태를 보고 비중을 정합니다. 실제 거래는 월초·뉴스 위험 증가·비중 차이가 클 때만 합니다.
- **리서치 에이전트:** 질문을 하위 검색으로 나눈 뒤, 뉴스 DB 검색 → 관련성 검증 → 필요하면 검색어 수정 → 근거로 답변하는 단계를 거칩니다(Self-Correction).
- **Docker Compose:** `api`, `dashboard` 두 컨테이너와 뉴스 DB를 볼륨에 복사하는 `news-db-init`으로 구성됩니다.

---

## 팀원 및 역할

| 이름 | 역할 | 주요 작업 |
| --- | --- | --- |
| 신연아 | 데이터 | ETF·경제 지표 수집과 전처리, Walk-Forward 학습 입력 생성 |
| 윤찬민 | 투자 AI | 강화학습 환경·보상 설계, PPO 등 4개 모델 학습, 저회전 거래 규칙, 추론 서버 |
| 언령 | 성능 분석 | 백테스트 성과 지표, 벤치마크 비교, SHAP 해석, ANOVA 통계 검증 |
| 이해찬 | 뉴스 AI | 뉴스·공시 수집, AI 위험 태깅, 뉴스 RAG 리서치 에이전트 |
| 조형준 | 웹·통합 | Streamlit 화면 설계·구현, FastAPI 연동과 대시보드 API, Docker 통합 실행, AI 도우미 성능 개선 |

---

## 기술적 고민

### 웹·통합 (조형준)
1. **초보자 눈높이:** 숫자보다 결론을 먼저 쉬운 말로 보여 주고, 메뉴를 "내 돈 지금 어때?"처럼 초보자의 질문으로 나눴습니다. 계산 근거는 자세히 보기 뒤로 보냈습니다.
2. **용어 장벽:** ? 아이콘 대신 어려운 용어에 밑줄을 긋고, 올리면 뜻·좋은 방향·예시가 보이게 했습니다(키보드·터치 지원).
3. **정직한 정보:** 시장보다 낮은 수익도 S&P500과 나란히 그대로 보여 주고, 근거 없이 정해진 "±15%면 비슷" 기준은 지웠습니다.
4. **AI 도우미 속도:** 단계별 시간을 재서 AI 호출 9번을 차례로 기다리는 병목을 찾았습니다. 독립적인 검색 3개를 병렬로 처리해 약 43초를 30초로 줄였고, 같은 질문은 캐시로 즉시 답합니다.
5. **흥미 요소:** 비행기가 수익률 선을 따라 나는 인터랙티브 차트와 비중이 움직이는 막대를 넣었고, 근거가 약한 효과는 뺐습니다.

### 데이터 (신연아)
1. **미래 정보 차단:** 경제 지표를 실제로 발표되어 쓸 수 있게 된 날짜 기준으로 맞춰, 모델이 그날 알 수 없던 값을 보지 않게 했습니다.
2. **결측 처리:** ETF 15개와 경제 지표 13개의 공통 유효 기간(2019-02-05 ~ 2026-09-30)만 쓰고, 빈 값을 앞뒤 값으로 메우지 않았습니다.
3. **Walk-Forward 분할:** 학습 4년 → 평가 1년을 세 구간으로 나누고, 정규화 기준은 각 학습 구간 데이터로만 계산했습니다.
4. **재현 가능한 입력:** 수집부터 분할까지 6단계 스크립트로 만들고, 학습 입력을 검증된 ZIP과 해시로 공유했습니다.

### 투자 AI (윤찬민)
1. **잦은 매매와 비용:** 월초·뉴스 위험 0.7 이상·비중 차이 10% 이상일 때만 거래하는 저회전 규칙으로, 187거래일 중 11일만 거래했습니다.
2. **분산과 단순함:** 목표 비중 3% 미만은 빼고 상위 7개만 남겨 지나치게 잘게 나뉜 포트폴리오를 막았습니다.
3. **손실 제한:** 최대 하락폭이 15%를 넘으면 현금으로 바꾸는 Safe-Guard를 학습 환경과 추론에 똑같이 적용했습니다.
4. **공정한 평가:** PPO·RecurrentPPO·SAC·TD3를 같은 환경에서 비교하고, 뉴스 위험 점수 포함·제외 실험을 나눴으며, 2026년은 최종 독립 평가용으로만 남겼습니다.

### 성능 분석 (언령)
1. **공정한 비교:** PPO를 MVO·동일가중·S&P500과 같은 비용 규칙, 같은 손실 제한 규칙으로 비교했습니다.
2. **일관된 지표:** 수익률·Sharpe·MDD·VaR 등 12개 지표를 한 모듈에서 계산해 화면과 보고서 숫자를 맞췄습니다.
3. **설명 가능성:** SHAP으로 결정마다 어떤 신호가 비중을 올리고 내렸는지 계산하고, 피처를 금리 환경·뉴스 위험 같은 읽기 쉬운 요인으로 묶었습니다.
4. **통계 검증:** ANOVA와 Tukey 사후검정으로 전략 간 차이가 우연인지 확인하고, 정규성·등분산 가정도 점검했습니다.

### 뉴스 AI (이해찬)
1. **뉴스 수집:** NYT·MarketWatch·SEC 공시에서 2019~2025년 기사·공시 약 6만 4천 건을 모으고, 중단돼도 이어서 받도록 캐시를 두었습니다.
2. **위험 점수화:** AI로 기사마다 위험 유형과 수준을 태깅해 ETF별 일별 위험 점수를 만들고, 이를 투자 AI 입력으로 넘겼습니다.
3. **비용과 품질:** 대량 태깅은 일괄 요청(Batch)으로 비용을 줄이고, 기준 라벨과의 일치도를 측정해 통과한 모델만 썼습니다.
4. **근거 있는 답변:** LangGraph로 계획 → 검색 → 관련성 검증 → 검색어 수정 → 답변 단계를 만들고, 모든 답에 출처를 달았습니다.

---

## 실행 방법

**필요한 것:** Docker Desktop(Linux 컨테이너, Docker Compose v2), Git

```bash
git clone https://github.com/neibler/first-class.git
cd first-class
cp .env.example .env        # Windows PowerShell: Copy-Item .env.example .env
docker compose up --build -d --wait
```

| 접속 대상 | 주소 |
| --- | --- |
| 대시보드 | http://localhost:8501 |
| API 문서(Swagger) | http://localhost:8000/docs |
| API 상태 | http://localhost:8000/health |

학습된 팀 공유 모델이 이미지에 포함되어 있어, **포트폴리오·ETF 분석·운용 리포트는 키 없이 바로 동작**합니다.
단, ANOVA 통계 검증 화면은 현재 모델(FINAL2026) 기준 결과가 아직 없어 "결과를 기다리는 중"으로 표시됩니다.
**AI 도우미**만 Claude API 키와 뉴스 DB가 필요합니다.

**환경 변수 (`.env`)** — 값은 각자 입력하며 Git에 올리지 않습니다.

```bash
# AI 도우미(Claude). 본인 키를 입력: https://console.anthropic.com
ANTHROPIC_API_KEY=
# 뉴스 DB 폴더 (비워 두면 ./data/processed/news/chroma)
NEWS_CHROMA_HOST_PATH=
# 선택: 접속 포트
API_PORT=8000
DASHBOARD_PORT=8501
```

뉴스 수집용 키(`NYT_API_KEY`, `MEDIACLOUD_API_KEY`, `SEC_USER_AGENT`)는 데이터를 새로 모을 때만 필요하며 앱 실행에는 필요 없습니다.

```bash
docker compose down         # 중지
```

> 더 자세한 실행·API·검사 방법은 [실행·API 상세 안내](docs/RUNNING.md), 모델 학습과 데이터 준비는 [학습 안내](docs/TRAINING.md)를 보세요.

---

## 디렉터리 구조와 API

```text
first-class/
├── backend/
│   ├── main.py               # FastAPI 앱 (라우터 등록)
│   ├── investment_ai/        # 강화학습 환경·학습·추론·백테스트, /optimize /backtest /next-plan
│   ├── performance/          # 성과 지표·SHAP·ANOVA, /performance/*
│   ├── news_research/        # 뉴스 수집·위험 태깅·RAG 에이전트
│   ├── insights_api.py       # 대시보드용 API (/risk /rebalancing /assets)
│   └── research_api.py       # /research, /research/stream
├── frontend/
│   ├── app.py                # Streamlit 진입점·메뉴
│   ├── app_pages/            # 화면 11개 (메뉴 4 + 상세 7)
│   └── assets/               # 테마 CSS, 애니메이션 컴포넌트(JS)
├── data_process/             # 데이터 수집·전처리 스크립트
├── config/                   # 모델·서빙·에이전트 설정
├── shared/                   # 팀 공유 모델·학습 입력
├── tests/                    # pytest (API·화면·에이전트)
└── docs/                     # 상세 문서
```

**주요 API** (전체 명세는 실행 후 http://localhost:8000/docs)

| API | 설명 |
| --- | --- |
| `GET /health`, `GET /ready` | 서버·모델 상태 |
| `GET /backtest` | 활성 모델의 백테스트 결과(수익률·지표·보유 비중) |
| `POST /optimize` | 현재 시장 데이터로 목표 비중 계산(주문 없음) |
| `GET /next-plan` | 백테스트 계좌를 이어서 계산한 다음 거래일 계획 |
| `GET /risk`, `GET /rebalancing`, `GET /assets/{ticker}/history` | VaR·CVaR, 날짜별 비중 변화, ETF 가격·RSI·MACD |
| `GET /performance/model-shap`, `/performance/statistics`, `/performance/correlation-matrix` | SHAP 판단 근거, ANOVA 결과, ETF 상관 행렬 |
| `POST /research`, `POST /research/stream`, `GET /research/coverage` | 뉴스 리서치 답변, 실시간 진행 로그, 뉴스 DB 날짜 범위 |

**데이터 저장소** (관계형 DB가 없어 ERD 대신 정리)

| 저장소 | 내용 |
| --- | --- |
| Parquet·CSV | 시장·경제 지표 학습 입력, 백테스트 기록 |
| 모델 번들(ZIP) | 학습된 PPO 모델·정규화 기준·평가 결과 |
| ChromaDB | 뉴스·공시 임베딩(리서치 검색용) |
| diskcache | AI 도우미 답변 캐시(7일) |

---

## 회고와 향후 개선

**아쉬운 점**
- 초보자가 실제로 더 쉽게 느끼는지는 사용자 테스트로 측정하지 못했습니다.
- 모의 운용 수익률이 S&P500보다 낮았습니다.

**배운 점**
- 서비스는 사람이 쓰기에 사용자의 눈높이에 공감해야 하고, AI가 빠르게 만든 결과도 근거를 확인해야 한다는 것을 배웠습니다.

**향후 개선**
- **개인화 포트폴리오:** 투자 성향·목표·기간을 입력받아 맞춤 비중과 위험 한도를 제안하는 방향으로 확장하고 싶습니다.

---

본 시스템은 교육 목적으로 개발되었으며 실제 투자 조언이 아닙니다. 과거 성과가 미래 수익을 보장하지 않습니다.
