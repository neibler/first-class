# 투자 모델 학습·데이터 준비 안내

> 2026-12-16 README 재구성 때 기존 README의 학습·모델 공유 안내를 그대로 옮긴 문서입니다. 요약은 [README](../README.md)를 보세요.

## 뉴스 리서치

질문·기준일·ETF로 뉴스 근거를 검색하고 답변과 출처를 표시합니다.
[RESEARCH_INTEGRATION.md](../RESEARCH_INTEGRATION.md)에서 DB·API 키 설정을 확인하세요.
기존 투자 모델 재학습은 필요하지 않습니다.


## 투자 강화학습 모델 4종 (학습은 수동 실행)

PPO / RecurrentPPO / SAC / TD3는 동일한 PortfolioEnv를 사용합니다.
기존 PPO 데모는 유지하며 새 실험은 모델·seed별 개별 bundle로 저장합니다.
설정은 `config/multi_model.json`, 서비스 선택은 `config/serving.json`입니다.

### 새 clone의 환경 및 입력 데이터 준비

아래는 clone한 저장소 루트에서 실행합니다. `python --version`으로 Python 3.12를 확인하고,
가상환경이 이미 준비되어 있다면 생성·설치 단계는 생략합니다.

```powershell
python --version
python -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install -r backend/investment_ai/requirements.txt
$env:INVESTMENT_AI_HOME = "$PWD/runtime"
.\.venv312\Scripts\python.exe scripts/install_training_inputs.py
.\.venv312\Scripts\python.exe local_run.py preflight --config config/multi_model.json
```

`install_training_inputs.py`는 검증된 학습 입력 ZIP을 설치합니다. 현재 config의
`data/prepared/d1e0a7c0b46d/market.parquet`, `news.parquet`와 일치하는 파일입니다.
기존 파일이 다르면 덮어쓰지 않고 오류를 냅니다. preflight에서 기간
2019-02-05~2026-09-30, 매크로 13개, observation 376과 세 평가 구간을 확인하세요.
모델 설치는 별도입니다. 과거 E 모델 ZIP의 2021~2025 입력은 최신 학습 입력을 대신하지 않습니다.

원본으로 입력을 다시 만들 때만 `prepare_training_inputs`를 실행합니다.
시장 원본과 `runtime/data/news/raw/news_risk_nyt_2019_2026.csv`가 필요합니다.
자세한 준비 절차는 [입력 기간 안내](TRAINING_2019_2026.md)를 따르세요.
재생성은 일반·다중 모델·risk_score 제외 설정의 데이터 경로를 함께 갱신합니다.
기존 학습 모델은 변경하지 않으며 저장된 hash와 다른 데이터로의 재평가는 거부될 수 있습니다.

### 학습 없이 계획 확인

입력 설치와 preflight가 성공한 뒤 실행하세요:

```powershell
.\.venv312\Scripts\python.exe local_run.py train --config config/multi_model.json --model ppo --reward return_mdd --timesteps 100000 --seed 42 --dry-run
```

나중에 직접 학습할 때는 위 명령에서 `--dry-run`을 제거합니다.
`--model`을 `recurrent_ppo`, `sac`, `td3`로 바꾸면 같은 환경의 다른 모델을 학습합니다.
seed 반복·평가·비교·서비스 변경과 향후 Walk-Forward의 조건은
[MULTI_MODEL_TRAINING.md](../MULTI_MODEL_TRAINING.md)를 참고하세요.
현재 기본 설정은 명시적인 Walk-Forward 세 구간입니다.

| 구간 | 학습 | 평가 |
|---|---|---|
| window_0 | 2019-02-05~2022-12-30 | 2023-01-03~2023-12-29 |
| window_1 | 2020-01-02~2023-12-29 | 2024-01-02~2024-12-31 |
| window_2 | 2021-01-04~2024-12-31 | 2025-01-02~2025-12-31 |

과거 80/20 단일 분할은 이전 E 모델의 실험 설정입니다. 현재 기본 설정과 구분하세요.
종류·설정 선정 후 `config/final_2026.json`으로 2022~2025 학습,
2026-01-02~2026-09-30 독립 최종 평가를 수행합니다.

## 최신 학습 완료 모델 공유

최신 PPO 모델·평가·SHAP과 필수 데이터 설치·실행은 [공유 모델 안내](../shared/TRAINED_MODELS.md)를 따릅니다.
기존 install_demo.py는 과거 PPO 데모입니다. 새 공유본은 scripts/install_trained_models.py로 설치합니다.


## 새 clone의 학습 입력 준비

학습 환경 의존성을 설치한 후 아래 순서로 실행합니다. 학습 입력은 이전 E 모델 설치 ZIP과 분리되어 있습니다.

```powershell
python scripts/install_training_inputs.py
python local_run.py preflight --config config/multi_model.json
python local_run.py train --config config/multi_model.json --model ppo --seed 22 --dry-run
```

기본 Docker 이미지도 같은 검증된 training_inputs ZIP을 설치하여 Correlation에 사용합니다. 사용자 지정 runtime을 마운트하면 `python scripts/install_training_inputs.py --destination <해당 경로>`로 먼저 설치하세요. 모델은 별도로 설치/선택해야 합니다. 거래 정책 버전이 없는 이전 공유 모델은 새 추론 코드에서 거부됩니다. 해당 모델의 새 정책 학습본으로 공유 패키지를 갱신해야 합니다.


### Low-churn 투자 실행 baseline

새 실행 정책과 보상은 [baseline 안내](LOW_CHURN_BASELINE.md)를 따릅니다.
`config/low_churn_baseline.json`으로 선택하며 기존 공유 모델의 정책을 바꾸지 않습니다.
