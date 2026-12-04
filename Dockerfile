FROM python:3.12-slim-bookworm AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app
WORKDIR /app
RUN useradd --create-home --uid 10001 appuser

FROM base AS api
COPY backend/investment_ai/requirements.txt /app/requirements.txt
COPY backend/news_research/requirements.txt /app/news-requirements.txt
# Investment inference explicitly loads on CPU; avoid unused CUDA packages.
RUN python -m pip install 'torch>=2.3,<3' --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install -r requirements.txt -r news-requirements.txt
# /research never downloads embeddings per request, so bake Chroma's default
# all-MiniLM-L6-v2 ONNX model into appuser's cache at build time.
RUN HOME=/home/appuser python -c "from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2 as E; E()(['warmup'])" \
    && chown -R appuser:appuser /home/appuser/.cache
COPY backend/main.py /app/backend/main.py
COPY backend/research_api.py backend/research_schemas.py backend/research_service.py backend/research_cache.py backend/insights_api.py /app/backend/
COPY backend/investment_ai/ /app/backend/investment_ai/
COPY backend/news_research/ /app/backend/news_research/
# 결과 JSON 을 읽어 내보내는 /performance 라우터. 분석 실행용 무거운 의존성
# (scipy/statsmodels/shap/matplotlib)은 설치하지 않는다 — 분석은 컨테이너 밖에서
# 돌리고 results/ 를 RESULTS_DIR 로 마운트한다.
COPY backend/performance/ /app/backend/performance/
COPY shared/trained_models_manifest.json /app/shared/trained_models_manifest.json
COPY config/agent.yaml config/etf_news_map.yaml config/serving.json config/investment_ai.json config/multi_model.json /app/config/
COPY shared/training_inputs.zip shared/training_inputs_manifest.json /app/shared/
COPY scripts/install_training_inputs.py /app/scripts/install_training_inputs.py
# 팀 공유 모델(Git 추적 ZIP)을 검증 후 설치한다. config/serving.json이 이 경로를
# 활성 모델로 가리키므로 `docker compose up`만으로 모델이 로드된다. 학습은 하지 않는다.
COPY shared/trained_models.zip /app/shared/trained_models.zip
COPY scripts/install_trained_models.py /app/scripts/install_trained_models.py
RUN python scripts/install_training_inputs.py --destination /app/runtime \
    && python scripts/install_trained_models.py --destination /app/runtime \
    && chown -R appuser:appuser /app/runtime
ENV INVESTMENT_AI_HOME=/app/runtime
ENV RESULTS_DIR=/results
# /app is root-owned, so the research answer cache defaults to appuser's home.
# Compose points it at a bind folder instead (RESEARCH_CACHE_DIR).
ENV RESEARCH_CACHE_DIR=/home/appuser/research_cache
# 추론은 CPU 1스레드로 충분하다. 수학 라이브러리가 코어 수만큼 작업 메모리를
# 미리 잡지 않게 해 메모리가 적은 PC에서도 할당 실패를 줄인다.
ENV OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1
USER appuser
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS dashboard
ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
COPY frontend/requirements.txt /app/requirements.txt
RUN python -m pip install -r requirements.txt
COPY frontend/ /app/frontend/
RUN python -c "from frontend.charts import allocation; from frontend.weight_format import format_weight; assert format_weight(0.105) == '11%'; allocation([{'ticker': 'SPY', 'weight': 1.0}]).to_dict()"
COPY .streamlit/config.toml /app/.streamlit/config.toml
USER appuser
EXPOSE 8501
CMD ["python", "-m", "streamlit", "run", "frontend/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
