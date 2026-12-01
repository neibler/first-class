"""FastAPI adapter shared by standalone and First Class deployments."""

import logging
from contextlib import asynccontextmanager
from typing import Literal
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, StrictBool
from .serving import InvestmentService
from .session_registry import SessionCapacityError


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class PortfolioState(Contract):
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    weights: dict[str, float]
    last_executed_weights: dict[str, float] | None = None
    portfolio_value: float = Field(gt=0)
    peak_value: float = Field(gt=0)
    max_drawdown: float = Field(ge=0, le=1)
    days_since_rebalance: int = Field(ge=0, strict=True)
    episode_start_date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    episode_elapsed_bars: int | None = Field(default=None, ge=0, strict=True)
    stopped: StrictBool = False
    safeguard_triggered: StrictBool = False
    episode_id: str = Field(default="default", min_length=1, max_length=128)
    reset_episode: StrictBool = False


class ExecutionConfirmation(Contract):
    execution_id: str = Field(min_length=1, max_length=128)
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    weights: dict[str, float]


class OptimizeRequest(Contract):
    session_token: str | None = Field(default=None, min_length=32, max_length=128)
    execution_confirmation: ExecutionConfirmation | None = None
    market: list[dict] | None = Field(default=None, min_length=1, max_length=100000)
    news: list[dict] | None = Field(default=None, max_length=100000)
    state: PortfolioState | None = None


class HealthResponse(Contract):
    status: Literal["ok"] = "ok"
    model_loaded: bool
    ready: bool
    model_version: str | None = None


class OptimizeResponse(Contract):
    session_token: str | None = None
    schema_version: str
    model_version: str
    data_source: str
    model_trained_on_synthetic: bool
    as_of: str
    status: Literal["cash_safeguard", "hold_until_rebalance", "target_proposal"]
    mode: str
    safeguard_triggered: bool
    episode_id: str
    episode_start_date: str
    episode_elapsed_bars: int
    rebalance_phase: float
    observation_date: str
    decision_date: str
    execution_date: str | None
    first_return_end_date: str | None
    first_return_end_delay_trading_bars: int
    raw_target_weights: dict[str, float] = Field(default_factory=dict)
    filtered_target_weights: dict[str, float] = Field(default_factory=dict)
    portfolio_weight_distance: float = Field(default=0.0, ge=0, le=1)
    max_risk_score: float = Field(default=0.0, ge=0, le=1)
    model_target_weights: dict[str, float] = Field(default_factory=dict)
    rebalance_reasons: list[str] = Field(default_factory=list)
    should_rebalance: bool = False
    last_executed_weights: dict[str, float] = Field(default_factory=dict)
    target_weights: dict[str, float]
    current_weights: dict[str, float]
    cash_weight: float
    current_cash_weight: float
    execution_delay_trading_bars: int
    is_order: Literal[False]


class Asset(Contract):
    ticker: str
    name: str
    weight: float = Field(ge=0, le=1)


class ReturnRow(Contract):
    date: str
    portfolio_log: float
    benchmark_log: float


class PathRow(Contract):
    date: str
    portfolio: float
    benchmark: float
    drawdown: float


class Metrics(Contract):
    rebalance_count: int = 0
    total_executed_turnover: float = 0.0
    average_turnover_per_rebalance: float = 0.0
    max_turnover_per_rebalance: float = 0.0
    total_transaction_cost: float = 0.0
    transaction_cost_initial_capital_ratio: float = 0.0
    transaction_cost_final_value_ratio: float = 0.0
    average_holdings_count: float | None = None
    min_holdings_count: int | None = None
    max_holdings_count: int | None = None
    entry_count: int = 0
    exit_count: int = 0
    rebalance_reason_counts: dict[str, int] = Field(default_factory=dict)
    days: int
    total_return: float
    annualized_return: float
    annualized_volatility: float
    sharpe: float | None
    max_drawdown: float
    total_turnover: float
    total_trade_notional_ratio: float | None = None
    total_cost_initial_capital: float
    cash_days: int
    stop_triggered: bool


class BacktestResponse(Contract):
    schema_version: str
    model_version: str
    data_source: str
    as_of: str
    benchmark: str
    periods_per_year: int
    annual_risk_free_rate: float
    metric_convention: str
    assets: list[Asset]
    cash_weight: float
    stopped: bool
    safeguard_triggered: bool
    allocation_kind: str
    returns: list[ReturnRow]
    path: list[PathRow]
    metrics: Metrics
    benchmark_metrics: Metrics
    safeguard_applied_to_benchmarks: bool


class NextPlanResponse(Contract):
    """The next-trading-day decision for the saved backtest account."""

    schema_version: str
    model_version: str
    as_of: str
    backtest_start_date: str
    status: Literal["cash_safeguard", "hold_until_rebalance", "target_proposal"]
    rebalance_reasons: list[str]
    should_rebalance: bool
    max_risk_score: float = Field(ge=0, le=1)
    risk_threshold: float = Field(ge=0, le=1)
    portfolio_weight_distance: float = Field(ge=0, le=1)
    distance_threshold: float = Field(ge=0, le=1)
    current_weights: dict[str, float]
    current_cash_weight: float = Field(ge=0, le=1)
    target_weights: dict[str, float]
    cash_weight: float = Field(ge=0, le=1)
    is_order: Literal[False] = False


def create_app(run_dir=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.service = None
        try:
            app.state.service = InvestmentService(run_dir)
        except Exception:
            logging.getLogger(__name__).exception(
                "Investment model service is unavailable"
            )
        yield
        app.state.service = None

    app = FastAPI(title="First Class Investment AI", version="1.0", lifespan=lifespan)

    def service():
        value = getattr(app.state, "service", None)
        if value is None:
            raise HTTPException(
                503, "Investment model is not ready; check server configuration"
            )
        return value

    @app.get("/health", response_model=HealthResponse)
    def health():
        value = getattr(app.state, "service", None)
        return HealthResponse(
            model_loaded=value is not None,
            ready=value is not None,
            model_version=value.run_id if value else None,
        )

    @app.get("/ready", response_model=HealthResponse)
    def ready():
        service()
        return health()

    @app.post("/inference-sessions")
    def create_inference_session():
        try:
            return {
                "schema_version": "3.0",
                "session_token": service().create_session(),
            }
        except SessionCapacityError as exc:
            raise HTTPException(429, str(exc)) from exc

    @app.post("/optimize", response_model=OptimizeResponse)
    def optimize(request: OptimizeRequest):
        try:
            engine = service()
            token = request.session_token
            if token is None:
                return engine.optimize_new_session(
                    request.market,
                    request.news,
                    request.state.model_dump() if request.state else None,
                    execution_confirmation=(
                        request.execution_confirmation.model_dump()
                        if request.execution_confirmation
                        else None
                    ),
                )
            result = engine.optimize(
                request.market,
                request.news,
                request.state.model_dump() if request.state else None,
                session_token=token,
                execution_confirmation=(
                    request.execution_confirmation.model_dump()
                    if request.execution_confirmation
                    else None
                ),
            )
            return {**result, "session_token": token}
        except SessionCapacityError as exc:
            raise HTTPException(429, str(exc)) from exc
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/backtest", response_model=BacktestResponse)
    def backtest(
        benchmark: str = "spy_buy_hold",
        observations: int | None = Query(default=None, ge=2),
    ):
        try:
            return service().backtest(benchmark, observations)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/next-plan", response_model=NextPlanResponse)
    def next_plan():
        """The AI's next decision, continuing the saved backtest account
        (read-only: no session, episode or order). Not a fresh-cash preview."""
        from .next_plan import next_plan as plan

        try:
            return plan(service())
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    from backend.research_api import router as research_router, validation_error
    from fastapi.exceptions import RequestValidationError

    app.add_exception_handler(RequestValidationError, validation_error)

    app.include_router(research_router)

    from backend.insights_api import router as insights_router

    app.include_router(insights_router)

    # 성능 분석 결과 API. 배포 이미지에 모듈을 넣지 않아도 서버는 떠야 하므로
    # 선택적으로 등록한다.
    performance_router = optional_performance_router()
    if performance_router is not None:
        app.include_router(performance_router)
    return app


def optional_performance_router():
    """성능 분석 라우터. 패키지가 없으면 None.

    ImportError 를 통째로 삼키면 모듈 안의 진짜 버그까지 조용히 숨는다. 그래서
    **패키지 자체가 없을 때만** 건너뛰고, 모듈이 있는데 안에서 실패하면 그대로
    예외를 올린다. 하위 모듈을 바로 find_spec 하면 부모 패키지가 없을 때
    ModuleNotFoundError 가 나므로(= 건너뛰어야 할 바로 그 상황) 부모부터 확인한다.
    """
    import importlib.util

    try:
        found = importlib.util.find_spec("backend.performance") is not None
    except ModuleNotFoundError:
        found = False
    if not found:
        logging.getLogger(__name__).warning(
            "Performance analysis module is not installed; /performance endpoints "
            "will not be served"
        )
        return None
    from backend.performance.api import router

    return router


app = create_app()
