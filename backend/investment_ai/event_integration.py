"""Persistent ETF-level risk-event state for backtest and serving paths."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EventConfiguration:
    name: str
    trigger_threshold: float = 0.70
    reset_threshold: float = 0.70
    daily_retrigger: bool = False

    def validate(self) -> None:
        if not self.name or not 0 <= self.reset_threshold <= self.trigger_threshold <= 1:
            raise ValueError("Invalid risk event configuration")


EVENT_CONFIGS = {
    "E0": EventConfiguration("E0_daily_0.70", 0.70, 0.70, True),
    "E1": EventConfiguration("E1_rising_0.70", 0.70, 0.70, False),
    "E2": EventConfiguration("E2_rising_0.70_reset_0.65", 0.70, 0.65, False),
}


def event_configuration(config: dict) -> EventConfiguration:
    policy = str(config.get("risk_event_policy", "E0")).upper()
    if policy not in EVENT_CONFIGS:
        raise ValueError("risk_event_policy must be E0, E1 or E2")
    base = EVENT_CONFIGS[policy]
    result = EventConfiguration(
        base.name,
        float(config.get("risk_event_trigger_threshold", base.trigger_threshold)),
        float(config.get("risk_event_rearm_threshold", base.reset_threshold)),
        base.daily_retrigger,
    )
    result.validate()
    return result


class PerEtfEventState:
    """Maintain ETF latches and aggregate same-day events once."""

    def __init__(self, tickers, configuration: EventConfiguration):
        configuration.validate()
        self.tickers = list(tickers)
        if not self.tickers or len(set(self.tickers)) != len(self.tickers):
            raise ValueError("Risk event tickers must be nonempty and unique")
        self.configuration = configuration
        self.latched = {ticker: False for ticker in self.tickers}
        self.last_scores = {ticker: 0.0 for ticker in self.tickers}
        self.last_date = None
        self.last_event = None

    def observe(self, date, scores) -> dict:
        # [E2 뉴스 위험 이벤트] ETF별 "래치(잠금)" 방식
        # - 위험 점수가 0.70 이상으로 올라가면 이벤트 1회 발생 후 잠금
        # - 잠긴 동안 점수가 계속 높아도 매일 반복 발생하지 않음
        # - 점수가 0.65 이하로 내려오면 잠금 해제 → 다시 0.70 이상이면 재발생
        values = np.asarray(scores, dtype=float)
        if values.shape != (len(self.tickers),) or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
            raise ValueError("Risk scores must be a finite vector within [0, 1]")
        stamp = pd.Timestamp(date)
        if self.last_date is not None:
            if stamp < self.last_date:
                raise ValueError("Risk event dates must be strictly increasing")
            if stamp == self.last_date:
                if self.last_event is None:
                    raise ValueError("Missing same-day risk event snapshot")
                return dict(self.last_event)
        config = self.configuration
        event_tickers, high_now, state_high, reset_tickers = [], [], [], []
        for ticker, score in zip(self.tickers, values):
            score = float(score)
            was_latched = self.latched[ticker]
            high = score >= config.trigger_threshold
            if config.daily_retrigger:
                self.latched[ticker] = high
                if high:
                    event_tickers.append(ticker)
            else:
                if was_latched and score <= config.reset_threshold:
                    self.latched[ticker] = False
                    reset_tickers.append(ticker)
                if not self.latched[ticker] and high:
                    self.latched[ticker] = True
                    event_tickers.append(ticker)
            if high:
                high_now.append(ticker)
            if self.latched[ticker]:
                state_high.append(ticker)
            self.last_scores[ticker] = score
        event = {
            "date": str(stamp)[:10],
            "policy": config.name,
            "event_tickers": event_tickers,
            "event_count": len(event_tickers),
            "portfolio_event": bool(event_tickers),
            "high_now_tickers": high_now,
            "state_high_tickers": state_high,
            "reset_tickers": reset_tickers,
            "max_risk_score": float(values.max()),
            "event_max_risk_score": float(max(values[self.tickers.index(t)] for t in event_tickers)) if event_tickers else 0.0,
            "affected_tickers": [t for t, score in zip(self.tickers, values) if score >= config.trigger_threshold],
            "trigger_threshold": config.trigger_threshold,
            "reset_threshold": config.reset_threshold,
        }
        self.last_date = stamp
        self.last_event = dict(event)
        return event

    def prime(self, dates, scores) -> None:
        for date, row in zip(dates, scores):
            self.observe(date, row)

    def triggers_on(self, date, scores) -> bool:
        """Preview the event bit without advancing the risk calendar."""
        if self.last_date == pd.Timestamp(date):
            return bool(self.last_event["portfolio_event"])
        config = self.configuration
        return any(
            score >= config.trigger_threshold
            and (config.daily_retrigger or not self.latched[ticker] or score <= config.reset_threshold)
            for ticker, score in zip(self.tickers, scores)
        )

    def latches_before(self, date):
        """Recover the pre-decision latches on a same-date E1/E2 retry."""
        active = {ticker for ticker in self.tickers if self.latched[ticker]}
        if self.last_date == pd.Timestamp(date) and not self.configuration.daily_retrigger:
            active.difference_update(self.last_event["event_tickers"])
            active.update(self.last_event["reset_tickers"])
        return [float(ticker in active) for ticker in self.tickers]

    def snapshot(self) -> dict:
        return {
            "policy": self.configuration.name,
            "trigger_threshold": self.configuration.trigger_threshold,
            "reset_threshold": self.configuration.reset_threshold,
            "daily_retrigger": self.configuration.daily_retrigger,
            "tickers": list(self.tickers),
            "latched": dict(self.latched),
            "last_scores": dict(self.last_scores),
            "last_date": None if self.last_date is None else str(self.last_date),
            "last_event": self.last_event,
        }

    @classmethod
    def from_snapshot(cls, snapshot: dict) -> "PerEtfEventState":
        required = {"tickers", "latched", "last_scores", "trigger_threshold", "reset_threshold", "daily_retrigger"}
        if not isinstance(snapshot, dict) or not required.issubset(snapshot):
            raise ValueError("Invalid risk event state snapshot")
        state = cls(
            snapshot["tickers"],
            EventConfiguration(
                str(snapshot.get("policy", "restored")),
                float(snapshot["trigger_threshold"]),
                float(snapshot["reset_threshold"]),
                bool(snapshot["daily_retrigger"]),
            ),
        )
        if set(snapshot["latched"]) != set(state.tickers) or set(snapshot["last_scores"]) != set(state.tickers):
            raise ValueError("Risk event state ticker set mismatch")
        state.latched = {t: bool(snapshot["latched"][t]) for t in state.tickers}
        state.last_scores = {t: float(snapshot["last_scores"][t]) for t in state.tickers}
        if any(not np.isfinite(v) or not 0 <= v <= 1 for v in state.last_scores.values()):
            raise ValueError("Invalid risk event state scores")
        state.last_date = None if snapshot.get("last_date") is None else pd.Timestamp(snapshot["last_date"])
        state.last_event = snapshot.get("last_event")
        return state

