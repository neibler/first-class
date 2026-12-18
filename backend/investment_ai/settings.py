"""Validated configuration and versioned experiment paths."""

import json
import hashlib
import os
from pathlib import Path
import numpy as np

SOURCE_DIR = Path(__file__).resolve().parent
ROOT = (
    Path(os.environ.get("INVESTMENT_AI_HOME", SOURCE_DIR.parent.parent / "runtime"))
    .expanduser()
    .resolve()
)
SCHEMA_VERSION = 3
REWARDS = (
    "return",
    "sharpe",
    "return_mdd",
    "return_mdd_incremental",
    "portfolio_return",
    "rolling_sharpe",
    # ✅【추가 · 납품판】"relative_return": 「AI가 아무것도 안 할 때」보다 더 번 부분
    "relative_return",
)


def read_config(path=None):
    config = json.loads(
        Path(path or ROOT / "config.json").read_text(encoding="utf-8-sig")
    )
    validate_config(config)
    return config


def risk_score_enabled(config):
    value = config.get("include_risk_score", True)
    if not isinstance(value, bool):
        raise ValueError("include_risk_score must be boolean")
    return value


def softmax_temperature(config):
    value = config.get("softmax_temperature", 1.0)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not np.isfinite(value)
        or value < 1.0
    ):
        raise ValueError("softmax_temperature must be finite and at least 1")
    return float(value)


def validate_config(c, *, completed_steps=0):
    risk_score_enabled(c)
    softmax_temperature(c)
    # ✅【수정 · 납품판】④ 24차원 입력(납품판)에는 decision state 칸이 없으므로 「PPO 전용」 조건만 검사
    # ┃ 이전: not include_decision_state or model_type != "ppo" 이면 오류
    if c.get("train_on_rebalance_days", False) and c.get("model_type", "ppo") != "ppo":
        raise ValueError("Decision-step training requires PPO")
    from .rebalancing import validate_rebalancing

    validate_rebalancing(c)
    if c.get("observation_lag", 0) != 0 or c.get("execution_delay", 1) != 1:
        raise ValueError("Schema v3 requires observation_lag=0 and execution_delay=1")
    if c.get("news_mode") not in {"required", "development"}:
        raise ValueError("Explicit news_mode required")
    for key in (
        "lookback",
        "total_timesteps",
        "n_steps",
        "batch_size",
        "rebalance_days",
        "reward_window",
        "checkpoint_steps",
        "initial_train_days",
        "validation_days",
        "folds",
        "min_episode_days",
    ):
        if isinstance(c[key], bool) or not isinstance(c[key], int) or c[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if c["observation_lag"] < 0 or not isinstance(c["observation_lag"], int):
        raise ValueError("observation_lag must be a nonnegative integer")
    if c["batch_size"] < 2 or c["n_steps"] < 2 or c["reward_window"] < 2:
        raise ValueError("batch_size, n_steps, reward_window must be >= 2")
    from .model_factory import validate_model_config

    validate_model_config(c, completed_steps=completed_steps)
    for key in (
        "max_drawdown",
        "transaction_cost_bps",
        "slippage_bps",
        "logit_scale",
        "mdd_lambda",
        "risk_free_annual",
        "selection_mdd_penalty",
    ):
        if not np.isfinite(c[key]):
            raise ValueError(f"{key} must be finite")
    if not 0 < c["max_drawdown"] < 1 or not 0 < c["test_fraction"] < 0.5:
        raise ValueError("Invalid max_drawdown/test_fraction")
    if (
        min(
            c["transaction_cost_bps"],
            c["slippage_bps"],
            c["mdd_lambda"],
            c["selection_mdd_penalty"],
        )
        < 0
    ):
        raise ValueError("Costs and mdd_lambda must be nonnegative")
    if (c["transaction_cost_bps"] + c["slippage_bps"]) >= 5000 or not 0 < c[
        "logit_scale"
    ] <= 10:
        raise ValueError("Invalid cost/logit_scale")
    if (
        c["risk_free_annual"] <= -1
        or c["reward"] not in REWARDS
        or not set(c["reward_candidates"]).issubset(REWARDS)
    ):
        raise ValueError("Invalid risk-free rate/reward")
    if (
        not c["reward_candidates"]
        or not c["seeds"]
        or len(set(c["seeds"])) != len(c["seeds"])
    ):
        raise ValueError("Provide unique seeds and reward candidates")
    from .rewards import canonical_reward

    if len({canonical_reward(x) for x in c["reward_candidates"]}) != len(
        c["reward_candidates"]
    ):
        raise ValueError("Duplicate reward candidates")
    if any(
        isinstance(s, bool) or not isinstance(s, int) or not 0 <= s < 2**32
        for s in [c["seed"], *c["seeds"]]
    ):
        raise ValueError("Seeds must be integers in [0, 2**32)")
    if not c["assets"] or len(c["assets"]) != len(set(c["assets"])):
        raise ValueError("Provide a nonempty unique asset list")


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


def bundle_input_root(bundle, default=ROOT):
    """Resolve portable installed inputs without rewriting signed bundle files."""
    bundle = Path(bundle).resolve()
    marker = bundle / "installed_inputs.json"
    if not marker.exists():
        return default
    binding = json.loads(marker.read_text(encoding="utf-8"))
    hashes = binding.get("sha256")
    if "absolute_root" in binding:
        value = binding["absolute_root"]
        if (
            "relative_root" in binding
            or not isinstance(value, str)
            or not Path(value).is_absolute()
            or not hashes
        ):
            raise ValueError("Invalid absolute input binding")
        root = Path(value).resolve()
    else:
        relative = binding["relative_root"]
        if not isinstance(relative, str) or Path(relative).is_absolute():
            raise ValueError("Invalid installed input root")
        root = (bundle / relative).resolve()
    if hashes is not None:
        config = json.loads((bundle / "config.json").read_text(encoding="utf-8"))
        expected = {config[k] for k in ("data_path", "news_path") if config.get(k)}
        if not isinstance(hashes, dict) or set(hashes) != expected or not hashes:
            raise ValueError("Invalid bound input checksums")
        for name, digest in hashes.items():
            path = (root / name).resolve()
            if (
                not path.is_relative_to(root)
                or hashlib.sha256(path.read_bytes()).hexdigest() != digest
            ):
                raise ValueError("Bound input checksum/path mismatch")
    elif root not in bundle.parents:
        raise ValueError("Installed input root must contain the model bundle")
    return root


def effective_mode(config, override=None):
    mode = (
        override
        if override is not None
        else config.get("mode", "single" if "model_type" in config else "legacy")
    )
    if mode not in ("single", "walk-forward", "legacy"):
        raise ValueError(f"Unsupported mode {mode!r}")
    return mode
