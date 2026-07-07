"""
optimizer.py
────────────
바벨 포트폴리오의 최적 비중을 산출하는 모듈.
PyPortfolioOpt 기반:
  Tech 바구니  → max_sharpe_weights (최대 샤프 비율, 공격 레그)
  Energy 바구니 → min_variance_weights (최소 분산, 방어 레그)
  전략 전체    → run_hrp (HRP, 대안 최적화)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pypfopt import EfficientFrontier, HRPOpt, risk_models, expected_returns

import config

# 연환산 거래일 기준 (수익률 → 연간 스케일링)
_TRADING_DAYS = 252
# 무위험 수익률 (미국 단기채 기준)
_RISK_FREE_RATE = 0.045


def max_sharpe_weights(
    returns: pd.DataFrame,
    max_weight: float = config.MAX_WEIGHT,
    risk_free_rate: float = _RISK_FREE_RATE,
) -> pd.Series:
    """
    주어진 수익률 데이터로 샤프 비율을 최대화하는 비중을 계산한다.
    PyPortfolioOpt EfficientFrontier.max_sharpe()를 사용한다.

    Parameters
    ----------
    returns : pd.DataFrame
        일별 수익률 DataFrame. index=DatetimeIndex, columns=티커 심볼.
    max_weight : float, optional
        단일 자산 최대 비중 상한 (기본값=config.MAX_WEIGHT).
    risk_free_rate : float, optional
        연환산 무위험 이자율 (기본값=4.5%).

    Returns
    -------
    pd.Series
        index=티커 심볼, values=최적 비중 (합=1).
    """
    mu = expected_returns.mean_historical_return(
        returns, returns_data=True, frequency=_TRADING_DAYS
    )
    S = risk_models.sample_cov(
        returns, returns_data=True, frequency=_TRADING_DAYS
    )

    ef = EfficientFrontier(mu, S, weight_bounds=(0, max_weight))
    ef.max_sharpe(risk_free_rate=risk_free_rate)
    cleaned = ef.clean_weights()

    weights = pd.Series(cleaned, name="weight").reindex(returns.columns).fillna(0.0)
    print(
        f"[max_sharpe] 최적화 완료 | "
        f"상위 비중: {weights.nlargest(3).to_dict()}"
    )
    return weights


def min_variance_weights(
    returns: pd.DataFrame,
    max_weight: float = config.MAX_WEIGHT,
) -> pd.Series:
    """
    주어진 수익률 데이터로 포트폴리오 분산을 최소화하는 비중을 계산한다.
    PyPortfolioOpt EfficientFrontier.min_volatility()를 사용한다.

    Parameters
    ----------
    returns : pd.DataFrame
        일별 수익률 DataFrame. index=DatetimeIndex, columns=티커 심볼.
    max_weight : float, optional
        단일 자산 최대 비중 상한 (기본값=config.MAX_WEIGHT).

    Returns
    -------
    pd.Series
        index=티커 심볼, values=최적 비중 (합=1).
    """
    mu = expected_returns.mean_historical_return(
        returns, returns_data=True, frequency=_TRADING_DAYS
    )
    S = risk_models.sample_cov(
        returns, returns_data=True, frequency=_TRADING_DAYS
    )

    ef = EfficientFrontier(mu, S, weight_bounds=(0, max_weight))
    ef.min_volatility()
    cleaned = ef.clean_weights()

    weights = pd.Series(cleaned, name="weight").reindex(returns.columns).fillna(0.0)
    print(
        f"[min_variance] 최적화 완료 | "
        f"상위 비중: {weights.nlargest(3).to_dict()}"
    )
    return weights


def combine_barbell_weights(
    tech_weights: pd.Series,
    energy_weights: pd.Series,
    tech_alloc: float = 0.5,
) -> pd.Series:
    """
    공격 레그(Tech)와 방어 레그(Energy) 비중을 전체 포트폴리오 비중으로 합산한다.
    각 레그의 내부 비중 합을 1로 정규화한 뒤 tech_alloc 비율로 스케일링한다.

    Parameters
    ----------
    tech_weights : pd.Series
        max_sharpe_weights()의 반환값. Tech 바구니 내 상대 비중.
    energy_weights : pd.Series
        min_variance_weights()의 반환값. Energy 바구니 내 상대 비중.
    tech_alloc : float, optional
        전체 자산 중 Tech 레그에 배분할 비율 (기본값=0.5).
        Energy 레그 배분 비율 = 1 - tech_alloc.

    Returns
    -------
    pd.Series
        index=전체 티커 심볼, values=최종 포트폴리오 비중 (합=1).
    """
    # 각 레그 내부를 1로 정규화한 뒤 배분 비율로 스케일링
    tech_sum = tech_weights.sum()
    energy_sum = energy_weights.sum()

    scaled_tech = (tech_weights / tech_sum) * tech_alloc if tech_sum > 0 else tech_weights * 0
    scaled_energy = (energy_weights / energy_sum) * (1 - tech_alloc) if energy_sum > 0 else energy_weights * 0

    combined = pd.concat([scaled_tech, scaled_energy]).fillna(0.0)
    combined = combined / combined.sum()  # 부동소수점 오차 보정

    print(
        f"[barbell] Tech {tech_alloc:.0%} / Energy {1 - tech_alloc:.0%} 합산 완료 | "
        f"총 비중 합: {combined.sum():.4f}"
    )
    return combined


# ── 신규 함수 ─────────────────────────────────────────────────────────────────

def run_hrp(returns: pd.DataFrame) -> dict[str, float]:
    """
    Hierarchical Risk Parity(HRP) 최적화를 실행하고 자산별 비중을 반환한다.
    자산 간 상관 구조를 계층적으로 클러스터링해 분산이 자동 조절된다.
    max_weight 제약이 없어 max_sharpe / min_variance의 대안으로 활용 가능하다.

    Parameters
    ----------
    returns : pd.DataFrame
        일별 수익률 DataFrame. index=DatetimeIndex, columns=티커 심볼.

    Returns
    -------
    dict[str, float]
        {티커: 비중} 형태의 딕셔너리 (값의 합=1).
    """
    hrp = HRPOpt(returns)
    hrp.optimize()
    weights = hrp.clean_weights()

    top3 = sorted(weights.items(), key=lambda x: x[1], reverse=True)[:3]
    print(
        f"[HRP] 최적화 완료 | "
        f"상위 3개: { {k: round(v, 4) for k, v in top3} }"
    )
    return dict(weights)


def apply_weight_cap(
    weights: dict[str, float],
    max_weight: float = config.MAX_WEIGHT,
) -> dict[str, float]:
    """
    각 자산 비중을 max_weight 이하로 클리핑하고 전체 합이 1이 되도록 재정규화한다.
    한 번의 클리핑으로 수렴하지 않을 경우 최대 10회 반복(iterative capping)한다.

    Parameters
    ----------
    weights : dict[str, float]
        {티커: 비중} 형태의 딕셔너리.
    max_weight : float, optional
        단일 자산 최대 비중 상한 (기본값=config.MAX_WEIGHT).

    Returns
    -------
    dict[str, float]
        클리핑 및 재정규화가 완료된 {티커: 비중} 딕셔너리 (값의 합=1).
    """
    w = dict(weights)

    for iteration in range(10):
        over = {k: v for k, v in w.items() if v > max_weight + 1e-9}
        if not over:
            break

        # 초과분을 cap으로 고정하고 미달 자산에 비례 배분
        excess = sum(v - max_weight for v in over.values())
        for k in over:
            w[k] = max_weight

        under = {k: v for k, v in w.items() if v < max_weight - 1e-9}
        if not under:
            break

        under_total = sum(under.values())
        for k in under:
            w[k] += excess * (under[k] / under_total)

        print(f"  [cap iter {iteration + 1}] 초과 자산 {len(over)}개, 잔여 초과분 {excess:.4f} 재배분")

    # 부동소수점 오차 보정
    total = sum(w.values())
    w = {k: v / total for k, v in w.items()}

    capped_count = sum(1 for v in w.values() if abs(v - max_weight) < 1e-6)
    print(
        f"[apply_weight_cap] 완료 | "
        f"cap({max_weight:.0%}) 적용 자산: {capped_count}개 | "
        f"총 비중 합: {sum(w.values()):.4f}"
    )
    return w


def get_portfolio_stats(
    weights: dict[str, float] | pd.Series,
    returns: pd.DataFrame,
    risk_free_rate: float = _RISK_FREE_RATE,
) -> dict[str, float]:
    """
    포트폴리오 성과 지표를 계산해 딕셔너리로 반환한다.

    Parameters
    ----------
    weights : dict[str, float] | pd.Series
        {티커: 비중} 딕셔너리 또는 pd.Series. 합=1이어야 한다.
    returns : pd.DataFrame
        일별 수익률 DataFrame. index=DatetimeIndex, columns=티커 심볼.
    risk_free_rate : float, optional
        연환산 무위험 이자율 (기본값=4.5%).

    Returns
    -------
    dict[str, float]
        {
          "annual_return"    : 연환산 수익률 (소수),
          "annual_volatility": 연환산 변동성 (소수),
          "sharpe_ratio"     : 샤프 비율,
          "max_drawdown"     : 최대 낙폭 MDD (음수, 소수),
        }
    """
    w = pd.Series(weights).reindex(returns.columns).fillna(0.0)
    port_returns = (returns * w).sum(axis=1)

    annual_return = port_returns.mean() * _TRADING_DAYS
    annual_volatility = port_returns.std() * np.sqrt(_TRADING_DAYS)
    sharpe_ratio = (annual_return - risk_free_rate) / annual_volatility if annual_volatility > 0 else 0.0

    # MDD = (peak - trough) / peak, 음수로 반환
    # 초기 투자 시점(1.0)을 포함해 낙폭이 첫 거래일부터 측정되도록 prepend
    cumulative = pd.concat([pd.Series([1.0], index=[port_returns.index[0]]),
                            (1 + port_returns).cumprod()])
    peak = cumulative.cummax()
    drawdown = (cumulative - peak) / peak.replace(0, np.nan)
    max_drawdown = float(drawdown.min())

    stats = {
        "annual_return": round(annual_return, 4),
        "annual_volatility": round(annual_volatility, 4),
        "sharpe_ratio": round(sharpe_ratio, 4),
        "max_drawdown": round(max_drawdown, 4),
    }

    print(
        f"[portfolio_stats] "
        f"Return: {annual_return:.2%} | "
        f"Vol: {annual_volatility:.2%} | "
        f"Sharpe: {sharpe_ratio:.2f} | "
        f"MDD: {max_drawdown:.2%}"
    )
    return stats


def build_sleeve_hrp_weights(
    returns: pd.DataFrame,
    tech_alloc: float = 0.5,
) -> dict[str, float]:
    """
    Tech / Energy 슬리브 각각 HRP 최적화 후 50/50(기본)으로 합산한다.
    """
    tech_returns = returns[config.TECH_TICKERS].dropna(axis=1, how="all")
    energy_returns = returns[config.ENERGY_TICKERS].dropna(axis=1, how="all")

    tech_hrp = run_hrp(tech_returns)
    energy_hrp = run_hrp(energy_returns)

    combined: dict[str, float] = {}
    for ticker, weight in tech_hrp.items():
        combined[ticker] = weight * tech_alloc
    for ticker, weight in energy_hrp.items():
        combined[ticker] = combined.get(ticker, 0.0) + weight * (1.0 - tech_alloc)

    total = sum(combined.values())
    if total > 0:
        combined = {k: v / total for k, v in combined.items()}

    return apply_weight_cap(combined, config.MAX_WEIGHT)


def get_portfolio_stats_from_returns(
    port_returns: pd.Series,
    risk_free_rate: float = _RISK_FREE_RATE,
) -> dict[str, float]:
    """
    일별 포트폴리오 수익률 시계열에서 성과 지표를 계산한다.
    백테스트 곡선과 동일한 기준으로 Sharpe / MDD / 총수익률을 산출한다.
    """
    port_returns = port_returns.dropna()
    if port_returns.empty:
        return {
            "total_return": 0.0,
            "annual_return": 0.0,
            "annual_volatility": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown": 0.0,
        }

    total_return = float((1 + port_returns).prod() - 1)
    annual_return = port_returns.mean() * _TRADING_DAYS
    annual_volatility = port_returns.std() * np.sqrt(_TRADING_DAYS)
    sharpe_ratio = (
        (annual_return - risk_free_rate) / annual_volatility
        if annual_volatility > 0
        else 0.0
    )

    cumulative = pd.concat(
        [pd.Series([1.0], index=[port_returns.index[0]]), (1 + port_returns).cumprod()]
    )
    peak = cumulative.cummax()
    drawdown = (cumulative - peak) / peak.replace(0, np.nan)
    max_drawdown = float(drawdown.min())

    stats = {
        "total_return": round(total_return, 4),
        "annual_return": round(annual_return, 4),
        "annual_volatility": round(annual_volatility, 4),
        "sharpe_ratio": round(sharpe_ratio, 4),
        "max_drawdown": round(max_drawdown, 4),
    }

    print(
        f"[portfolio_stats] "
        f"Total: {total_return:.2%} | "
        f"CAGR: {annual_return:.2%} | "
        f"Vol: {annual_volatility:.2%} | "
        f"Sharpe: {sharpe_ratio:.2f} | "
        f"MDD: {max_drawdown:.2%}"
    )
    return stats
