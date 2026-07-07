"""
signals.py
──────────
변동성 기반 트리거 시그널을 생성하고 동적 비중 조정을 수행하는 모듈.
Tech 섹터의 롤링 변동성이 VOL_THRESHOLD를 초과하면 방어 레그 비중을 VOL_SHIFT만큼 늘린다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.tseries.offsets import BMonthBegin

import config

_TRADING_DAYS = 252


# ── 기존 스텁 구현 ────────────────────────────────────────────────────────────

def compute_rolling_volatility(
    returns: pd.DataFrame,
    lookback: int,
) -> pd.DataFrame:
    """
    각 자산의 롤링 연환산 변동성을 계산한다.

    Parameters
    ----------
    returns : pd.DataFrame
        일별 수익률 DataFrame. index=DatetimeIndex, columns=티커 심볼.
    lookback : int
        변동성 측정에 사용할 롤링 윈도우 크기 (거래일 기준).
        예) LOOKBACK_DAYS=21 → 약 1개월.

    Returns
    -------
    pd.DataFrame
        index=DatetimeIndex, columns=티커 심볼,
        값=연환산 변동성 (= 일별 표준편차 × √252).
        첫 (lookback-1)행은 NaN.
    """
    rolling_vol = returns.rolling(window=lookback).std() * np.sqrt(_TRADING_DAYS)
    print(
        f"[rolling_vol] 윈도우={lookback}일 | "
        f"유효 행 수: {rolling_vol.dropna().shape[0]} / {len(returns)}"
    )
    return rolling_vol


def generate_vol_signal(
    rolling_vol: pd.DataFrame,
    tech_tickers: list[str],
    vol_threshold: float,
) -> pd.Series:
    """
    Tech 바구니의 평균 변동성이 임계치를 초과하는 날을 트리거로 표시한다.

    Parameters
    ----------
    rolling_vol : pd.DataFrame
        compute_rolling_volatility()의 반환값.
    tech_tickers : list[str]
        변동성 평균 계산에 사용할 Tech 티커 목록.
    vol_threshold : float
        트리거 발동 기준 연환산 변동성. 예) VOL_THRESHOLD=0.25.

    Returns
    -------
    pd.Series
        index=DatetimeIndex, dtype=bool.
        True: 해당 날짜에 변동성 트리거 발동 (고변동성 구간).
        False: 정상 구간.
    """
    available = [t for t in tech_tickers if t in rolling_vol.columns]
    tech_avg_vol = rolling_vol[available].mean(axis=1)
    signal = tech_avg_vol > vol_threshold

    triggered_days = signal.sum()
    print(
        f"[vol_signal] 임계치={vol_threshold:.0%} | "
        f"트리거 발동일: {triggered_days}일 / {len(signal)}일 "
        f"({triggered_days / len(signal):.1%})"
    )
    return signal


def adjust_weights_on_signal(
    base_weights: pd.Series,
    signal: pd.Series,
    tech_tickers: list[str],
    energy_tickers: list[str],
    vol_shift: float,
) -> pd.DataFrame:
    """
    변동성 트리거 시그널에 따라 날짜별 포트폴리오 비중을 동적으로 조정한다.

    트리거 발동일: Tech 비중을 vol_shift/n씩 줄이고 Energy 비중을 동일 금액만큼 늘림.
    트리거 미발동일: base_weights를 그대로 적용.
    조정 후 0 미만 클리핑 → 행 합=1로 재정규화한다.

    Parameters
    ----------
    base_weights : pd.Series
        combine_barbell_weights()의 반환값. 기준 포트폴리오 비중.
    signal : pd.Series
        generate_vol_signal()의 반환값. index=DatetimeIndex, dtype=bool.
    tech_tickers : list[str]
        Tech 레그 티커 목록.
    energy_tickers : list[str]
        Energy 레그 티커 목록.
    vol_shift : float
        트리거 발동 시 이동할 총 비중. 예) VOL_SHIFT=0.05 → 5%p 이동.

    Returns
    -------
    pd.DataFrame
        index=DatetimeIndex (signal과 동일), columns=전체 티커 심볼,
        values=날짜별 조정된 포트폴리오 비중 (행 합=1).
    """
    # 모든 날짜에 base_weights를 브로드캐스트
    weights_df = pd.DataFrame(
        np.tile(base_weights.values, (len(signal), 1)),
        index=signal.index,
        columns=base_weights.index,
    )

    triggered_dates = signal[signal].index
    if len(triggered_dates) > 0:
        per_tech = vol_shift / len(tech_tickers)
        per_energy = vol_shift / len(energy_tickers)

        active_tech = [t for t in tech_tickers if t in weights_df.columns]
        active_energy = [t for t in energy_tickers if t in weights_df.columns]

        weights_df.loc[triggered_dates, active_tech] -= per_tech
        weights_df.loc[triggered_dates, active_energy] += per_energy

    # 0 미만 클리핑 후 행 합=1로 재정규화
    weights_df = weights_df.clip(lower=0)
    row_sums = weights_df.sum(axis=1)
    weights_df = weights_df.div(row_sums, axis=0)

    print(
        f"[adjust_weights] 트리거 발동일 {len(triggered_dates)}일에 비중 조정 완료 | "
        f"비중 합 확인: min={weights_df.sum(axis=1).min():.4f}, "
        f"max={weights_df.sum(axis=1).max():.4f}"
    )
    return weights_df


# ── 신규 함수 ─────────────────────────────────────────────────────────────────

def calc_sector_volatility(
    returns: pd.DataFrame,
    tickers: list[str],
    lookback: int,
) -> float:
    """
    지정 티커들의 최근 lookback일 수익률로 각 종목의 연환산 변동성을 계산하고
    섹터 평균을 반환한다.

    Parameters
    ----------
    returns : pd.DataFrame
        일별 수익률 DataFrame. index=DatetimeIndex, columns=티커 심볼.
    tickers : list[str]
        변동성을 계산할 티커 목록.
    lookback : int
        사용할 최근 거래일 수.

    Returns
    -------
    float
        지정 티커들의 연환산 변동성 평균 (소수, 예: 0.31 = 31%).
    """
    available = [t for t in tickers if t in returns.columns]
    recent = returns[available].tail(lookback)
    vol_per_ticker = recent.std() * np.sqrt(_TRADING_DAYS)
    sector_vol = float(vol_per_ticker.mean())

    print(
        f"[sector_vol] 티커={available} | lookback={lookback}일 | "
        f"개별 변동성: { {t: round(v, 4) for t, v in vol_per_ticker.items()} } | "
        f"섹터 평균: {sector_vol:.2%}"
    )
    return sector_vol


def check_vol_trigger(returns: pd.DataFrame) -> dict[str, float | bool | str]:
    """
    Tech와 Energy 섹터의 현재 변동성을 계산하고 트리거 발동 여부를 판단한다.
    config.py의 LOOKBACK_DAYS, VOL_THRESHOLD를 기준으로 사용한다.

    Parameters
    ----------
    returns : pd.DataFrame
        일별 수익률 DataFrame. index=DatetimeIndex, columns=티커 심볼.

    Returns
    -------
    dict
        {
          "tech_vol"   : float  — Tech 섹터 연환산 변동성,
          "energy_vol" : float  — Energy 섹터 연환산 변동성,
          "triggered"  : bool   — True: 방어 모드 전환,
          "regime"     : str    — "defensive" | "normal",
        }
    """
    tech_vol = calc_sector_volatility(
        returns, config.TECH_TICKERS, config.LOOKBACK_DAYS
    )
    energy_vol = calc_sector_volatility(
        returns, config.ENERGY_TICKERS, config.LOOKBACK_DAYS
    )

    triggered = tech_vol > config.VOL_THRESHOLD
    regime = "defensive" if triggered else "normal"

    result: dict[str, float | bool | str] = {
        "tech_vol": round(tech_vol, 4),
        "energy_vol": round(energy_vol, 4),
        "triggered": triggered,
        "regime": regime,
    }

    print(
        f"[vol_trigger] Tech={tech_vol:.2%} / Energy={energy_vol:.2%} | "
        f"임계치={config.VOL_THRESHOLD:.0%} | "
        f"Regime: {regime.upper()}"
    )
    return result


def shift_weights(
    weights: dict[str, float],
    signal: dict[str, float | bool | str],
    returns: pd.DataFrame,
) -> dict[str, float]:
    """
    check_vol_trigger()의 시그널에 따라 포트폴리오 비중을 조정한다.
    triggered=True면 Tech 각 종목에서 VOL_SHIFT/5씩 차감하고
    Energy 각 종목에 VOL_SHIFT/5씩 추가한 뒤 재정규화 및 MAX_WEIGHT 상한 재적용한다.

    Parameters
    ----------
    weights : dict[str, float]
        현재 포트폴리오 비중 {티커: 비중}.
    signal : dict
        check_vol_trigger()의 반환값.
    returns : pd.DataFrame
        실제 보유 티커 확인용 수익률 DataFrame (columns 기준).

    Returns
    -------
    dict[str, float]
        조정 후 비중 {티커: 비중} (합=1, 각 값 ≤ MAX_WEIGHT).
    """
    w = dict(weights)

    if signal["triggered"]:
        n_tech = len(config.TECH_TICKERS)
        n_energy = len(config.ENERGY_TICKERS)
        per_tech = config.VOL_SHIFT / n_tech
        per_energy = config.VOL_SHIFT / n_energy

        for ticker in config.TECH_TICKERS:
            if ticker in w:
                w[ticker] = max(0.0, w[ticker] - per_tech)

        for ticker in config.ENERGY_TICKERS:
            if ticker in w:
                w[ticker] = w[ticker] + per_energy

        # 재정규화
        total = sum(w.values())
        w = {k: v / total for k, v in w.items()}

        # MAX_WEIGHT 상한 재적용 (단순 1회 클리핑 + 재정규화)
        w = {k: min(v, config.MAX_WEIGHT) for k, v in w.items()}
        total = sum(w.values())
        w = {k: v / total for k, v in w.items()}

        print(
            f"[shift_weights] 방어 모드 적용 | "
            f"Tech -{per_tech:.2%}/종목, Energy +{per_energy:.2%}/종목 | "
            f"총 비중 합: {sum(w.values()):.4f}"
        )
    else:
        print("[shift_weights] 정상 모드 — 비중 변경 없음")

    return w


def build_monthly_hrp_weights(
    returns: pd.DataFrame,
    rebalance_dates: list[pd.Timestamp],
    min_history: int = 60,
) -> pd.DataFrame:
    """
    매월 첫 영업일마다 슬리브 HRP 비중을 재추정하고, 그 비중을 다음 리밸런스까지 유지한다.
    """
    import optimizer

    rebalance_dates = sorted(d for d in rebalance_dates if d in returns.index or d <= returns.index[-1])
    if not rebalance_dates:
        rebalance_dates = [returns.index[min_history]]

    weight_rows: list[pd.Series] = []
    weight_index: list[pd.Timestamp] = []

    for rb_date in rebalance_dates:
        hist_end = returns.index[returns.index <= rb_date]
        if len(hist_end) < min_history:
            continue
        hist = returns.loc[:hist_end[-1]]
        weights = optimizer.build_sleeve_hrp_weights(hist)
        weight_rows.append(pd.Series(weights).reindex(returns.columns).fillna(0.0))
        weight_index.append(hist_end[-1])

    if not weight_rows:
        fallback = optimizer.build_sleeve_hrp_weights(returns.iloc[min_history:])
        base = pd.Series(fallback).reindex(returns.columns).fillna(0.0)
        return pd.DataFrame(
            np.tile(base.values, (len(returns), 1)),
            index=returns.index,
            columns=returns.columns,
        )

    rebalance_panel = pd.DataFrame(weight_rows, index=weight_index)
    daily_weights = rebalance_panel.reindex(returns.index, method="ffill").fillna(0.0)
    row_sums = daily_weights.sum(axis=1).replace(0, np.nan)
    daily_weights = daily_weights.div(row_sums, axis=0).fillna(0.0)

    print(
        f"[monthly_hrp] 리밸런싱 {len(weight_index)}회 | "
        f"첫 리밸런스: {weight_index[0].date()} | "
        f"마지막: {weight_index[-1].date()}"
    )
    return daily_weights


def get_rebalance_dates(
    start: str,
    end: str,
) -> list[pd.Timestamp]:
    """
    start~end 사이의 매월 첫 영업일(Business Month Begin) 리스트를 반환한다.

    Parameters
    ----------
    start : str
        시작일 (YYYY-MM-DD 형식). 예) config.START_DATE.
    end : str
        종료일 (YYYY-MM-DD 형식). 예) config.END_DATE.

    Returns
    -------
    list[pd.Timestamp]
        매월 첫 영업일 Timestamp 목록.
        예) [Timestamp('2024-05-01'), Timestamp('2024-06-03'), ...]
    """
    dates = pd.date_range(start=start, end=end, freq=BMonthBegin())
    rebalance_dates = dates.tolist()

    print(
        f"[rebalance_dates] {start} ~ {end} | "
        f"리밸런싱 횟수: {len(rebalance_dates)}회 | "
        f"첫 날짜: {rebalance_dates[0].date() if rebalance_dates else 'N/A'}"
    )
    return rebalance_dates
