"""
data_loader.py
──────────────
yfinance를 통해 주가 데이터를 수집하고 전처리하는 모듈.
"""

from __future__ import annotations

import os
import warnings

import pandas as pd
import yfinance as yf

_CACHE_DIR = "cache"


def fetch_prices(
    tickers: list[str],
    start: str,
    end: str,
) -> pd.DataFrame:
    """
    지정한 티커들의 일별 수정 종가를 다운로드한다.
    로컬 CSV 캐시(cache/prices_{start}_{end}.csv)가 존재하면
    yfinance 호출 없이 캐시를 바로 반환한다.
    캐시가 없으면 티커별로 다운로드한 뒤 CSV로 저장한다.

    다운로드 실패 티커는 경고를 출력하고 건너뛴다.

    Parameters
    ----------
    tickers : list[str]
        다운로드할 티커 심볼 목록. 예) ["NVDA", "CEG"]
    start : str
        데이터 시작일 (YYYY-MM-DD 형식). 예) "2024-04-10"
    end : str
        데이터 종료일 (YYYY-MM-DD 형식). 예) "2025-12-31"

    Returns
    -------
    pd.DataFrame
        index=DatetimeIndex, columns=티커 심볼,
        값=수정 종가(Auto-adjusted Close). shape: (거래일 수, len(tickers))

    Raises
    ------
    RuntimeError
        모든 티커 다운로드에 실패한 경우.
    """
    os.makedirs(_CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(_CACHE_DIR, f"prices_{start}_{end}.csv")

    if os.path.exists(cache_path):
        print(f"[캐시 히트] CSV 로드: {cache_path}")
        prices = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        prices.index = pd.to_datetime(prices.index)
        return prices

    print(f"[캐시 미스] {len(tickers)}개 티커 다운로드 시작: {tickers}")
    frames: dict[str, pd.Series] = {}

    for ticker in tickers:
        try:
            raw = yf.download(
                ticker,
                start=start,
                end=end,
                auto_adjust=True,
                progress=False,
            )
            if raw.empty:
                warnings.warn(f"[경고] {ticker}: 수신된 데이터가 없습니다. 건너뜁니다.")
                continue
            # yfinance >= 0.2.x: auto_adjust=True 시 'Close'가 수정 종가
            close = raw["Close"].squeeze()
            frames[ticker] = close
            print(f"  {ticker}: {len(close)} rows downloaded")
        except Exception as exc:
            warnings.warn(f"[오류] {ticker} 다운로드 실패: {exc}")

    if not frames:
        raise RuntimeError("모든 티커 다운로드에 실패했습니다. 네트워크 상태를 확인하세요.")

    prices = pd.DataFrame(frames)
    prices.index = pd.to_datetime(prices.index)

    prices.to_csv(cache_path)
    print(f"[캐시 저장] {cache_path}")

    return prices


def clean_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """
    수집한 가격 데이터에서 결측치를 처리하고 공통 거래일로 정렬한다.
    결측치 비율이 20% 이상인 컬럼은 경고 후 제거하고,
    나머지 결측치는 forward fill → backward fill로 보정한다.

    Parameters
    ----------
    prices : pd.DataFrame
        fetch_prices()의 반환값. 일부 셀이 NaN일 수 있음.

    Returns
    -------
    pd.DataFrame
        정제 후 모든 셀이 유효한 DataFrame.
        index=DatetimeIndex, columns=생존한 티커 심볼.
    """
    total_rows = len(prices)
    nan_threshold = 0.20

    nan_ratio = prices.isna().mean()
    cols_to_drop = nan_ratio[nan_ratio > nan_threshold].index.tolist()
    if cols_to_drop:
        print(f"[경고] 결측치 {nan_threshold:.0%} 초과로 제거된 컬럼: {cols_to_drop}")
        prices = prices.drop(columns=cols_to_drop)

    prices = prices.ffill().bfill()
    prices = prices.dropna()

    print(
        f"데이터 정제 완료: {len(prices)}/{total_rows} 행 사용 "
        f"({len(prices.columns)}개 티커 유지)"
    )
    return prices


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    일별 단순 수익률을 계산한다. 첫 번째 NaN 행은 제거한다.

    Parameters
    ----------
    prices : pd.DataFrame
        clean_prices()의 반환값.

    Returns
    -------
    pd.DataFrame
        index=DatetimeIndex (첫 행 제거됨), columns=티커 심볼,
        값=일별 수익률 (소수 표기, 예: 0.012 = 1.2%).
    """
    returns = prices.pct_change().iloc[1:]
    print(f"수익률 계산 완료: {len(returns)} 거래일 × {len(returns.columns)}개 티커")
    return returns


def validate_data(prices: pd.DataFrame, min_rows: int = 120) -> bool:
    """
    각 티커의 유효 데이터가 최소 거래일 수(min_rows) 이상인지 검증한다.
    기준 미달 티커가 있으면 어떤 티커인지와 실제 행 수를 출력한다.

    Parameters
    ----------
    prices : pd.DataFrame
        fetch_prices() 또는 clean_prices()의 반환값.
    min_rows : int, optional
        최소 요구 유효 거래일 수 (기본값=120, 약 6개월).

    Returns
    -------
    bool
        모든 티커가 min_rows 이상이면 True, 하나라도 미달이면 False.
    """
    is_valid = True
    for ticker in prices.columns:
        valid_count = prices[ticker].notna().sum()
        if valid_count < min_rows:
            print(
                f"[검증 실패] {ticker}: 유효 데이터 {valid_count}행 "
                f"(최소 {min_rows}행 필요, {min_rows - valid_count}행 부족)"
            )
            is_valid = False

    if is_valid:
        print(
            f"[검증 통과] 전체 {len(prices.columns)}개 티커 모두 "
            f"{min_rows}행 이상 확보"
        )
    return is_valid
