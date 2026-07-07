"""
main.py
───────
바벨 포트폴리오 전략 파이프라인 진입점.
CLI: python main.py [--start-date YYYY-MM-DD] [--end-date YYYY-MM-DD]
"""

from __future__ import annotations

import argparse
import os
import time

import pandas as pd

import config
import data_loader
import optimizer
import signals
import visualizer

_TOTAL_STEPS = 8


# ── 유틸리티 ──────────────────────────────────────────────────────────────────

def _banner(step: int, title: str) -> None:
    """단계 구분선과 제목을 출력한다."""
    print(f"\n{'=' * 50}")
    print(f"  STEP {step}/{_TOTAL_STEPS}  |  {title}")
    print(f"{'=' * 50}")


def _weight_bar(weights: dict[str, float]) -> None:
    """터미널에 티커별 비중을 막대 형태로 출력한다."""
    for ticker, w in sorted(weights.items(), key=lambda x: x[1], reverse=True):
        filled = int(w * 200)
        bar    = "█" * filled + "░" * (30 - filled)
        sector = "Tech  " if ticker in config.TECH_TICKERS else "Energy"
        print(f"    [{sector}] {ticker:6s}  {bar}  {w:.1%}")


# ── 메인 파이프라인 ────────────────────────────────────────────────────────────

def run_pipeline(start_date: str, end_date: str) -> None:
    """
    8단계 파이프라인을 순서대로 실행한다.

    Parameters
    ----------
    start_date : str
        백테스트 시작일 (YYYY-MM-DD).
    end_date : str
        백테스트 종료일 (YYYY-MM-DD).
    """
    t_start = time.time()
    os.makedirs("output", exist_ok=True)

    # ── STEP 1: 설정값 확인 ──────────────────────────────────────────────────
    _banner(1, "설정값 확인")
    print(f"  기간           : {start_date}  →  {end_date}")
    print(f"  Tech 티커      : {config.TECH_TICKERS}")
    print(f"  Energy 티커    : {config.ENERGY_TICKERS}")
    print(f"  단일 자산 상한 : {config.MAX_WEIGHT:.0%}")
    print(f"  변동성 임계치  : {config.VOL_THRESHOLD:.0%}")
    print(f"  비중 이동폭    : {config.VOL_SHIFT:.0%}")
    print(f"  롤링 윈도우    : {config.LOOKBACK_DAYS}일")

    # ── STEP 2: 가격 데이터 다운로드 ─────────────────────────────────────────
    _banner(2, "가격 데이터 다운로드")
    raw_prices = data_loader.fetch_prices(
        tickers=config.ALL_TICKERS,
        start=start_date,
        end=end_date,
    )
    prices = data_loader.clean_prices(raw_prices)

    # ── STEP 3: 데이터 품질 검증 ─────────────────────────────────────────────
    _banner(3, "데이터 품질 검증")
    is_valid = data_loader.validate_data(prices, min_rows=120)
    if not is_valid:
        print("  [경고] 일부 티커가 최소 행 수 미달 — 결과에 영향이 있을 수 있습니다.")

    # ── STEP 4: 수익률 계산 ──────────────────────────────────────────────────
    _banner(4, "일별 수익률 계산")
    returns = data_loader.compute_returns(prices)
    print(f"  수익률 DataFrame shape: {returns.shape}")
    print(f"  기간 범위: {returns.index[0].date()}  ~  {returns.index[-1].date()}")

    # ── STEP 5: HRP 최적화 → 비중 산출 ───────────────────────────────────────
    _banner(5, "HRP 포트폴리오 최적화")
    hrp_raw     = optimizer.run_hrp(returns)
    hrp_weights = optimizer.apply_weight_cap(hrp_raw, config.MAX_WEIGHT)
    base_weights = pd.Series(hrp_weights).reindex(config.ALL_TICKERS).fillna(0.0)

    print("\n  HRP 최적 비중 (상한 적용 후):")
    _weight_bar(hrp_weights)

    # 비중 차트 저장 후 output/ 폴더로 이동
    visualizer.plot_weights(hrp_weights, title="HRP Optimal Weights")
    os.replace("barbell_portfolio.png", "output/hrp_weights.png")
    print("  → output/hrp_weights.png 저장 완료")

    # ── STEP 6: 변동성 트리거 체크 → 최종 비중 확정 ──────────────────────────
    _banner(6, "변동성 트리거 체크 및 최종 비중 확정")

    # 현재 시점 트리거 판단 (직전 LOOKBACK_DAYS 기준)
    vol_trigger = signals.check_vol_trigger(returns)
    final_weights = signals.shift_weights(hrp_weights, vol_trigger, returns)
    final_weights = optimizer.apply_weight_cap(final_weights, config.MAX_WEIGHT)

    print(f"\n  현재 Regime : {vol_trigger['regime'].upper()}")
    print(f"  Tech 변동성  : {vol_trigger['tech_vol']:.2%}")
    print(f"  Energy 변동성: {vol_trigger['energy_vol']:.2%}")
    print(f"  트리거 발동  : {vol_trigger['triggered']}")
    print("\n  최종 포트폴리오 비중:")
    _weight_bar(final_weights)

    # 백테스트용 일별 동적 비중 (전체 기간 롤링 시그널 기반)
    rolling_vol = signals.compute_rolling_volatility(returns, config.LOOKBACK_DAYS)
    vol_signal  = signals.generate_vol_signal(
        rolling_vol=rolling_vol,
        tech_tickers=config.TECH_TICKERS,
        vol_threshold=config.VOL_THRESHOLD,
    )
    dynamic_weights = signals.adjust_weights_on_signal(
        base_weights=base_weights,
        signal=vol_signal,
        tech_tickers=config.TECH_TICKERS,
        energy_tickers=config.ENERGY_TICKERS,
        vol_shift=config.VOL_SHIFT,
    )

    # ── STEP 7: 성과 지표 계산 및 출력 ───────────────────────────────────────
    _banner(7, "성과 지표 계산")

    # 바벨 포트폴리오 일별 수익률 (인덱스 정렬)
    common_idx = dynamic_weights.index.intersection(returns.index)
    portfolio_returns = (
        dynamic_weights.loc[common_idx] * returns.loc[common_idx]
    ).sum(axis=1).dropna()

    # 동일가중 벤치마크
    ew_returns = returns[config.ALL_TICKERS].mean(axis=1)
    common_ew  = portfolio_returns.index.intersection(ew_returns.index)
    portfolio_returns = portfolio_returns.loc[common_ew]
    ew_returns        = ew_returns.loc[common_ew]

    ew_weights_dict = {t: 1.0 / len(config.ALL_TICKERS) for t in config.ALL_TICKERS}

    barbell_stats = optimizer.get_portfolio_stats(final_weights, returns)
    ew_stats      = optimizer.get_portfolio_stats(ew_weights_dict, returns)

    visualizer.print_summary_table({
        "HRP Barbell" : barbell_stats,
        "Equal Weight": ew_stats,
    })

    # ── STEP 8: 시각화 차트 저장 ─────────────────────────────────────────────
    _banner(8, "시각화 차트 저장")

    trigger_dates = vol_signal[vol_signal].index.tolist()

    # 백테스트 비교 차트
    visualizer.plot_backtest(
        cumulative_returns_dict={
            "HRP Barbell" : portfolio_returns,
            "Equal Weight": ew_returns,
        },
        trigger_dates=trigger_dates,
    )
    os.replace("barbell_portfolio.png", "output/backtest.png")
    print("  → output/backtest.png 저장 완료")

    # 성과 요약 대시보드
    visualizer.plot_performance_summary(
        portfolio_returns=portfolio_returns,
        weights=dynamic_weights.loc[common_ew],
        save_path="output/performance_summary.png",
    )

    # 누적 수익률 (벤치마크 비교)
    visualizer.plot_cumulative_returns(
        portfolio_returns=portfolio_returns,
        benchmark_returns=ew_returns,
        save_path="output/cumulative_returns.png",
    )

    # 비중 변화
    visualizer.plot_weight_over_time(
        weights=dynamic_weights,
        save_path="output/weight_over_time.png",
    )

    # 롤링 변동성
    visualizer.plot_rolling_volatility(
        rolling_vol=rolling_vol,
        vol_threshold=config.VOL_THRESHOLD,
        tech_tickers=config.TECH_TICKERS,
        save_path="output/rolling_volatility.png",
    )

    # ── 완료 ─────────────────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    print(f"\n{'=' * 50}")
    print(f"  파이프라인 완료")
    print(f"  총 실행 시간 : {elapsed:.1f}초")
    print(f"  결과 위치    : output/")
    print(f"    ├ hrp_weights.png")
    print(f"    ├ backtest.png")
    print(f"    ├ performance_summary.png")
    print(f"    ├ cumulative_returns.png")
    print(f"    ├ weight_over_time.png")
    print(f"    └ rolling_volatility.png")
    print(f"{'=' * 50}\n")


# ── CLI 진입점 ────────────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Barbell Portfolio 백테스트 파이프라인",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--start-date",
        default=config.START_DATE,
        metavar="YYYY-MM-DD",
        help="백테스트 시작일",
    )
    parser.add_argument(
        "--end-date",
        default=config.END_DATE,
        metavar="YYYY-MM-DD",
        help="백테스트 종료일",
    )
    return parser


if __name__ == "__main__":
    args = _build_parser().parse_args()
    run_pipeline(start_date=args.start_date, end_date=args.end_date)
