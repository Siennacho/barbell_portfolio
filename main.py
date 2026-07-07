"""
main.py
───────
바벨 포트폴리오 전략 파이프라인 진입점.
CLI: python main.py [--start-date YYYY-MM-DD] [--end-date YYYY-MM-DD]
"""

from __future__ import annotations

import argparse
import json
import os
import time

import pandas as pd

import config
import data_loader
import optimizer
import signals
import visualizer

_TOTAL_STEPS = 8


def _banner(step: int, title: str) -> None:
    print(f"\n{'=' * 50}")
    print(f"  STEP {step}/{_TOTAL_STEPS}  |  {title}")
    print(f"{'=' * 50}")


def _weight_bar(weights: dict[str, float]) -> None:
    for ticker, w in sorted(weights.items(), key=lambda x: x[1], reverse=True):
        filled = int(w * 200)
        bar = "█" * filled + "░" * (30 - filled)
        sector = "Tech  " if ticker in config.TECH_TICKERS else "Energy"
        print(f"    [{sector}] {ticker:6s}  {bar}  {w:.1%}")


def run_pipeline(start_date: str, end_date: str) -> dict[str, dict[str, float]]:
  """
  8단계 파이프라인을 순서대로 실행하고 성과 지표를 반환한다.
  """
  t_start = time.time()
  os.makedirs("output", exist_ok=True)

  _banner(1, "설정값 확인")
  print(f"  기간           : {start_date}  →  {end_date}")
  print(f"  Tech 티커      : {config.TECH_TICKERS}")
  print(f"  Energy 티커    : {config.ENERGY_TICKERS}")
  print(f"  단일 자산 상한 : {config.MAX_WEIGHT:.0%}")
  print(f"  변동성 임계치  : {config.VOL_THRESHOLD:.0%}")
  print(f"  비중 이동폭    : {config.VOL_SHIFT:.0%}")
  print(f"  롤링 윈도우    : {config.LOOKBACK_DAYS}일")

  _banner(2, "가격 데이터 다운로드")
  raw_prices = data_loader.fetch_prices(
      tickers=config.ALL_TICKERS,
      start=start_date,
      end=end_date,
  )
  prices = data_loader.clean_prices(raw_prices)

  _banner(3, "데이터 품질 검증")
  is_valid = data_loader.validate_data(prices, min_rows=120)
  if not is_valid:
      print("  [경고] 일부 티커가 최소 행 수 미달 — 결과에 영향이 있을 수 있습니다.")

  _banner(4, "일별 수익률 계산")
  returns = data_loader.compute_returns(prices)
  print(f"  수익률 DataFrame shape: {returns.shape}")
  print(f"  기간 범위: {returns.index[0].date()}  ~  {returns.index[-1].date()}")

  _banner(5, "슬리브 HRP 비중 산출 (Tech 50% / Energy 50%)")
  rebalance_dates = signals.get_rebalance_dates(start_date, end_date)
  monthly_weights = signals.build_monthly_hrp_weights(returns, rebalance_dates)
  latest_weights = monthly_weights.iloc[-1].to_dict()
  latest_weights = optimizer.apply_weight_cap(latest_weights, config.MAX_WEIGHT)

  print("\n  최신 월별 HRP 비중:")
  _weight_bar(latest_weights)

  visualizer.plot_weights(latest_weights, title="HRP Sleeve Weights (Latest Rebalance)")
  os.replace("barbell_portfolio.png", "output/hrp_weights.png")
  print("  → output/hrp_weights.png 저장 완료")

  _banner(6, "변동성 트리거 + 월별 HRP 동적 비중")
  rolling_vol = signals.compute_rolling_volatility(returns, config.LOOKBACK_DAYS)
  vol_signal = signals.generate_vol_signal(
      rolling_vol=rolling_vol,
      tech_tickers=config.TECH_TICKERS,
      vol_threshold=config.VOL_THRESHOLD,
  )

  dynamic_weights = monthly_weights.copy()
  for date in dynamic_weights.index:
      if bool(vol_signal.get(date, False)):
          shifted = signals.adjust_weights_on_signal(
              base_weights=dynamic_weights.loc[date],
              signal=vol_signal.loc[[date]],
              tech_tickers=config.TECH_TICKERS,
              energy_tickers=config.ENERGY_TICKERS,
              vol_shift=config.VOL_SHIFT,
          )
          dynamic_weights.loc[date] = shifted.iloc[0]

  vol_trigger = signals.check_vol_trigger(returns)
  print(f"\n  현재 Regime : {vol_trigger['regime'].upper()}")
  print(f"  Tech 변동성  : {vol_trigger['tech_vol']:.2%}")
  print(f"  Energy 변동성: {vol_trigger['energy_vol']:.2%}")
  print(f"  트리거 발동  : {vol_trigger['triggered']}")

  _banner(7, "성과 지표 계산")
  common_idx = dynamic_weights.index.intersection(returns.index)
  portfolio_returns = (
      dynamic_weights.loc[common_idx].shift(1).fillna(0) * returns.loc[common_idx]
  ).sum(axis=1).dropna()

  ew_returns = returns[config.ALL_TICKERS].mean(axis=1)
  common_ew = portfolio_returns.index.intersection(ew_returns.index)
  portfolio_returns = portfolio_returns.loc[common_ew]
  ew_returns = ew_returns.loc[common_ew]

  barbell_stats = optimizer.get_portfolio_stats_from_returns(portfolio_returns)
  ew_stats = optimizer.get_portfolio_stats_from_returns(ew_returns)

  visualizer.print_summary_table({
      "HRP Barbell": barbell_stats,
      "Equal Weight": ew_stats,
  })

  results = {
      "start_date": start_date,
      "end_date": end_date,
      "tickers": config.ALL_TICKERS,
      "barbell": barbell_stats,
      "equal_weight": ew_stats,
  }
  with open("output/results.json", "w", encoding="utf-8") as f:
      json.dump(results, f, indent=2, ensure_ascii=False)
  print("  → output/results.json 저장 완료")

  _banner(8, "시각화 차트 저장")
  trigger_dates = vol_signal[vol_signal].index.tolist()

  visualizer.plot_backtest(
      cumulative_returns_dict={
          "HRP Barbell": portfolio_returns,
          "Equal Weight": ew_returns,
      },
      trigger_dates=trigger_dates,
  )
  os.replace("barbell_portfolio.png", "output/backtest.png")
  print("  → output/backtest.png 저장 완료")

  visualizer.plot_performance_summary(
      portfolio_returns=portfolio_returns,
      weights=dynamic_weights.loc[common_ew],
      save_path="output/performance_summary.png",
  )
  visualizer.plot_cumulative_returns(
      portfolio_returns=portfolio_returns,
      benchmark_returns=ew_returns,
      save_path="output/cumulative_returns.png",
  )
  visualizer.plot_weight_over_time(
      weights=dynamic_weights,
      save_path="output/weight_over_time.png",
  )
  visualizer.plot_rolling_volatility(
      rolling_vol=rolling_vol,
      vol_threshold=config.VOL_THRESHOLD,
      tech_tickers=config.TECH_TICKERS,
      save_path="output/rolling_volatility.png",
  )

  elapsed = time.time() - t_start
  print(f"\n{'=' * 50}")
  print("  파이프라인 완료")
  print(f"  총 실행 시간 : {elapsed:.1f}초")
  print(f"  결과 위치    : output/")
  print(f"{'=' * 50}\n")

  return results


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
