"""
visualizer.py
─────────────
백테스트 결과를 시각화하는 모듈.
matplotlib / seaborn 기반 차트를 생성하고 파일로 저장한다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
from matplotlib.patches import Patch
import seaborn as sns
from tabulate import tabulate

import config

# ── 전역 스타일 설정 ──────────────────────────────────────────────────────────
_DPI = 150
_TECH_COLOR   = "#1a73e8"   # Google Blue — 공격 레그
_ENERGY_COLOR = "#34a853"   # Google Green — 방어 레그
_CAP_COLOR    = "#ea4335"   # Google Red — 상한선
_DRAW_COLOR   = "#b0b0b0"   # 드로다운 영역 회색

plt.rcParams.update({
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "grid.linestyle":    "--",
    "figure.facecolor":  "white",
    "axes.facecolor":    "white",
})


# ── 내부 헬퍼 ─────────────────────────────────────────────────────────────────

def _compute_drawdown(returns: pd.Series) -> pd.Series:
    """누적 수익률 시리즈에서 각 시점의 드로다운(음수)을 반환한다."""
    cumulative = (1 + returns).cumprod()
    peak = cumulative.cummax()
    return (cumulative - peak) / peak.replace(0, np.nan)


def _save(fig: plt.Figure, path: str) -> None:
    fig.savefig(path, dpi=_DPI, bbox_inches="tight")
    print(f"[visualizer] 저장 완료: {path}")
    plt.close(fig)


# ── 기존 스텁 구현 ────────────────────────────────────────────────────────────

def plot_cumulative_returns(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series | None = None,
    save_path: str | None = None,
) -> plt.Figure:
    """
    포트폴리오 누적 수익률 곡선을 그린다. 벤치마크가 있으면 함께 표시한다.

    Parameters
    ----------
    portfolio_returns : pd.Series
        일별 포트폴리오 수익률. index=DatetimeIndex.
    benchmark_returns : pd.Series | None, optional
        일별 벤치마크 수익률. 없으면 생략.
    save_path : str | None, optional
        저장 경로. None이면 저장하지 않고 Figure만 반환.

    Returns
    -------
    plt.Figure
    """
    fig, ax = plt.subplots(figsize=(11, 4))

    cum_port = (1 + portfolio_returns).cumprod()
    ax.plot(cum_port.index, cum_port.values,
            color=_TECH_COLOR, linewidth=1.8, label="Barbell Portfolio")

    if benchmark_returns is not None:
        common = cum_port.index.intersection(benchmark_returns.index)
        cum_bm = (1 + benchmark_returns.loc[common]).cumprod()
        ax.plot(cum_bm.index, cum_bm.values,
                color=_DRAW_COLOR, linewidth=1.4, linestyle="--", label="Benchmark (EW)")

    ax.axhline(1.0, color="black", linewidth=0.8, linestyle=":")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:.1f}x"))
    ax.set_title("Cumulative Returns", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    fig.tight_layout()

    if save_path:
        _save(fig, save_path)
    return fig


def plot_weight_over_time(
    weights: pd.DataFrame,
    save_path: str | None = None,
) -> plt.Figure:
    """
    날짜별 포트폴리오 비중 변화를 누적 영역(area) 차트로 시각화한다.

    Parameters
    ----------
    weights : pd.DataFrame
        index=DatetimeIndex, columns=티커 심볼, values=비중.
    save_path : str | None, optional
        저장 경로.

    Returns
    -------
    plt.Figure
    """
    fig, ax = plt.subplots(figsize=(11, 4))

    tech_cols   = [t for t in config.TECH_TICKERS   if t in weights.columns]
    energy_cols = [t for t in config.ENERGY_TICKERS if t in weights.columns]
    ordered     = tech_cols + energy_cols

    tech_palette   = plt.cm.Blues(np.linspace(0.45, 0.85, len(tech_cols)))
    energy_palette = plt.cm.Greens(np.linspace(0.45, 0.85, len(energy_cols)))
    palette        = list(tech_palette) + list(energy_palette)

    ax.stackplot(weights.index,
                 [weights[c].values for c in ordered],
                 labels=ordered,
                 colors=palette,
                 alpha=0.85)

    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.set_ylim(0, 1)
    ax.set_title("Weight Over Time", fontsize=12, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8, ncol=2, framealpha=0.6)
    fig.tight_layout()

    if save_path:
        _save(fig, save_path)
    return fig


def plot_rolling_volatility(
    rolling_vol: pd.DataFrame,
    vol_threshold: float,
    tech_tickers: list[str],
    save_path: str | None = None,
) -> plt.Figure:
    """
    Tech 바구니의 롤링 변동성과 임계치 기준선을 함께 시각화한다.

    Parameters
    ----------
    rolling_vol : pd.DataFrame
        compute_rolling_volatility()의 반환값.
    vol_threshold : float
        기준선으로 표시할 연환산 변동성 임계치.
    tech_tickers : list[str]
        차트에 포함할 Tech 티커 목록.
    save_path : str | None, optional
        저장 경로.

    Returns
    -------
    plt.Figure
    """
    fig, ax = plt.subplots(figsize=(11, 4))
    available = [t for t in tech_tickers if t in rolling_vol.columns]

    palette = plt.cm.Blues(np.linspace(0.45, 0.9, len(available)))
    for ticker, color in zip(available, palette):
        ax.plot(rolling_vol.index, rolling_vol[ticker],
                color=color, linewidth=1.2, alpha=0.8, label=ticker)

    ax.axhline(vol_threshold, color=_CAP_COLOR, linewidth=1.4,
               linestyle="--", label=f"Threshold {vol_threshold:.0%}")
    ax.fill_between(rolling_vol.index, vol_threshold,
                    rolling_vol[available].max(axis=1).clip(lower=vol_threshold),
                    alpha=0.12, color=_CAP_COLOR, label="Trigger Zone")

    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.set_title("Tech Sector Rolling Volatility", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, ncol=3)
    fig.tight_layout()

    if save_path:
        _save(fig, save_path)
    return fig


def plot_performance_summary(
    portfolio_returns: pd.Series,
    weights: pd.DataFrame,
    save_path: str | None = None,
) -> plt.Figure:
    """
    2×2 대시보드: 누적 수익률 / 드로다운 / 월별 수익률 히트맵 / 비중 변화.

    Parameters
    ----------
    portfolio_returns : pd.Series
        일별 포트폴리오 수익률. index=DatetimeIndex.
    weights : pd.DataFrame
        날짜별 자산 비중 DataFrame.
    save_path : str | None, optional
        저장 경로.

    Returns
    -------
    plt.Figure
    """
    fig = plt.figure(figsize=(14, 9))
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.32)

    ax_cum  = fig.add_subplot(gs[0, 0])
    ax_dd   = fig.add_subplot(gs[0, 1])
    ax_heat = fig.add_subplot(gs[1, 0])
    ax_wt   = fig.add_subplot(gs[1, 1])

    # ── (1) 누적 수익률 ──────────────────────────────────────────────────────
    cum = (1 + portfolio_returns).cumprod()
    ax_cum.plot(cum.index, cum.values, color=_TECH_COLOR, linewidth=1.8)
    ax_cum.axhline(1.0, color="black", linewidth=0.7, linestyle=":")
    ax_cum.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:.1f}x"))
    ax_cum.set_title("Cumulative Returns", fontsize=11, fontweight="bold")

    # ── (2) 드로다운 ─────────────────────────────────────────────────────────
    dd = _compute_drawdown(portfolio_returns)
    ax_dd.fill_between(dd.index, dd.values, 0, color=_DRAW_COLOR, alpha=0.7)
    ax_dd.plot(dd.index, dd.values, color="#555555", linewidth=0.8)
    ax_dd.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax_dd.set_title("Drawdown", fontsize=11, fontweight="bold")

    # ── (3) 월별 수익률 히트맵 ───────────────────────────────────────────────
    monthly = portfolio_returns.resample("ME").apply(lambda r: (1 + r).prod() - 1)
    heat_df = monthly.to_frame("ret")
    heat_df["year"]  = heat_df.index.year
    heat_df["month"] = heat_df.index.month
    pivot = heat_df.pivot(index="year", columns="month", values="ret")
    pivot.columns = ["Jan","Feb","Mar","Apr","May","Jun",
                     "Jul","Aug","Sep","Oct","Nov","Dec"][:len(pivot.columns)]

    sns.heatmap(pivot, ax=ax_heat, cmap="RdYlGn", center=0,
                fmt=".1%", annot=True, annot_kws={"size": 7},
                linewidths=0.4, cbar=False)
    ax_heat.set_title("Monthly Returns", fontsize=11, fontweight="bold")
    ax_heat.set_ylabel("")

    # ── (4) 비중 변화 (area) ─────────────────────────────────────────────────
    tech_cols   = [t for t in config.TECH_TICKERS   if t in weights.columns]
    energy_cols = [t for t in config.ENERGY_TICKERS if t in weights.columns]
    ordered     = tech_cols + energy_cols
    tp = plt.cm.Blues(np.linspace(0.45, 0.85, len(tech_cols)))
    ep = plt.cm.Greens(np.linspace(0.45, 0.85, len(energy_cols)))
    ax_wt.stackplot(weights.index,
                    [weights[c].values for c in ordered],
                    labels=ordered, colors=list(tp) + list(ep), alpha=0.85)
    ax_wt.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax_wt.set_ylim(0, 1)
    ax_wt.set_title("Weight Over Time", fontsize=11, fontweight="bold")
    ax_wt.legend(fontsize=7, ncol=2, loc="upper left", framealpha=0.6)

    fig.suptitle("Barbell Portfolio — Performance Summary", fontsize=14,
                 fontweight="bold", y=1.01)

    if save_path:
        _save(fig, save_path)
    return fig


# ── 신규 함수 ─────────────────────────────────────────────────────────────────

def plot_weights(
    weights: dict[str, float] | pd.Series,
    title: str = "HRP Optimal Weights",
) -> None:
    """
    자산별 비중을 수평 막대 차트로 시각화한다.
    Tech: 파란색(#1a73e8), Energy: 녹색(#34a853).
    MAX_WEIGHT 상한선을 빨간 점선으로 표시하고, 각 막대 끝에 % 라벨을 붙인다.

    Parameters
    ----------
    weights : dict[str, float] | pd.Series
        {티커: 비중} 딕셔너리 또는 pd.Series. 비중이 작은 순으로 정렬해 표시.
    title : str, optional
        차트 제목 (기본값="HRP 최적 비중").
    """
    w = pd.Series(weights).sort_values(ascending=True)

    colors = [
        _TECH_COLOR if t in config.TECH_TICKERS else _ENERGY_COLOR
        for t in w.index
    ]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(w.index, w.values, color=colors, height=0.6, edgecolor="white")

    # 15% 상한선
    ax.axvline(config.MAX_WEIGHT, color=_CAP_COLOR, linestyle="--",
               linewidth=1.4, zorder=3)
    ax.text(config.MAX_WEIGHT + 0.002, ax.get_ylim()[0] - 0.6,
            f"Cap {config.MAX_WEIGHT:.0%}",
            color=_CAP_COLOR, fontsize=8, va="top")

    # 막대 끝 % 라벨
    for bar, val in zip(bars, w.values):
        ax.text(val + 0.003,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.1%}", va="center", ha="left", fontsize=9)

    legend_handles = [
        Patch(facecolor=_TECH_COLOR,   label="Tech"),
        Patch(facecolor=_ENERGY_COLOR, label="Energy"),
    ]
    ax.legend(handles=legend_handles, fontsize=9, loc="lower right")

    ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.set_xlim(0, max(w.values) * 1.28)
    ax.set_xlabel("Weight", fontsize=10)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()

    _save(fig, "barbell_portfolio.png")


def plot_backtest(
    cumulative_returns_dict: dict[str, pd.Series],
    trigger_dates: list | None = None,
) -> None:
    """
    두 전략의 누적 수익률을 한 그래프에, 하단에 드로다운을 표시한다.
    변동성 트리거 발동 시점이 제공되면 수직선으로 표시한다.

    Parameters
    ----------
    cumulative_returns_dict : dict[str, pd.Series]
        {"HRP Barbell": <일별 수익률 Series>, "Equal Weight": <일별 수익률 Series>}
        형태. 누적 수익률이 아닌 일별 수익률을 입력한다.
    trigger_dates : list | None, optional
        변동성 트리거 발동일 목록 (DatetimeIndex 또는 date 리스트).
        None이면 수직선 생략.
    """
    line_colors = [_TECH_COLOR, _ENERGY_COLOR, "#f4b400", "#555555"]

    fig = plt.figure(figsize=(13, 7))
    gs  = gridspec.GridSpec(2, 1, figure=fig,
                            height_ratios=[3, 1], hspace=0.08)
    ax_ret = fig.add_subplot(gs[0])
    ax_dd  = fig.add_subplot(gs[1], sharex=ax_ret)

    all_dd: list[pd.Series] = []

    for (label, daily_ret), color in zip(cumulative_returns_dict.items(), line_colors):
        cum = (1 + daily_ret).cumprod()
        ax_ret.plot(cum.index, cum.values,
                    color=color, linewidth=1.8, label=label)

        dd = _compute_drawdown(daily_ret)
        all_dd.append(dd)

    # 드로다운: 첫 번째 전략 기준 회색 영역
    if all_dd:
        dd0 = all_dd[0]
        ax_dd.fill_between(dd0.index, dd0.values, 0,
                           color=_DRAW_COLOR, alpha=0.75, label="Drawdown")
        ax_dd.plot(dd0.index, dd0.values, color="#555555", linewidth=0.7)
        ax_dd.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))

    # 트리거 발동 수직선
    if trigger_dates:
        for d in trigger_dates:
            ax_ret.axvline(d, color=_CAP_COLOR, linewidth=0.7,
                           alpha=0.5, linestyle=":")
        # 범례용 더미 라인
        ax_ret.axvline(trigger_dates[0], color=_CAP_COLOR, linewidth=0.9,
                       linestyle=":", label="Volatility Trigger")

    ax_ret.axhline(1.0, color="black", linewidth=0.8, linestyle=":")
    ax_ret.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda y, _: f"{y:.1f}x")
    )
    ax_ret.set_title("Cumulative Returns by Strategy", fontsize=13,
                     fontweight="bold", pad=10)
    ax_ret.legend(fontsize=9)
    ax_ret.set_ylabel("NAV (Initial = 1.0)")

    ax_dd.set_ylabel("Drawdown")
    plt.setp(ax_ret.get_xticklabels(), visible=False)

    fig.tight_layout()
    _save(fig, "barbell_portfolio.png")


def print_summary_table(stats_dict: dict[str, dict[str, float]]) -> None:
    """
    전략별 성과 지표를 tabulate로 깔끔한 테이블 형태로 출력한다.

    Parameters
    ----------
    stats_dict : dict[str, dict[str, float]]
        {전략명: get_portfolio_stats() 반환값} 형태.
        예) {"HRP Barbell": {"annual_return": 0.23, ...},
             "Equal Weight": {"annual_return": 0.15, ...}}
    """
    _LABELS = {
        "total_return":      "총 수익률",
        "annual_return":     "연환산 수익률",
        "annual_volatility": "연환산 변동성",
        "sharpe_ratio":      "샤프 비율",
        "max_drawdown":      "최대 낙폭 (MDD)",
    }
    _FMT = {
        "total_return":      lambda v: f"{v:+.2%}",
        "annual_return":     lambda v: f"{v:.2%}",
        "annual_volatility": lambda v: f"{v:.2%}",
        "sharpe_ratio":      lambda v: f"{v:.2f}",
        "max_drawdown":      lambda v: f"{v:.2%}",
    }

    strategy_names = list(stats_dict.keys())
    rows = []
    for key, label in _LABELS.items():
        row = [label]
        for name in strategy_names:
            val = stats_dict[name].get(key, float("nan"))
            row.append(_FMT[key](val))
        rows.append(row)

    headers = ["지표"] + strategy_names
    print("\n" + tabulate(rows, headers=headers, tablefmt="rounded_outline"))
    print()
