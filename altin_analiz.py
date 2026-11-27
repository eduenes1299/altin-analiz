#!/usr/bin/env python3
"""Ons Altın (GC=F) Teknik Analiz Scripti.

yfinance ile Ons Altın (GC=F) günlük fiyat verilerini çeker,
14 günlük RSI ve 20/50 günlük EMA göstergelerini hesaplar ve
mantıksal AL / SAT / BEKLE sinyalini nedenleriyle birlikte
renkli bir tablo halinde ekrana yazdırır.
"""

from __future__ import annotations

from dataclasses import dataclass
import sys

import pandas as pd
import yfinance as yf
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

TICKER_SYMBOL = "GC=F"
HISTORY_PERIOD = "1y"
RSI_PERIOD = 14
EMA_SHORT_PERIOD = 20
EMA_LONG_PERIOD = 50


@dataclass
class IndicatorRow:
    name: str
    value: str
    status: str
    status_style: str
    impact: str
    impact_style: str


@dataclass
class AnalysisResult:
    ticker: str
    last_date: str
    price: float
    prev_close: float
    change: float
    change_pct: float
    rsi_14: float
    prev_rsi_14: float
    ema_20: float
    ema_50: float
    ema_20_diff_pct: float
    ema_50_diff_pct: float
    ema_spread_pct: float
    signal: str
    signal_style: str
    score: int
    max_score: int
    indicator_rows: list[IndicatorRow]
    reasons: list[tuple[str, str]]
    summary: str


def fetch_gold_data(symbol: str = TICKER_SYMBOL, period: str = HISTORY_PERIOD) -> pd.DataFrame:
    """Yahoo Finance üzerinden Ons Altın günlük OHLCV verilerini çeker."""
    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period, interval="1d", auto_adjust=False)

    if df is None or df.empty:
        raise ValueError(f"{symbol} için Yahoo Finance üzerinden veri alınamadı.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    if "Close" not in df.columns:
        raise ValueError("Alınan veri setinde 'Close' (Kapanış) sütunu bulunamadı.")

    df = df.dropna(subset=["Close"]).copy()
    min_required = EMA_LONG_PERIOD + 5
    if len(df) < min_required:
        raise ValueError(
            f"Teknik analiz için yeterli veri yok (en az {min_required} gün gerekli, alınan: {len(df)})."
        )

    return df


def calculate_rsi(series: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    """Wilder's Smoothing yöntemiyle 14 günlük RSI hesaplar."""
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = pd.Series(index=series.index, dtype="float64")
    avg_loss = pd.Series(index=series.index, dtype="float64")

    avg_gain.iloc[period] = gain.iloc[1 : period + 1].mean()
    avg_loss.iloc[period] = loss.iloc[1 : period + 1].mean()

    for i in range(period + 1, len(series)):
        avg_gain.iloc[i] = (avg_gain.iloc[i - 1] * (period - 1) + gain.iloc[i]) / period
        avg_loss.iloc[i] = (avg_loss.iloc[i - 1] * (period - 1) + loss.iloc[i]) / period

    rsi = pd.Series(index=series.index, dtype="float64")
    for i in range(period, len(series)):
        g = avg_gain.iloc[i]
        l = avg_loss.iloc[i]
        if l == 0 and g == 0:
            rsi.iloc[i] = 50.0
        elif l == 0:
            rsi.iloc[i] = 100.0
        else:
            rs = g / l
            rsi.iloc[i] = 100.0 - (100.0 / (1.0 + rs))

    return rsi


def calculate_ema(series: pd.Series, span: int) -> pd.Series:
    """Üstel Hareketli Ortalama (EMA) hesaplar."""
    return series.ewm(span=span, adjust=False).mean()


def analyze_gold(df: pd.DataFrame) -> AnalysisResult:
    """Göstergeleri hesaplar ve mantıksal AL / SAT / BEKLE sinyali üretir."""
    close = df["Close"].astype(float)

    rsi_series = calculate_rsi(close, RSI_PERIOD)
    ema_20_series = calculate_ema(close, EMA_SHORT_PERIOD)
    ema_50_series = calculate_ema(close, EMA_LONG_PERIOD)

    price = float(close.iloc[-1])
    prev_close = float(close.iloc[-2])
    change = price - prev_close
    change_pct = (change / prev_close) * 100.0 if prev_close != 0 else 0.0

    rsi_14 = float(rsi_series.iloc[-1])
    prev_rsi_14 = float(rsi_series.iloc[-2])
    ema_20 = float(ema_20_series.iloc[-1])
    ema_50 = float(ema_50_series.iloc[-1])
    prev_ema_20 = float(ema_20_series.iloc[-2])
    prev_ema_50 = float(ema_50_series.iloc[-2])

    ema_20_diff_pct = ((price - ema_20) / ema_20) * 100.0
    ema_50_diff_pct = ((price - ema_50) / ema_50) * 100.0
    ema_spread_pct = ((ema_20 - ema_50) / ema_50) * 100.0

    last_idx = df.index[-1]
    last_date = last_idx.strftime("%Y-%m-%d") if hasattr(last_idx, "strftime") else str(last_idx)

    score = 0
    max_score = 5
    indicator_rows: list[IndicatorRow] = []
    reasons: list[tuple[str, str]] = []

    # 1. Güncel Fiyat Satırı
    if change > 0:
        price_status = f"Günlük Yükseliş (+${change:,.2f} / +{change_pct:.2f}%)"
        price_style = "bold green"
    elif change < 0:
        price_status = f"Günlük Düşüş (-${abs(change):,.2f} / {change_pct:.2f}%)"
        price_style = "bold red"
    else:
        price_status = "Günlük Yatay ($0.00 / 0.00%)"
        price_style = "yellow"

    indicator_rows.append(
        IndicatorRow(
            name="Güncel Fiyat",
            value=f"${price:,.2f}",
            status=price_status,
            status_style=price_style,
            impact="Referans",
            impact_style="dim",
        )
    )

    # 2. 14 Günlük RSI Analizi (-2 ile +2 arası puan)
    rsi_trend_arrow = "↑" if rsi_14 > prev_rsi_14 else ("↓" if rsi_14 < prev_rsi_14 else "→")
    if rsi_14 <= 30:
        score += 2
        rsi_status = f"Aşırı Satım (≤30, Önceki: {prev_rsi_14:.1f})"
        rsi_style = "bold green"
        rsi_impact, rsi_impact_style = "+2 Pozitif", "bold green"
        reasons.append(
            (
                "green",
                f"RSI ({rsi_14:.2f}, önceki {prev_rsi_14:.2f}) aşırı satım bölgesinde (≤ 30); satış baskısı yorulmuş olabilir, tepki alımı potansiyeli yüksek.",
            )
        )
    elif rsi_14 < 45:
        score -= 1
        rsi_status = f"Zayıf Momentum (Önceki: {prev_rsi_14:.1f})"
        rsi_style = "red"
        rsi_impact, rsi_impact_style = "-1 Negatif", "red"
        reasons.append(
            (
                "red",
                f"RSI ({rsi_14:.2f}, önceki {prev_rsi_14:.2f}) 45 seviyesinin altında; zayıf momentum ve satış baskısı görülüyor.",
            )
        )
    elif rsi_14 <= 55:
        rsi_status = f"Nötr Bölge (Önceki: {prev_rsi_14:.1f})"
        rsi_style = "yellow"
        rsi_impact, rsi_impact_style = "0 Nötr", "yellow"
        reasons.append(
            (
                "yellow",
                f"RSI ({rsi_14:.2f}, önceki {prev_rsi_14:.2f}) nötr bölgede (45–55); belirgin bir aşırı alım veya aşırı satım durumu yok.",
            )
        )
    elif rsi_14 < 70:
        score += 1
        rsi_status = f"Pozitif Momentum (Önceki: {prev_rsi_14:.1f})"
        rsi_style = "green"
        rsi_impact, rsi_impact_style = "+1 Pozitif", "green"
        reasons.append(
            (
                "green",
                f"RSI ({rsi_14:.2f}, önceki {prev_rsi_14:.2f}) 55–70 bandında; aşırı alıma ulaşmadan sağlıklı yükseliş momentumu gösteriyor.",
            )
        )
    else:
        score -= 2
        rsi_status = f"Aşırı Alım (≥70, Önceki: {prev_rsi_14:.1f})"
        rsi_style = "bold red"
        rsi_impact, rsi_impact_style = "-2 Negatif", "bold red"
        reasons.append(
            (
                "red",
                f"RSI ({rsi_14:.2f}, önceki {prev_rsi_14:.2f}) aşırı alım bölgesinde (≥ 70); kısa vadede kâr realizasyonu veya düzeltme riski artmış durumda.",
            )
        )

    indicator_rows.append(
        IndicatorRow(
            name="14 Günlük RSI",
            value=f"{rsi_14:.2f} {rsi_trend_arrow}",
            status=rsi_status,
            status_style=rsi_style,
            impact=rsi_impact,
            impact_style=rsi_impact_style,
        )
    )

    # 3. Fiyat vs 20 Günlük EMA (-1 ile +1 arası puan)
    if price > ema_20:
        score += 1
        e20_status = f"Fiyat EMA20 Üzerinde (+{ema_20_diff_pct:.2f}%)"
        e20_style = "green"
        e20_impact, e20_impact_style = "+1 Pozitif", "green"
        reasons.append(
            (
                "green",
                f"Güncel fiyat (${price:,.2f}), 20 günlük EMA'nın (${ema_20:,.2f}) %{ema_20_diff_pct:.2f} üzerinde; kısa vadeli görünüm pozitif.",
            )
        )
    elif price < ema_20:
        score -= 1
        e20_status = f"Fiyat EMA20 Altında ({ema_20_diff_pct:.2f}%)"
        e20_style = "red"
        e20_impact, e20_impact_style = "-1 Negatif", "red"
        reasons.append(
            (
                "red",
                f"Güncel fiyat (${price:,.2f}), 20 günlük EMA'nın (${ema_20:,.2f}) %{abs(ema_20_diff_pct):.2f} altında; kısa vadeli baskı mevcut.",
            )
        )
    else:
        e20_status = "Fiyat EMA20 Seviyesinde (0.00%)"
        e20_style = "yellow"
        e20_impact, e20_impact_style = "0 Nötr", "yellow"
        reasons.append(("yellow", f"Güncel fiyat tam 20 günlük EMA (${ema_20:,.2f}) seviyesinde dengeleniyor."))

    indicator_rows.append(
        IndicatorRow(
            name="20 Günlük EMA",
            value=f"${ema_20:,.2f}",
            status=e20_status,
            status_style=e20_style,
            impact=e20_impact,
            impact_style=e20_impact_style,
        )
    )

    # 4. Fiyat vs 50 Günlük EMA (-1 ile +1 arası puan)
    if price > ema_50:
        score += 1
        e50_status = f"Fiyat EMA50 Üzerinde (+{ema_50_diff_pct:.2f}%)"
        e50_style = "green"
        e50_impact, e50_impact_style = "+1 Pozitif", "green"
        reasons.append(
            (
                "green",
                f"Güncel fiyat (${price:,.2f}), 50 günlük EMA'nın (${ema_50:,.2f}) %{ema_50_diff_pct:.2f} üzerinde; orta vadeli destek korunuyor.",
            )
        )
    elif price < ema_50:
        score -= 1
        e50_status = f"Fiyat EMA50 Altında ({ema_50_diff_pct:.2f}%)"
        e50_style = "red"
        e50_impact, e50_impact_style = "-1 Negatif", "red"
        reasons.append(
            (
                "red",
                f"Güncel fiyat (${price:,.2f}), 50 günlük EMA'nın (${ema_50:,.2f}) %{abs(ema_50_diff_pct):.2f} altında; orta vadeli görünüm zayıf.",
            )
        )
    else:
        e50_status = "Fiyat EMA50 Seviyesinde (0.00%)"
        e50_style = "yellow"
        e50_impact, e50_impact_style = "0 Nötr", "yellow"
        reasons.append(("yellow", f"Güncel fiyat tam 50 günlük EMA (${ema_50:,.2f}) seviyesinde."))

    indicator_rows.append(
        IndicatorRow(
            name="50 Günlük EMA",
            value=f"${ema_50:,.2f}",
            status=e50_status,
            status_style=e50_style,
            impact=e50_impact,
            impact_style=e50_impact_style,
        )
    )

    # 5. EMA 20 / EMA 50 Trend Kesişimi (-1 ile +1 arası puan)
    fresh_golden_cross = prev_ema_20 <= prev_ema_50 and ema_20 > ema_50
    fresh_death_cross = prev_ema_20 >= prev_ema_50 and ema_20 < ema_50

    if ema_20 > ema_50:
        score += 1
        cross_label = "Yeni Golden Cross!" if fresh_golden_cross else "Yükseliş Trendi (EMA20 > EMA50)"
        cross_style = "bold green"
        cross_impact, cross_impact_style = "+1 Pozitif", "green"
        if fresh_golden_cross:
            reasons.append(
                (
                    "green",
                    f"EMA 20 (${ema_20:,.2f}), EMA 50'yi (${ema_50:,.2f}) yukarı kesti (Yeni Golden Cross); güçlü yükseliş trendi teyidi.",
                )
            )
        else:
            reasons.append(
                (
                    "green",
                    f"EMA 20 (${ema_20:,.2f}), EMA 50'nin (${ema_50:,.2f}) %{ema_spread_pct:.2f} üzerinde; ana trend yükseliş yönünde.",
                )
            )
    elif ema_20 < ema_50:
        score -= 1
        cross_label = "Yeni Death Cross!" if fresh_death_cross else "Düşüş Trendi (EMA20 < EMA50)"
        cross_style = "bold red"
        cross_impact, cross_impact_style = "-1 Negatif", "red"
        if fresh_death_cross:
            reasons.append(
                (
                    "red",
                    f"EMA 20 (${ema_20:,.2f}), EMA 50'yi (${ema_50:,.2f}) aşağı kesti (Yeni Death Cross); düşüş trendi teyidi.",
                )
            )
        else:
            reasons.append(
                (
                    "red",
                    f"EMA 20 (${ema_20:,.2f}), EMA 50'nin (${ema_50:,.2f}) %{abs(ema_spread_pct):.2f} altında; ana trend düşüş yönünde.",
                )
            )
    else:
        cross_label = "Yatay / Kesişim (EMA20 = EMA50)"
        cross_style = "yellow"
        cross_impact, cross_impact_style = "0 Nötr", "yellow"
        reasons.append(("yellow", "EMA 20 ve EMA 50 eşit seviyede; net bir trend yönü henüz oluşmamış."))

    indicator_rows.append(
        IndicatorRow(
            name="EMA20 / EMA50",
            value=f"{ema_spread_pct:+.2f}%",
            status=cross_label,
            status_style=cross_style,
            impact=cross_impact,
            impact_style=cross_impact_style,
        )
    )

    # Nihai Sinyal Kararı
    if score >= 2:
        signal = "AL"
        signal_style = "bold white on green"
        summary = (
            f"Teknik skor ({score:+d}/{max_score}) pozitif eşik üzerinde: "
            "Hareketli ortalamalar ve RSI göstergeleri yükseliş yönünü destekliyor."
        )
    elif score <= -2:
        signal = "SAT"
        signal_style = "bold white on red"
        summary = (
            f"Teknik skor ({score:+d}/{max_score}) negatif eşik altında: "
            "Hareketli ortalamalar ve RSI göstergeleri düşüş / satış baskısına işaret ediyor."
        )
    else:
        signal = "BEKLE"
        signal_style = "bold black on yellow"
        if rsi_14 >= 70 and ema_20 > ema_50:
            summary = (
                f"Teknik skor ({score:+d}/{max_score}) kararsız bölgede: "
                "Ana trend yükseliş yönünde olsa da RSI aşırı alımda olduğu için yeni giriş öncesi düzeltme beklenmeli."
            )
        elif rsi_14 <= 30 and ema_20 < ema_50:
            summary = (
                f"Teknik skor ({score:+d}/{max_score}) kararsız bölgede: "
                "Ana trend düşüş yönünde olsa da RSI aşırı satımda; olası tepki alımı nedeniyle net teyit beklenmeli."
            )
        else:
            summary = (
                f"Teknik skor ({score:+d}/{max_score}) nötr bölgede: "
                "Göstergeler arasında tam uzlaşma yok; daha net bir kırılım veya teyit beklenmeli."
            )

    return AnalysisResult(
        ticker=TICKER_SYMBOL,
        last_date=last_date,
        price=price,
        prev_close=prev_close,
        change=change,
        change_pct=change_pct,
        rsi_14=rsi_14,
        prev_rsi_14=prev_rsi_14,
        ema_20=ema_20,
        ema_50=ema_50,
        ema_20_diff_pct=ema_20_diff_pct,
        ema_50_diff_pct=ema_50_diff_pct,
        ema_spread_pct=ema_spread_pct,
        signal=signal,
        signal_style=signal_style,
        score=score,
        max_score=max_score,
        indicator_rows=indicator_rows,
        reasons=reasons,
        summary=summary,
    )


def render_report(result: AnalysisResult, console: Console) -> None:
    """Analiz sonucunu renkli tablolar ve özet paneli halinde yazdırır."""
    change_color = "green" if result.change >= 0 else "red"
    change_sign = "+" if result.change >= 0 else "-"

    header_text = Text()
    header_text.append("ONS ALTIN (GC=F) TEKNİK ANALİZ RAPORU\n", style="bold gold1")
    header_text.append("Tarih: ", style="dim")
    header_text.append(f"{result.last_date}  |  ", style="bold cyan")
    header_text.append("Fiyat: ", style="dim")
    header_text.append(f"${result.price:,.2f} ", style="bold white")
    header_text.append(
        f"({change_sign}${abs(result.change):,.2f} / {result.change_pct:+.2f}%)",
        style=f"bold {change_color}",
    )

    console.print()
    console.print(Panel(header_text, border_style="gold1", box=box.DOUBLE_EDGE, expand=True))

    # Teknik Göstergeler Tablosu
    tech_table = Table(
        title="Teknik Göstergeler",
        title_style="bold cyan",
        box=box.ROUNDED,
        border_style="bright_blue",
        header_style="bold white on dark_blue",
        show_lines=True,
        expand=True,
    )
    tech_table.add_column("Gösterge", style="bold white", no_wrap=True)
    tech_table.add_column("Değer", justify="right", style="bold bright_white", no_wrap=True)
    tech_table.add_column("Durum / Yorum", ratio=1)
    tech_table.add_column("Etki", justify="center", no_wrap=True)

    for row in result.indicator_rows:
        tech_table.add_row(
            row.name,
            row.value,
            Text(row.status, style=row.status_style),
            Text(row.impact, style=row.impact_style),
        )

    console.print(tech_table)

    # Sinyal ve Nedenler Tablosu
    border_color = {"AL": "green", "SAT": "red", "BEKLE": "yellow"}[result.signal]
    signal_badge = Text(f"  {result.signal}  ", style=result.signal_style)
    score_text = Text(f"  (Toplam Skor: {result.score:+d} / {result.max_score})", style="bold white")

    signal_table = Table(
        title="Karar ve Gerekçeler",
        title_style=f"bold {border_color}",
        box=box.ROUNDED,
        border_style=border_color,
        header_style="bold white",
        show_header=False,
        show_lines=True,
        expand=True,
    )
    signal_table.add_column("Başlık", style="bold cyan", width=15, no_wrap=True)
    signal_table.add_column("Detay", ratio=1)

    decision_line = Text()
    decision_line.append_text(signal_badge)
    decision_line.append_text(score_text)
    signal_table.add_row("Nihai Sinyal", decision_line)

    reasons_text = Text()
    for idx, (color, text) in enumerate(result.reasons):
        marker = "▲" if color == "green" else ("▼" if color == "red" else "●")
        reasons_text.append(f"{marker} ", style=f"bold {color}")
        reasons_text.append(text, style="white")
        if idx < len(result.reasons) - 1:
            reasons_text.append("\n")

    signal_table.add_row("Nedenler", reasons_text)
    signal_table.add_row("Değerlendirme", Text(result.summary, style=f"bold {border_color}"))

    console.print(signal_table)
    console.print(
        Text(
            "Not: Bu analiz yalnızca teknik göstergelere dayalı bilgilendirme amaçlıdır; yatırım tavsiyesi değildir.",
            style="dim italic",
        )
    )
    console.print()


def main() -> int:
    console = Console()
    try:
        with console.status("[bold gold1]Ons Altın (GC=F) verileri Yahoo Finance üzerinden çekiliyor...[/]"):
            df = fetch_gold_data()
            result = analyze_gold(df)
        render_report(result, console)
        return 0
    except Exception as exc:  # noqa: BLE001
        console.print(f"[bold red]Hata:[/] {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
