# Ons Altın (GC=F) Teknik Analiz Scripti

`yfinance` kütüphanesi kullanarak Yahoo Finance üzerinden **Ons Altın (`GC=F`)** günlük verilerini çeken, **14 günlük RSI** ile **20/50 günlük EMA** göstergelerini hesaplayan ve mantıksal **AL / SAT / BEKLE** sinyalini nedenleriyle birlikte renkli bir tablo halinde terminale yazdıran Python aracı.

## Özellikler

- **Veri Kaynağı:** Yahoo Finance (`GC=F`, son 1 yıllık günlük veriler)
- **Teknik Göstergeler:**
  - **14 Günlük RSI:** Wilder's Smoothing yöntemiyle hesaplanır
  - **20 Günlük EMA & 50 Günlük EMA:** Standart üstel hareketli ortalamalar
  - **EMA20 / EMA50 Trend İlişkisi:** Golden Cross / Death Cross ve trend yönü tespiti
- **Sinyal Puanlama (-5 ile +5 arası):**
  - `RSI ≤ 30`: `+2` (Aşırı satım) | `30–45`: `-1` | `45–55`: `0` | `55–70`: `+1` | `RSI ≥ 70`: `-2` (Aşırı alım)
  - `Fiyat > EMA20` / `Fiyat < EMA20`: `+1` / `-1`
  - `Fiyat > EMA50` / `Fiyat < EMA50`: `+1` / `-1`
  - `EMA20 > EMA50` / `EMA20 < EMA50`: `+1` / `-1`
  - **Nihai Karar:** Skor `≥ +2` ise **AL**, `≤ -2` ise **SAT**, `-1` ile `+1` arasında ise **BEKLE**
- **Renkli Terminal Çıktısı:** `rich` kütüphanesi ile düzenli ve renkli tablolar

## Kurulum

```bash
pip install -r requirements.txt
```

## Kullanım

```bash
python3 altin_analiz.py
```

> **Not:** Bu araç yalnızca teknik göstergelere dayalı bilgilendirme amaçlıdır; yatırım tavsiyesi değildir.
