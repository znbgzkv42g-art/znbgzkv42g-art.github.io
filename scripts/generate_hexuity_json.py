import json
import os
import re as _re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

OUTPUT_PATH = Path("hexuity/data.json")
HISTORY_PATH = Path("hexuity/history.json")
HISTORY_MAX_POINTS = 300
ID_TO_HISTORY_KEY = {
    "sp500": "SPX",
    "nikkei225": "N225",
    "acwi": "ACWI",
    "gold": "GLD",
}

INDEX_CONFIGS = [
    {
        "id": "sp500",
        "name": "S&P 500 (SPX)",
        "ticker": "^GSPC",
    },
    {
        "id": "nikkei225",
        "name": "日経平均株価 (N225)",
        "ticker": "^N225",
    },
    {
        "id": "acwi",
        "name": "全世界株式・オルカン (ACWI)",
        "ticker": "ACWI",
    },
    {
        "id": "gold",
        "name": "ゴールド (GLD)",
        "ticker": "GLD",
    },
]


def fetch_history_with_retry(
    ticker: str,
    period: str,
    interval: str,
    retries: int = 3,
) -> pd.DataFrame:
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            df = yf.download(
                ticker,
                period=period,
                interval=interval,
                auto_adjust=True,
                progress=False,
                threads=False,
            )
            if df is not None and not df.empty:
                return df
        except Exception as exc:
            last_err = exc
        if attempt < retries:
            time.sleep(2 * attempt)
    if last_err:
        raise last_err
    return pd.DataFrame()


def clamp(val: float, low: float = 0.0, high: float = 100.0) -> int:
    return int(round(max(low, min(high, float(val)))))


def extract_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    required = {"High", "Low", "Close"}
    if not required.issubset(set(df.columns)):
        return pd.DataFrame()
    clean = df[["High", "Low", "Close"]].dropna().copy()
    for col in ["High", "Low", "Close"]:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")
    return clean.dropna()


def compute_rsi(close: pd.Series, period: int = 14) -> float:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    val = rsi.iloc[-1]
    return float(val) if pd.notna(val) else 50.0


def compute_adx(df: pd.DataFrame, period: int = 14) -> tuple[float, float, float]:
    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    up_move = high - prev_high
    down_move = prev_low - low

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    atr = pd.Series(tr, index=df.index).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / atr.replace(0.0, np.nan)
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / atr.replace(0.0, np.nan)

    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    adx = dx.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

    adx_val = float(adx.iloc[-1]) if pd.notna(adx.iloc[-1]) else 20.0
    pdi_val = float(plus_di.iloc[-1]) if pd.notna(plus_di.iloc[-1]) else 20.0
    mdi_val = float(minus_di.iloc[-1]) if pd.notna(minus_di.iloc[-1]) else 20.0
    return adx_val, pdi_val, mdi_val


def compute_bollinger(close: pd.Series, period: int = 20, num_std: float = 2.0) -> tuple[float, float]:
    mid = close.rolling(period).mean()
    std = close.rolling(period).std(ddof=0)
    last_close = float(close.iloc[-1])
    last_mid = float(mid.iloc[-1])
    last_std = float(std.iloc[-1])

    if pd.isna(last_mid) or last_mid == 0.0 or pd.isna(last_std) or last_std == 0.0:
        return 0.0, 0.0

    z_score = (last_close - last_mid) / last_std
    upper = last_mid + num_std * last_std
    lower = last_mid - num_std * last_std
    band_width_pct = ((upper - lower) / last_mid) * 100.0
    return float(z_score), float(band_width_pct)


def build_index_payload(cfg: dict) -> dict | None:
    daily_raw = fetch_history_with_retry(cfg["ticker"], period="1y", interval="1d")
    weekly_raw = fetch_history_with_retry(cfg["ticker"], period="2y", interval="1wk")

    daily = extract_ohlc(daily_raw)
    weekly = extract_ohlc(weekly_raw)

    if len(daily) < 50 or len(weekly) < 25:
        print(f"[WARN] Insufficient bars for {cfg['id']}: daily={len(daily)}, weekly={len(weekly)}")
        return None

    close = daily["Close"]
    last_close = float(close.iloc[-1])
    prev_close = float(close.iloc[-2]) if len(close) >= 2 else last_close
    change_pct = ((last_close - prev_close) / prev_close * 100.0) if prev_close else 0.0

    ma20_series = close.rolling(20).mean()
    ma50_series = close.rolling(50).mean()
    ma200_series = close.rolling(200).mean()

    ma20 = float(ma20_series.iloc[-1])
    ma50 = float(ma50_series.iloc[-1])
    ma200 = float(ma200_series.iloc[-1]) if pd.notna(ma200_series.iloc[-1]) else ma50

    ma20_dev_pct = ((last_close - ma20) / ma20 * 100.0) if ma20 else 0.0

    w_close = weekly["Close"]
    w_ma20_series = w_close.rolling(20).mean()
    w_ma52_series = w_close.rolling(52).mean()
    w_ma20 = float(w_ma20_series.iloc[-1]) if pd.notna(w_ma20_series.iloc[-1]) else float(w_close.iloc[-1])
    w_ma52 = float(w_ma52_series.iloc[-1]) if pd.notna(w_ma52_series.iloc[-1]) else w_ma20
    w_ma20_dev_pct = ((float(w_close.iloc[-1]) - w_ma20) / w_ma20 * 100.0) if w_ma20 else 0.0

    adx_val, plus_di, minus_di = compute_adx(daily, period=14)
    z_score, band_width_pct = compute_bollinger(close, period=20, num_std=2.0)
    rsi_val = compute_rsi(close, period=14)

    # 6軸レーダースコア（0〜100）
    weekly_score = clamp(
        50.0
        + (18.0 if float(w_close.iloc[-1]) > w_ma20 else -18.0)
        + (12.0 if w_ma20 > w_ma52 else -12.0)
        + np.clip(w_ma20_dev_pct * 2.5, -15.0, 15.0)
    )

    perfect_order = (last_close > ma20) and (ma20 > ma50) and (ma50 >= ma200)
    reverse_order = (last_close < ma20) and (ma20 < ma50) and (ma50 <= ma200)
    daily_score = clamp(
        50.0
        + (18.0 if perfect_order else (-18.0 if reverse_order else 0.0))
        + np.clip(change_pct * 5.0, -12.0, 12.0)
        + np.clip(ma20_dev_pct * 3.0, -12.0, 12.0)
    )

    ma_score = clamp(
        50.0
        + (15.0 if ma20 > ma50 else -15.0)
        + (10.0 if ma50 >= ma200 else -10.0)
        + np.clip(ma20_dev_pct * 4.0, -15.0, 15.0)
    )

    adx_score = clamp(25.0 + adx_val * 1.8)
    bb_score = clamp(35.0 + band_width_pct * 5.5 + np.clip(abs(z_score) * 8.0, 0.0, 20.0))

    # RSIは55〜68付近を健全な強気ゾーンとして評価しつつ、極端な過熱/売られすぎを調整
    if rsi_val >= 50.0:
        rsi_score = clamp(55.0 + (rsi_val - 50.0) * 1.4 - max(0.0, rsi_val - 75.0) * 1.2)
    else:
        rsi_score = clamp(55.0 - (50.0 - rsi_val) * 1.2)

    total_score = clamp(
        weekly_score * 0.22
        + daily_score * 0.18
        + ma_score * 0.20
        + adx_score * 0.15
        + bb_score * 0.10
        + rsi_score * 0.15
    )

    # 総合判定（将来の価格断定を避け、現在の環境分類のみ）
    if total_score >= 65 and adx_val >= 20 and ma20_dev_pct > -1.0:
        judgment = "上昇トレンド"
        summary = "上位足・下位足の方向感が揃いやすく、現在のトレンド構造を確認できる局面です。"
    elif total_score <= 35 and adx_val >= 20 and ma20_dev_pct < 1.0:
        judgment = "下降トレンド"
        summary = "移動平均線やモメンタムの弱さが目立ち、下方向への圧力に注意が必要な局面です。"
    elif adx_val < 20:
        judgment = "レンジ相場"
        summary = "トレンドの強さ（ADX）が控えめで、一定幅内での値動きになりやすい局面です。"
    else:
        judgment = "移行期"
        summary = "指標や時間軸ごとの強弱に差があり、次の方向性が定まりつつある局面です。"

    ma_status = "上向き順行" if ma20 > ma50 else ("下向き逆行" if ma20 < ma50 else "横ばい")
    adx_status = "トレンド強" if adx_val >= 25 else ("トレンド発生圏" if adx_val >= 20 else "トレンド弱")
    bb_status = "拡大傾向" if band_width_pct >= 8.0 else ("緩やか拡大" if band_width_pct >= 5.0 else "スクイーズ（収縮）")
    rsi_status = "過熱圏注意" if rsi_val >= 70 else ("強気巡航" if rsi_val >= 55 else ("売られすぎ圏" if rsi_val <= 30 else "中立圏"))

    as_of_date = daily.index[-1].strftime("%Y/%m/%d")

    return {
        "id": cfg["id"],
        "name": cfg["name"],
        "asOfDate": as_of_date,
        "close": round(last_close, 2),
        "changePercent": round(change_pct, 2),
        "judgment": judgment,
        "totalScore": total_score,
        "summary": summary,
        "radarScores": {
            "weekly": weekly_score,
            "daily": daily_score,
            "ma": ma_score,
            "adx": adx_score,
            "bbWidth": bb_score,
            "rsi": rsi_score,
        },
        "indicators": {
            "ma": {
                "valueText": f"{ma20_dev_pct:+.1f}%",
                "status": ma_status,
                "note": "対20日MA乖離（20日/50日/200日配列確認）",
            },
            "adx": {
                "valueText": f"{adx_val:.1f}",
                "status": adx_status,
                "note": f"+DI {plus_di:.1f} / -DI {minus_di:.1f}",
            },
            "bb": {
                "valueText": f"{z_score:+.1f}σ / 幅{band_width_pct:.1f}%",
                "status": bb_status,
                "note": "20日ボリンジャーバンド位置と幅",
            },
            "rsi": {
                "valueText": f"{rsi_val:.1f}",
                "status": rsi_status,
                "note": "14日RSIモメンタム",
            },
        },
    }


def _parse_as_of_date(value: str | None) -> datetime | None:
    if not value:
        return None
    normalized = str(value).strip().replace("-", "/")[:10]
    try:
        return datetime.strptime(normalized, "%Y/%m/%d")
    except ValueError:
        return None


def load_existing_indexes() -> dict[str, dict]:
    if not OUTPUT_PATH.exists():
        return {}
    try:
        data = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
        return {item["id"]: item for item in data.get("indexes", []) if "id" in item}
    except Exception:
        return {}


def load_existing_history_latest_dates() -> dict[str, datetime]:
    if not HISTORY_PATH.exists():
        return {}
    try:
        hist = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
        series = hist.get("series", {})
    except Exception:
        return {}

    latest: dict[str, datetime] = {}
    for index_id, key in ID_TO_HISTORY_KEY.items():
        dates = []
        for entry in series.get(key, []):
            dt = _parse_as_of_date(entry.get("date"))
            if dt is not None:
                dates.append(dt)
        if dates:
            latest[index_id] = max(dates)
    return latest


# --- 案B: 方向性優先の判定＆総合スコア整合 ---
def _hex_parse_float(text, default=0.0):
    if not text:
        return default
    m = _re.search(r"[-+]?\d+(?:\.\d+)?", str(text))
    return float(m.group(0)) if m else default


def _hex_parse_di(note):
    pos_m = _re.search(r"\+DI\s*([-+]?\d+(?:\.\d+)?)", note or "")
    neg_m = _re.search(r"-DI\s*([-+]?\d+(?:\.\d+)?)", note or "")
    return (
        float(pos_m.group(1)) if pos_m else 0.0,
        float(neg_m.group(1)) if neg_m else 0.0,
    )


def _apply_option_b(item):
    radar = item.get("radarScores", {})
    ind = item.get("indicators", {})
    weekly = float(radar.get("weekly", 50))
    daily = float(radar.get("daily", 50))
    ma_score = float(radar.get("ma", 50))
    adx_score = float(radar.get("adx", 50))
    bb_score = float(radar.get("bbWidth", 50))
    rsi_score = float(radar.get("rsi", 50))

    ma_status = str(ind.get("ma", {}).get("status", ""))
    ma_diff = _hex_parse_float(ind.get("ma", {}).get("valueText", "0"), 0.0)
    adx_val = _hex_parse_float(ind.get("adx", {}).get("valueText", "0"), 0.0)
    plus_di, minus_di = _hex_parse_di(ind.get("adx", {}).get("note", ""))
    bb_status = str(ind.get("bb", {}).get("status", ""))

    is_ma_down = ("下向き" in ma_status) or ("逆行" in ma_status) or (ma_diff < -1.5)
    is_ma_up = ("上向き" in ma_status) or ("順行" in ma_status) or (ma_diff > 1.5)
    has_di = (plus_di > 0.0) or (minus_di > 0.0)
    is_di_down = has_di and (minus_di > plus_di + 3.0)
    is_di_up = has_di and (plus_di > minus_di + 3.0)

    down_signals = int(is_ma_down) + int(is_di_down) + int(weekly < 42 and ma_score < 42)
    up_signals = int(is_ma_up) + int(is_di_up) + int(weekly > 58 and ma_score > 58)

    if adx_val >= 25.0 and down_signals >= 1 and up_signals == 0:
        judgment = "下降トレンド"
        summary = "下方向のトレンドエネルギーが強く、戻り売りや下値リスクに注意が必要な局面です。"
    elif adx_val >= 25.0 and up_signals >= 1 and down_signals == 0:
        judgment = "上昇トレンド"
        summary = "上方向のトレンドエネルギーが強く、押し目を探りやすい地合いとなっています。"
    elif adx_val < 20.0 and ("収縮" in bb_status or bb_score < 45.0):
        judgment = "レンジ相場"
        summary = "トレンドの強さ・値動きの幅ともに落ち着いており、一定レンジ内の推移が中心です。"
    else:
        judgment = "移行期"
        summary = "指標や時間軸ごとの強弱に差があり、次の方向性が定まりつつある局面です。"

    base_score = 0.30 * ma_score + 0.25 * weekly + 0.20 * daily + 0.25 * rsi_score
    energy = max(0.0, min(1.0, 0.5 * (adx_score / 100.0) + 0.5 * (bb_score / 100.0)))
    direction_bias = (
        0.35 * ((ma_score - 50.0) / 50.0)
        + 0.25 * ((weekly - 50.0) / 50.0)
        + 0.20 * ((daily - 50.0) / 50.0)
        + 0.20 * ((rsi_score - 50.0) / 50.0)
    )

    if judgment == "下降トレンド":
        adjusted = base_score - (12.0 + 18.0 * energy)
    elif judgment == "上昇トレンド":
        adjusted = base_score + (12.0 + 18.0 * energy)
    elif judgment == "レンジ相場":
        adjusted = 0.7 * base_score + 0.3 * 50.0
    else:
        adjusted = base_score + (8.0 * direction_bias)

    item["judgment"] = judgment
    item["totalScore"] = int(round(max(0.0, min(100.0, adjusted))))
    item["summary"] = summary


def update_history(payload: dict) -> None:
    if HISTORY_PATH.exists():
        history = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    else:
        history = {"updatedAt": "", "series": {}}

    series = history.setdefault("series", {})
    updated_at = payload.get("updatedAt", "")

    for item in payload.get("indexes", []):
        key = ID_TO_HISTORY_KEY.get(item.get("id"))
        if not key:
            continue
        date_str = (item.get("asOfDate") or updated_at)[:10]
        if not date_str:
            continue

        point = {
            "date": date_str,
            "score": item.get("totalScore"),
            "regime": item.get("judgment", ""),
        }
        entries = [e for e in series.get(key, []) if e.get("date") != date_str]
        entries.append(point)
        entries.sort(key=lambda e: e["date"])
        series[key] = entries[-HISTORY_MAX_POINTS:]

    history["updatedAt"] = updated_at
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_PATH.write_text(
        json.dumps(history, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    existing_map = load_existing_indexes()
    history_latest = load_existing_history_latest_dates()
    results = []
    kept_existing_ids: set[str] = set()

    for cfg in INDEX_CONFIGS:
        index_id = cfg["id"]
        prev = existing_map.get(index_id)
        prev_date = _parse_as_of_date(prev.get("asOfDate") if prev else None)
        guard_candidates = [d for d in (prev_date, history_latest.get(index_id)) if d is not None]
        guard_date = max(guard_candidates) if guard_candidates else None

        try:
            payload = build_index_payload(cfg)
        except Exception as exc:
            print(f"[WARN] Failed to build {index_id}: {exc}")
            payload = None

        if payload is not None:
            new_date = _parse_as_of_date(payload.get("asOfDate"))
            if prev is not None and guard_date is not None and new_date is not None and new_date < guard_date:
                print(
                    f"[SKIP ROLLBACK] {index_id}: fetched asOfDate={payload.get('asOfDate')} "
                    f"< guardDate={guard_date.strftime('%Y/%m/%d')} (data={prev.get('asOfDate')}); keeping previous data"
                )
                results.append(prev)
                kept_existing_ids.add(index_id)
            else:
                print(f"[OK] Built {index_id} asOfDate={payload.get('asOfDate')}")
                results.append(payload)
        elif prev is not None:
            print(f"[INFO] Keeping previous data for {index_id} (asOfDate={prev.get('asOfDate')})")
            results.append(prev)
            kept_existing_ids.add(index_id)

    if not results:
        raise RuntimeError("No market index data could be generated.")

    for _item in results:
        if _item.get("id") not in kept_existing_ids:
            _apply_option_b(_item)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    output_obj = {
        "updatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "indexes": results,
    }
    OUTPUT_PATH.write_text(
        json.dumps(output_obj, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[OK] Wrote {len(results)} indexes to {OUTPUT_PATH}")
    update_history(output_obj)


if __name__ == "__main__":
    main()
