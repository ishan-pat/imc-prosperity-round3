from datamodel import OrderDepth, TradingState, Order
from typing import List, Dict, Optional
import json, math

# ── Black-Scholes calibration ──────────────────────────────────────────────
# Round 4: TTE = 7 sim-days at open. σ = 0.0125 calibrated from R4 implied
# vols (ATM strikes). Passive-only quotes prevent buying at overpriced T=7.
SIGMA   = 0.0125
T_START = 7.0
T_DECAY = 1.0e-6

LIMITS: Dict[str, int] = {
    "HYDROGEL_PACK":       200,
    "VELVETFRUIT_EXTRACT": 200,
    "VEV_4000": 300, "VEV_4500": 300,
    "VEV_5000": 300, "VEV_5100": 300, "VEV_5200": 300,
    "VEV_5300": 300, "VEV_5400": 300, "VEV_5500": 300,
    "VEV_6000": 300, "VEV_6500": 300,
}

_ALL_STRIKES = [4000, 4500, 5000, 5100, 5200, 5300, 5400, 5500, 6000, 6500]
_SQRT2 = math.sqrt(2.0)


def _ncdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / _SQRT2))


def _bs(S: float, K: int, T: float, sig: float) -> float:
    if T <= 0 or S <= 0:
        return max(float(S - K), 0.0)
    sq = sig * math.sqrt(T)
    d1 = (math.log(S / K) + 0.5 * sig * sig * T) / sq
    return S * _ncdf(d1) - K * _ncdf(d1 - sq)


def _delta(S: float, K: int, T: float, sig: float) -> float:
    if T <= 0:
        return 1.0 if S >= K else 0.0
    sq = sig * math.sqrt(T)
    d1 = (math.log(S / K) + 0.5 * sig * sig * T) / sq
    return _ncdf(d1)


class Trader:
    def run(self, state: TradingState):
        td = json.loads(state.traderData) if state.traderData else {}

        last_ts = td.get("last_ts", -1)
        day = td.get("day", 0)
        ts = state.timestamp
        if last_ts > 0 and ts < last_ts:
            day += 1
        td["day"] = day
        td["last_ts"] = ts

        global_ts = day * 1_000_000 + ts
        T = max(0.001, T_START - T_DECAY * global_ts)

        vfx_od = state.order_depths.get("VELVETFRUIT_EXTRACT")
        S = self._mid(vfx_od) or td.get("S", 5250.0)
        td["S"] = S

        opt_delta = sum(
            state.position.get(f"VEV_{K}", 0) * _delta(S, K, T, SIGMA)
            for K in _ALL_STRIKES
        )

        result: Dict[str, List[Order]] = {}
        for product, od in state.order_depths.items():
            pos = state.position.get(product, 0)
            lim = LIMITS.get(product, 50)

            if product == "HYDROGEL_PACK":
                result[product] = self._hydrogel(od, pos, ts, lim)
            elif product == "VELVETFRUIT_EXTRACT":
                result[product] = self._vfx(od, pos, S, opt_delta, lim)
            elif product.startswith("VEV_"):
                K = int(product.split("_")[1])
                result[product] = self._vev(product, K, od, pos, S, T, lim)
            else:
                result[product] = []

        return result, 0, json.dumps(td)

    @staticmethod
    def _mid(od) -> Optional[float]:
        if od is None:
            return None
        bb = max(od.buy_orders) if od.buy_orders else None
        ba = min(od.sell_orders) if od.sell_orders else None
        if bb is not None and ba is not None:
            return (bb + ba) / 2.0
        return float(bb) if bb is not None else (float(ba) if ba is not None else None)

    # ── HYDROGEL_PACK ─────────────────────────────────────────────────────
    # Four strictly separate modes — no cross-contamination:
    #  1. EOD (ts≥950000): aggressive flatten ONLY, backstop at FAIR±500.
    #  2. COVER: close signal position when price reverts toward FAIR.
    #     Only fires when |pos|≥20 to avoid disrupting small passive fills.
    #  3. Signal (|dev|>THR=50): sweep up to ±100 cap. THR raised from 30→50
    #     because competition data runs at mean≈10033; THR=30 fired on 67% of
    #     ticks, killing passive MM and accumulating -200 short against the trend.
    #  4. Quiet zone (|dev|≤THR): passive MM at mid±7 (Mark 38 intercept).
    def _hydrogel(self, od: OrderDepth, pos: int, ts: int,
                  lim: int) -> List[Order]:
        FAIR      = 10000
        THR       = 50    # raised from 30: only signal at true extremes
        COVER_THR = 20    # cover when within 20 of FAIR (not waiting for full reversion)
        SIG_CAP   = 100   # max directional position from signal (not passive MM)
        MM_HALF   = 7

        bb = max(od.buy_orders) if od.buy_orders else None
        ba = min(od.sell_orders) if od.sell_orders else None
        buy_cap  = lim - pos
        sell_cap = lim + pos
        orders: List[Order] = []

        # ── Mode 1: EOD flatten — MUST come before mid=None guard ──────────
        if ts >= 950000:
            if pos < 0 and buy_cap > 0:
                for ap in sorted(od.sell_orders.keys()):
                    if buy_cap <= 0 or pos >= 0:
                        break
                    vol = min(buy_cap, -od.sell_orders[ap], -pos)
                    if vol > 0:
                        orders.append(Order("HYDROGEL_PACK", ap, vol))
                        buy_cap -= vol
                        pos     += vol
                if pos < 0 and buy_cap > 0:
                    orders.append(Order("HYDROGEL_PACK",
                                        FAIR + 500, min(-pos, buy_cap)))
            elif pos > 0 and sell_cap > 0:
                for bp in sorted(od.buy_orders.keys(), reverse=True):
                    if sell_cap <= 0 or pos <= 0:
                        break
                    vol = min(sell_cap, od.buy_orders[bp], pos)
                    if vol > 0:
                        orders.append(Order("HYDROGEL_PACK", bp, -vol))
                        sell_cap -= vol
                        pos      -= vol
                if pos > 0 and sell_cap > 0:
                    orders.append(Order("HYDROGEL_PACK",
                                        max(1, FAIR - 500), -min(pos, sell_cap)))
            return orders

        mid = (bb + ba) / 2.0 if (bb is not None and ba is not None) \
              else (float(bb) if bb is not None else
                   (float(ba) if ba is not None else None))
        if mid is None:
            return []

        dev = mid - FAIR

        # ── Mode 2: COVER — exit signal position on partial reversion ──────
        if pos <= -20 and dev <= COVER_THR:
            for ap in sorted(od.sell_orders.keys()):
                if buy_cap <= 0 or pos >= 0:
                    break
                vol = min(buy_cap, -od.sell_orders[ap], -pos)
                if vol > 0:
                    orders.append(Order("HYDROGEL_PACK", ap, vol))
                    buy_cap -= vol
                    pos     += vol
            return orders

        elif pos >= 20 and dev >= -COVER_THR:
            for bp in sorted(od.buy_orders.keys(), reverse=True):
                if sell_cap <= 0 or pos <= 0:
                    break
                vol = min(sell_cap, od.buy_orders[bp], pos)
                if vol > 0:
                    orders.append(Order("HYDROGEL_PACK", bp, -vol))
                    sell_cap -= vol
                    pos      -= vol
            return orders

        # ── Mode 3: Signal — sweep up to SIG_CAP, NO passive quotes ────────
        elif dev > THR:
            sig_sell = min(sell_cap, max(0, SIG_CAP + pos))
            for bp in sorted(od.buy_orders.keys(), reverse=True):
                if sig_sell <= 0:
                    break
                vol = min(sig_sell, od.buy_orders[bp])
                if vol > 0:
                    orders.append(Order("HYDROGEL_PACK", bp, -vol))
                    sig_sell -= vol

        elif dev < -THR:
            sig_buy = min(buy_cap, max(0, SIG_CAP - pos))
            for ap in sorted(od.sell_orders.keys()):
                if sig_buy <= 0:
                    break
                vol = min(sig_buy, -od.sell_orders[ap])
                if vol > 0:
                    orders.append(Order("HYDROGEL_PACK", ap, vol))
                    sig_buy -= vol

        # ── Mode 4: Quiet zone — passive MM inside Mark 14's mid±8 ─────────
        else:
            our_bid = int(mid) - MM_HALF
            our_ask = int(mid) + MM_HALF
            if buy_cap > 0 and our_bid >= 1:
                orders.append(Order("HYDROGEL_PACK", our_bid, buy_cap))
            if sell_cap > 0:
                orders.append(Order("HYDROGEL_PACK", our_ask, -sell_cap))

        return orders

    # ── VELVETFRUIT_EXTRACT ───────────────────────────────────────────────
    # Mark 55 pays mid±2.5 (dumb taker). Post at bb+1/ba-1 to intercept.
    def _vfx(self, od: OrderDepth, pos: int, S: float,
              opt_delta: float, lim: int) -> List[Order]:
        if S is None:
            return []

        bb = max(od.buy_orders) if od.buy_orders else None
        ba = min(od.sell_orders) if od.sell_orders else None

        tgt = max(-lim, min(lim, round(-opt_delta)))
        err = pos - tgt

        orders: List[Order] = []
        buy_cap  = lim - pos
        sell_cap = lim + pos

        # Aggressive sweep toward delta-neutral when badly off
        if abs(err) > 15:
            if err > 0:
                for bid_price in sorted(od.buy_orders.keys(), reverse=True):
                    if sell_cap <= 0 or err <= 5:
                        break
                    vol = min(sell_cap, od.buy_orders[bid_price], abs(err) - 5)
                    if vol > 0:
                        orders.append(Order("VELVETFRUIT_EXTRACT", bid_price, -vol))
                        sell_cap -= vol
                        err      -= vol
            else:
                for ask_price in sorted(od.sell_orders.keys()):
                    if buy_cap <= 0 or err >= -5:
                        break
                    vol = min(buy_cap, -od.sell_orders[ask_price], abs(err) - 5)
                    if vol > 0:
                        orders.append(Order("VELVETFRUIT_EXTRACT", ask_price, vol))
                        buy_cap -= vol
                        err     += vol

        # Passive MM at bb+1/ba-1 to intercept Mark 55 (~6551 units/3 days)
        if bb is not None and ba is not None and ba > bb + 2:
            skew = max(-1, min(1, err // 30))
            inner_bid = bb + 1 + max(0, skew)
            inner_ask = ba - 1 + min(0, skew)
            if inner_bid < inner_ask:
                if buy_cap > 0 and inner_bid >= 1:
                    orders.append(Order("VELVETFRUIT_EXTRACT",
                                        inner_bid, min(buy_cap, 30)))
                if sell_cap > 0:
                    orders.append(Order("VELVETFRUIT_EXTRACT",
                                        inner_ask, -min(sell_cap, 30)))

        return orders

    # ── VEV Options ───────────────────────────────────────────────────────
    # PASSIVE-ONLY market making. Removed all aggressive takes: they caused
    # us to buy "cheap" options at T=7 where BS overprices relative to market.
    # The crossing guard (safe_bid/safe_ask) prevents any order that would
    # cross the current NBBO — we only fill when a taker hits our resting quote.
    # Size capped at 2 per trade; inv_cap limits total position.
    def _vev(self, product: str, K: int, od: OrderDepth, pos: int,
             S: float, T: float, lim: int) -> List[Order]:
        if K >= 6000:
            return []

        fair = _bs(S, K, T, SIGMA)
        if fair < 1.0:
            return []

        dlt  = _delta(S, K, T, SIGMA)
        half = 1 if dlt < 0.45 else 2

        bid_p = max(1, round(fair) - half)
        ask_p = round(fair) + half

        size = 2   # small size: limit delta accumulation

        buy_cap  = lim - pos
        sell_cap = lim + pos

        inv_cap = min(0.20, 40.0 / max(dlt * lim, 1.0))
        inv_f   = pos / lim if lim > 0 else 0.0

        orders: List[Order] = []

        bb = max(od.buy_orders) if od.buy_orders else None
        ba = min(od.sell_orders) if od.sell_orders else None

        # Passive bid: never above live ask (crossing guard)
        if buy_cap > 0 and inv_f < inv_cap:
            safe_bid = min(bid_p, (ba - 1) if ba is not None else bid_p)
            if safe_bid >= 1:
                orders.append(Order(product, safe_bid, min(size, buy_cap)))

        # Passive ask: never below live bid (crossing guard)
        if sell_cap > 0 and inv_f > -inv_cap:
            safe_ask = max(ask_p, (bb + 1) if bb is not None else ask_p)
            orders.append(Order(product, safe_ask, -min(size, sell_cap)))

        return orders
