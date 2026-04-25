from datamodel import OrderDepth, TradingState, Order
from typing import List, Dict, Optional
import json, math

# ── Black-Scholes calibration ──────────────────────────────────────────────
# σ = 0.01251 per √sim-day, fitted to historical data (days 0-2, TTE 8-6d)
# Round 3 starts at TTE=5 sim-days; each sim-day = 1_000_000 timestamp units
SIGMA   = 0.01251
T_START = 5.0
T_DECAY = 1.0e-6

# ── Position limits (from official Round 3 spec) ───────────────────────────
LIMITS: Dict[str, int] = {
    "INTARIAN_PEPPER_ROOT": 80,
    "ASH_COATED_OSMIUM":    80,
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

        # ── Day boundary detection ─────────────────────────────────────────
        last_ts = td.get("last_ts", -1)
        day = td.get("day", 0)
        ts  = state.timestamp
        if last_ts > 0 and ts < last_ts:
            day += 1
            td.pop("pepper_init", None)
            td.pop("osm_mid", None)
        td["day"]     = day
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

            if product == "INTARIAN_PEPPER_ROOT":
                result[product] = self._pepper(od, pos, ts, td, lim)
            elif product == "ASH_COATED_OSMIUM":
                result[product] = self._osmium(od, pos, ts, td, lim)
            elif product == "HYDROGEL_PACK":
                result[product] = self._hydrogel(od, pos, ts, td, lim)
            elif product == "VELVETFRUIT_EXTRACT":
                result[product] = self._vfx(od, pos, S, opt_delta, lim)
            elif product.startswith("VEV_"):
                K = int(product.split("_")[1])
                result[product] = self._vev(product, K, od, pos, S, T, lim)
            else:
                result[product] = []

        return result, 0, json.dumps(td)

    # ── Utility ───────────────────────────────────────────────────────────
    @staticmethod
    def _mid(od) -> Optional[float]:
        if od is None:
            return None
        bb = max(od.buy_orders) if od.buy_orders else None
        ba = min(od.sell_orders) if od.sell_orders else None
        if bb is not None and ba is not None:
            return (bb + ba) / 2.0
        return float(bb) if bb is not None else (float(ba) if ba is not None else None)

    @staticmethod
    def _safe_orders(product: str, res: float,
                     buy_cap: int, sell_cap: int,
                     market_bid: Optional[float],
                     market_ask: Optional[float],
                     levels: int = 4) -> List[Order]:
        """
        Multi-level passive quotes that NEVER cross the live market.
        Bids stay strictly below market_ask; asks stay strictly above market_bid.
        """
        orders: List[Order] = []

        if buy_cap > 0:
            vpl = max(1, buy_cap // levels)
            rem = buy_cap
            for i in range(1, levels + 1):
                if rem <= 0:
                    break
                v = min(vpl if i < levels else rem, rem)
                p = int(res) - i
                # Never cross the live ask
                if market_ask is not None:
                    p = min(p, int(market_ask) - 1)
                if p >= 1:
                    orders.append(Order(product, p, v))
                    rem -= v

        if sell_cap > 0:
            vpl = max(1, sell_cap // levels)
            rem = sell_cap
            for i in range(1, levels + 1):
                if rem <= 0:
                    break
                v = min(vpl if i < levels else rem, rem)
                p = max(int(res) + i, int(res) + 1)
                # Never cross the live bid
                if market_bid is not None:
                    p = max(p, int(market_bid) + 1)
                orders.append(Order(product, p, -v))
                rem -= v

        return orders

    # ── INTARIAN_PEPPER_ROOT ───────────────────────────────────────────────
    def _pepper(self, od: OrderDepth, pos: int, ts: int,
                td: dict, lim: int) -> List[Order]:
        orders: List[Order] = []
        mid = self._mid(od)
        if mid is None:
            return orders
        if not td.get("pepper_init"):
            td["pepper_base"] = mid - ts / 1000.0
            td["pepper_init"] = True
        fv = td["pepper_base"] + ts / 1000.0
        buy_cap = lim - pos
        if buy_cap <= 0:
            return orders
        for ask in sorted(od.sell_orders):
            if buy_cap <= 0:
                break
            if ask <= fv + 10:
                vol = min(buy_cap, -od.sell_orders[ask])
                orders.append(Order("INTARIAN_PEPPER_ROOT", ask, vol))
                buy_cap -= vol
        if buy_cap > 0:
            bb = max(od.buy_orders) if od.buy_orders else int(fv) - 5
            orders.append(Order("INTARIAN_PEPPER_ROOT",
                                min(bb + 1, int(fv) + 1), buy_cap))
        return orders

    # ── ASH_COATED_OSMIUM ─────────────────────────────────────────────────
    def _osmium(self, od: OrderDepth, pos: int, ts: int,
                td: dict, lim: int) -> List[Order]:
        FAIR   = 10000
        LEVELS = 4
        orders: List[Order] = []
        mid = self._mid(od)
        if mid is None:
            return orders

        bb = max(od.buy_orders) if od.buy_orders else None
        ba = min(od.sell_orders) if od.sell_orders else None

        last_mid = td.get("osm_mid", float(FAIR))
        ret = mid - last_mid
        td["osm_mid"] = mid

        bc = 1 if ret < -3 else 0
        ac = 1 if ret >  3 else 0
        rs = 1.0 if ret < -5 else (-1.0 if ret > 5 else 0.0)

        if ts > 950000:
            tighten = (ts - 950000) // 10000
            if pos > 0:
                ac += tighten
            elif pos < 0:
                bc += tighten

        res      = FAIR - pos * (6.0 / lim) + rs
        buy_cap  = lim - pos
        sell_cap = lim + pos
        if pos <= -60:
            sell_cap = 0

        if buy_cap > 0:
            vpl = max(1, buy_cap // LEVELS)
            rem = buy_cap
            for i in range(1, LEVELS + 1):
                if rem <= 0:
                    break
                v = min(vpl if i < LEVELS else rem, rem)
                p = int(res) - i + bc
                if ba is not None:
                    p = min(p, int(ba) - 1)
                if p >= 1:
                    orders.append(Order("ASH_COATED_OSMIUM", p, v))
                    rem -= v

        if sell_cap > 0:
            vpl = max(1, sell_cap // LEVELS)
            rem = sell_cap
            for i in range(1, LEVELS + 1):
                if rem <= 0:
                    break
                v = min(vpl if i < LEVELS else rem, rem)
                p = max(int(res) + i - ac, int(res) + 1)
                if bb is not None:
                    p = max(p, int(bb) + 1)
                orders.append(Order("ASH_COATED_OSMIUM", p, -v))
                rem -= v

        return orders

    # ── HYDROGEL_PACK ─────────────────────────────────────────────────────
    # Mean-reverts near 10000.  Use a slow EWMA of the market mid as fair
    # value so our passive quotes track the true mean and never cross the
    # live spread (which caused large losses when FAIR was static at 10000).
    def _hydrogel(self, od: OrderDepth, pos: int, ts: int,
                  td: dict, lim: int) -> List[Order]:
        mid = self._mid(od)
        if mid is None:
            return []

        bb = max(od.buy_orders) if od.buy_orders else None
        ba = min(od.sell_orders) if od.sell_orders else None

        # Slow EWMA — converges to the true session mean (~9990) without
        # oscillating with tick-level noise.  Prior = 9990 from historical data.
        ALPHA = 0.005
        ewma  = td.get("hydro_ewma", 9990.0)
        ewma  = ALPHA * mid + (1.0 - ALPHA) * ewma
        td["hydro_ewma"] = ewma

        # Inventory-skewed reservation: ±12 ticks at full limit.
        res      = ewma - pos * (12.0 / lim)
        buy_cap  = lim - pos
        sell_cap = lim + pos

        orders: List[Order] = []

        # Mean-reversion signal: when market is >30 ticks from EWMA, take
        # a small directional position (size-capped to prevent runaway)
        dev = mid - ewma
        if abs(dev) > 30 and abs(pos) < lim * 0.65:
            if dev > 30 and sell_cap > 0 and bb is not None:
                for bp in sorted(od.buy_orders.keys(), reverse=True):
                    if sell_cap <= 0:
                        break
                    vol = min(12, sell_cap, od.buy_orders[bp])
                    if vol > 0:
                        orders.append(Order("HYDROGEL_PACK", bp, -vol))
                        sell_cap -= vol
            elif dev < -30 and buy_cap > 0 and ba is not None:
                for ap in sorted(od.sell_orders.keys()):
                    if buy_cap <= 0:
                        break
                    vol = min(12, buy_cap, -od.sell_orders[ap])
                    if vol > 0:
                        orders.append(Order("HYDROGEL_PACK", ap, vol))
                        buy_cap -= vol

        # End-of-day: sweep market aggressively to flatten position
        if ts > 950000 and pos != 0:
            if pos > 0 and bb is not None:
                for bp in sorted(od.buy_orders.keys(), reverse=True):
                    if sell_cap <= 0 or pos <= 10:
                        break
                    vol = min(sell_cap, od.buy_orders[bp], pos - 10)
                    if vol > 0:
                        orders.append(Order("HYDROGEL_PACK", bp, -vol))
                        sell_cap -= vol
                        pos      -= vol
            elif pos < 0 and ba is not None:
                for ap in sorted(od.sell_orders.keys()):
                    if buy_cap <= 0 or pos >= -10:
                        break
                    vol = min(buy_cap, -od.sell_orders[ap], abs(pos) - 10)
                    if vol > 0:
                        orders.append(Order("HYDROGEL_PACK", ap, vol))
                        buy_cap -= vol
                        pos     += vol

        orders += self._safe_orders(
            "HYDROGEL_PACK", res, buy_cap, sell_cap, bb, ba, levels=4)
        return orders

    # ── VELVETFRUIT_EXTRACT ───────────────────────────────────────────────
    def _vfx(self, od: OrderDepth, pos: int, S: float,
              opt_delta: float, lim: int) -> List[Order]:
        LEVELS = 3
        if S is None:
            return []

        bb = max(od.buy_orders) if od.buy_orders else None
        ba = min(od.sell_orders) if od.sell_orders else None

        # Delta-neutral target
        tgt = max(-lim, min(lim, round(-opt_delta)))
        err = pos - tgt

        orders: List[Order] = []
        buy_cap  = lim - pos
        sell_cap = lim + pos

        # Aggressive sweep toward hedge target when far off
        if abs(err) > 15:
            if err > 0:  # too long vs target → sell VFX
                for bid_price in sorted(od.buy_orders.keys(), reverse=True):
                    if sell_cap <= 0 or err <= 5:
                        break
                    vol = min(sell_cap, od.buy_orders[bid_price], abs(err) - 5)
                    if vol > 0:
                        orders.append(Order("VELVETFRUIT_EXTRACT", bid_price, -vol))
                        sell_cap -= vol
                        err      -= vol
            else:        # too short vs target → buy VFX
                for ask_price in sorted(od.sell_orders.keys()):
                    if buy_cap <= 0 or err >= -5:
                        break
                    vol = min(buy_cap, -od.sell_orders[ask_price], abs(err) - 5)
                    if vol > 0:
                        orders.append(Order("VELVETFRUIT_EXTRACT", ask_price, vol))
                        buy_cap -= vol
                        err     += vol

        # Passive quotes skewed toward hedge target
        res = S - err * (5.0 / lim)
        orders += self._safe_orders(
            "VELVETFRUIT_EXTRACT", res, buy_cap, sell_cap, bb, ba, LEVELS)
        return orders

    # ── VEV Options ───────────────────────────────────────────────────────
    def _vev(self, product: str, K: int, od: OrderDepth, pos: int,
             S: float, T: float, lim: int) -> List[Order]:
        # Skip deep OTM (worthless) and deep ITM (tiny theta, high delta risk)
        if K >= 6000 or K <= 4500:
            return []

        fair = _bs(S, K, T, SIGMA)
        if fair < 1.0:
            return []

        dlt  = _delta(S, K, T, SIGMA)
        half = 1 if dlt < 0.45 else 2

        bid_p = max(1, round(fair) - half)
        ask_p = round(fair) + half

        # Position size: more contracts on low-delta OTM (less delta risk per unit)
        size = max(1, min(8, int(7 * (1.0 - dlt) + 0.5)))

        buy_cap  = lim - pos
        sell_cap = lim + pos

        # Delta-weighted inventory cap: total delta across all strikes ≤ ~192 (VFX limit=200)
        # formula: max delta per strike = min(0.25*lim*dlt, 50) → sum over 6 strikes ≤ 192
        inv_cap = min(0.25, 50.0 / (dlt * lim))
        inv_f   = pos / lim if lim > 0 else 0.0

        orders: List[Order] = []

        # Aggressive take: cross market if clearly mispriced (tighter: 4% threshold)
        thresh = max(1, round(fair * 0.04))

        bb = max(od.buy_orders) if od.buy_orders else None
        ba = min(od.sell_orders) if od.sell_orders else None

        if ba is not None and buy_cap > 0 and inv_f < inv_cap:
            if ba < fair - thresh:
                vol = min(size, buy_cap, -od.sell_orders[ba])
                if vol > 0:
                    orders.append(Order(product, ba, vol))
                    buy_cap -= vol
                    inv_f    = (pos + vol) / lim

        if bb is not None and sell_cap > 0 and inv_f > -inv_cap:
            if bb > fair + thresh:
                vol = min(size, sell_cap, od.buy_orders[bb])
                if vol > 0:
                    orders.append(Order(product, bb, -vol))
                    sell_cap -= vol
                    inv_f    = (pos - vol) / lim

        # Passive quotes (no crossing guard needed — these are ATM/OTM options
        # where bid_p < ask_p is guaranteed by construction)
        if buy_cap > 0 and inv_f < inv_cap and bid_p >= 1:
            orders.append(Order(product, bid_p, min(size, buy_cap)))
        if sell_cap > 0 and inv_f > -inv_cap:
            orders.append(Order(product, ask_p, -min(size, sell_cap)))

        return orders