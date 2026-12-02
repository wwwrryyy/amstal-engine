"""
Unix Domain Socket JSON-RPC 2.0 Server (QARE-MM v1.3 PRD Section 2.1)
Handles mnemonic execution requests, synchronous signal queries,
and 2,000ms terminal heartbeat pings from amstal-terminal over /tmp/amstal.sock.
"""

from datetime import datetime, timedelta, timezone
import asyncio
import json
import math
import os
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Set

KNOWN_MNEMONICS = {
    "HMM", "PORT", "GP", "FA", "DES", "HELP", "TOP",
    "SPLC", "EDGAR", "NEWS", "HP", "ANR", "COPILOT",
    "GRID", "ALL", "CLEAR", "QARE",
}


def parse_mnemonic_command(raw_input: str) -> Dict[str, Any]:
    """
    Parses Bloomberg-style RPN mnemonic commands:
    Syntax: [TICKER] [MARKET] <ASSET CLASS> [MNEMONIC] <GO>
    Examples:
      - 'NVDA US <EQUITY> FA <GO>'
      - 'AAPL US <EQUITY> GP <GO>'
      - 'CRWD PORT <GO>'
      - 'HMM <GO>'
    """
    cleaned = raw_input.strip()
    if not cleaned:
        return {"raw_input": "", "is_valid": False, "error": "Empty command"}

    tokens = cleaned.split()
    # Normalize ending <GO> or GO
    has_go = False
    if tokens and tokens[-1].upper() in ("<GO>", "GO"):
        has_go = True
        tokens = tokens[:-1]

    identifier = ""
    market = "US"
    asset_class = "EQUITY"
    mnemonic = "GP"
    parameters: Dict[str, Any] = {}

    # Extract <ASSET CLASS> if present (e.g. <EQUITY>, <INDEX>, <CORP>)
    asset_class_match = re.search(r"<(?!GO\b)([A-Za-z]+)>", cleaned, re.IGNORECASE)
    if asset_class_match:
        asset_class = asset_class_match.group(1).upper()
        # Remove the <ASSET_CLASS> token from token list
        tokens = [t for t in tokens if not re.match(r"^<(?!GO\b)[A-Za-z]+>$", t, re.IGNORECASE)]

    recognized_markets = ("US", "LN", "GY", "JP", "HK", "IN", "TO", "PA")
    if len(tokens) == 1:
        # e.g. "HMM", "DES", "PORT", "FA" or standalone ticker "NVDA"
        tok = tokens[0].upper()
        if tok in KNOWN_MNEMONICS:
            mnemonic = tok
        else:
            identifier = tok
    elif len(tokens) == 2:
        # e.g. "NVDA FA", "CRWD PORT", "AAPL US"
        identifier = tokens[0].upper()
        second = tokens[1].upper()
        if second in recognized_markets:
            market = second
        else:
            mnemonic = second
    elif len(tokens) >= 3:
        # e.g. "NVDA US FA", "NVDA FA 1D", "NVDA 1D GP"
        identifier = tokens[0].upper()
        t1 = tokens[1].upper()
        if t1 in recognized_markets:
            market = t1
            mnemonic = tokens[2].upper()
            if len(tokens) > 3:
                parameters["args"] = [t.upper() for t in tokens[3:]]
        elif t1 in KNOWN_MNEMONICS:
            mnemonic = t1
            parameters["args"] = [t.upper() for t in tokens[2:]]
        else:
            mnemonic = tokens[-1].upper()
            parameters["args"] = [t.upper() for t in tokens[1:-1]]

    return {
        "raw_input": raw_input,
        "is_valid": True,
        "has_go": has_go,
        "identifier": identifier,
        "market": market,
        "asset_class": asset_class,
        "mnemonic": mnemonic,
        "parameters": parameters,
    }


class JsonRpcUdsServer:
    """
    Unix Domain Socket JSON-RPC 2.0 Server.
    Provides low-latency IPC control plane for amstal-terminal.
    """

    def __init__(
        self,
        socket_path: str = "/tmp/amstal.sock",
        signal_provider: Optional[Callable[[str], Dict[str, Any]]] = None,
        portfolio_provider: Optional[Callable[[], Dict[str, Any]]] = None,
        regime_provider: Optional[Callable[[], Dict[str, Any]]] = None,
        security_master_provider: Optional[Callable[[str], Dict[str, Any]]] = None,
        peer_graph_provider: Optional[Callable[[str], Dict[str, Any]]] = None,
        edgar_provider: Optional[Callable[[str], Dict[str, Any]]] = None,
        news_provider: Optional[Callable[[str], List[Dict[str, Any]]]] = None,
        historical_prices_provider: Optional[Callable[..., List[Dict[str, Any]]]] = None,
        analyst_ratings_provider: Optional[Callable[[str], Dict[str, Any]]] = None,
        copilot_query_provider: Optional[Callable[[str, Optional[str]], Dict[str, Any]]] = None,
        tick_provider: Optional[Callable[[str], Dict[str, Any]]] = None,
        financials_provider: Optional[Callable[[str, bool], Dict[str, Any]]] = None,
    ) -> None:
        self.socket_path = socket_path
        self.signal_provider = signal_provider
        self.portfolio_provider = portfolio_provider
        self.regime_provider = regime_provider
        self.security_master_provider = security_master_provider
        self.peer_graph_provider = peer_graph_provider
        self.edgar_provider = edgar_provider
        self.news_provider = news_provider
        self.historical_prices_provider = historical_prices_provider
        self.analyst_ratings_provider = analyst_ratings_provider
        self.copilot_query_provider = copilot_query_provider
        self.tick_provider = tick_provider
        self.financials_provider = financials_provider
        self.active_tickers: Set[str] = set()
        self._active_order: List[str] = []
        self.recent_tickers: List[str] = []
        self._ticker_lock = threading.Lock()
        self.server: Optional[asyncio.AbstractServer] = None
        self.is_running: bool = False

    def _record_active_ticker(self, ticker: str) -> None:
        sym = ticker.upper().strip()
        if not sym:
            return
        with self._ticker_lock:
            if sym in self._active_order:
                self._active_order.remove(sym)
            elif len(self.active_tickers) >= 64 and self._active_order:
                evicted = self._active_order.pop(0)
                self.active_tickers.discard(evicted)
            self._active_order.append(sym)
            self.active_tickers.add(sym)
            if sym in self.recent_tickers:
                self.recent_tickers.remove(sym)
            self.recent_tickers.append(sym)
            if len(self.recent_tickers) > 24:
                self.recent_tickers = self.recent_tickers[-24:]

    def get_ticker_snapshots(self) -> tuple[List[str], List[str]]:
        """Returns atomic copies of (recent_tickers, active_tickers)."""
        with self._ticker_lock:
            return list(self.recent_tickers), sorted(self.active_tickers)

    def process_message(self, raw_json_str: str) -> str:
        """Parses and dispatches a JSON-RPC 2.0 request string synchronously."""
        try:
            req = json.loads(raw_json_str)
        except json.JSONDecodeError as e:
            return json.dumps({
                "jsonrpc": "2.0",
                "error": {"code": -32700, "message": f"Parse error: {e}"},
                "id": None,
            })

        req_id = req.get("id")
        method = req.get("method")
        params = req.get("params", {})

        if req.get("jsonrpc") != "2.0" or not method:
            return json.dumps({
                "jsonrpc": "2.0",
                "error": {
                    "code": -32600,
                    "message": "Invalid Request: missing jsonrpc=2.0 or method",
                },
                "id": req_id,
            })

        # Method dispatch
        if "ticker" in params and isinstance(params["ticker"], str) and params["ticker"]:
            self._record_active_ticker(params["ticker"])

        if method == "ping":
            return json.dumps({
                "jsonrpc": "2.0",
                "result": {
                    "status": "PONG",
                    "client_timestamp": params.get("timestamp"),
                    "server_timestamp": int(time.time() * 1000),
                },
                "id": req_id,
            })

        elif method == "execute_command":
            raw_input = params.get("raw_input", "")
            parsed = parse_mnemonic_command(raw_input)
            # Merge client-provided parsed parameters if available
            if "parsed" in params and isinstance(params["parsed"], dict):
                parsed.update(params["parsed"])
            ident = str(parsed.get("identifier", "")).strip().upper()
            if ident and ident not in KNOWN_MNEMONICS:
                self._record_active_ticker(ident)

            return json.dumps({
                "jsonrpc": "2.0",
                "result": {
                    "status": "COMMAND_PROCESSED",
                    "raw_input": raw_input,
                    "parsed": parsed,
                    "timestamp": int(time.time() * 1000),
                },
                "id": req_id,
            })

        elif method == "get_tick":
            ticker = params.get("ticker", "SPY").upper()
            if self.tick_provider:
                tick_data = self.tick_provider(ticker)
            else:
                tick_data = {
                    "ticker": ticker,
                    "price": 0.0,
                    "change": 0.0,
                    "change_pct": 0.0,
                    "volume": 0,
                    "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                    "timestamp_ms": int(time.time() * 1000),
                }
            return json.dumps({
                "jsonrpc": "2.0",
                "result": tick_data,
                "id": req_id,
            })

        elif method == "get_signal":
            ticker = params.get("ticker", "SPY").upper()
            if self.signal_provider:
                signal_data = self.signal_provider(ticker)
            else:
                signal_data = {
                    "ticker": ticker,
                    "message": "Default signal stub",
                    "action": "HOLD",
                }
            return json.dumps({
                "jsonrpc": "2.0",
                "result": signal_data,
                "id": req_id,
            })

        elif method == "get_portfolio":
            if self.portfolio_provider:
                portfolio_data = self.portfolio_provider()
            else:
                portfolio_data = {"allocations": {}, "gross_exposure": 0.0}
            return json.dumps({
                "jsonrpc": "2.0",
                "result": portfolio_data,
                "id": req_id,
            })

        elif method == "get_macro_regime":
            if self.regime_provider:
                regime_data = self.regime_provider()
            else:
                regime_data = {
                    "current_state": "LOW_VOLATILITY",
                    "state_index": 0,
                    "kappa": 0.47,
                    "filtered_probabilities": {
                        "low_volatility": 0.812,
                        "medium_volatility": 0.145,
                        "high_volatility": 0.043,
                    },
                    "transition_matrix": [
                        [0.898, 0.096, 0.006],
                        [0.185, 0.766, 0.049],
                        [0.012, 0.321, 0.667],
                    ],
                }
            return json.dumps({
                "jsonrpc": "2.0",
                "result": regime_data,
                "id": req_id,
            })

        elif method == "get_security_master":
            ticker = params.get("ticker", "SPY").upper()
            if self.security_master_provider:
                master_data = self.security_master_provider(ticker)
            else:
                master_data = {
                    "ticker": ticker,
                    "company_name": f"{ticker} Inc.",
                    "primary_exchange": "NASDAQ",
                    "cik": "0001045810",
                    "figi": f"BBG000{ticker}001",
                    "gics_sector": "Information Technology",
                    "gics_sub_industry": "Semiconductors",
                    "beta_market_60d": 1.25,
                    "beta_sector_60d": 1.08,
                    "adv_30d_shares": 45000000,
                    "market_cap_billions": 3250.5,
                    "pe_ratio_ltm": 52.4,
                    "pe_forward": 34.8,
                    "dividend_yield_pct": 0.03,
                    "high_52w": 149.76,
                    "low_52w": 75.60,
                    "business_summary": f"{ticker} designs high-performance accelerated computing platforms for enterprise AI workloads.",
                    "headquarters": "Santa Clara, CA",
                    "ceo": "Jensen Huang",
                    "employees": 29600,
                }
            return json.dumps({
                "jsonrpc": "2.0",
                "result": master_data,
                "id": req_id,
            })

        elif method == "get_peer_graph":
            ticker = params.get("ticker", "SPY").upper()
            if self.peer_graph_provider:
                graph_data = self.peer_graph_provider(ticker)
            else:
                graph_data = {
                    "target_ticker": ticker,
                    "nodes": [
                        {"id": ticker, "role": "TARGET", "role_code": 0.0, "label": ticker, "return_5d": 3.42, "spillover_contribution": 0.0},
                        {"id": "AMD", "role": "GICS_PEER", "role_code": 0.33, "label": "AMD", "return_5d": 2.15, "spillover_contribution": 0.14},
                        {"id": "AVGO", "role": "GICS_PEER", "role_code": 0.33, "label": "AVGO", "return_5d": 1.88, "spillover_contribution": 0.12},
                        {"id": "QCOM", "role": "GICS_PEER", "role_code": 0.33, "label": "QCOM", "return_5d": -0.45, "spillover_contribution": -0.03},
                        {"id": "INTC", "role": "GICS_PEER", "role_code": 0.33, "label": "INTC", "return_5d": -1.20, "spillover_contribution": -0.05},
                        {"id": "TSM", "role": "LEAD_LAG", "role_code": 0.66, "label": "TSM", "cross_corr_5d": 0.68, "return_5d": 4.10, "spillover_contribution": 0.22},
                        {"id": "ASML", "role": "LEAD_LAG", "role_code": 0.66, "label": "ASML", "cross_corr_5d": 0.61, "return_5d": 1.65, "spillover_contribution": 0.09},
                        {"id": "MSFT", "role": "LEAD_LAG", "role_code": 0.66, "label": "MSFT", "cross_corr_5d": 0.54, "return_5d": 1.12, "spillover_contribution": 0.07},
                        {"id": "AMZN", "role": "LEAD_LAG", "role_code": 0.66, "label": "AMZN", "cross_corr_5d": 0.51, "return_5d": 0.95, "spillover_contribution": 0.05},
                        {"id": "XLK", "role": "SECTOR_ETF", "role_code": 1.0, "label": "XLK", "return_5d": 1.54, "spillover_contribution": -0.12},
                    ],
                    "edges": [
                        {"source": ticker, "target": "AMD", "attention_weight": 0.135},
                        {"source": ticker, "target": "AVGO", "attention_weight": 0.116},
                        {"source": ticker, "target": "QCOM", "attention_weight": 0.097},
                        {"source": ticker, "target": "INTC", "attention_weight": 0.070},
                        {"source": "TSM", "target": ticker, "attention_weight": 0.152, "lead_days": 5},
                        {"source": "ASML", "target": ticker, "attention_weight": 0.110, "lead_days": 5},
                        {"source": "MSFT", "target": ticker, "attention_weight": 0.080, "lead_days": 5},
                        {"source": "AMZN", "target": ticker, "attention_weight": 0.060, "lead_days": 5},
                        {"source": "XLK", "target": ticker, "attention_weight": 0.180},
                    ],
                    "gat_attention_entropy": 2.15,
                    "top_spillover_contributor": "TSM",
                }
            return json.dumps({
                "jsonrpc": "2.0",
                "result": graph_data,
                "id": req_id,
            })

        elif method == "get_edgar_filings":
            ticker = params.get("ticker", "SPY").upper()
            if self.edgar_provider:
                edgar_data = self.edgar_provider(ticker)
            else:
                edgar_data = {
                    "ticker": ticker,
                    "filing_type": "10-Q / 10-K",
                    "current_filing_date": "2026-10-28",
                    "prior_filing_date": "2026-07-29",
                    "acceptance_timestamp_et": "2026-10-28 16:14:22 ET (Shifted T+1)",
                    "item1a_similarity": 0.88,
                    "mda_similarity": 0.74,
                    "item1a_sentiment_drift": -0.04,
                    "mda_catalyst_score": 0.28,
                    "redlines": [
                        {
                            "section": "Item 1A Risk Factors",
                            "status": "MODIFIED",
                            "added_clauses": [
                                "Export controls and geopolitical tensions surrounding high-bandwidth AI accelerators could impact regional supply chain fluidity.",
                                "Increased reliance on specialized third-party fabrication for advanced sub-3nm nodes introduces single-source disruption liabilities.",
                            ],
                            "removed_clauses": [
                                "Legacy semiconductor packaging capacity constraints historically observed in fiscal 2024.",
                            ],
                        },
                        {
                            "section": "Item 7 MD&A",
                            "status": "MODIFIED",
                            "added_clauses": [
                                "Data Center revenue expanded by 154% year-over-year driven by compute architecture adoption across cloud hyperscalers.",
                            ],
                            "removed_clauses": [],
                        },
                    ],
                    "form4_transactions": [
                        {
                            "filing_date": "2026-10-15",
                            "insider_name": "Huang Jen Hsun",
                            "relationship": "CEO & President",
                            "transaction_code": "S",
                            "shares": 120000,
                            "price": 135.50,
                            "value": 16260000,
                            "is_10b5_1": True,
                        },
                        {
                            "filing_date": "2026-09-20",
                            "insider_name": "Stevens Mark A",
                            "relationship": "Director",
                            "transaction_code": "P",
                            "shares": 25000,
                            "price": 131.80,
                            "value": 3295000,
                            "is_10b5_1": False,
                        },
                    ],
                }
            return json.dumps({
                "jsonrpc": "2.0",
                "result": edgar_data,
                "id": req_id,
            })

        elif method == "get_news_feed":
            ticker = params.get("ticker", "SPY").upper()
            if self.news_provider:
                news_data = self.news_provider(ticker)
            else:
                news_data = [
                    {
                        "id": f"nw-{ticker}-1",
                        "ticker": ticker,
                        "headline": f"{ticker} Secures Strategic Hyperscale Cloud Infrastructure Supply Agreement",
                        "source": "Bloomberg News",
                        "published_at": "2026-11-06T14:30:00Z",
                        "finbert_score": 0.82,
                        "sentiment_label": "BULLISH",
                        "decay_half_life_days": 3.0,
                        "decayed_sentiment": 0.65,
                        "category": "EARNINGS",
                    },
                    {
                        "id": f"nw-{ticker}-2",
                        "ticker": ticker,
                        "headline": f"Tech Sector Momentum Continues as {ticker} Expands Edge AI Architecture",
                        "source": "Reuters",
                        "published_at": "2026-11-05T11:15:00Z",
                        "finbert_score": 0.64,
                        "sentiment_label": "BULLISH",
                        "decay_half_life_days": 3.0,
                        "decayed_sentiment": 0.40,
                        "category": "PRODUCT",
                    },
                    {
                        "id": f"nw-{ticker}-3",
                        "ticker": ticker,
                        "headline": f"Semiconductor Supply Chain Logistics Show Mild Short-Term Bottlenecks",
                        "source": "Dow Jones Newswires",
                        "published_at": "2026-11-04T09:45:00Z",
                        "finbert_score": -0.31,
                        "sentiment_label": "BEARISH",
                        "decay_half_life_days": 3.0,
                        "decayed_sentiment": -0.15,
                        "category": "MACRO",
                    },
                ]
            return json.dumps({
                "jsonrpc": "2.0",
                "result": news_data,
                "id": req_id,
            })

        elif method == "get_historical_prices":
            ticker = params.get("ticker", "SPY").upper()
            count = int(params.get("count", 30))
            interval = str(params.get("interval", "1d"))
            if self.historical_prices_provider:
                try:
                    prices_data = self.historical_prices_provider(ticker, count, interval)
                except TypeError:
                    prices_data = self.historical_prices_provider(ticker, count)
            else:
                now_utc = datetime.now(timezone.utc)
                d0 = now_utc.strftime("%Y-%m-%d")
                d1 = (now_utc - timedelta(days=1)).strftime("%Y-%m-%d")
                prices_data = [
                    {
                        "date": d0,
                        "open": 134.83,
                        "high": 140.27,
                        "low": 133.99,
                        "close": 134.29,
                        "vwap": 136.18,
                        "volume": 167734700,
                        "overnight_return": -1.59,
                        "intraday_return": -0.40,
                        "total_return": -1.99,
                    },
                    {
                        "date": d1,
                        "open": 138.54,
                        "high": 139.02,
                        "low": 134.71,
                        "close": 137.01,
                        "vwap": 136.91,
                        "volume": 170582600,
                        "overnight_return": -0.99,
                        "intraday_return": -1.10,
                        "total_return": -2.09,
                    },
                ]
            return json.dumps({
                "jsonrpc": "2.0",
                "result": prices_data,
                "id": req_id,
            })

        elif method == "get_financials":
            ticker = params.get("ticker", "NVDA").upper()
            pit_strict = bool(params.get("pit_strict", True))
            if self.financials_provider:
                fin_data = self.financials_provider(ticker, pit_strict)
            else:
                fin_data = {
                    "ticker": ticker,
                    "available": False,
                    "source": "UNAVAILABLE",
                    "pit_strict": pit_strict,
                    "filings": [],
                    "incomeStatement": [],
                    "balanceSheet": [],
                    "cashFlow": [],
                    "ratios": [],
                    "message": "No financials provider configured.",
                }
            return json.dumps({
                "jsonrpc": "2.0",
                "result": fin_data,
                "id": req_id,
            })

        elif method == "get_analyst_ratings":
            ticker = params.get("ticker", "SPY").upper()
            if self.analyst_ratings_provider:
                ratings_data = self.analyst_ratings_provider(ticker)
            else:
                current_p = 134.29 if ticker == "NVDA" else 176.55
                mean_t = 168.50 if ticker == "NVDA" else 205.00
                median_t = 165.00 if ticker == "NVDA" else 200.00
                high_t = 200.00 if ticker == "NVDA" else 240.00
                low_t = 135.00 if ticker == "NVDA" else 160.00
                upside = round(((mean_t - current_p) / current_p) * 100.0, 2)
                ratings_data = {
                    "ticker": ticker,
                    "current_price": current_p,
                    "target_mean": mean_t,
                    "target_median": median_t,
                    "target_high": high_t,
                    "target_low": low_t,
                    "upside_pct": upside,
                    "consensus_rating": "BUY",
                    "consensus_score": 4.46,
                    "total_analysts": 48,
                    "ratings_breakdown": {
                        "strong_buy": 28,
                        "buy": 15,
                        "hold": 4,
                        "underperform": 1,
                        "sell": 0,
                    },
                    "consensus_price_target": {
                        "mean": mean_t,
                        "median": median_t,
                        "high": high_t,
                        "low": low_t,
                        "current_price": current_p,
                        "upside_pct": upside,
                    },
                    "recommendation_distribution": {
                        "strong_buy": 28,
                        "buy": 15,
                        "hold": 4,
                        "underperform": 1,
                        "sell": 0,
                        "total_analysts": 48,
                        "consensus_score": 4.46,
                        "consensus_rating": "BUY",
                    },
                    "historical_revisions": [
                        {"period": "Current", "mean_target": mean_t, "buy_pct": 89.6},
                        {"period": "1M Ago", "mean_target": round(mean_t - 5.0, 2), "buy_pct": 87.5},
                        {"period": "2M Ago", "mean_target": round(mean_t - 12.5, 2), "buy_pct": 85.0},
                        {"period": "3M Ago", "mean_target": round(mean_t - 20.0, 2), "buy_pct": 82.5},
                    ],
                    # Convenience top-level mappings
                    "mean": mean_t,
                    "median": median_t,
                    "high": high_t,
                    "low": low_t,
                    "strong_buy": 28,
                    "buy": 15,
                    "hold": 4,
                    "underperform": 1,
                    "sell": 0,
                }
            return json.dumps({
                "jsonrpc": "2.0",
                "result": ratings_data,
                "id": req_id,
            })

        elif method == "copilot_query":
            query = params.get("query", "")
            raw_ticker = params.get("ticker")
            ticker = raw_ticker.upper() if raw_ticker and isinstance(raw_ticker, str) else None
            eff_ticker = ticker or "SPY"

            if self.copilot_query_provider:
                copilot_data = self.copilot_query_provider(query, ticker)
            else:
                q_lower = query.lower()
                # 1. Kelly / Allocation / Sizing / Conviction
                if any(k in q_lower for k in ("kelly", "size", "sizing", "allocation", "conviction")):
                    tool_routed = "kelly_sizer"
                    if self.signal_provider:
                        sig = self.signal_provider(eff_ticker)
                    else:
                        sig = {
                            "ticker": eff_ticker,
                            "action": "BUY",
                            "conviction_tier": "HIGH",
                            "unconstrained_kelly_pct": 6.40,
                            "l1_normalized_portfolio_allocation_pct": 6.40,
                            "entry_price": 134.29 if eff_ticker == "NVDA" else 176.55,
                            "dynamic_take_profit": 146.50 if eff_ticker == "NVDA" else 192.00,
                            "dynamic_stop_loss": 128.20 if eff_ticker == "NVDA" else 168.80,
                            "reward_to_risk_ratio": 2.0,
                        }
                    rec_obj = sig.get("execution_recommendation", sig)
                    action = rec_obj.get("action", "HOLD")
                    conviction = rec_obj.get("conviction_tier", "MEDIUM")
                    kelly_pct = rec_obj.get("unconstrained_kelly_pct", 0.0)
                    alloc_pct = rec_obj.get("l1_normalized_portfolio_allocation_pct", kelly_pct)
                    tp = rec_obj.get("dynamic_take_profit", 0.0)
                    sl = rec_obj.get("dynamic_stop_loss", 0.0)
                    rr = rec_obj.get("reward_to_risk_ratio", 2.0)
                    resp_text = (
                        f"QARE-MM v1.3 Sizing Recommendation for {eff_ticker}: "
                        f"Action: {action} (Conviction: {conviction}). "
                        f"Kelly Allocation: {alloc_pct:.2f}% (Unconstrained: {kelly_pct:.2f}%). "
                        f"Dynamic ATR Take-Profit: ${tp:.2f}, Stop-Loss: ${sl:.2f} (Reward/Risk: {rr:.2f}:1). "
                        f"Base-rate payoff centering active (Zero-skill prior maps strictly to 0.0% cash)."
                    )
                    routed_data = sig

                # 2. Macro / Volatility / Regime / HMM
                elif any(k in q_lower for k in ("regime", "volatility", "macro", "hmm")):
                    tool_routed = "regime_hmm"
                    if self.regime_provider:
                        reg = self.regime_provider()
                    else:
                        reg = {
                            "current_state": "LOW_VOLATILITY",
                            "state_index": 0,
                            "kappa": 0.47,
                            "filtered_probabilities": {
                                "low_volatility": 0.812,
                                "medium_volatility": 0.145,
                                "high_volatility": 0.043,
                            },
                        }
                    from src.ipc.ws_broadcaster import _sanitize_json_obj, normalize_regime_probs

                    state = reg.get("current_state", "LOW_VOLATILITY")
                    raw_k = reg.get("kappa")
                    kappa: Optional[float] = (
                        float(raw_k)
                        if isinstance(raw_k, (int, float)) and not isinstance(raw_k, bool) and math.isfinite(float(raw_k))
                        else None
                    )
                    kappa_str = f"{kappa:.2f}" if kappa is not None else "N/A"
                    state_idx = reg.get("state_index", 0)
                    clean_probs = (
                        normalize_regime_probs(reg.get("filtered_probabilities"))
                        if reg.get("available") is not False
                        else {}
                    )
                    if clean_probs:
                        p_low = clean_probs["low_volatility"]
                        p_med = clean_probs["medium_volatility"]
                        p_high = clean_probs["high_volatility"]
                        probs_text = (
                            f"Forward-filtered regime probabilities: "
                            f"Low Volatility: {p_low * 100:.1f}%, Medium Volatility: {p_med * 100:.1f}%, "
                            f"High Volatility / Turbulent: {p_high * 100:.1f}%."
                        )
                    else:
                        probs_text = "Forward-filtered regime probabilities: unavailable."
                    resp_text = (
                        f"Macro Volatility Regime Analysis: Current State is {state} (State Index: {state_idx}, "
                        f"Kelly Multiplier kappa: {kappa_str}). {probs_text} Log-space forward recursion "
                        f"strictly avoids backward Baum-Welch lookahead leaks."
                    )
                    if isinstance(reg, dict):
                        routed_data = _sanitize_json_obj({**reg, "kappa": kappa, "filtered_probabilities": clean_probs})
                    else:
                        routed_data = reg

                # 3. SEC EDGAR / Form 4 / Insider / Cluster
                elif any(k in q_lower for k in ("insider", "form 4", "cluster", "sec")):
                    tool_routed = "sec_edgar"
                    if self.edgar_provider:
                        edg = self.edgar_provider(eff_ticker)
                    else:
                        edg = {
                            "ticker": eff_ticker,
                            "item1a_similarity": 0.88,
                            "mda_similarity": 0.74,
                            "item1a_sentiment_drift": -0.04,
                            "mda_catalyst_score": 0.28,
                            "form4_transactions": [{"shares": 120000, "is_10b5_1": True}],
                        }
                    item1a_sim = edg.get("item1a_similarity", 0.88)
                    mda_cat = edg.get("mda_catalyst_score", 0.28)
                    tx_count = len(edg.get("form4_transactions", []))
                    resp_text = (
                        f"SEC EDGAR Intelligence for {eff_ticker}: Item 1A Risk Factor cosine similarity is {item1a_sim:.2f}, "
                        f"Item 7 MD&A catalyst score is {mda_cat:.2f}. Identified {tx_count} Form 4 insider transactions "
                        f"(10b5-1 plans discounted per PRD Section 4.3). All filings strictly governed by the post-16:00 ET "
                        f"Point-in-Time acceptance invariant."
                    )
                    routed_data = edg

                # 4. Peer GAT / Competitor / Supply Chain / SPLC
                elif any(k in q_lower for k in ("peer", "competitor", "supply chain", "splc")):
                    tool_routed = "peer_gat"
                    if self.peer_graph_provider:
                        pg = self.peer_graph_provider(eff_ticker)
                    else:
                        pg = {
                            "target_ticker": eff_ticker,
                            "nodes": [{"id": eff_ticker}, {"id": "AMD"}, {"id": "TSM"}],
                            "edges": [{"source": eff_ticker, "target": "AMD", "attention_weight": 0.165}],
                        }
                    nodes_cnt = len(pg.get("nodes", []))
                    edges_cnt = len(pg.get("edges", []))
                    resp_text = (
                        f"Dynamic Peer GAT Topology for {eff_ticker}: Subgraph contains {nodes_cnt} nodes and {edges_cnt} directed edges. "
                        f"Attention-weighted messages capture cross-sectional lead-lag momentum spillover from sector peers and upstream "
                        f"supply chain nodes net of sector ETF absorption."
                    )
                    routed_data = pg

                # 5. Default General Quant Insight
                else:
                    tool_routed = "general_quant"
                    routed_data = {"ticker": eff_ticker, "query": query}
                    resp_text = (
                        f"Amstal Institutional Quantitative Copilot: Invariant-enforced alpha & risk engine "
                        f"operating strictly under zero-lookahead point-in-time constraints. All microstructure features "
                        f"utilize causal warm-up burn-in and SEC filings adhere to post-16:00 ET cutoff rules. "
                        f"Query with keywords like 'kelly sizing', 'macro regime', 'insider filings', or 'peer graph' "
                        f"for specialized multi-modal analytics."
                    )

                copilot_data = {
                    "query": query,
                    "ticker": eff_ticker,
                    "tool_routed": tool_routed,
                    "answer": resp_text,
                    "response": resp_text,
                    "content": resp_text,
                    "sources": [
                        f"QARE-MM v1.3 {tool_routed.upper()} Pipeline",
                        f"SEC EDGAR PIT Lakehouse ({eff_ticker})",
                        "Forward-Filtered 3-State HMM",
                    ],
                    "suggested_commands": [
                        f"{eff_ticker} PORT <GO>",
                        f"{eff_ticker} GP <GO>",
                        "HMM <GO>",
                    ],
                    "model": "QARE-MM-v1.3-Copilot",
                    "data": routed_data,
                }

            return json.dumps({
                "jsonrpc": "2.0",
                "result": copilot_data,
                "id": req_id,
            })

        elif method == "shutdown":
            self.stop()
            return json.dumps({
                "jsonrpc": "2.0",
                "result": {"status": "SHUTDOWN_INITIATED"},
                "id": req_id,
            })

        else:
            return json.dumps({
                "jsonrpc": "2.0",
                "error": {"code": -32601, "message": f"Method not found: {method}"},
                "id": req_id,
            })

    async def handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        """Handles an incoming connection on the Unix Domain Socket."""
        while self.is_running:
            try:
                line = await reader.readline()
                if not line:
                    break
                raw_str = line.decode("utf-8").strip()
                if not raw_str:
                    continue
                response = await asyncio.to_thread(self.process_message, raw_str)
                writer.write((response + "\n").encode("utf-8"))
                await writer.drain()
            except asyncio.CancelledError:
                break
            except Exception:
                break
        try:
            writer.close()
            await writer.wait_closed()
        except Exception:
            pass

    async def start(self) -> None:
        """Starts asynchronous UDS server listening at socket_path."""
        # Clean up stale socket file if present
        if os.path.exists(self.socket_path):
            try:
                os.unlink(self.socket_path)
            except OSError:
                pass

        self.server = await asyncio.start_unix_server(
            self.handle_client,
            path=self.socket_path,
        )
        try:
            os.chmod(self.socket_path, 0o600)
        except OSError:
            pass
        self.is_running = True

    def stop(self) -> None:
        """Stops the server and cleanly unlinks the socket file."""
        self.is_running = False
        if self.server:
            self.server.close()
            self.server = None
        if os.path.exists(self.socket_path):
            try:
                os.unlink(self.socket_path)
            except OSError:
                pass
