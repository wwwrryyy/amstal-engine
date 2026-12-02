"""
Unit Tests for Local IPC Servers & Target Output Streaming Engine (QARE-MM v1.3)
Verifies:
1. Mnemonic Command Grammar RPN Parsing ([TICKER] [MARKET] <ASSET CLASS> [MNEMONIC] <GO>)
2. Unix Domain Socket JSON-RPC 2.0 Server (Heartbeat PING/PONG, execute_command, get_signal)
3. QARE-MM v1.3 Target Output API Contract Frame Schema Compliance
4. WebSocket 100ms Conflation Buffer and Payload Serialization
"""

import json
from pathlib import Path
import pytest

from src.ipc.uds_server import JsonRpcUdsServer, parse_mnemonic_command
from src.ipc.ws_broadcaster import WebSocketBroadcaster, build_qare_signal_frame


def test_mnemonic_command_parser() -> None:
    # 1. Full Bloomberg RPN syntax
    cmd1 = parse_mnemonic_command("NVDA US <EQUITY> FA <GO>")
    assert cmd1["is_valid"] is True
    assert cmd1["identifier"] == "NVDA"
    assert cmd1["market"] == "US"
    assert cmd1["asset_class"] == "EQUITY"
    assert cmd1["mnemonic"] == "FA"
    assert cmd1["has_go"] is True

    # 2. Short form ticker + mnemonic
    cmd2 = parse_mnemonic_command("CRWD PORT <GO>")
    assert cmd2["is_valid"] is True
    assert cmd2["identifier"] == "CRWD"
    assert cmd2["mnemonic"] == "PORT"
    assert cmd2["has_go"] is True

    # 3. Macro regime command
    cmd3 = parse_mnemonic_command("HMM <GO>")
    assert cmd3["is_valid"] is True
    assert cmd3["mnemonic"] == "HMM"
    assert cmd3["has_go"] is True

    # 4. Empty or invalid command
    cmd4 = parse_mnemonic_command("")
    assert cmd4["is_valid"] is False


def test_jsonrpc_uds_server_ping() -> None:
    server = JsonRpcUdsServer(socket_path="/tmp/test_amstal.sock")

    ping_req = json.dumps({
        "jsonrpc": "2.0",
        "method": "ping",
        "params": {"timestamp": 1730825600000},
        "id": "ping-1",
    })

    resp_str = server.process_message(ping_req)
    resp = json.loads(resp_str)

    assert resp["jsonrpc"] == "2.0"
    assert resp["id"] == "ping-1"
    assert resp["result"]["status"] == "PONG"
    assert resp["result"]["client_timestamp"] == 1730825600000
    assert "server_timestamp" in resp["result"]


def test_jsonrpc_uds_server_execute_command() -> None:
    server = JsonRpcUdsServer(socket_path="/tmp/test_amstal.sock")

    cmd_req = json.dumps({
        "jsonrpc": "2.0",
        "method": "execute_command",
        "params": {
            "raw_input": "AAPL US <EQUITY> GP <GO>",
            "client_timestamp": "2026-11-05T20:00:00.120Z",
        },
        "id": "cmd-42",
    })

    resp = json.loads(server.process_message(cmd_req))

    assert resp["jsonrpc"] == "2.0"
    assert resp["id"] == "cmd-42"
    assert resp["result"]["status"] == "COMMAND_PROCESSED"
    assert resp["result"]["parsed"]["identifier"] == "AAPL"
    assert resp["result"]["parsed"]["mnemonic"] == "GP"


def test_jsonrpc_uds_server_error_handling() -> None:
    server = JsonRpcUdsServer(socket_path="/tmp/test_amstal.sock")

    # 1. Parse error
    resp1 = json.loads(server.process_message("{bad_json"))
    assert resp1["error"]["code"] == -32700

    # 2. Invalid Request (missing jsonrpc version)
    resp2 = json.loads(server.process_message(json.dumps({"method": "ping"})))
    assert resp2["error"]["code"] == -32600

    # 3. Method not found
    resp3 = json.loads(server.process_message(json.dumps({
        "jsonrpc": "2.0",
        "method": "unknown_action",
        "id": "err-1",
    })))
    assert resp3["error"]["code"] == -32601


def test_qare_signal_frame_schema() -> None:
    sample_probs = {
        "low_volatility": 0.812,
        "medium_volatility": 0.145,
        "high_volatility": 0.043,
    }
    sample_breakdown = {
        "residual_momentum_20d_rank": 0.78,
        "overnight_return_rank": 0.42,
        "intraday_return_rank": 0.15,
        "amihud_illiquidity_rank": -0.31,
        "closing_power_rank": 0.65,
        "decayed_finbert_sentiment": 0.54,
        "decayed_form4_insider_cluster": 0.82,
        "decayed_pead_shock": 0.35,
        "decayed_10q_legal_risk_delta": -0.04,
        "decayed_mda_catalyst_score": 0.28,
        "peer_gat_spillover": 0.49,
        "smart_money_divergence_pos": 0.0,
        "smart_money_divergence_neg": 0.19,
    }
    frame = build_qare_signal_frame(
        ticker="CRWD",
        action="BUY",
        conviction_tier="HIGH",
        p_buy=0.635,
        p_hold=0.245,
        p_sell=0.120,
        temperature=1.34,
        unconstrained_kelly_pct=6.40,
        l1_normalized_pct=6.40,
        entry_price=312.40,
        dynamic_take_profit=334.80,
        dynamic_stop_loss=301.20,
        reward_to_risk_ratio=2.0,
        regime_probs=sample_probs,
        signal_breakdown=sample_breakdown,
    )

    # Validate PRD Section 2.4.2 Target Output API Contract
    assert frame["ticker"] == "CRWD"
    assert frame["horizon_days"] == 10
    assert frame["winning_engine"] == "LIGHTGBM_105"
    assert frame["execution_mode"] == "LONG_ONLY"

    # Data integrity audit block
    assert frame["data_integrity"]["point_in_time_shifted"] is True
    assert frame["data_integrity"]["xbrl_filed_date_verified"] is True
    assert frame["data_integrity"]["intraday_mode"] == "HOURLY_FULL"

    # Macro regime block
    assert frame["macro_regime"]["current_state"] == "LOW_VOLATILITY"
    assert frame["macro_regime"]["state_index"] == 0
    assert frame["macro_regime"]["filtered_probabilities"] == sample_probs

    # Signal breakdown block: all 13 keys from PRD Section 2.4.2
    assert len(frame["signal_breakdown"]) == 13
    assert "decayed_finbert_sentiment" in frame["signal_breakdown"]
    assert "decayed_form4_insider_cluster" in frame["signal_breakdown"]
    assert "decayed_pead_shock" in frame["signal_breakdown"]
    assert "peer_gat_spillover" in frame["signal_breakdown"]

    # Ensure build_qare_signal_frame NEVER invents fake scores or fake probs when omitted
    empty_frame = build_qare_signal_frame(ticker="CRWD", winning_engine="NONE")
    assert empty_frame["signal_breakdown"] == {}
    assert empty_frame["macro_regime"]["filtered_probabilities"] == {}
    assert empty_frame["macro_regime"]["transition_matrix"] == []
    assert empty_frame["macro_regime"]["kappa"] is None
    assert empty_frame["data_integrity"]["xbrl_filed_date_verified"] is False

    # Calibration block
    assert frame["calibration"]["temperature"] == 1.34
    cal_probs = frame["calibration"]["calibrated_probabilities"]
    assert cal_probs["outperform_buy"] == 0.635
    assert cal_probs["neutral_hold"] == 0.245
    assert cal_probs["underperform_sell"] == 0.120

    # Execution recommendation block
    exec_rec = frame["execution_recommendation"]
    assert exec_rec["action"] == "BUY"
    assert exec_rec["conviction_tier"] == "HIGH"
    assert exec_rec["unconstrained_kelly_pct"] == 6.40
    assert exec_rec["l1_normalized_portfolio_allocation_pct"] == 6.40
    assert exec_rec["entry_price"] == 312.40
    assert exec_rec["dynamic_take_profit"] == 334.80
    assert exec_rec["dynamic_stop_loss"] == 301.20
    assert exec_rec["reward_to_risk_ratio"] == 2.0
    assert exec_rec["estimated_round_trip_cost_bps"] == 15.0


def test_websocket_broadcaster_conflation() -> None:
    broadcaster = WebSocketBroadcaster(host="127.0.0.1", port=8194)

    assert broadcaster.has_pending_data() is False
    assert broadcaster.flush_conflated_frame() is None

    # Queue multiple tick updates for the same ticker (conflation)
    broadcaster.queue_tick("NVDA", {"price": 140.0, "volume": 1000})
    broadcaster.queue_tick("NVDA", {"price": 141.5, "volume": 1500})  # Overwrites price

    # Queue a signal
    sig_frame = build_qare_signal_frame("NVDA")
    broadcaster.queue_signal("NVDA", sig_frame)

    # Queue macro regime
    broadcaster.queue_regime({"current_state": "LOW_VOLATILITY", "kappa": 0.50})

    assert broadcaster.has_pending_data() is True

    # Flush 100ms conflated frame
    payload = broadcaster.flush_conflated_frame()
    assert payload is not None

    frame = json.loads(payload)
    assert frame["type"] == "CONFLATED_STREAM_FRAME"
    assert frame["ticks"]["NVDA"]["price"] == 141.5  # Conflated to latest price
    assert frame["ticks"]["NVDA"]["volume"] == 1500
    assert frame["signals"]["NVDA"]["ticker"] == "NVDA"
    assert frame["macro_regime"]["current_state"] == "LOW_VOLATILITY"

    # Subsequent flush must be empty
    assert broadcaster.has_pending_data() is False
    assert broadcaster.flush_conflated_frame() is None


def test_jsonrpc_uds_server_security_master_and_peer_graph() -> None:
    server = JsonRpcUdsServer(socket_path="/tmp/test_amstal.sock")

    # 1. get_security_master
    sm_req = json.dumps({
        "jsonrpc": "2.0",
        "method": "get_security_master",
        "params": {"ticker": "NVDA"},
        "id": "sm-1",
    })
    sm_resp = json.loads(server.process_message(sm_req))
    assert sm_resp["jsonrpc"] == "2.0"
    assert sm_resp["id"] == "sm-1"
    assert sm_resp["result"]["ticker"] == "NVDA"
    assert "gics_sector" in sm_resp["result"]
    assert "beta_market_60d" in sm_resp["result"]

    # 2. get_peer_graph
    pg_req = json.dumps({
        "jsonrpc": "2.0",
        "method": "get_peer_graph",
        "params": {"ticker": "NVDA"},
        "id": "pg-1",
    })
    pg_resp = json.loads(server.process_message(pg_req))
    assert pg_resp["jsonrpc"] == "2.0"
    assert pg_resp["id"] == "pg-1"
    assert pg_resp["result"]["target_ticker"] == "NVDA"
    assert len(pg_resp["result"]["nodes"]) == 10
    assert len(pg_resp["result"]["edges"]) >= 9
    assert pg_resp["result"]["nodes"][0]["role"] == "TARGET"


def test_jsonrpc_uds_server_edgar_news_and_historical_prices() -> None:
    server = JsonRpcUdsServer(socket_path="/tmp/test_amstal.sock")

    # 1. get_edgar_filings
    edgar_req = json.dumps({
        "jsonrpc": "2.0",
        "method": "get_edgar_filings",
        "params": {"ticker": "NVDA"},
        "id": "edgar-1",
    })
    edgar_resp = json.loads(server.process_message(edgar_req))
    assert edgar_resp["jsonrpc"] == "2.0"
    assert edgar_resp["id"] == "edgar-1"
    assert "item1a_similarity" in edgar_resp["result"]
    assert "redlines" in edgar_resp["result"]
    assert "form4_transactions" in edgar_resp["result"]
    assert len(edgar_resp["result"]["form4_transactions"]) > 0

    # 2. get_news_feed
    news_req = json.dumps({
        "jsonrpc": "2.0",
        "method": "get_news_feed",
        "params": {"ticker": "NVDA"},
        "id": "news-1",
    })
    news_resp = json.loads(server.process_message(news_req))
    assert news_resp["jsonrpc"] == "2.0"
    assert news_resp["id"] == "news-1"
    assert isinstance(news_resp["result"], list)
    assert len(news_resp["result"]) >= 2
    assert "finbert_score" in news_resp["result"][0]
    assert "decayed_sentiment" in news_resp["result"][0]

    # 3. get_historical_prices
    hp_req = json.dumps({
        "jsonrpc": "2.0",
        "method": "get_historical_prices",
        "params": {"ticker": "NVDA", "count": 20},
        "id": "hp-1",
    })
    hp_resp = json.loads(server.process_message(hp_req))
    assert hp_resp["jsonrpc"] == "2.0"
    assert hp_resp["id"] == "hp-1"
    assert isinstance(hp_resp["result"], list)
    assert "overnight_return" in hp_resp["result"][0]
    assert "intraday_return" in hp_resp["result"][0]


def test_websocket_jsonrpc_dispatch() -> None:
    class MockWebSocket:
        def __init__(self, incoming_messages: list[str]) -> None:
            self.incoming = incoming_messages
            self.sent: list[str] = []
            self._idx = 0

        async def send(self, data: str) -> None:
            self.sent.append(data)

        def __aiter__(self) -> "MockWebSocket":
            self._idx = 0
            return self

        async def __anext__(self) -> str:
            if self._idx < len(self.incoming):
                msg = self.incoming[self._idx]
                self._idx += 1
                return msg
            raise StopAsyncIteration

    async def _run_test() -> None:
        server = JsonRpcUdsServer(socket_path="/tmp/test_amstal_ws.sock")
        broadcaster = WebSocketBroadcaster(
            host="127.0.0.1",
            port=8199,
            rpc_handler=server.process_message,
        )

        ping_req = json.dumps({
            "jsonrpc": "2.0",
            "method": "ping",
            "params": {"timestamp": 12345},
            "id": "ws-rpc-ping",
        })
        cmd_req = json.dumps({
            "jsonrpc": "2.0",
            "method": "execute_command",
            "params": {"raw_input": "NVDA US <EQUITY> DES <GO>"},
            "id": "ws-rpc-cmd",
        })

        mock_ws = MockWebSocket([ping_req, cmd_req])
        await broadcaster.register_client(mock_ws)

        assert len(mock_ws.sent) == 3

        # 1. First message is connection greeting
        greeting = json.loads(mock_ws.sent[0])
        assert greeting["type"] == "CONNECTION_ESTABLISHED"
        assert greeting["port"] == 8199

        # 2 & 3. Correlate concurrent JSON-RPC responses by id
        by_id = {m["id"]: m for m in (json.loads(raw) for raw in mock_ws.sent[1:])}
        resp = by_id["ws-rpc-ping"]
        assert resp["jsonrpc"] == "2.0"
        assert resp["result"]["status"] == "PONG"
        assert resp["result"]["client_timestamp"] == 12345

        cmd_resp = by_id["ws-rpc-cmd"]
        assert cmd_resp["jsonrpc"] == "2.0"
        assert cmd_resp["result"]["status"] == "COMMAND_PROCESSED"
        assert cmd_resp["result"]["parsed"]["identifier"] == "NVDA"
        assert cmd_resp["result"]["parsed"]["mnemonic"] == "DES"

    import asyncio
    asyncio.run(_run_test())


def test_jsonrpc_uds_server_analyst_ratings_and_copilot_query() -> None:
    # 1. Default providers
    server = JsonRpcUdsServer(socket_path="/tmp/test_amstal.sock")

    # A. get_analyst_ratings (default)
    anr_req = json.dumps({
        "jsonrpc": "2.0",
        "method": "get_analyst_ratings",
        "params": {"ticker": "NVDA"},
        "id": "anr-1",
    })
    anr_resp = json.loads(server.process_message(anr_req))
    assert anr_resp["jsonrpc"] == "2.0"
    assert anr_resp["id"] == "anr-1"
    anr_res = anr_resp["result"]

    # Consensus price target
    assert "consensus_price_target" in anr_res
    cpt = anr_res["consensus_price_target"]
    assert cpt["mean"] > 0
    assert cpt["high"] >= cpt["mean"] >= cpt["low"]
    assert cpt["current_price"] > 0
    assert "upside_pct" in cpt

    # Recommendation distribution breakdown
    assert "recommendation_distribution" in anr_res
    rd = anr_res["recommendation_distribution"]
    assert rd["total_analysts"] == (
        rd["strong_buy"] + rd["buy"] + rd["hold"] + rd["underperform"] + rd["sell"]
    )
    assert 1.0 <= rd["consensus_score"] <= 5.0
    assert rd["consensus_rating"] in ("BUY", "STRONG_BUY", "HOLD", "SELL")

    # Historical revisions
    assert "historical_revisions" in anr_res
    revs = anr_res["historical_revisions"]
    assert len(revs) == 4
    assert [r["period"] for r in revs] == ["Current", "1M Ago", "2M Ago", "3M Ago"]
    assert all("mean_target" in r and "buy_pct" in r for r in revs)

    # Direct top-level accessors
    assert anr_res["mean"] == cpt["mean"]
    assert anr_res["consensus_score"] == rd["consensus_score"]

    # B. copilot_query - Deterministic Tool Routing
    # Case 1: Kelly / Sizing / Allocation
    cq_kelly = json.loads(server.process_message(json.dumps({
        "jsonrpc": "2.0",
        "method": "copilot_query",
        "params": {"query": "What is the optimal Kelly sizing and conviction for NVDA?", "ticker": "NVDA"},
        "id": "cq-1",
    })))
    assert cq_kelly["result"]["tool_routed"] == "kelly_sizer"
    assert "Kelly" in cq_kelly["result"]["response"]
    assert "Take-Profit" in cq_kelly["result"]["response"]

    # Case 2: Regime / Volatility / HMM
    cq_regime = json.loads(server.process_message(json.dumps({
        "jsonrpc": "2.0",
        "method": "copilot_query",
        "params": {"query": "Show macro volatility regime and HMM probabilities"},
        "id": "cq-2",
    })))
    assert cq_regime["result"]["tool_routed"] == "regime_hmm"
    assert "Macro Volatility Regime" in cq_regime["result"]["response"]
    assert "probabilities" in cq_regime["result"]["response"]

    # Case 3: SEC / Insider / Form 4
    cq_edgar = json.loads(server.process_message(json.dumps({
        "jsonrpc": "2.0",
        "method": "copilot_query",
        "params": {"query": "Any SEC Form 4 insider cluster transactions?", "ticker": "NVDA"},
        "id": "cq-3",
    })))
    assert cq_edgar["result"]["tool_routed"] == "sec_edgar"
    assert "Item 1A" in cq_edgar["result"]["response"]
    assert "Form 4" in cq_edgar["result"]["response"]

    # Case 4: Peer / Competitor / SPLC
    cq_peer = json.loads(server.process_message(json.dumps({
        "jsonrpc": "2.0",
        "method": "copilot_query",
        "params": {"query": "Analyze competitor peer graph and supply chain spillover", "ticker": "NVDA"},
        "id": "cq-4",
    })))
    assert cq_peer["result"]["tool_routed"] == "peer_gat"
    assert "Peer GAT" in cq_peer["result"]["response"]
    assert "edges" in cq_peer["result"]["response"]

    # Case 5: Default General Quant
    cq_default = json.loads(server.process_message(json.dumps({
        "jsonrpc": "2.0",
        "method": "copilot_query",
        "params": {"query": "Tell me about model methodology"},
        "id": "cq-5",
    })))
    assert cq_default["result"]["tool_routed"] == "general_quant"
    assert "zero-lookahead" in cq_default["result"]["response"]

    # 2. Custom Providers Verification
    custom_server = JsonRpcUdsServer(
        socket_path="/tmp/test_custom_amstal.sock",
        analyst_ratings_provider=lambda t: {
            "ticker": t,
            "mean": 200.0,
            "consensus_rating": "STRONG_BUY",
            "custom": True,
        },
        copilot_query_provider=lambda q, t: {
            "query": q,
            "ticker": t,
            "tool_routed": "custom_llm",
            "response": f"Custom copilot answer for {t}: {q}",
            "custom": True,
        },
    )

    custom_anr = json.loads(custom_server.process_message(json.dumps({
        "jsonrpc": "2.0",
        "method": "get_analyst_ratings",
        "params": {"ticker": "CRWD"},
        "id": "c-anr",
    })))
    assert custom_anr["result"]["custom"] is True
    assert custom_anr["result"]["mean"] == 200.0

    custom_cq = json.loads(custom_server.process_message(json.dumps({
        "jsonrpc": "2.0",
        "method": "copilot_query",
        "params": {"query": "custom prompt", "ticker": "CRWD"},
        "id": "c-cq",
    })))
    assert custom_cq["result"]["custom"] is True
    assert custom_cq["result"]["tool_routed"] == "custom_llm"


def test_negative_b_lower_barrier_orientation_and_live_providers(tmp_path: Path) -> None:
    """
    Regression test for BUG-8, BUG-4, BUG-5, BUG-6, BUG-11, BUG-15, BUG-16:
    Verifies that negative b_lower still produces dynamic_stop_loss < entry_price < dynamic_take_profit
    and positive reward_to_risk_ratio, and that LiveInferenceProvider produces valid calibrated
    posteriors, transition_matrix, kappa, and percentage historical returns.
    """
    import numpy as np
    import pandas as pd
    from src.risk.kelly_engine import MultiOutcomeKellySizer
    from src.risk.calibration import TemperatureScaler
    from src.ipc.live_providers import LiveInferenceProvider

    sizer = MultiOutcomeKellySizer()
    rec = sizer.compute_recommendation(
        p_buy=0.65,
        p_hold=0.25,
        p_sell=0.10,
        b_upper=0.04,
        b_lower=-0.02,
        entry_price=137.13,
        kappa=0.80,
        execution_mode="LONG_ONLY",
    )
    assert rec.dynamic_stop_loss < rec.entry_price < rec.dynamic_take_profit
    assert rec.reward_to_risk_ratio == pytest.approx(2.0, rel=1e-3)

    # Self-contained offline calibration verification independent of bundled lakehouse state
    lh_det = tmp_path / "lh_det"
    wt_det = tmp_path / "wt_det"
    wt_det.mkdir(parents=True, exist_ok=True)
    prov_det = LiveInferenceProvider(lakehouse_dir=lh_det, weights_dir=wt_det, enable_live_fetch=False)
    idx_det = pd.bdate_range(end="2025-11-28", periods=160)
    rng_det = np.random.default_rng(17)
    r_spy_det = rng_det.normal(0.0004, 0.01, size=160)
    r_nvda_det = 1.3 * r_spy_det + rng_det.normal(0.0003, 0.008, size=160)
    c_spy_det = 400.0 * np.exp(np.cumsum(r_spy_det))
    c_nvda_det = 120.0 * np.exp(np.cumsum(r_nvda_det))
    obs_det_ms = int(pd.Timestamp("2025-11-28 13:00:00", tz="America/New_York").timestamp() * 1000)
    for sym_d, c_arr in (("SPY", c_spy_det), ("NVDA", c_nvda_det)):
        df_d = pd.DataFrame(
            {"open": c_arr * 0.995, "high": c_arr * 1.01, "low": c_arr * 0.99, "close": c_arr, "volume": np.full(160, 1_500_000.0)},
            index=idx_det,
        )
        df_d.index.name = "timestamp"
        df_d.attrs = {"observation_timestamp_ms": obs_det_ms, "obs_bar_date": "2025-11-28"}
        prov_det.market_loader.save_ticker_daily(sym_d, df_d)
    sc_det = TemperatureScaler()
    sc_det.temperature_ = 1.25
    prov_det.temp_scaler = sc_det
    prov_det.lgbm_backbone = type("DetLGBM", (), {"predict_proba": lambda self, x: np.tile([0.58, 0.27, 0.15], (len(x), 1))})()
    prov_det.regime_hmm = object()
    prov_det._class_priors = (0.33, 0.34, 0.33)
    sig_det = prov_det.get_signal("NVDA", regime={"current_state": "LOW_VOLATILITY", "state_index": 0, "kappa": 0.45})
    assert "UNREADY" not in sig_det["execution_mode"]
    assert sig_det["winning_engine"] != "NONE"
    cal_det = sig_det["calibration"]["calibrated_probabilities"]
    raw_det = np.array([0.58, 0.27, 0.15], dtype=np.float64)
    scaled_exp = np.power(raw_det, 1.0 / 1.25)
    scaled_exp /= float(np.sum(scaled_exp))
    assert cal_det["outperform_buy"] == pytest.approx(round(float(scaled_exp[0]), 3), abs=1e-3)
    assert cal_det["neutral_hold"] == pytest.approx(round(float(scaled_exp[1]), 3), abs=1e-3)
    assert cal_det["underperform_sell"] == pytest.approx(round(float(scaled_exp[2]), 3), abs=1e-3)
    assert cal_det["outperform_buy"] != pytest.approx(0.58, abs=0.01)
    assert pytest.approx(cal_det["outperform_buy"] + cal_det["neutral_hold"] + cal_det["underperform_sell"], abs=0.01) == 1.0
    rec_det = sig_det["execution_recommendation"]
    assert rec_det["dynamic_stop_loss"] < rec_det["entry_price"] < rec_det["dynamic_take_profit"]
    assert rec_det["reward_to_risk_ratio"] > 0

    # Isolated analyst-ratings checks inside tmp_path (independent of default lakehouse yf_meta cache)
    anr_missing = prov_det.get_analyst_ratings("NVDA")
    assert anr_missing["available"] is False
    assert anr_missing["target_mean"] is None
    assert anr_missing["total_analysts"] == 0
    assert anr_missing["source"] == "UNAVAILABLE"

    import json as _json
    import os as _os
    import time as _time
    stale_meta_p = lh_det / "raw" / "yf_meta" / "NVDA.json"
    stale_meta_p.parent.mkdir(parents=True, exist_ok=True)
    stale_meta_p.write_text(
        _json.dumps({
            "fetched_at": "2025-11-01T12:00:00Z",
            "info": {"targetMeanPrice": 185.0, "numberOfAnalystOpinions": 14},
            "rec_trend": [{"period": "0m", "strong_buy": 10, "buy": 4, "hold": 0, "underperform": 0, "sell": 0}],
        }),
        encoding="utf-8",
    )
    old_meta_epoch = _time.time() - 86400 * 5
    _os.utime(stale_meta_p, (old_meta_epoch, old_meta_epoch))
    with prov_det._lock:
        prov_det._ratings_cache.clear()
    anr_stale = prov_det.get_analyst_ratings("NVDA")
    assert anr_stale["available"] is True
    assert anr_stale["source"] == "YFINANCE_CACHED_STALE"
    assert anr_stale["target_mean"] == pytest.approx(185.0, abs=0.01)
    assert anr_stale["total_analysts"] == 14

    # Isolated offline security master without cached yf_meta uses bundled Boeing Co. fallback cleanly
    ba_sm_iso = prov_det.get_security_master("BA")
    assert ba_sm_iso["company_name"] == "Boeing Co."
    assert ba_sm_iso["gics_sector"] == "Industrials"


def test_live_provider_bundled_artifacts_ready() -> None:
    from src.ipc.live_providers import LiveInferenceProvider

    provider = LiveInferenceProvider()
    required = (
        provider.weights_dir / "manifest.json",
        provider.weights_dir / "regime_hmm.pkl",
        provider.weights_dir / "lightgbm_backbone.pkl",
        provider.weights_dir / "temperature_scaler.pkl",
        provider.market_loader.daily_dir / "SPY.parquet",
        provider.market_loader.daily_dir / "NVDA.parquet",
        provider.market_loader.daily_dir / "BA.parquet",
    )
    if not all(p.exists() for p in required):
        pytest.skip("Bundled model weights and lakehouse parquet partitions not present")

    assert provider.is_ready()
    mr = provider.get_macro_regime()
    assert "transition_matrix" in mr
    fp = mr["filtered_probabilities"]
    expected_kappa = round(
        0.50 * fp["low_volatility"] + 0.35 * fp["medium_volatility"] + 0.25 * fp["high_volatility"],
        2,
    )
    assert mr["kappa"] == expected_kappa

    import pandas as pd

    sig = provider.get_signal("NVDA")
    spy_d = provider._load_disk_daily("SPY")
    nvda_d = provider._load_disk_daily("NVDA")
    min_hist = provider.micro_extractor.lookback_window + 1
    nv_aligned = False
    nv_short_len = nvda_d is None or len(nvda_d) < min_hist
    nv_overlap_short = True
    if spy_d is not None and nvda_d is not None and len(spy_d) > 0 and len(nvda_d) > 0:
        common_nv = nvda_d.index.intersection(spy_d.index)
        nv_overlap_short = len(common_nv) < min_hist
        nv_obs_ms, nv_comp, _ = provider._daily_bar_status_ms(nvda_d)
        spy_check_d = spy_d
        if (
            len(common_nv) > 0
            and pd.Timestamp(common_nv[-1]).normalize() < pd.Timestamp(spy_d.index[-1]).normalize()
        ):
            spy_check_d = provider._slice_aligned_frame(
                spy_d,
                common_nv[-provider._TAIL_WARMUP_BARS:],
            )
        spy_obs_ms, spy_comp, _ = provider._daily_bar_status_ms(spy_check_d)
        nv_attrs = getattr(nvda_d, "attrs", {}) or {}
        spy_attrs = getattr(spy_check_d, "attrs", {}) or {}
        nv_mtime = nv_attrs.get("disk_mtime_ms")
        spy_mtime = spy_attrs.get("disk_mtime_ms")
        spy_not_sliced = pd.Timestamp(spy_check_d.index[-1]).normalize() == pd.Timestamp(spy_d.index[-1]).normalize()
        ts_ok = nv_obs_ms is not None and spy_obs_ms is not None and spy_obs_ms <= nv_obs_ms
        offline_ok = bool(
            spy_not_sliced
            and not provider.enable_live_fetch
            and not nv_comp
            and not spy_comp
            and nv_obs_ms is None
            and spy_obs_ms is None
            and not nv_attrs.get("_bar_unsettled")
            and not spy_attrs.get("_bar_unsettled")
            and isinstance(nv_mtime, (int, float))
            and isinstance(spy_mtime, (int, float))
            and spy_mtime <= nv_mtime
        )
        nv_aligned = bool(
            not nv_short_len
            and not nv_overlap_short
            and pd.Timestamp(common_nv[-1]).normalize() == pd.Timestamp(nvda_d.index[-1]).normalize()
            and (ts_ok or offline_ok)
        )
    if nv_aligned:
        assert "UNREADY" not in sig["execution_mode"]
        assert sig["winning_engine"] != "NONE"
        cal = sig["calibration"]["calibrated_probabilities"]
        assert 0.0 <= cal["outperform_buy"] <= 1.0
        assert 0.0 <= cal["neutral_hold"] <= 1.0
        assert 0.0 <= cal["underperform_sell"] <= 1.0
        assert pytest.approx(cal["outperform_buy"] + cal["neutral_hold"] + cal["underperform_sell"], abs=0.01) == 1.0
        s_rec = sig["execution_recommendation"]
        assert s_rec["dynamic_stop_loss"] < s_rec["entry_price"] < s_rec["dynamic_take_profit"]
        assert s_rec["reward_to_risk_ratio"] > 0
    else:
        assert sig["execution_mode"] == "UNREADY"
        expected_mod = (
            "MODEL_WEIGHTS_OR_HISTORY_MISSING"
            if nv_short_len
            else "BENCHMARK_OBSERVATIONS_UNALIGNED"
        )
        assert expected_mod in sig["data_integrity"]["missing_modalities"]

    hp = provider.get_historical_prices("NVDA", count=10)
    assert len(hp) == 10
    assert "vwap" in hp[0]

    # Verify BA resolves from lakehouse with current BA pricing and 52w range
    ba_df = provider.market_loader.load_ticker_daily("BA")
    assert ba_df is not None and len(ba_df) >= 20
    ba_close = float(ba_df["close"].iloc[-1])
    ba_window = ba_df.tail(252)
    ba_high_52w = float(ba_window["high"].max())
    ba_low_52w = float(ba_window["low"].min())

    ba_sig = provider.get_signal("BA")
    ba_rec = ba_sig["execution_recommendation"]
    assert ba_rec["entry_price"] == pytest.approx(ba_close, abs=0.5)
    if "UNREADY" not in ba_sig["execution_mode"] and ba_sig["winning_engine"] != "NONE":
        assert ba_rec["dynamic_stop_loss"] < ba_rec["entry_price"] < ba_rec["dynamic_take_profit"]
    else:
        assert ba_rec["l1_normalized_portfolio_allocation_pct"] == 0.0

    ba_sm = provider.get_security_master("BA")
    ba_meta = provider.fundamentals_client.get_yf_meta("BA", enable_live_fetch=False) or {}
    ba_meta_info = ba_meta.get("info") if isinstance(ba_meta, dict) else {}
    expected_ba_name = (
        (ba_meta_info.get("longName") or ba_meta_info.get("shortName"))
        if isinstance(ba_meta_info, dict)
        else None
    ) or "Boeing Co."
    assert ba_sm["company_name"] == expected_ba_name
    assert ba_sm["gics_sector"] == "Industrials"
    assert ba_sm["high_52w"] == pytest.approx(ba_high_52w, abs=0.5)
    assert ba_sm["low_52w"] == pytest.approx(ba_low_52w, abs=0.5)

    ba_anr = provider.get_analyst_ratings("BA")
    assert isinstance(ba_anr["available"], bool)
    assert ba_anr["total_analysts"] >= 0
    expected_avail = bool(
        ba_anr["target_mean"] is not None
        and ba_anr["target_mean"] > 0
        and ba_anr["total_analysts"] > 0
    )
    assert ba_anr["available"] == expected_avail
    if not ba_anr["available"]:
        assert ba_anr["current_price"] > 0.0


def test_parse_mnemonic_command_standalone_and_extra_tokens() -> None:
    standalone = parse_mnemonic_command("HMM <GO>")
    assert standalone["identifier"] == ""
    assert standalone["mnemonic"] == "HMM"

    three_tok = parse_mnemonic_command("NVDA FA 1D <GO>")
    assert three_tok["identifier"] == "NVDA"
    assert three_tok["mnemonic"] == "FA"
    assert three_tok["parameters"]["args"] == ["1D"]

    four_tok = parse_mnemonic_command("AAPL US GP 1W <GO>")
    assert four_tok["identifier"] == "AAPL"
    assert four_tok["market"] == "US"
    assert four_tok["mnemonic"] == "GP"
    assert four_tok["parameters"]["args"] == ["1W"]


def test_jsonrpc_uds_server_tick_and_interval_forwarding() -> None:
    seen_calls: list[tuple[str, int, str]] = []

    def tick_fn(ticker: str) -> dict:
        return {
            "ticker": ticker,
            "price": 123.45,
            "change": 1.25,
            "change_pct": 1.02,
            "volume": 9000,
            "date": "2026-11-13",
            "timestamp_ms": 1794570000000,
        }

    def hist_fn_3arg(ticker: str, count: int, interval: str = "1d") -> list[dict]:
        seen_calls.append((ticker, count, interval))
        return [{"date": "2026-11-13 10:00", "open": 100.0, "high": 101.0, "low": 99.5, "close": 100.5, "volume": 1000}]

    def hist_fn_2arg(ticker: str, count: int) -> list[dict]:
        seen_calls.append((ticker, count, "legacy-2arg"))
        return [{"date": "2026-11-13", "open": 100.0, "high": 101.0, "low": 99.5, "close": 100.5, "volume": 1000}]

    srv = JsonRpcUdsServer(
        socket_path="/tmp/test_tick_amstal.sock",
        tick_provider=tick_fn,
        historical_prices_provider=hist_fn_3arg,
    )

    tick_resp = json.loads(srv.process_message(json.dumps({
        "jsonrpc": "2.0",
        "method": "get_tick",
        "params": {"ticker": "nvda"},
        "id": "t1",
    })))
    assert tick_resp["result"]["ticker"] == "NVDA"
    assert tick_resp["result"]["price"] == 123.45
    assert tick_resp["result"]["date"] == "2026-11-13"

    hist_resp = json.loads(srv.process_message(json.dumps({
        "jsonrpc": "2.0",
        "method": "get_historical_prices",
        "params": {"ticker": "NVDA", "count": 50, "interval": "1h"},
        "id": "h1",
    })))
    assert isinstance(hist_resp["result"], list)
    assert len(hist_resp["result"]) == 1
    assert hist_resp["result"][0]["date"] == "2026-11-13 10:00"
    assert seen_calls[-1] == ("NVDA", 50, "1h")

    srv_legacy = JsonRpcUdsServer(
        socket_path="/tmp/test_tick_legacy.sock",
        historical_prices_provider=hist_fn_2arg,
    )
    legacy_resp = json.loads(srv_legacy.process_message(json.dumps({
        "jsonrpc": "2.0",
        "method": "get_historical_prices",
        "params": {"ticker": "AAPL", "count": 15, "interval": "4h"},
        "id": "h2",
    })))
    assert isinstance(legacy_resp["result"], list)
    assert len(legacy_resp["result"]) == 1
    assert seen_calls[-1] == ("AAPL", 15, "legacy-2arg")


def test_live_provider_new_rpcs_offline(tmp_path: Path) -> None:
    from src.data.fundamentals_client import FundamentalsClient
    from src.ipc.live_providers import LiveInferenceProvider

    provider = LiveInferenceProvider()
    provider.fundamentals_client = FundamentalsClient(lakehouse_dir=tmp_path)

    quote = provider.get_latest_quote("NVDA")
    assert quote["ticker"] == "NVDA"
    assert quote["price"] > 0
    assert isinstance(quote["date"], str) and len(quote["date"]) >= 10
    assert quote["timestamp_ms"] > 0

    hp_1h = provider.get_historical_prices("NVDA", count=10, interval="1h")
    assert len(hp_1h) == 10
    assert "vwap" in hp_1h[0]

    graph = provider.get_peer_graph("NVDA")
    assert graph["target_ticker"] == "NVDA"
    assert len(graph["nodes"]) >= 3
    assert len(graph["edges"]) >= 2

    filings = provider.get_edgar_filings("NVDA")
    assert filings["ticker"] == "NVDA"
    assert filings["available"] is False
    assert len(filings["redlines"]) >= 1
    assert filings["form4_transactions"] == []

    news = provider.get_news_feed("NVDA")
    assert news == []

    fin = provider.get_financials("NVDA", pit_strict=True)
    assert fin["ticker"] == "NVDA"
    assert fin["available"] is False

    copilot = provider.query_copilot("Summarize current risk and conviction for NVDA", ticker="NVDA")
    assert "response" in copilot and "NVDA" in copilot["response"]

    # Test get_financials JSON-RPC routing on UDS server
    fin_server = JsonRpcUdsServer(
        socket_path="/tmp/test_fin_amstal.sock",
        financials_provider=lambda sym, pit: {
            "ticker": sym,
            "available": True,
            "pit_strict": pit,
            "filings": [{"period": "FY2025"}],
            "incomeStatement": [],
            "balanceSheet": [],
            "cashFlow": [],
            "ratios": [],
        },
    )
    fin_resp = json.loads(fin_server.process_message(json.dumps({
        "jsonrpc": "2.0",
        "method": "get_financials",
        "params": {"ticker": "NVDA", "pit_strict": False},
        "id": "fin-1",
    })))
    assert fin_resp["result"]["ticker"] == "NVDA"
    assert fin_resp["result"]["pit_strict"] is False
    assert fin_resp["result"]["available"] is True


def test_fundamentals_client_xbrl_pit_vs_restated(tmp_path: Path) -> None:
    from src.data.fundamentals_client import FundamentalsClient

    client = FundamentalsClient(lakehouse_dir=tmp_path)
    cik = "0001045810"
    client._write_json_cache(
        f"edgar_submissions/CIK{cik}.json",
        {
            "cik": cik,
            "recent": {
                "form": ["10-K", "10-K"],
                "filingDate": ["2025-02-26", "2024-02-21"],
                "reportDate": ["2025-01-26", "2024-01-28"],
                "accessionNumber": ["0001045810-25-000010", "0001045810-24-000010"],
                "primaryDocument": ["nvda2025.htm", "nvda2024.htm"],
            },
        },
    )
    client._write_json_cache(
        f"edgar_facts/CIK{cik}.json",
        {
            "cik": cik,
            "entityName": "NVIDIA CORP",
            "us_gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "start": "2023-01-30", "end": "2024-01-28", "filed": "2024-02-21", "accn": "0001045810-24-000010", "val": 60922000000},
                            {"form": "10-K", "start": "2023-01-30", "end": "2024-01-28", "filed": "2025-02-26", "accn": "0001045810-25-000010", "val": 61200000000},
                            {"form": "10-K", "start": "2024-01-29", "end": "2025-01-26", "filed": "2025-02-26", "accn": "0001045810-25-000010", "val": 130497000000},
                        ]
                    }
                },
                "NetIncomeLoss": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "start": "2023-01-30", "end": "2024-01-28", "filed": "2024-02-21", "accn": "0001045810-24-000010", "val": 29760000000},
                            {"form": "10-K", "start": "2024-01-29", "end": "2025-01-26", "filed": "2025-02-26", "accn": "0001045810-25-000010", "val": 72880000000},
                        ]
                    }
                },
            },
        },
    )

    pit = client.build_financials_payload("NVDA", known_cik=cik, pit_strict=True, enable_live_fetch=False)
    rest = client.build_financials_payload("NVDA", known_cik=cik, pit_strict=False, enable_live_fetch=False)

    assert pit["available"] is True
    rev_pit = next(r for r in pit["incomeStatement"] if r["tag"] == "Revenues")["values"]
    rev_rest = next(r for r in rest["incomeStatement"] if r["tag"] == "Revenues")["values"]
    assert rev_pit["FY2024"] == 60922.0
    assert rev_rest["FY2024"] == 61200.0
    assert rev_pit["FY2025"] == 130497.0
    f24 = next(f for f in pit["filings"] if f["period"] == "FY2024")
    assert f24["is_restated"] is True


def test_missing_signal_has_no_fabricated_factors_and_ny_market_hours() -> None:
    import datetime
    from src.ipc.live_providers import LiveInferenceProvider
    from src.main import is_us_equity_market_open

    provider = LiveInferenceProvider()
    missing_sig = provider.get_signal("ZZZZ")
    assert missing_sig["winning_engine"] == "NONE"
    assert missing_sig["execution_mode"] == "UNREADY"
    assert missing_sig["signal_breakdown"] == {}
    assert missing_sig["data_integrity"]["intraday_mode"] == "UNAVAILABLE"
    assert missing_sig["data_integrity"]["xbrl_filed_date_verified"] is False
    assert "PRICE_HISTORY_UNAVAILABLE" in missing_sig["data_integrity"]["missing_modalities"]
    assert missing_sig["execution_recommendation"]["entry_price"] == 0.0

    # Summer EDT (UTC-4): 13:35 UTC is 09:35 EDT (open); 20:05 UTC is 16:05 EDT (closed)
    assert is_us_equity_market_open(datetime.datetime(2026, 7, 15, 13, 35, tzinfo=datetime.timezone.utc)) is True
    assert is_us_equity_market_open(datetime.datetime(2026, 7, 15, 20, 5, tzinfo=datetime.timezone.utc)) is False
    # Winter EST (UTC-5): 13:45 UTC is 08:45 EST (closed); 20:45 UTC is 15:45 EST (open)
    assert is_us_equity_market_open(datetime.datetime(2026, 11, 12, 13, 45, tzinfo=datetime.timezone.utc)) is False
    assert is_us_equity_market_open(datetime.datetime(2026, 11, 12, 20, 45, tzinfo=datetime.timezone.utc)) is True
    # Weekend Saturday (closed)
    assert is_us_equity_market_open(datetime.datetime(2026, 11, 14, 16, 0, tzinfo=datetime.timezone.utc)) is False


def test_single_flight_dedup_and_swr_historical_prices(tmp_path: Path, monkeypatch) -> None:
    import asyncio
    from concurrent.futures import ThreadPoolExecutor
    import threading
    import time
    import pandas as pd
    from src.ipc.live_providers import LiveInferenceProvider
    from src.ipc.ws_broadcaster import WebSocketBroadcaster

    prov = LiveInferenceProvider(lakehouse_dir=tmp_path, enable_live_fetch=True)
    idx = pd.bdate_range(end="2025-11-10", periods=10, name="timestamp")
    df_stale = pd.DataFrame(
        {
            "open": [100.0 + i for i in range(10)],
            "high": [101.0 + i for i in range(10)],
            "low": [99.0 + i for i in range(10)],
            "close": [100.5 + i for i in range(10)],
            "volume": [100_000 for _ in range(10)],
            "vwap": [100.2 + i for i in range(10)],
        },
        index=idx,
    )
    prov.market_loader.save_ticker_daily("SFLY", df_stale)
    monkeypatch.setattr(prov.market_loader, "_latest_expected_trading_date", lambda: pd.Timestamp("2025-11-14"))

    # 1. prefer_cached=True returns disk bars immediately with zero blocking network I/O and invokes on_stale once
    monkeypatch.setattr(
        prov.market_loader,
        "refresh_ticker_daily",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("refresh_ticker_daily should not run synchronously")),
    )
    monkeypatch.setattr(
        prov.market_loader,
        "fetch_live_quote",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("fetch_live_quote should not run synchronously")),
    )
    stale_calls: list[tuple[str, str]] = []
    swr_rows = prov.get_historical_prices(
        "SFLY",
        count=5,
        interval="1d",
        prefer_cached=True,
        on_stale=lambda s, iv: stale_calls.append((s, iv)),
    )
    assert len(swr_rows) == 5
    assert swr_rows[0]["date"] == "2025-11-10"
    assert stale_calls == [("SFLY", "1d")]

    # 2. Single-flight deduplication ensures concurrent threads share one daily/quote/intraday fetch
    quote_calls = 0
    refresh_calls = 0
    intraday_calls = 0
    count_lock = threading.Lock()
    quote_barrier = threading.Event()

    def slow_quote(sym: str):
        nonlocal quote_calls
        with count_lock:
            quote_calls += 1
        quote_barrier.wait(timeout=0.08)
        return {
            "ticker": sym,
            "price": 115.25,
            "open": 114.0,
            "high": 116.0,
            "low": 113.5,
            "volume": 250_000,
            "date": "2025-11-10",
            "timestamp_ms": int(pd.Timestamp("2025-11-10 15:00:00", tz="America/New_York").timestamp() * 1000),
            "observation_timestamp_ms": int(pd.Timestamp("2025-11-10 15:00:00", tz="America/New_York").timestamp() * 1000),
        }

    def slow_daily(sym: str, **kw):
        nonlocal refresh_calls
        with count_lock:
            refresh_calls += 1
        time.sleep(0.04)
        idx_new = pd.bdate_range(end="2025-11-14", periods=14, name="timestamp")
        df_fresh = pd.DataFrame(
            {
                "open": [100.0 + i for i in range(14)],
                "high": [101.0 + i for i in range(14)],
                "low": [99.0 + i for i in range(14)],
                "close": [100.5 + i for i in range(14)],
                "volume": [100_000 for _ in range(14)],
                "vwap": [100.2 + i for i in range(14)],
            },
            index=idx_new,
        )
        prov.market_loader.save_ticker_daily(sym, df_fresh)
        out = df_fresh.copy()
        out.attrs["_refresh_wrote"] = True
        out.attrs["_target_row_replaced"] = True
        return out

    def slow_intraday(sym: str, interval: str = "1h", count: int = 10):
        nonlocal intraday_calls
        with count_lock:
            intraday_calls += 1
        time.sleep(0.04)
        return [{"date": 1762800000, "open": 110.0, "high": 111.0, "low": 109.0, "close": 110.5, "volume": 5000}]

    monkeypatch.setattr(prov.market_loader, "fetch_live_quote", slow_quote)
    monkeypatch.setattr(prov.market_loader, "refresh_ticker_daily", slow_daily)
    monkeypatch.setattr(prov.market_loader, "fetch_intraday_bars", slow_intraday)

    with ThreadPoolExecutor(max_workers=5) as pool:
        q_futs = [pool.submit(prov._fetch_live_quote_cached, "SFLY") for _ in range(5)]
        d_futs = [pool.submit(prov._maybe_refresh_daily, "SFLY") for _ in range(5)]
        ih_futs = [pool.submit(prov.get_historical_prices, "SFLY", 1, "1h") for _ in range(5)]
        quote_results = [f.result() for f in q_futs]
        for f in d_futs:
            f.result()
        ih_results = [f.result() for f in ih_futs]

    assert quote_calls == 1
    assert refresh_calls == 1
    assert intraday_calls == 1
    assert all(r is not None and r["price"] == 115.25 for r in quote_results)
    assert all(len(r) == 1 for r in ih_results)

    # 3. get_latest_quote skips _maybe_refresh_daily when live quote succeeds
    monkeypatch.setattr(
        prov,
        "_maybe_refresh_daily",
        lambda sym: (_ for _ in ()).throw(AssertionError("get_latest_quote should not block on daily refresh")),
    )
    q_fast = prov.get_latest_quote("SFLY")
    assert q_fast["price"] == 115.25

    # 4. WebSocketBroadcaster candle_refreshes conflation & fast-lane dispatch
    bc = WebSocketBroadcaster()
    bc.queue_candle_refresh("ba", "1D")
    bc.queue_candle_refresh("BA", "1h")
    assert bc.has_pending_data() is True
    flushed = json.loads(bc.flush_conflated_frame() or "{}")
    assert flushed["candle_refreshes"] == {"BA": ["1d", "1h"]}
    assert bc.has_pending_data() is False

    async def _verify_fast_lane() -> None:
        gate = threading.Event()
        slow_entered = threading.Event()
        methods_seen: list[str] = []

        def rpc_fn(raw: str) -> str:
            req = json.loads(raw)
            m = req["method"]
            methods_seen.append(m)
            if m == "get_signal":
                slow_entered.set()
                gate.wait(timeout=10.0)
            return json.dumps({"jsonrpc": "2.0", "result": {"ok": True}, "id": req["id"]})

        class _WS:
            def __init__(self) -> None:
                self.sent: list[str] = []

            async def send(self, data: str) -> None:
                self.sent.append(data)

        fast_bc = WebSocketBroadcaster(rpc_handler=rpc_fn)
        fast_bc._rpc_semaphore = asyncio.Semaphore(1)
        fast_bc._history_rpc_semaphore = asyncio.Semaphore(1)
        fast_ws = _WS()
        slow_task = asyncio.create_task(
            fast_bc._dispatch_client_rpc(
                fast_ws,
                json.dumps({"jsonrpc": "2.0", "method": "get_signal", "params": {"ticker": "NVDA"}, "id": 1}),
            )
        )
        try:
            entered = await asyncio.to_thread(slow_entered.wait, 2.0)
            assert entered is True
            # Separate history lane completes even while slow signal semaphore is saturated
            await asyncio.wait_for(
                fast_bc._dispatch_client_rpc(
                    fast_ws,
                    json.dumps({"jsonrpc": "2.0", "method": "get_historical_prices", "params": {"ticker": "BA"}, "id": 2}),
                ),
                timeout=1.5,
            )
            # Fast control lane (ping / execute_command) also completes independently
            await asyncio.wait_for(
                fast_bc._dispatch_client_rpc(
                    fast_ws,
                    json.dumps({"jsonrpc": "2.0", "method": "execute_command", "params": {"raw_input": "BA GP"}, "id": 3}),
                ),
                timeout=1.5,
            )
            parsed_msgs = [json.loads(s) for s in fast_ws.sent]
            by_id = {m["id"]: m for m in parsed_msgs}
            assert by_id.get(2, {}).get("result") == {"ok": True}
            assert by_id.get(3, {}).get("result") == {"ok": True}
            assert 1 not in by_id
        finally:
            gate.set()
            await slow_task
        final_by_id = {json.loads(s)["id"]: json.loads(s) for s in fast_ws.sent}
        assert final_by_id.get(1, {}).get("result") == {"ok": True}

    asyncio.run(_verify_fast_lane())

    # 5. Daemon SWR path returns disk bars immediately and drains background queue on stop_async
    from src.main import AmstalEngineDaemon

    prov_swr = LiveInferenceProvider(lakehouse_dir=tmp_path / "swr_lh", enable_live_fetch=True)
    daemon = AmstalEngineDaemon(socket_path=str(tmp_path / "swr_daemon.sock"), ws_port=0)
    daemon.live_provider = prov_swr
    prov_swr._on_daily_bars_updated = daemon._notify_daily_bars_updated
    daemon.uds_server.signal_provider = prov_swr.get_signal
    daemon.uds_server.tick_provider = prov_swr.get_latest_quote
    daemon.uds_server.historical_prices_provider = daemon._serve_historical_prices_swr
    prov_swr.market_loader.save_ticker_daily("SWRD", df_stale)
    monkeypatch.setattr(prov_swr.market_loader, "_latest_expected_trading_date", lambda: pd.Timestamp("2025-11-14"))

    updated_flag = {"ran": False}

    def bg_daily_update(sym: str, **kw):
        updated_flag["ran"] = True
        idx_new = pd.bdate_range(end="2025-11-14", periods=14, name="timestamp")
        df_fresh = pd.DataFrame(
            {
                "open": [100.0 + i for i in range(14)],
                "high": [101.0 + i for i in range(14)],
                "low": [99.0 + i for i in range(14)],
                "close": [100.5 + i for i in range(14)],
                "volume": [100_000 for _ in range(14)],
                "vwap": [100.2 + i for i in range(14)],
            },
            index=idx_new,
        )
        prov_swr.market_loader.save_ticker_daily(sym, df_fresh)
        out = df_fresh.copy()
        out.attrs["_refresh_wrote"] = True
        out.attrs["_target_row_replaced"] = True
        return out

    monkeypatch.setattr(prov_swr.market_loader, "refresh_ticker_daily", bg_daily_update)
    monkeypatch.setattr(prov_swr.market_loader, "fetch_live_quote", lambda s: {
        "ticker": s,
        "price": 115.25,
        "open": 114.0,
        "high": 116.0,
        "low": 113.5,
        "volume": 250_000,
        "date": "2025-11-14",
        "timestamp_ms": int(pd.Timestamp("2025-11-14 15:00:00", tz="America/New_York").timestamp() * 1000),
        "observation_timestamp_ms": int(pd.Timestamp("2025-11-14 15:00:00", tz="America/New_York").timestamp() * 1000),
    })

    async def _verify_daemon_swr() -> None:
        daemon._loop = asyncio.get_running_loop()
        daemon._stop_event = asyncio.Event()
        try:
            raw_resp = await asyncio.to_thread(
                daemon.uds_server.process_message,
                json.dumps({
                    "jsonrpc": "2.0",
                    "method": "get_historical_prices",
                    "params": {"ticker": "SWRD", "count": 5, "interval": "1d"},
                    "id": "swr-1",
                }),
            )
            resp = json.loads(raw_resp)
            assert len(resp["result"]) == 5
            assert resp["result"][0]["date"] == "2025-11-10"
            await asyncio.sleep(0.05)
            if daemon._bg_refresh_queue is not None:
                await asyncio.wait_for(daemon._bg_refresh_queue.join(), timeout=2.0)
            assert updated_flag["ran"] is True
            flushed_swr = json.loads(daemon.ws_broadcaster.flush_conflated_frame() or "{}")
            assert "SWRD" in flushed_swr.get("ticks", {})
            assert "SWRD" in flushed_swr.get("signals", {})
            assert flushed_swr.get("candle_refreshes", {}).get("SWRD") == ["1d"]

            # Expired quote fallback must NOT spuriously emit bars_updated=True when fetch fails
            with prov_swr._lock:
                old_ts, old_q = prov_swr._live_quote_cache["SWRD"]
                prov_swr._live_quote_cache["SWRD"] = (old_ts - prov_swr._QUOTE_TTL_SECONDS - 5.0, old_q)
            monkeypatch.setattr(prov_swr.market_loader, "fetch_live_quote", lambda s: None)
            noop = prov_swr.refresh_symbol_for_stream("SWRD", "1d")
            assert noop["bars_updated"] is False

            # get_latest_quote still refreshes daily on expired fallback
            refreshed_daily_on_fb = {"called": False}
            orig_maybe = prov_swr._maybe_refresh_daily
            monkeypatch.setattr(prov_swr, "_maybe_refresh_daily", lambda sym: refreshed_daily_on_fb.__setitem__("called", True))
            q_fb = prov_swr.get_latest_quote("SWRD")
            assert q_fb["price"] == 115.25
            assert refreshed_daily_on_fb["called"] is True
            monkeypatch.setattr(prov_swr, "_maybe_refresh_daily", orig_maybe)
        finally:
            await daemon.stop_async()

    asyncio.run(_verify_daemon_swr())

    # 6. Joined short intraday fetch allows follow-up larger fetch, and event-synchronized ordering
    short_started = threading.Event()
    short_gate = threading.Event()
    intraday_reqs: list[int] = []

    def var_intraday(sym: str, interval: str = "1h", count: int = 10):
        intraday_reqs.append(count)
        if count <= 5:
            short_started.set()
            short_gate.wait(timeout=2.0)
        return [
            {"date": 1762800000 + i * 3600, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 1000}
            for i in range(count)
        ]

    prov_ih = LiveInferenceProvider(lakehouse_dir=tmp_path / "ih_lh", enable_live_fetch=True)
    monkeypatch.setattr(prov_ih.market_loader, "fetch_intraday_bars", var_intraday)
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_small = pool.submit(prov_ih.get_historical_prices, "IHVAR", 5, "1h")
        assert short_started.wait(timeout=2.0) is True
        f_large = pool.submit(prov_ih.get_historical_prices, "IHVAR", 12, "1h")
        time.sleep(0.02)
        short_gate.set()
        small_res = f_small.result()
        large_res = f_large.result()
    assert len(small_res) == 5
    assert len(large_res) == 12
    assert intraday_reqs == [5, 12]
    # Interval-specific intraday failure backoff: empty 1h does NOT block 4h
    monkeypatch.setattr(
        prov_ih.market_loader,
        "fetch_intraday_bars",
        lambda sym, interval="1h", count=10: (
            []
            if interval == "1h"
            else [{"date": 1762800000, "open": 200.0, "high": 201.0, "low": 199.0, "close": 200.5, "volume": 500}]
        ),
    )
    assert prov_ih.get_historical_prices("IHFAIL", 5, "1h") == []
    res_4h_after_1h_fail = prov_ih.get_historical_prices("IHFAIL", 5, "4h")
    assert len(res_4h_after_1h_fail) == 1
    assert res_4h_after_1h_fail[0]["close"] == 200.5
    # Background refresh preserves larger 12-bar request count instead of shrinking to count=4
    monkeypatch.setattr(prov_ih.market_loader, "fetch_intraday_bars", var_intraday)
    prov_ih._intraday_cache[("IHVAR", "1h")] = (0.0, large_res)
    prev_ih_len = len(intraday_reqs)
    prov_ih.refresh_symbol_for_stream("IHVAR", "1h", count=4)
    assert intraday_reqs[prev_ih_len:] == [12]

    # 7. Active ticker cap evicts oldest ticker cleanly instead of permanently wedging first 64
    from src.ipc.uds_server import JsonRpcUdsServer

    srv_cap = JsonRpcUdsServer(socket_path="/tmp/test_cap.sock")
    for i in range(70):
        srv_cap._record_active_ticker(f"SYM{i}")
    rec_snap, act_snap = srv_cap.get_ticker_snapshots()
    assert len(act_snap) == 64
    assert "SYM0" not in act_snap
    assert "SYM69" in act_snap
    assert len(rec_snap) == 24
    assert rec_snap[-1] == "SYM69"


def test_swr_signal_tick_regime_duckdb_reuse_and_event_conflation(tmp_path, monkeypatch) -> None:
    """SWR signal/tick/regime never block on network for cached Parquets and DuckDB reuse skips re-opening."""
    import asyncio
    import time
    from unittest.mock import MagicMock
    import duckdb
    import numpy as np
    import pandas as pd

    from src.ipc.live_providers import LiveInferenceProvider
    from src.main import AmstalEngineDaemon

    prov = LiveInferenceProvider(lakehouse_dir=tmp_path / "lh_swr2", enable_live_fetch=True)
    idx = pd.bdate_range(end="2025-11-10", periods=40, name="timestamp")
    df_base = pd.DataFrame(
        {
            "open": np.linspace(100.0, 120.0, len(idx)),
            "high": np.linspace(101.0, 121.5, len(idx)),
            "low": np.linspace(99.0, 119.0, len(idx)),
            "close": np.linspace(100.5, 120.8, len(idx)),
            "volume": [150_000 for _ in idx],
            "vwap": np.linspace(100.3, 120.4, len(idx)),
        },
        index=idx,
    )
    for sym in ("SPY", "SMH", "SWRS"):
        prov.market_loader.save_ticker_daily(sym, df_base)

    monkeypatch.setattr(prov.market_loader, "_latest_expected_trading_date", lambda: pd.Timestamp("2025-11-14"))
    mock_quote_err = MagicMock(side_effect=AssertionError("fetch_live_quote must not run synchronously under prefer_cached"))
    mock_refresh_err = MagicMock(side_effect=AssertionError("refresh_ticker_daily must not run synchronously under prefer_cached"))
    monkeypatch.setattr(prov.market_loader, "fetch_live_quote", mock_quote_err)
    monkeypatch.setattr(prov.market_loader, "refresh_ticker_daily", mock_refresh_err)

    stale_calls: list[tuple[str, str]] = []
    q_swr = prov.get_latest_quote(
        "SWRS", prefer_cached=True, on_stale=lambda s, iv: stale_calls.append((f"q:{s}", iv))
    )
    assert q_swr["price"] == round(float(df_base["close"].iloc[-1]), 2)
    assert ("q:SWRS", "1d") in stale_calls

    sig_swr = prov.get_signal(
        "SWRS", prefer_cached=True, on_stale=lambda s, iv: stale_calls.append((f"s:{s}", iv))
    )
    assert sig_swr["ticker"] == "SWRS"
    assert ("s:SWRS", "1d") in stale_calls
    mock_quote_err.assert_not_called()
    mock_refresh_err.assert_not_called()

    # Thread-local DuckDB reuse executes without creating a new connection per call when unpatched,
    # while falling back to duckdb.connect whenever tests monkeypatch duckdb.connect.
    p_swrs = prov.market_loader.daily_dir / "SWRS.parquet"
    df_reuse_1 = prov.market_loader.query_parquet_duckdb(p_swrs)
    df_reuse_2 = prov.market_loader.query_parquet_duckdb(p_swrs)
    assert len(df_reuse_1) == len(df_base) == len(df_reuse_2)

    patched_calls = {"count": 0}
    orig_conn = duckdb.connect

    def _counting_connect(*args, **kwargs):
        patched_calls["count"] += 1
        return orig_conn(*args, **kwargs)

    monkeypatch.setattr(duckdb, "connect", _counting_connect)
    df_patched = prov.market_loader.query_parquet_duckdb(p_swrs)
    assert len(df_patched) == len(df_base)
    assert patched_calls["count"] == 1

    # Daemon wires SWR signal/tick providers & wakes conflation loop via event without 250ms idle stall
    monkeypatch.setattr(duckdb, "connect", orig_conn)
    monkeypatch.setattr(prov.market_loader, "fetch_live_quote", lambda s: None)
    monkeypatch.setattr(prov.market_loader, "refresh_ticker_daily", lambda s, **kw: None)

    daemon = AmstalEngineDaemon(
        socket_path=str(tmp_path / "swr2.sock"),
        ws_host="127.0.0.1",
        ws_port=0,
    )
    daemon.live_provider = prov
    prov._on_daily_bars_updated = daemon._notify_daily_bars_updated

    async def _verify_event_wakeup() -> None:
        daemon._loop = asyncio.get_running_loop()
        daemon._stop_event = asyncio.Event()
        daemon.ws_broadcaster.is_running = True
        sent_frames: list[str] = []

        class _DummyClient:
            async def send(self, msg: str) -> None:
                sent_frames.append(msg)

        client = _DummyClient()
        daemon.ws_broadcaster.clients.add(client)
        daemon.ws_broadcaster._client_locks[client] = asyncio.Lock()
        conflation_task = asyncio.create_task(daemon.ws_broadcaster._conflation_loop())
        try:
            await asyncio.sleep(0.01)
            raw_sig = await asyncio.to_thread(
                daemon.uds_server.process_message,
                json.dumps({"jsonrpc": "2.0", "method": "get_signal", "params": {"ticker": "SWRS"}, "id": "sig-swr"}),
            )
            assert json.loads(raw_sig)["result"]["ticker"] == "SWRS"

            t_push = time.monotonic()
            daemon.ws_broadcaster.queue_candle_refresh("SWRS", "1d")
            for _ in range(40):
                if sent_frames:
                    break
                await asyncio.sleep(0.01)
            elapsed = time.monotonic() - t_push
            assert len(sent_frames) >= 1
            assert elapsed < 0.15
            payload = json.loads(sent_frames[-1])
            assert payload["candle_refreshes"]["SWRS"] == ["1d"]
        finally:
            daemon.ws_broadcaster.is_running = False
            if daemon.ws_broadcaster._wakeup_event is not None:
                daemon.ws_broadcaster._wakeup_event.set()
            conflation_task.cancel()
            try:
                await conflation_task
            except asyncio.CancelledError:
                pass
            await daemon.stop_async()

    asyncio.run(_verify_event_wakeup())

    # 8. Stream refresh must not republish expired quote on failure, prewarm short SPY skips network,
    # and provider can cleanly reopen after daemon stop_async().
    prov.start()
    short_prov = LiveInferenceProvider(lakehouse_dir=tmp_path / "short_spy_lh", enable_live_fetch=True)
    short_idx = pd.bdate_range(end="2025-11-10", periods=10, name="timestamp")
    df_short = df_base.iloc[:10].copy()
    df_short.index = short_idx
    short_prov.market_loader.save_ticker_daily("SPY", df_short)
    mock_short_regime = MagicMock()
    monkeypatch.setattr(short_prov, "get_macro_regime", mock_short_regime)
    assert short_prov.prewarm_tickers(["SPY"]) == 1
    mock_short_regime.assert_not_called()

    with prov._lock:
        prov._live_quote_cache["SWRS"] = (0.0, {"ticker": "SWRS", "price": 99.0, "date": "2025-11-10"})
        prov._failed_yf_until.pop("q:SWRS", None)
    monkeypatch.setattr(prov.market_loader, "fetch_live_quote", lambda s: None)
    res_expired = prov.refresh_symbol_for_stream("SWRS", "1d")
    assert res_expired["quote"] is None

    # Failed intraday refresh retains prior cached depth & returns cached slice on the failing attempt
    with prov._lock:
        cached_ih = [{"date": 1762800000 + i * 3600, "open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5, "volume": 100} for i in range(15)]
        prov._intraday_cache[("IHKEEP", "1h")] = (0.0, cached_ih)
        prov._intraday_requested_counts[("IHKEEP", "1h")] = 15
        prov._failed_yf_until.pop("ih:IHKEEP:1h", None)
    ih_req_seen: list[int] = []
    monkeypatch.setattr(
        prov.market_loader,
        "fetch_intraday_bars",
        lambda sym, interval="1h", count=10: (ih_req_seen.append(count) or []),
    )
    got_ih = prov.get_historical_prices("IHKEEP", count=5, interval="1h")
    assert ih_req_seen == [15]
    assert len(got_ih) == 5

    # Expired quote revalidating to same values marks bars_updated=True (quote became usable again)
    with prov._lock:
        prov._live_quote_cache["SWRS"] = (0.0, {"ticker": "SWRS", "price": 99.0, "date": "2025-11-10"})
        prov._failed_yf_until.pop("q:SWRS", None)
    monkeypatch.setattr(prov.market_loader, "fetch_live_quote", lambda s: {"ticker": s, "price": 99.0, "date": "2025-11-10"})
    res_usable = prov.refresh_symbol_for_stream("SWRS", "1d")
    assert res_usable["bars_updated"] is True
    assert res_usable["quote"]["price"] == 99.0
    prov.shutdown()









