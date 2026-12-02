"""
Amstal Engine Daemon Entrypoint
Spawns the UDS JSON-RPC 2.0 listener (/tmp/amstal.sock) and WebSocket broadcaster (:8194).
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import datetime
import logging
import signal
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple
from zoneinfo import ZoneInfo

_NY_TZ = ZoneInfo("America/New_York")


def is_us_equity_market_open(now_utc: Optional[datetime.datetime] = None) -> bool:
    """Returns True during regular NYSE/NASDAQ cash trading hours (09:30–16:00 America/New_York, Mon–Fri)."""
    dt = now_utc or datetime.datetime.now(datetime.timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    et = dt.astimezone(_NY_TZ)
    if et.weekday() >= 5:
        return False
    et_minutes = et.hour * 60 + et.minute
    return 9 * 60 + 30 <= et_minutes <= 16 * 60

from src.ipc.live_providers import LiveInferenceProvider
from src.ipc.uds_server import JsonRpcUdsServer
from src.ipc.ws_broadcaster import WebSocketBroadcaster

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("amstal.engine")


class AmstalEngineDaemon:
    """Coordinates lifecycle of Amstal IPC control plane and streaming servers."""

    def __init__(
        self,
        socket_path: str = "/tmp/amstal.sock",
        ws_host: str = "127.0.0.1",
        ws_port: int = 8194,
    ) -> None:
        self.live_provider = LiveInferenceProvider()
        self.live_provider._on_daily_bars_updated = self._notify_daily_bars_updated
        self.live_provider._on_intraday_bars_updated = self._notify_intraday_bars_updated
        self.live_provider._on_quote_updated = self._notify_quote_updated
        logger.info("Initializing JsonRpcUdsServer with lakehouse & live model providers.")
        self.uds_server = JsonRpcUdsServer(
            socket_path=socket_path,
            signal_provider=self._serve_signal_swr,
            portfolio_provider=self.live_provider.get_portfolio,
            regime_provider=self._serve_regime_swr,
            security_master_provider=self.live_provider.get_security_master,
            peer_graph_provider=self.live_provider.get_peer_graph,
            edgar_provider=self.live_provider.get_edgar_filings,
            news_provider=self.live_provider.get_news_feed,
            historical_prices_provider=self._serve_historical_prices_swr,
            analyst_ratings_provider=self.live_provider.get_analyst_ratings,
            copilot_query_provider=self.live_provider.query_copilot,
            tick_provider=self._serve_tick_swr,
            financials_provider=self.live_provider.get_financials,
        )

        self.ws_broadcaster = WebSocketBroadcaster(
            host=ws_host,
            port=ws_port,
            rpc_handler=self.uds_server.process_message,
        )
        self._stop_event: Optional[asyncio.Event] = None
        self._stream_task: Optional[asyncio.Task] = None
        self._prewarm_task: Optional[asyncio.Task] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._bg_executor: Optional[ThreadPoolExecutor] = ThreadPoolExecutor(
            max_workers=6,
            thread_name_prefix="amstal-bg",
        )
        self._stream_executor: Optional[ThreadPoolExecutor] = ThreadPoolExecutor(
            max_workers=2,
            thread_name_prefix="amstal-stream",
        )
        self._bg_refresh_queue: Optional[asyncio.Queue[Optional[Tuple[str, str]]]] = None
        self._bg_refresh_queued_or_active: Set[Tuple[str, str]] = set()
        self._bg_workers: List[asyncio.Task[Any]] = []
        self._bg_stopping: bool = False
        self._stream_exec_lock = threading.Lock()
        self._stream_inflight_count: int = 0
        self._stream_exec_idle = threading.Event()
        self._stream_exec_idle.set()

    def _run_stream_job(self, fn: Any, *args: Any) -> Any:
        with self._stream_exec_lock:
            self._stream_inflight_count += 1
            self._stream_exec_idle.clear()
        try:
            return fn(*args)
        finally:
            with self._stream_exec_lock:
                self._stream_inflight_count -= 1
                if self._stream_inflight_count <= 0:
                    self._stream_inflight_count = 0
                    self._stream_exec_idle.set()

    def _notify_daily_bars_updated(self, sym: str) -> None:
        self._notify_intraday_bars_updated(sym, "1d")

    def _notify_intraday_bars_updated(self, sym: str, iv: str = "1d") -> None:
        loop = self._loop
        if loop is None or loop.is_closed() or self._bg_stopping:
            return
        if self._stop_event and self._stop_event.is_set():
            return
        clean = sym.upper().strip()
        clean_iv = (iv or "1d").lower().strip() or "1d"
        if clean:
            try:
                loop.call_soon_threadsafe(self.ws_broadcaster.queue_candle_refresh, clean, clean_iv)
            except RuntimeError:
                pass

    def _notify_quote_updated(self, sym: str, quote: Dict[str, Any]) -> None:
        loop = self._loop
        if loop is None or loop.is_closed() or self._bg_stopping:
            return
        if self._stop_event and self._stop_event.is_set():
            return
        clean = sym.upper().strip()
        if clean and isinstance(quote, dict) and float(quote.get("price", 0.0) or 0.0) > 0.0:
            try:
                loop.call_soon_threadsafe(self.ws_broadcaster.queue_tick, clean, quote)
            except RuntimeError:
                pass

    def _ensure_bg_workers(self) -> None:
        if self._bg_executor is None:
            self._bg_executor = ThreadPoolExecutor(
                max_workers=6,
                thread_name_prefix="amstal-bg",
            )
        if self._stream_executor is None:
            self._stream_executor = ThreadPoolExecutor(
                max_workers=2,
                thread_name_prefix="amstal-stream",
            )
        if self._bg_refresh_queue is None:
            self._bg_refresh_queue = asyncio.Queue(maxsize=128)
        self._bg_workers = [w for w in self._bg_workers if not w.done()]
        while len(self._bg_workers) < 4:
            self._bg_workers.append(asyncio.create_task(self._bg_refresh_worker()))

    def _serve_signal_swr(
        self, ticker: str, regime: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Serves calibrated QARE signal from warm disk/memory immediately and schedules background refresh when stale."""
        return self.live_provider.get_signal(
            ticker,
            regime=regime,
            prefer_cached=True,
            on_stale=self._schedule_bg_refresh,
        )

    def _serve_tick_swr(self, ticker: str) -> Dict[str, Any]:
        """Serves warm quote or disk last-bar snapshot immediately and schedules live quote fetch when stale."""
        return self.live_provider.get_latest_quote(
            ticker,
            prefer_cached=True,
            on_stale=self._schedule_bg_refresh,
        )

    def _serve_regime_swr(self) -> Dict[str, Any]:
        """Serves cached HMM macro regime from disk SPY immediately and refreshes in background if stale."""
        return self.live_provider.get_macro_regime(
            prefer_cached=True,
            on_stale=self._schedule_bg_refresh,
        )

    def _serve_historical_prices_swr(
        self, ticker: str, count: int = 30, interval: str = "1d"
    ) -> List[Dict[str, Any]]:
        """Serves cached lakehouse bars immediately and schedules non-blocking refresh when stale."""
        return self.live_provider.get_historical_prices(
            ticker,
            count=count,
            interval=interval,
            prefer_cached=True,
            on_stale=self._schedule_bg_refresh,
        )

    async def _prewarm_startup_cache(self) -> None:
        """Warms core watchlist, benchmarks, and sector ETF Parquets in memory without blocking IPC startup."""
        if self._stream_executor is None or self._bg_stopping:
            return
        warmup_syms = [
            "SPY",
            "NVDA",
            "MSFT",
            "AAPL",
            "CRWD",
            "TSLA",
            "AMD",
            "AMZN",
            "META",
            "GOOGL",
            "SMH",
            "XLK",
            "XLF",
            "XLV",
            "XLE",
            "XLY",
            "XLP",
            "XLI",
            "XLB",
            "XLRE",
            "XLU",
        ]
        try:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(
                self._stream_executor,
                self._run_stream_job,
                self.live_provider.prewarm_tickers,
                warmup_syms,
            )
        except Exception:
            pass

    def _schedule_bg_refresh(self, ticker: str, interval: str = "1d") -> None:
        loop = self._loop
        if loop is None or loop.is_closed() or self._bg_stopping:
            return
        if self._stop_event and self._stop_event.is_set():
            return
        sym = ticker.upper().strip()
        iv = (interval or "1d").lower().strip() or "1d"
        if not sym:
            return
        try:
            loop.call_soon_threadsafe(self._enqueue_bg_refresh, sym, iv)
        except RuntimeError:
            pass

    def _enqueue_bg_refresh(self, sym: str, iv: str) -> None:
        if self._bg_stopping or (self._stop_event and self._stop_event.is_set()):
            return
        self._ensure_bg_workers()
        assert self._bg_refresh_queue is not None
        key = (sym, iv)
        if key in self._bg_refresh_queued_or_active:
            return
        try:
            self._bg_refresh_queue.put_nowait(key)
            self._bg_refresh_queued_or_active.add(key)
        except asyncio.QueueFull:
            logger.debug(f"Background refresh queue full; skipping {sym} ({iv})")

    async def _bg_refresh_worker(self) -> None:
        assert self._bg_refresh_queue is not None
        loop = asyncio.get_running_loop()
        while True:
            item = await self._bg_refresh_queue.get()
            if item is None:
                self._bg_refresh_queue.task_done()
                break
            sym, iv = item
            try:
                if self._bg_stopping or (self._stop_event and self._stop_event.is_set()):
                    continue
                if self._bg_executor is None:
                    continue
                res = await loop.run_in_executor(
                    self._bg_executor, self.live_provider.refresh_symbol_for_stream, sym, iv
                )
                if self._bg_stopping or (self._stop_event and self._stop_event.is_set()):
                    continue
                quote = res.get("quote") if isinstance(res, dict) else None
                if isinstance(quote, dict) and float(quote.get("price", 0.0) or 0.0) > 0.0:
                    self.ws_broadcaster.queue_tick(sym, quote)
                if isinstance(res, dict) and res.get("bars_updated"):
                    self.ws_broadcaster.queue_candle_refresh(sym, iv)
                    if iv == "1d":
                        sig = await loop.run_in_executor(
                            self._bg_executor, self.live_provider.get_signal, sym
                        )
                        if not self._bg_stopping and not (self._stop_event and self._stop_event.is_set()):
                            self.ws_broadcaster.queue_signal(sym, sig)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.debug(f"Background refresh skipped for {sym} ({iv}): {e}")
            finally:
                self._bg_refresh_queued_or_active.discard((sym, iv))
                self._bg_refresh_queue.task_done()

    async def _stream_feed_loop(self) -> None:
        """Periodically refreshes live quotes, and queues conflated tick, signal, and regime frames."""
        watchlist = ["NVDA", "MSFT", "AAPL", "CRWD", "SPY", "TSLA"]
        step = 0
        last_closed_broadcast = 0.0
        last_refresh_ts = 0.0
        last_client_count = 0
        loop = asyncio.get_running_loop()
        while self._stop_event and not self._stop_event.is_set():
            try:
                client_count = len(self.ws_broadcaster.clients)
                if client_count > 0:
                    # Regular NYSE/NASDAQ session in DST-aware America/New_York time
                    is_market_open = is_us_equity_market_open()
                    now_ts = time.time()
                    recent, active_all = self.uds_server.get_ticker_snapshots()
                    recent_desc = list(reversed(recent))
                    active_pool = list(dict.fromkeys(recent_desc + watchlist + active_all))
                    priority_pool = list(dict.fromkeys(recent_desc[:16] + watchlist))

                    # Refresh stale lakehouse partitions / quote caches in dedicated stream pool
                    refresh_interval = 60.0 if is_market_open else 180.0
                    if self._stream_executor is not None and (now_ts - last_refresh_ts >= refresh_interval):
                        await loop.run_in_executor(
                            self._stream_executor,
                            self._run_stream_job,
                            lambda syms: self.live_provider.refresh_tickers_if_needed(
                                syms, stop_event=self._stop_event
                            ),
                            priority_pool,
                        )
                        last_refresh_ts = time.time()

                    new_client_joined = client_count > last_client_count
                    last_client_count = client_count

                    if not is_market_open:
                        # Off-market hours: push priority symbols plus bounded rotating overflow active symbols
                        if self._stream_executor is not None and (new_client_joined or (now_ts - last_closed_broadcast >= 60.0)):
                            regime = await loop.run_in_executor(
                                self._stream_executor,
                                self._run_stream_job,
                                self.live_provider.get_macro_regime,
                            )
                            self.ws_broadcaster.queue_regime(regime)
                            priority_set = set(priority_pool)
                            overflow = [s for s in active_pool if s not in priority_set]
                            if new_client_joined or len(overflow) <= 8:
                                overflow_slice = overflow
                            else:
                                off = (step * 8) % len(overflow)
                                overflow_slice = (overflow + overflow)[off:off + 8]
                                step += 1
                            broadcast_pool = priority_pool + overflow_slice
                            for sym in broadcast_pool:
                                if self._stop_event and self._stop_event.is_set():
                                    break
                                sig = await loop.run_in_executor(
                                    self._stream_executor,
                                    self._run_stream_job,
                                    self.live_provider.get_signal,
                                    sym,
                                    regime,
                                )
                                self.ws_broadcaster.queue_signal(sym, sig)
                                quote = await loop.run_in_executor(
                                    self._stream_executor,
                                    self._run_stream_job,
                                    self.live_provider.get_latest_quote,
                                    sym,
                                )
                                if quote["price"] > 0:
                                    self.ws_broadcaster.queue_tick(sym, quote)
                            last_closed_broadcast = now_ts
                        await asyncio.sleep(2.0)
                        continue

                    # Active session: stream conflated updates across active symbols
                    if self._stream_executor is not None:
                        regime = await loop.run_in_executor(
                            self._stream_executor,
                            self._run_stream_job,
                            self.live_provider.get_macro_regime,
                        )
                        self.ws_broadcaster.queue_regime(regime)
                        sym = active_pool[step % len(active_pool)]
                        sig = await loop.run_in_executor(
                            self._stream_executor,
                            self._run_stream_job,
                            self.live_provider.get_signal,
                            sym,
                            regime,
                        )
                        self.ws_broadcaster.queue_signal(sym, sig)
                        quote = await loop.run_in_executor(
                            self._stream_executor,
                            self._run_stream_job,
                            self.live_provider.get_latest_quote,
                            sym,
                        )
                        if quote["price"] > 0:
                            self.ws_broadcaster.queue_tick(sym, quote)
                    step += 1
                    await asyncio.sleep(1.0)
                else:
                    last_client_count = 0
                    await asyncio.sleep(2.0)
            except Exception as e:
                logger.debug(f"Stream feed loop warning: {e}")
                await asyncio.sleep(2.0)

    async def start(self) -> None:
        logger.info("Initializing Amstal Quantitative Alpha & Risk Engine (QARE-MM v1.3)...")
        self._loop = asyncio.get_running_loop()
        self._stop_event = asyncio.Event()
        self._bg_stopping = False
        self.live_provider.start()
        self._ensure_bg_workers()

        # Start UDS Control Plane
        await self.uds_server.start()
        logger.info(f"UDS Control Plane listening on {self.uds_server.socket_path}")

        # Start WebSocket Broadcaster
        await self.ws_broadcaster.start()
        logger.info(
            f"WebSocket Broadcaster listening on ws://{self.ws_broadcaster.host}:{self.ws_broadcaster.port}"
        )

        self._prewarm_task = asyncio.create_task(self._prewarm_startup_cache())
        self._stream_task = asyncio.create_task(self._stream_feed_loop())

        logger.info("Engine daemon fully active. Awaiting terminal connections...")
        await self._stop_event.wait()

    async def stop_async(self) -> None:
        """Asynchronously and cleanly shuts down UDS server and WebSocket broadcaster."""
        logger.info("Initiating graceful teardown of Amstal Engine daemon...")
        self._bg_stopping = True
        self.live_provider.begin_shutdown()
        if self._stop_event:
            self._stop_event.set()
        if self._prewarm_task:
            self._prewarm_task.cancel()
            try:
                await self._prewarm_task
            except asyncio.CancelledError:
                pass
            self._prewarm_task = None
        if self._stream_task:
            self._stream_task.cancel()
            try:
                await self._stream_task
            except asyncio.CancelledError:
                pass
        timed_out_workers = False
        if self._bg_refresh_queue is not None and self._bg_workers:
            # Drain unstarted items cleanly, then enqueue sentinel for each worker so active threads finish
            while not self._bg_refresh_queue.empty():
                try:
                    dropped = self._bg_refresh_queue.get_nowait()
                    if dropped is not None:
                        self._bg_refresh_queued_or_active.discard(dropped)
                    self._bg_refresh_queue.task_done()
                except asyncio.QueueEmpty:
                    break
            for _ in self._bg_workers:
                await self._bg_refresh_queue.put(None)
            try:
                await asyncio.wait_for(
                    asyncio.gather(*self._bg_workers, return_exceptions=True),
                    timeout=5.0,
                )
            except asyncio.TimeoutError:
                timed_out_workers = True
                for w in self._bg_workers:
                    if not w.done():
                        w.cancel()
                await asyncio.gather(*self._bg_workers, return_exceptions=True)
        self._bg_workers.clear()
        self._bg_refresh_queued_or_active.clear()
        self._bg_refresh_queue = None
        stream_exec_finished = await asyncio.to_thread(self._stream_exec_idle.wait, 5.0)
        if self._bg_executor is not None:
            exec_ref = self._bg_executor
            self._bg_executor = None
            await asyncio.to_thread(
                exec_ref.shutdown,
                wait=not timed_out_workers,
                cancel_futures=timed_out_workers,
            )
        if self._stream_executor is not None:
            stream_ref = self._stream_executor
            self._stream_executor = None
            stream_wait = stream_exec_finished and not timed_out_workers
            await asyncio.to_thread(
                stream_ref.shutdown,
                wait=stream_wait,
                cancel_futures=not stream_wait,
            )
        await asyncio.to_thread(
            self.live_provider.shutdown,
            wait=not timed_out_workers,
            cancel_futures=timed_out_workers,
        )
        self.uds_server.stop()
        if self.ws_broadcaster:
            await self.ws_broadcaster.stop()
        logger.info("Amstal Engine daemon teardown complete.")

    def stop(self) -> None:
        if self._stop_event:
            self._stop_event.set()
        self.uds_server.stop()
        if self.ws_broadcaster:
            try:
                loop = asyncio.get_running_loop()
                if loop.is_running():
                    loop.create_task(self.ws_broadcaster.stop())
            except RuntimeError:
                pass


async def _run_daemon() -> None:
    daemon = AmstalEngineDaemon()
    loop = asyncio.get_running_loop()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, daemon.stop)
        except NotImplementedError:
            pass

    try:
        await daemon.start()
    except asyncio.CancelledError:
        pass
    finally:
        await daemon.stop_async()


def main() -> int:
    try:
        asyncio.run(_run_daemon())
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())

