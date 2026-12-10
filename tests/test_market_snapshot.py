import asyncio
import logging

import pytest

from market_snapshot import MarketSnapshotProvider
from live.market_snapshot import MarketSnapshotUnavailable
from utils import utc_ms


@pytest.mark.asyncio
async def test_cached_snapshots_preserve_quote_identity_and_require_complete_fresh_cohort(
    monkeypatch,
):
    from dataclasses import replace
    from live import market_snapshot

    now = [10_000]
    calls = []
    monkeypatch.setattr(market_snapshot, "utc_ms", lambda: now[0])

    async def fetch():
        calls.append(True)
        return {
            "A": {"bid": 99.0, "ask": 101.0, "last": 100.0, "timestamp": 9_900},
            "B": {"bid": 199.0, "ask": 201.0, "last": 200.0},
        }

    provider = MarketSnapshotProvider(exchange_name="fake", fetch_tickers=fetch)
    assert provider.get_cached_snapshots([], max_age_ms=5_000) == {}
    first = await provider.get_snapshots(["A", "B"], max_age_ms=5_000)
    now[0] += 5_000
    cached = provider.get_cached_snapshots(["B", "A", "B", ""], max_age_ms=5_000)
    assert list(cached) == ["B", "A"]
    assert cached["A"] is first["A"] and cached["B"] is first["B"]
    assert cached["A"].fetched_ms == 10_000 and cached["A"].exchange_timestamp_ms == 9_900
    assert provider.get_cached_snapshots(["A", "missing"], max_age_ms=5_000) is None

    for bad_quote in (
        replace(first["B"], ask=198.0),
        replace(first["B"], fetched_ms=0),
        replace(first["B"], fetched_ms=-1),
        replace(first["B"], fetched_ms=now[0] + 1),
    ):
        provider._cache["B"] = bad_quote
        assert provider.get_cached_snapshots(["A", "B"], max_age_ms=5_000) is None
    provider._cache["B"] = first["B"]
    now[0] += 1
    assert provider.get_cached_snapshots(["A", "B"], max_age_ms=5_000) is None
    assert calls == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["bulk", "symbols"])
async def test_cancelled_waiter_does_not_cancel_shared_quote_or_other_waiter(strategy):
    started, release = asyncio.Event(), asyncio.Event()
    calls = 0

    async def fetch(*args):
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return {"A": {"bid": 99.0, "ask": 101.0, "last": 100.0}}

    provider = MarketSnapshotProvider(
        exchange_name="fake",
        fetch_tickers=fetch,
        fetch_tickers_for_symbols=fetch,
        ticker_strategy=strategy,
    )
    protection = asyncio.create_task(provider.get_snapshots(["A"]))
    ordinary = asyncio.create_task(provider.get_snapshots(["A"]))
    await started.wait()
    protection.cancel()
    with pytest.raises(asyncio.CancelledError):
        await protection
    release.set()
    assert (await ordinary)["A"].last == 100.0
    assert calls == 1
    assert provider._fetch_task is None and not provider._symbol_fetch_tasks


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["bulk", "symbols"])
@pytest.mark.parametrize("outcome", ["success", "failure", "shutdown"])
async def test_abandoned_shared_quote_is_owned_until_completion_or_shutdown(
    strategy, outcome
):
    started, release = asyncio.Event(), asyncio.Event()

    async def fetch(*args):
        started.set()
        await release.wait()
        if outcome == "failure":
            raise OSError("synthetic offline failure")
        return {"A": {"bid": 99.0, "ask": 101.0, "last": 100.0}}

    provider = MarketSnapshotProvider(
        exchange_name="fake",
        fetch_tickers=fetch,
        fetch_tickers_for_symbols=fetch,
        ticker_strategy=strategy,
    )
    waiter = asyncio.create_task(provider.get_snapshots(["A"]))
    await started.wait()
    shared = provider._fetch_task or next(iter(provider._symbol_fetch_tasks.values()))
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert not shared.done()
    if outcome == "shutdown":
        provider.cancel_pending()
    else:
        release.set()
    await asyncio.wait({shared})
    await asyncio.sleep(0)  # provider completion callback, even without a waiter
    assert provider._fetch_task is None and not provider._symbol_fetch_tasks
    assert shared.cancelled() == (outcome == "shutdown")
    assert not shared._log_traceback  # an abandoned failure was retrieved


@pytest.mark.asyncio
async def test_hsl_quote_deadline_cannot_cancel_ordinary_shared_request():
    from time import monotonic
    from live.hsl_live import Owner
    from passivbot import Passivbot

    started, release = asyncio.Event(), asyncio.Event()

    async def fetch():
        started.set()
        await release.wait()
        return {"A": {"bid": 99.0, "ask": 101.0, "last": 100.0}}

    provider = MarketSnapshotProvider(exchange_name="fake", fetch_tickers=fetch)
    bot = Passivbot.__new__(Passivbot)
    bot.market_snapshot_provider = provider
    owner = Owner(bot)
    assert await owner.acquire_quotes({"A"}) == {}
    ordinary = asyncio.create_task(provider.get_snapshots(["A"]))
    await asyncio.sleep(0)
    owner._quote_started["A"] = monotonic() - 6.0
    assert await owner.acquire_quotes({"A"}) == {}
    await asyncio.sleep(0)
    assert not ordinary.done()
    release.set()
    assert (await ordinary)["A"].last == 100.0
    assert (await owner.acquire_quotes({"A"}))["A"].last == 100.0
    owner.cancel_inputs()


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback", [False, True])
async def test_hsl_quote_completion_preserves_ordinary_market_snapshot(monkeypatch, fallback):
    from copy import copy
    from types import SimpleNamespace

    import passivbot as pb
    from live.hsl_live import Owner
    from live.market_snapshot import MarketSnapshot

    clock = [1_800_000_000_000]
    monkeypatch.setattr(pb, "utc_ms", lambda: clock[0])
    started, release = asyncio.Event(), asyncio.Event()
    held, flat = "BTC/USDT:USDT", "ETH/USDT:USDT"

    def snapshots(symbols):
        return {
            symbol: MarketSnapshot(symbol, 99.0, 101.0, 100.0, clock[0], "fixture")
            for symbol in symbols
        }

    async def get_snapshots(symbols, *, max_age_ms):
        assert max_age_ms == 5_000
        if symbols == [held]:
            started.set()
            await release.wait()
            if fallback:
                raise MarketSnapshotUnavailable("offline primary quote unavailable")
        return snapshots(symbols)

    async def explicit_fallback(symbols, **kwargs):
        assert symbols == [held]
        assert kwargs["allow_completed_candle_fallback"] is False
        return snapshots(symbols)

    bot = pb.Passivbot.__new__(pb.Passivbot)
    bot.exchange = "hyperliquid" if fallback else "fake"
    bot.market_snapshot_provider = SimpleNamespace(get_snapshots=get_snapshots)
    bot._get_live_market_snapshots = explicit_fallback
    owner = Owner(bot)

    hsl_read = asyncio.create_task(owner.acquire_quotes({held}))
    try:
        await asyncio.wait_for(started.wait(), 1.0)
        assert set(await bot._get_orchestrator_market_snapshots([held, flat])) == {held, flat}
        ledger = bot._ensure_freshness_ledger()
        before = copy(ledger.surfaces["market_snapshot"])
        quote_task = owner._quote_tasks[held]
        release.set()
        assert set(await quote_task) == {held}
        await hsl_read
        assert ledger.surfaces["market_snapshot"] == before
        assert bot._market_snapshot_signature_invalid([held, flat]) == []

        clock[0] += 10_001
        invalid = bot._market_snapshot_signature_invalid([held, flat])
        assert {(row["symbol"], row["reason"]) for row in invalid} == {
            (held, "stale"), (flat, "stale"),
        }
    finally:
        release.set()
        try:
            await hsl_read
        finally:
            owner.cancel_inputs()


@pytest.mark.asyncio
async def test_bot_shutdown_cancels_provider_owned_requests():
    from types import SimpleNamespace
    from passivbot import Passivbot

    started = asyncio.Event()

    async def fetch():
        started.set()
        await asyncio.Event().wait()

    provider = MarketSnapshotProvider(exchange_name="fake", fetch_tickers=fetch)
    waiter = asyncio.create_task(provider.get_snapshots(["A"]))
    await started.wait()
    from unittest.mock import AsyncMock

    bot = Passivbot.__new__(Passivbot)
    bot.market_snapshot_provider = provider
    bot.cca, bot.ccp = SimpleNamespace(close=AsyncMock()), None
    bot._close_live_event_pipeline = lambda **kwargs: True
    await bot.close()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert provider._fetch_task is None


def _unsafe_snapshot_exception(secret: str) -> RuntimeError:
    unsafe_type = type("SnapshotCredentialFailure", (RuntimeError,), {})
    return unsafe_type(secret)


@pytest.mark.asyncio
async def test_market_snapshot_provider_fetches_bulk_tickers_and_caches():
    calls = {"fetch": 0}
    cache_sink = []

    async def fetch_tickers():
        calls["fetch"] += 1
        return {
            "BTC/USDT:USDT": {"bid": 99.0, "ask": 101.0, "last": 100.0},
            "ETH/USDT:USDT": {"bid": 199.0, "ask": 201.0, "last": 200.0},
        }

    provider = MarketSnapshotProvider(
        exchange_name="bybit",
        fetch_tickers=fetch_tickers,
        cache_sink=lambda symbol, price, ts: cache_sink.append((symbol, price, ts)),
    )

    first = await provider.get_snapshots(
        ["BTC/USDT:USDT", "ETH/USDT:USDT"], max_age_ms=60_000
    )
    second = await provider.get_snapshots(["BTC/USDT:USDT"], max_age_ms=60_000)

    assert calls["fetch"] == 1
    assert first["BTC/USDT:USDT"].bid == 99.0
    assert first["BTC/USDT:USDT"].ask == 101.0
    assert first["BTC/USDT:USDT"].last == 100.0
    assert second["BTC/USDT:USDT"].last == 100.0
    assert cache_sink[0][0] == "BTC/USDT:USDT"
    assert cache_sink[0][1] == 100.0


@pytest.mark.asyncio
async def test_market_snapshot_provider_caches_all_bulk_ticker_results():
    calls = {"fetch": 0}

    async def fetch_tickers():
        calls["fetch"] += 1
        return {
            "BTC/USDT:USDT": {"bid": 99.0, "ask": 101.0, "last": 100.0},
            "ETH/USDT:USDT": {"bid": 199.0, "ask": 201.0, "last": 200.0},
        }

    provider = MarketSnapshotProvider(
        exchange_name="bybit", fetch_tickers=fetch_tickers
    )

    first = await provider.get_snapshots(["BTC/USDT:USDT"], max_age_ms=60_000)
    second = await provider.get_snapshots(["ETH/USDT:USDT"], max_age_ms=60_000)

    assert calls["fetch"] == 1
    assert first["BTC/USDT:USDT"].last == 100.0
    assert second["ETH/USDT:USDT"].last == 200.0


@pytest.mark.asyncio
async def test_market_snapshot_provider_retries_missing_bulk_symbols_strictly():
    calls = {"bulk": 0, "symbols": []}

    async def fetch_tickers():
        calls["bulk"] += 1
        return {
            "BTC/USDT:USDT": {"bid": 99.0, "ask": 101.0, "last": 100.0},
        }

    async def fetch_tickers_for_symbols(symbols):
        calls["symbols"].append(list(symbols))
        return {
            "ETH/USDT:USDT": {"bid": 199.0, "ask": 201.0, "last": 200.0},
        }

    provider = MarketSnapshotProvider(
        exchange_name="gateio",
        fetch_tickers=fetch_tickers,
        fetch_tickers_for_symbols=fetch_tickers_for_symbols,
    )

    out = await provider.get_snapshots(
        ["BTC/USDT:USDT", "ETH/USDT:USDT"], max_age_ms=60_000
    )

    assert calls["bulk"] == 1
    assert calls["symbols"] == [["ETH/USDT:USDT"]]
    assert out["BTC/USDT:USDT"].source == "fetch_tickers"
    assert out["ETH/USDT:USDT"].source == "fetch_tickers_symbols"
    assert out["ETH/USDT:USDT"].last == 200.0


@pytest.mark.asyncio
@pytest.mark.parametrize("retry", [False, True])
async def test_provider_preserves_local_receipt_through_bulk_and_retry(monkeypatch, retry):
    from unittest.mock import AsyncMock
    import live.market_snapshot as snapshots

    observed = 1_800_000_000_000
    clock = [observed + 2_000]
    monkeypatch.setattr(snapshots, "utc_ms", lambda: clock[0])
    ticker = {
        "bid": 99.0, "ask": 101.0, "last": 100.0,
        "timestamp": observed + 60_000,
        "snapshot_received_ms": observed,
    }
    provider = MarketSnapshotProvider(
        exchange_name="fake",
        fetch_tickers=AsyncMock(return_value={} if retry else {"A": ticker}),
        fetch_tickers_for_symbols=AsyncMock(return_value={"A": ticker}) if retry else None,
    )

    quote = (await provider.get_snapshots(["A"], max_age_ms=5_000))["A"]
    assert quote.fetched_ms == observed
    assert quote.exchange_timestamp_ms == observed + 60_000
    clock[0] = observed + 5_001
    with pytest.raises(MarketSnapshotUnavailable):
        await provider.get_snapshots(["A"], max_age_ms=5_000, refresh=True)


@pytest.mark.asyncio
async def test_provider_stricter_age_does_not_share_a_weaker_connector_request(monkeypatch):
    import live.market_snapshot as snapshots

    now = 1_800_000_000_000
    monkeypatch.setattr(snapshots, "utc_ms", lambda: now)
    first_started = asyncio.Event()
    complete_first = asyncio.Event()
    requests = []

    async def fetch(symbols, *, max_age_ms):
        requests.append((symbols, max_age_ms))
        if max_age_ms == 5_000:
            first_started.set()
            await complete_first.wait()
        return {
            "A": {
                "bid": 99.0, "ask": 101.0, "last": 100.0,
                "snapshot_received_ms": now if max_age_ms == 1_000 else now - 2_000,
            }
        }

    provider = MarketSnapshotProvider(
        exchange_name="fake", fetch_tickers=None,
        fetch_market_tickers_for_symbols=fetch, ticker_strategy="symbols",
    )
    first = asyncio.create_task(provider.get_snapshots(["A"], max_age_ms=5_000))
    await first_started.wait()
    try:
        fresh = await asyncio.wait_for(
            provider.get_snapshots(["A"], max_age_ms=1_000, refresh=True), timeout=1
        )
        assert fresh["A"].fetched_ms == now
    finally:
        complete_first.set()
        await first
    assert requests == [(["A"], 5_000), (["A"], 1_000)]
    assert provider.get_cached_snapshots(["A"], max_age_ms=5_000) == fresh


@pytest.mark.asyncio
async def test_provider_targeted_refresh_requires_the_connector_to_return_each_quote(monkeypatch):
    from unittest.mock import AsyncMock
    import live.market_snapshot as snapshots

    now = 1_800_000_000_000
    monkeypatch.setattr(snapshots, "utc_ms", lambda: now)
    ticker = {
        "bid": 99.0, "ask": 101.0, "last": 100.0, "snapshot_received_ms": now
    }
    fetch = AsyncMock(side_effect=[{"A": ticker, "B": ticker}, {"A": ticker}])
    provider = MarketSnapshotProvider(
        exchange_name="fake", fetch_tickers=None,
        fetch_market_tickers_for_symbols=fetch, ticker_strategy="symbols",
    )
    await provider.get_snapshots(["A", "B"], max_age_ms=5_000)
    with pytest.raises(MarketSnapshotUnavailable, match="symbols=B"):
        await provider.get_snapshots(["A", "B"], max_age_ms=5_000, refresh=True)
    # The provider can still serve the valid earlier observation to a cache reader.
    assert provider.get_cached_snapshots(["B"], max_age_ms=5_000)["B"].fetched_ms == now
    assert fetch.await_count == 2


@pytest.mark.asyncio
async def test_market_snapshot_provider_uses_symbol_strategy():
    calls = {"bulk": 0, "symbols": []}

    async def fetch_tickers():
        calls["bulk"] += 1
        return {}

    async def fetch_tickers_for_symbols(symbols):
        calls["symbols"].append(list(symbols))
        return {
            symbol: {"bid": 99.0, "ask": 101.0, "last": 100.0} for symbol in symbols
        }

    provider = MarketSnapshotProvider(
        exchange_name="bitget",
        fetch_tickers=fetch_tickers,
        fetch_tickers_for_symbols=fetch_tickers_for_symbols,
        ticker_strategy="symbols",
    )

    first = await provider.get_snapshots(
        ["BTC/USDC:USDC", "ETH/USDC:USDC"], max_age_ms=60_000
    )
    second = await provider.get_snapshots(["BTC/USDC:USDC"], max_age_ms=60_000)

    assert calls["bulk"] == 0
    assert calls["symbols"] == [["BTC/USDC:USDC", "ETH/USDC:USDC"]]
    assert first["BTC/USDC:USDC"].source == "fetch_tickers_symbols"
    assert first["ETH/USDC:USDC"].last == 100.0
    assert second["BTC/USDC:USDC"].last == 100.0


@pytest.mark.asyncio
async def test_market_snapshot_provider_coalesces_concurrent_bulk_fetches():
    calls = {"fetch": 0}
    release = asyncio.Event()

    async def fetch_tickers():
        calls["fetch"] += 1
        await release.wait()
        return {
            "BTC/USDT:USDT": {"bid": 99.0, "ask": 101.0, "last": 100.0},
            "ETH/USDT:USDT": {"bid": 199.0, "ask": 201.0, "last": 200.0},
        }

    provider = MarketSnapshotProvider(
        exchange_name="bybit", fetch_tickers=fetch_tickers
    )

    task_a = asyncio.create_task(
        provider.get_snapshots(["BTC/USDT:USDT"], max_age_ms=60_000)
    )
    task_b = asyncio.create_task(
        provider.get_snapshots(["ETH/USDT:USDT"], max_age_ms=60_000)
    )
    await asyncio.sleep(0)
    release.set()
    first, second = await asyncio.gather(task_a, task_b)

    assert calls["fetch"] == 1
    assert first["BTC/USDT:USDT"].last == 100.0
    assert second["ETH/USDT:USDT"].last == 200.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ticker",
    [
        {"last": 42.0, "bid": None, "ask": 43.0},
        {"last": 42.0, "bid": 41.0, "ask": None},
        {"last": None, "bid": 41.0, "ask": 43.0},
    ],
)
async def test_market_snapshot_provider_rejects_partial_ticker_fields(ticker):
    async def fetch_tickers():
        return {"HYPE/USDC:USDC": ticker}

    provider = MarketSnapshotProvider(
        exchange_name="hyperliquid", fetch_tickers=fetch_tickers
    )

    with pytest.raises(RuntimeError, match="ticker snapshots incomplete"):
        await provider.get_snapshots(["HYPE/USDC:USDC"], max_age_ms=60_000)


@pytest.mark.asyncio
async def test_market_snapshot_provider_raises_on_fetch_failure_for_missing_symbols():
    calls = {"fetch": 0}

    async def fetch_tickers():
        calls["fetch"] += 1
        if calls["fetch"] == 1:
            return {"BTC/USDT:USDT": {"bid": 99.0, "ask": 101.0, "last": 100.0}}
        raise RuntimeError("rate limited")

    provider = MarketSnapshotProvider(
        exchange_name="bybit", fetch_tickers=fetch_tickers
    )

    first = await provider.get_snapshots(["BTC/USDT:USDT"], max_age_ms=60_000)

    assert first["BTC/USDT:USDT"].last == 100.0
    with pytest.raises(RuntimeError, match="ticker snapshot fetch failed"):
        await provider.get_snapshots(
            ["BTC/USDT:USDT", "ETH/USDT:USDT"], max_age_ms=60_000
        )


@pytest.mark.asyncio
async def test_market_snapshot_provider_redacts_primary_fetch_failure_and_preserves_cause(
    caplog,
):
    secret = "api_key=provider-secret https://example.invalid/request"
    original = _unsafe_snapshot_exception(secret)

    async def fetch_tickers():
        raise original

    provider = MarketSnapshotProvider(
        exchange_name="bybit", fetch_tickers=fetch_tickers
    )

    with caplog.at_level(logging.WARNING):
        with pytest.raises(
            RuntimeError, match="ticker snapshot fetch failed"
        ) as raised:
            await provider.get_snapshots(["BTC/USDT:USDT"], max_age_ms=60_000)

    assert raised.value.__cause__ is original
    assert "error_type=RuntimeError" in caplog.text
    assert "action=propagate" in caplog.text
    assert secret not in caplog.text
    assert type(original).__name__ not in caplog.text


@pytest.mark.asyncio
async def test_market_snapshot_provider_redacts_missing_symbol_retry_failure_and_preserves_cause(
    caplog,
):
    secret = "token=retry-secret https://example.invalid/retry"
    original = _unsafe_snapshot_exception(secret)
    calls = {"symbols": []}

    async def fetch_tickers():
        return {"BTC/USDT:USDT": {"bid": 99.0, "ask": 101.0, "last": 100.0}}

    async def fetch_tickers_for_symbols(symbols):
        calls["symbols"].append(list(symbols))
        raise original

    provider = MarketSnapshotProvider(
        exchange_name="bybit",
        fetch_tickers=fetch_tickers,
        fetch_tickers_for_symbols=fetch_tickers_for_symbols,
    )

    with caplog.at_level(logging.WARNING):
        with pytest.raises(
            RuntimeError, match="ticker missing-symbol retry failed"
        ) as raised:
            await provider.get_snapshots(
                ["BTC/USDT:USDT", "ETH/USDT:USDT"], max_age_ms=60_000
            )

    assert calls["symbols"] == [["ETH/USDT:USDT"]]
    assert raised.value.__cause__ is original
    assert "error_type=RuntimeError" in caplog.text
    assert "action=propagate" in caplog.text
    assert secret not in caplog.text
    assert type(original).__name__ not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("use_retry", [False, True], ids=["initial", "retry"])
async def test_market_snapshot_provider_cache_sink_failure_is_redacted_and_nonblocking(
    use_retry, caplog
):
    secret = "password=cache-secret https://example.invalid/cache"
    original = _unsafe_snapshot_exception(secret)
    sink_calls = []

    async def fetch_tickers():
        return (
            {"BTC/USDT:USDT": {"bid": 99.0, "ask": 101.0, "last": 100.0}}
            if use_retry
            else {"ETH/USDT:USDT": {"bid": 199.0, "ask": 201.0, "last": 200.0}}
        )

    async def fetch_tickers_for_symbols(symbols):
        assert use_retry
        assert symbols == ["ETH/USDT:USDT"]
        return {"ETH/USDT:USDT": {"bid": 199.0, "ask": 201.0, "last": 200.0}}

    def cache_sink(symbol, price, timestamp):
        sink_calls.append((symbol, price, timestamp))
        raise original

    provider = MarketSnapshotProvider(
        exchange_name="bybit",
        fetch_tickers=fetch_tickers,
        fetch_tickers_for_symbols=fetch_tickers_for_symbols if use_retry else None,
        cache_sink=cache_sink,
    )
    symbols = ["BTC/USDT:USDT", "ETH/USDT:USDT"] if use_retry else ["ETH/USDT:USDT"]

    with caplog.at_level(logging.DEBUG):
        out = await provider.get_snapshots(symbols, max_age_ms=60_000)

    assert set(out) == set(symbols)
    assert [call[0] for call in sink_calls] == symbols
    assert "error_type=RuntimeError" in caplog.text
    assert "action=preserve_snapshot" in caplog.text
    assert secret not in caplog.text
    assert type(original).__name__ not in caplog.text


@pytest.mark.asyncio
async def test_market_snapshot_provider_uses_explicit_ticker_source_label():
    async def fetch_tickers():
        return {
            "HYPE/USDC:USDC": {
                "bid": 42.0,
                "ask": 42.0,
                "last": 42.0,
                "source": "hyperliquid_all_mids",
            }
        }

    provider = MarketSnapshotProvider(
        exchange_name="hyperliquid", fetch_tickers=fetch_tickers
    )

    out = await provider.get_snapshots(["HYPE/USDC:USDC"], max_age_ms=60_000)

    assert out["HYPE/USDC:USDC"].bid == 42.0
    assert out["HYPE/USDC:USDC"].source == "hyperliquid_all_mids"


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["primary", "missing_symbol"])
@pytest.mark.parametrize(
    "kind",
    [
        "AuthenticationError",
        "BadRequest",
        "NotSupported",
        "ValueError",
        "TypeError",
        "KeyError",
    ],
)
async def test_market_snapshot_preserves_permanent_connector_errors(path, kind, caplog):
    from ccxt.base import errors
    import builtins

    error_type = getattr(builtins, kind, None) or getattr(errors, kind)
    original = error_type("api_key=private")

    async def fail(*args):
        raise original

    async def empty():
        return {}

    provider = MarketSnapshotProvider(
        exchange_name="bybit",
        fetch_tickers=fail if path == "primary" else empty,
        fetch_tickers_for_symbols=fail,
    )
    with caplog.at_level(logging.WARNING):
        with pytest.raises(type(original)) as caught:
            await provider.get_snapshots(["A"])
    assert caught.value is original
    assert "api_key=private" not in caplog.text


@pytest.mark.asyncio
async def test_crossed_quotes_are_unavailable_and_recover_on_next_fetch():
    from live.market_snapshot import MarketSnapshotUnavailable

    book = {"bid": 101.0, "ask": 100.0, "last": 100.5}

    async def fetch():
        return {"BTC/USDT:USDT": dict(book)}

    provider = MarketSnapshotProvider(exchange_name="fake", fetch_tickers=fetch)
    with pytest.raises(MarketSnapshotUnavailable):
        await provider.get_snapshots(["BTC/USDT:USDT"])
    assert provider.get_cached("BTC/USDT:USDT", now_ms=0, max_age_ms=10_000) is None
    book["ask"] = 102.0
    snapshots = await provider.get_snapshots(["BTC/USDT:USDT"])
    assert snapshots["BTC/USDT:USDT"].is_valid()


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["bulk", "symbols"])
@pytest.mark.parametrize(
    "error_name", ["AuthenticationError", "BadRequest", "ValueError", "RequestTimeout"]
)
async def test_abandoned_fetch_preserves_fatal_failure_for_next_reader(
    strategy, error_name
):
    from ccxt.base.errors import AuthenticationError, BadRequest, RequestTimeout
    from market_snapshot import MarketSnapshot

    errors = {
        e.__name__: e
        for e in (AuthenticationError, BadRequest, ValueError, RequestTimeout)
    }
    failure = errors[error_name]("synthetic quote failure")
    started, release = asyncio.Event(), asyncio.Event()
    calls = 0

    async def fetch(*args):
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            await release.wait()
            raise failure
        return {"A": {"bid": 99.0, "ask": 101.0, "last": 100.0}}

    provider = MarketSnapshotProvider(
        exchange_name="fake",
        fetch_tickers=fetch,
        fetch_tickers_for_symbols=fetch,
        ticker_strategy=strategy,
    )
    waiter = asyncio.create_task(provider.get_snapshots(["A"]))
    await started.wait()
    shared = provider.pending_tasks()[0]
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    release.set()
    await asyncio.wait({shared})
    await asyncio.sleep(0)
    if error_name != "RequestTimeout":
        # Even a different, cached symbol must not bypass late fatal delivery.
        from utils import utc_ms

        provider._cache["B"] = MarketSnapshot("B", 99.0, 101.0, 100.0, utc_ms(), "test")
        with pytest.raises(errors[error_name]) as caught:
            await provider.get_snapshots(["B"])
        assert caught.value is failure
        assert calls == 1
    assert (await provider.get_snapshots(["A"]))["A"].last == 100.0
    assert calls == 2
    assert not shared._log_traceback


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["bulk", "symbols"])
async def test_failure_delivered_to_active_reader_is_not_replayed(strategy):
    calls = 0

    async def fetch(*args):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ValueError("synthetic active failure")
        return {"A": {"bid": 99.0, "ask": 101.0, "last": 100.0}}

    provider = MarketSnapshotProvider(
        exchange_name="fake",
        fetch_tickers=fetch,
        fetch_tickers_for_symbols=fetch,
        ticker_strategy=strategy,
    )
    with pytest.raises(ValueError):
        await provider.get_snapshots(["A"])
    assert (await provider.get_snapshots(["A"]))["A"].last == 100.0
    assert calls == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["bulk", "symbols"])
@pytest.mark.parametrize(
    "cleanup",
    [
        "restart",
        "shutdown",
        "close",
        "bitunix_close",
        "shutdown_bot",
        "bitunix_shutdown_bot",
    ],
)
async def test_bot_cleanup_awaits_shared_quote_cleanup_before_client_close(
    strategy, cleanup
):
    from passivbot import Passivbot
    from unittest.mock import AsyncMock

    started, cancelled, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    calls = []

    async def fetch(*args):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            await release.wait()  # asynchronous connector teardown
            calls.append("quote_stopped")
            raise

    class Client:
        async def close(self):
            assert calls == ["quote_stopped"]
            calls.append("client_closed")

    provider = MarketSnapshotProvider(
        exchange_name="fake",
        fetch_tickers=fetch,
        fetch_tickers_for_symbols=fetch,
        ticker_strategy=strategy,
    )
    waiter = asyncio.create_task(provider.get_snapshots(["A"]))
    await started.wait()
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    from exchanges.bitunix import BitunixBot

    cls = BitunixBot if cleanup.startswith("bitunix") else Passivbot
    bot = cls.__new__(cls)
    bot.market_snapshot_provider = provider
    bot.maintainers = {}
    bot.WS_ohlcvs_1m_tasks = {}
    bot.ccp, bot.cca = None, Client()
    bot.monitor_publisher = None
    bot._close_live_event_pipeline = lambda **kwargs: True
    bot._shutdown_in_progress = False
    bot.stop_signal_received = False
    bot._monitor_emit_stop = lambda *args, **kwargs: None
    bot._monitor_flush_snapshot = AsyncMock()
    from passivbot import shutdown_bot

    if cleanup == "restart":
        operation = bot.cleanup_for_restart()
    elif cleanup == "shutdown":
        operation = bot.shutdown_gracefully()
    elif cleanup.endswith("shutdown_bot"):
        operation = shutdown_bot(bot)
    else:
        operation = bot.close()
    task = asyncio.create_task(operation)
    await cancelled.wait()
    assert not task.done() and calls == []
    release.set()
    await task
    assert calls == ["quote_stopped", "client_closed"]
    assert provider.pending_tasks() == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["bulk", "symbols"])
@pytest.mark.parametrize("malformed", [None, [], 42, "invalid"])
async def test_abandoned_malformed_result_is_validated_by_shared_owner(
    strategy, malformed
):
    started, release = asyncio.Event(), asyncio.Event()
    calls = 0

    async def fetch(*args):
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            await release.wait()
            return malformed
        return {"A": {"bid": 99.0, "ask": 101.0, "last": 100.0}}

    provider = MarketSnapshotProvider(
        exchange_name="fake",
        fetch_tickers=fetch,
        fetch_tickers_for_symbols=fetch,
        ticker_strategy=strategy,
    )
    waiter = asyncio.create_task(provider.get_snapshots(["A"]))
    await started.wait()
    shared = provider.pending_tasks()[0]
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    release.set()
    await asyncio.wait({shared})
    await asyncio.sleep(0)
    with pytest.raises(RuntimeError, match="returned non-dict"):
        await provider.get_snapshots(["A"])
    assert calls == 1
    assert (await provider.get_snapshots(["A"]))["A"].last == 100.0
    assert calls == 2


@pytest.mark.asyncio
async def test_shared_quote_cleanup_repeated_cancellation_waits_then_is_bounded():
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def fetch():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            await asyncio.Event().wait()

    provider = MarketSnapshotProvider(exchange_name="fake", fetch_tickers=fetch)
    reader = asyncio.create_task(provider.get_snapshots(["A"]))
    await started.wait()
    shared = provider.pending_tasks()[0]
    provider.cancel_pending()
    await cancelled.wait()
    provider.cancel_pending()
    assert shared.cancelling() == 1  # don't interrupt asynchronous cleanup twice
    await asyncio.wait_for(provider.wait_pending(timeout_seconds=0), timeout=1.5)
    with pytest.raises(asyncio.CancelledError):
        await reader
    assert shared.done() and provider.pending_tasks() == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("caller", ["shutdown_bot", "contract_capture"])
async def test_outer_close_deadline_allows_slow_provider_cleanup(caller, monkeypatch):
    from passivbot import Passivbot, shutdown_bot, BOT_CLOSE_TIMEOUT_SECONDS
    import ccxt_contracts
    from live.market_snapshot import (
        SHARED_QUOTE_CLEANUP_SECONDS,
        SHARED_QUOTE_CANCEL_GRACE_SECONDS,
    )

    assert (
        BOT_CLOSE_TIMEOUT_SECONDS
        == SHARED_QUOTE_CLEANUP_SECONDS + SHARED_QUOTE_CANCEL_GRACE_SECONDS + 3.0
    )
    started = asyncio.Event()
    calls = []

    async def fetch():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await asyncio.sleep(3.2)  # outlast the former outer three-second limit
            calls.append("quote_stopped")
            raise

    class Client:
        async def close(self):
            assert calls == ["quote_stopped"]
            calls.append("client_closed")

    provider = MarketSnapshotProvider(exchange_name="fake", fetch_tickers=fetch)
    reader = asyncio.create_task(provider.get_snapshots(["A"]))
    await started.wait()
    bot = Passivbot.__new__(Passivbot)
    bot.market_snapshot_provider = provider
    bot.exchange = "fake"
    bot.cca, bot.ccp = Client(), None
    bot._close_live_event_pipeline = lambda **kwargs: True
    if caller == "shutdown_bot":
        await shutdown_bot(bot)
    else:
        monkeypatch.setattr(
            ccxt_contracts, "prepare_live_config_for_user", lambda _: {}
        )
        monkeypatch.setattr(ccxt_contracts, "setup_bot", lambda _: bot)
        await ccxt_contracts.capture_contract_snapshot(user="synthetic", sections=())
    assert calls == ["quote_stopped", "client_closed"]
    assert provider.pending_tasks() == ()
    with pytest.raises(asyncio.CancelledError):
        await reader


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["bulk", "symbols"])
async def test_replacing_maintainers_preserves_shared_quote_readers(strategy):
    from passivbot import Passivbot

    started, release = asyncio.Event(), asyncio.Event()

    async def fetch(*args):
        started.set()
        await release.wait()
        return {"A": {"bid": 99.0, "ask": 101.0, "last": 100.0}}

    provider = MarketSnapshotProvider(
        exchange_name="fake",
        fetch_tickers=fetch,
        fetch_tickers_for_symbols=fetch,
        ticker_strategy=strategy,
    )
    ordinary = asyncio.create_task(provider.get_snapshots(["A"]))
    protective = asyncio.create_task(provider.get_snapshots(["A"]))
    await started.wait()
    shared = provider.pending_tasks()[0]
    bot = Passivbot.__new__(Passivbot)
    bot._schedule_first_timestamp_refresh = lambda: None
    bot.market_snapshot_provider = provider
    bot.ws_enabled = False
    bot.maintain_hourly_cycle = lambda: asyncio.Event().wait()
    old = asyncio.create_task(asyncio.Event().wait())
    bot.maintainers = {"maintain_hourly_cycle": old}
    try:
        await bot.start_data_maintainers()
        await asyncio.sleep(0)
        assert old.cancelled()
        assert not shared.cancelling()
        assert not ordinary.done() and not protective.done()
        release.set()
        for reader in (ordinary, protective):
            assert (await reader)["A"].last == 100.0
    finally:
        bot.stop_data_maintainers(verbose=False)
        for task in bot.maintainers.values():
            with pytest.raises(asyncio.CancelledError):
                await task


@pytest.mark.asyncio
@pytest.mark.parametrize("bot_type", ["base", "bitunix"])
@pytest.mark.parametrize("failure", ["rest", "stream", "rest_cancelled"])
async def test_close_attempts_all_resources_after_client_failure(bot_type, failure):
    from passivbot import Passivbot
    from exchanges.bitunix import BitunixBot

    calls = []

    class Client:
        def __init__(self, name):
            self.name = name

        async def close(self):
            calls.append(self.name)
            if failure == self.name:
                raise RuntimeError("test close failure")
            if failure == "rest_cancelled" and self.name == "rest":
                raise asyncio.CancelledError()

    cls = Passivbot if bot_type == "base" else BitunixBot
    bot = cls.__new__(cls)
    bot.cca, bot.ccp = Client("rest"), Client("stream")
    bot._close_live_event_pipeline = lambda **kwargs: calls.append("pipeline")
    error = asyncio.CancelledError if failure == "rest_cancelled" else RuntimeError
    with pytest.raises(error):
        await bot.close()
    assert calls == ["rest", "stream", "pipeline"]


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["error", "cancelled"])
async def test_close_preserves_first_failure_when_later_cleanup_also_fails(
    first, caplog
):
    from passivbot import Passivbot

    calls = []
    primary = (
        ValueError("first failure") if first == "error" else asyncio.CancelledError()
    )

    class Client:
        def __init__(self, name, error):
            self.name, self.error = name, error

        async def close(self):
            calls.append(self.name)
            raise self.error

    bot = Passivbot.__new__(Passivbot)
    bot.cca, bot.ccp = Client("rest", primary), Client(
        "stream", RuntimeError("stream-secret")
    )

    def pipeline(**kwargs):
        calls.append("pipeline")
        raise OSError("pipeline-secret")

    bot._close_live_event_pipeline = pipeline
    with pytest.raises(type(primary)) as raised:
        await bot.close()
    assert raised.value is primary
    assert calls == ["rest", "stream", "pipeline"]
    assert caplog.text.count("additional close failure") == 2
    assert "stream-secret" not in caplog.text and "pipeline-secret" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["bulk", "symbols"])
@pytest.mark.parametrize("release_cleanup", [True, False])
async def test_cancelled_close_finishes_one_bounded_quote_wait(
    strategy, release_cleanup
):
    from passivbot import Passivbot
    from functools import partial

    started, cancelled, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    calls = []

    async def fetch(*args):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            try:
                await release.wait()
            finally:
                calls.append("quote_stopped")
            raise

    provider = MarketSnapshotProvider(
        exchange_name="fake",
        fetch_tickers=fetch,
        fetch_tickers_for_symbols=fetch,
        ticker_strategy=strategy,
    )
    provider.wait_pending = partial(provider.wait_pending, timeout_seconds=0.05)
    reader = asyncio.create_task(provider.get_snapshots(["A"]))
    await started.wait()

    class Client:
        def __init__(self, name):
            self.name = name

        async def close(self):
            assert calls[0] == "quote_stopped"
            calls.append(self.name)

    bot = Passivbot.__new__(Passivbot)
    bot.market_snapshot_provider = provider
    bot.cca, bot.ccp = Client("rest"), Client("stream")
    bot._close_live_event_pipeline = lambda **kwargs: calls.append("pipeline")
    closer = asyncio.create_task(bot.close())
    await cancelled.wait()
    for _ in range(2):
        closer.cancel()
        await asyncio.sleep(0)
        assert not closer.done() and calls == []
    if release_cleanup:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(closer, 1.0)
    with pytest.raises(asyncio.CancelledError):
        await reader
    assert calls == ["quote_stopped", "rest", "stream", "pipeline"]
    assert provider.pending_tasks() == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["bulk", "symbols"])
async def test_shutdown_rejects_quote_request_from_late_execution_cycle(strategy):
    from passivbot import Passivbot
    from unittest.mock import AsyncMock

    permit = asyncio.Event()
    calls = []

    async def fetch(*args):
        calls.append("fetch")
        return {"A": {"bid": 99.0, "ask": 101.0, "last": 100.0}}

    provider = MarketSnapshotProvider(
        exchange_name="fake",
        fetch_tickers=fetch,
        fetch_tickers_for_symbols=fetch,
        ticker_strategy=strategy,
    )

    async def execution():
        await permit.wait()  # already entered cycle before shutdown
        with pytest.raises(MarketSnapshotUnavailable, match="shutting down"):
            await provider.get_snapshots(["A"])
        calls.append("execution_stopped")

    class Client:
        async def close(self):
            assert calls == ["execution_stopped"]
            calls.append("client_closed")

    bot = Passivbot.__new__(Passivbot)
    bot.market_snapshot_provider = provider
    bot.maintainers, bot.WS_ohlcvs_1m_tasks = {}, {}
    bot.cca, bot.ccp = Client(), None
    bot.monitor_publisher = None
    bot._shutdown_in_progress = False
    bot.stop_signal_received = False
    bot._monitor_emit_stop = lambda *args, **kwargs: None
    bot._monitor_flush_snapshot = AsyncMock()
    bot._close_live_event_pipeline = lambda **kwargs: True
    bot._emit_shutdown_stage = lambda stage, **kwargs: (
        permit.set() if stage == "execution_loop_waiting" else None
    )
    bot._execution_loop_task = asyncio.create_task(execution())
    await bot.shutdown_gracefully()
    await bot._execution_loop_task
    assert calls == ["execution_stopped", "client_closed"]
    assert provider.pending_tasks() == ()


@pytest.mark.asyncio
async def test_shutdown_blocks_cache_reads_and_retry_after_suppressed_cancellation():
    started = asyncio.Event()
    calls = []

    async def bulk():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return {}  # a connector can finish normally after cancellation

    async def symbols(names):
        calls.append(names)
        return {"A": {"bid": 99.0, "ask": 101.0, "last": 100.0}}

    provider = MarketSnapshotProvider(
        exchange_name="fake", fetch_tickers=bulk, fetch_tickers_for_symbols=symbols
    )
    reader = asyncio.create_task(provider.get_snapshots(["A"]))
    await started.wait()
    provider.begin_shutdown()
    with pytest.raises(MarketSnapshotUnavailable):
        await reader
    await provider.wait_pending()
    assert not calls and provider.pending_tasks() == ()
    provider._cache["A"] = provider._snapshot_from_ticker(
        "A", {"bid": 99.0, "ask": 101.0, "last": 100.0}, fetched_ms=int(utc_ms())
    )
    with pytest.raises(MarketSnapshotUnavailable, match="shutting down"):
        await provider.get_snapshots(["A"])
    with pytest.raises(MarketSnapshotUnavailable, match="shutting down"):
        provider.get_cached_snapshots(["A"], max_age_ms=5_000)


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["bulk", "symbols"])
@pytest.mark.parametrize("completed_before_close", [False, True])
async def test_close_reports_abandoned_quote_cleanup_failure(
    strategy, completed_before_close, caplog
):
    from passivbot import Passivbot

    started = asyncio.Event()
    primary = RuntimeError("connector-secret")
    calls = []

    async def fetch(*args):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            raise primary

    provider = MarketSnapshotProvider(
        exchange_name="fake",
        fetch_tickers=fetch,
        fetch_tickers_for_symbols=fetch,
        ticker_strategy=strategy,
    )
    reader = asyncio.create_task(provider.get_snapshots(["A"]))
    await started.wait()
    reader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reader
    if completed_before_close:
        owned = provider.pending_tasks()
        provider.begin_shutdown()
        await asyncio.wait(owned)

    class Client:
        async def close(self):
            calls.append("client_closed")

    bot = Passivbot.__new__(Passivbot)
    bot.market_snapshot_provider = provider
    bot.cca, bot.ccp = Client(), None
    bot._close_live_event_pipeline = lambda **kwargs: calls.append("pipeline")
    with pytest.raises(RuntimeError) as raised:
        await bot.close()
    assert raised.value is primary
    assert calls == ["client_closed", "pipeline"]
    assert provider.pending_tasks() == ()
    assert not provider._pending_failures
    assert (
        "report_cleanup_failure" in caplog.text
        and "connector-secret" not in caplog.text
    )
    await provider.wait_pending()  # delivered cleanup errors are not replayed


@pytest.mark.asyncio
async def test_shutdown_reports_failure_after_bounded_abandonment(monkeypatch, caplog):
    import live.market_snapshot as snapshots

    monkeypatch.setattr(snapshots, "SHARED_QUOTE_CANCEL_GRACE_SECONDS", 0.01)
    started, cancelled_twice, release = (
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
    )

    async def fetch():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled_twice.set()
                await release.wait()
                raise ValueError("late-secret")

    provider = MarketSnapshotProvider(exchange_name="fake", fetch_tickers=fetch)
    reader = asyncio.create_task(provider.get_snapshots(["A"]))
    await started.wait()
    reader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reader
    provider.begin_shutdown()
    await asyncio.sleep(0)
    await provider.wait_pending(timeout_seconds=0)
    assert cancelled_twice.is_set() and len(provider.pending_tasks()) == 1
    owned = provider.pending_tasks()
    release.set()
    await asyncio.wait(owned)
    with pytest.raises(ValueError):
        await provider.wait_pending()
    assert "report_cleanup_failure" in caplog.text and "late-secret" not in caplog.text
    await provider.wait_pending()


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["bulk", "symbols"])
@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("cache_only", [False, True])
async def test_completed_fatal_precedes_callback_cache_and_replacement(
    strategy, cached, cache_only
):
    started, release = asyncio.Event(), asyncio.Event()
    calls = 0
    primary = ValueError("private-connector-detail")

    async def fetch(*args):
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            await release.wait()
            raise primary
        return {"A": {"bid": 99.0, "ask": 101.0, "last": 100.0}}

    provider = MarketSnapshotProvider(
        exchange_name="fake",
        fetch_tickers=fetch,
        fetch_tickers_for_symbols=fetch,
        ticker_strategy=strategy,
    )
    abandoned = asyncio.create_task(provider.get_snapshots(["A"]))
    await started.wait()
    abandoned.cancel()
    with pytest.raises(asyncio.CancelledError):
        await abandoned
    owned = provider.pending_tasks()[0]
    if cached:
        provider._cache["A"] = provider._snapshot_from_ticker(
            "A", {"bid": 99.0, "ask": 101.0, "last": 100.0}, fetched_ms=int(utc_ms())
        )
    # The failing fetch runs first; the new reader then runs before its callbacks.
    release.set()

    async def read_before_callback():
        assert owned.done() and not provider._pending_failures
        if cache_only:
            return provider.get_cached_snapshots(["A"], max_age_ms=5_000)
        return await provider.get_snapshots(["A"])

    reader = asyncio.create_task(read_before_callback())
    with pytest.raises(ValueError) as raised:
        await reader
    assert raised.value is primary and calls == 1
    await asyncio.sleep(0)
    assert not provider._pending_failures  # callback cannot replay delivered failure
    assert (await provider.get_snapshots(["A"]))["A"].last == 100.0
    assert calls == (1 if cached else 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("lifecycle", ["cleanup_for_restart", "shutdown_gracefully"])
@pytest.mark.parametrize("strategy", ["bulk", "symbols"])
async def test_lifecycle_reports_failure_retained_before_shutdown(
    lifecycle, strategy, caplog
):
    from passivbot import Passivbot
    from unittest.mock import AsyncMock

    started, release = asyncio.Event(), asyncio.Event()
    primary = ValueError("private-failure-text")

    async def fetch(*args):
        started.set()
        await release.wait()
        raise primary

    provider = MarketSnapshotProvider(
        exchange_name="fake",
        fetch_tickers=fetch,
        fetch_tickers_for_symbols=fetch,
        ticker_strategy=strategy,
    )
    reader = asyncio.create_task(provider.get_snapshots(["A"]))
    await started.wait()
    reader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reader
    owned = provider.pending_tasks()
    release.set()
    await asyncio.wait(owned)
    assert (
        list(provider._pending_failures.values()) == [primary]
        and provider.pending_tasks() == ()
    )
    calls = []

    class Client:
        async def close(self):
            calls.append("client")

    bot = Passivbot.__new__(Passivbot)
    bot.market_snapshot_provider = provider
    bot.maintainers, bot.WS_ohlcvs_1m_tasks = {}, {}
    bot.cca, bot.ccp = Client(), None
    bot.monitor_publisher = None
    bot._shutdown_in_progress = False
    bot.stop_signal_received = False
    bot._monitor_emit_stop = lambda *args, **kwargs: None
    bot._monitor_flush_snapshot = AsyncMock()
    bot._close_live_event_pipeline = lambda **kwargs: True
    bot._emit_shutdown_stage = lambda *args, **kwargs: None
    await getattr(bot, lifecycle)()
    assert calls == ["client"] and not provider._pending_failures
    assert "quote cleanup failed" in caplog.text and "ValueError" in caplog.text
    assert "private-failure-text" not in caplog.text
    await provider.wait_pending()


@pytest.mark.asyncio
@pytest.mark.parametrize("external_cancel", [False, True])
async def test_close_bounds_all_clients_even_if_they_suppress_cancellation(
    external_cancel, caplog
):
    from passivbot import Passivbot

    started, release = asyncio.Event(), asyncio.Event()
    calls, owned = [], []

    class Client:
        def __init__(self, name):
            self.name = name

        async def close(self):
            owned.append(asyncio.current_task())
            calls.append(self.name)
            started.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                await release.wait()
                raise ValueError("late-private-text")

    bot = Passivbot.__new__(Passivbot)
    bot.cca, bot.ccp = Client("rest"), Client("stream")
    bot._close_live_event_pipeline = lambda **kwargs: calls.append("pipeline")
    t0 = asyncio.get_running_loop().time()
    closer = asyncio.create_task(bot.close())
    await started.wait()
    if external_cancel:
        closer.cancel()
    try:
        done, pending = await asyncio.wait({closer}, timeout=1.5)
        assert not pending, "cleanup swallowed cancellation and hung on another client"
        with pytest.raises(
            asyncio.CancelledError if external_cancel else asyncio.TimeoutError
        ):
            closer.result()
        assert asyncio.get_running_loop().time() - t0 < 1.5
        assert calls == ["rest", "stream", "pipeline"]
        assert len(owned) == 2 and all(t.cancelling() for t in owned)
    finally:
        release.set()
        await asyncio.gather(*owned, return_exceptions=True)
        await asyncio.sleep(0)
    assert "late-private-text" not in caplog.text


@pytest.mark.asyncio
async def test_graceful_shutdown_bounds_quote_that_ignores_repeated_cancellation(
    caplog,
):
    from passivbot import Passivbot
    from unittest.mock import AsyncMock

    started, release = asyncio.Event(), asyncio.Event()

    async def fetch():
        started.set()
        while not release.is_set():
            try:
                await release.wait()
            except asyncio.CancelledError:
                continue
        raise ValueError("private-late-quote")

    provider = MarketSnapshotProvider(exchange_name="fake", fetch_tickers=fetch)
    reader = asyncio.create_task(provider.get_snapshots(["A"]))
    await started.wait()
    reader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reader
    owned = provider.pending_tasks()
    calls = []

    class Client:
        async def close(self):
            calls.append("client")

    bot = Passivbot.__new__(Passivbot)
    bot.market_snapshot_provider = provider
    bot.maintainers, bot.WS_ohlcvs_1m_tasks = {}, {}
    bot.cca, bot.ccp = Client(), None
    bot.monitor_publisher = None
    bot._shutdown_in_progress = False
    bot.stop_signal_received = False
    bot._shutdown_maintainer_grace_seconds = 0.01
    bot._monitor_emit_stop = lambda *args, **kwargs: None
    bot._monitor_flush_snapshot = AsyncMock()
    bot._close_live_event_pipeline = lambda **kwargs: True
    bot._emit_shutdown_stage = lambda *args, **kwargs: None
    closer = asyncio.create_task(bot.shutdown_gracefully())
    try:
        _, pending = await asyncio.wait({closer}, timeout=1.5)
        assert not pending, "graceful shutdown exceeded its cancellation grace"
        closer.result()
        assert calls == ["client"]
    finally:
        release.set()
        await asyncio.gather(*owned, return_exceptions=True)
        await closer
    assert "private-late-quote" not in caplog.text
    assert "report_cleanup_failure" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "destination", ["reader", "cached_reader", "direct_close", "restart", "graceful"]
)
@pytest.mark.parametrize("callbacks_completed", [False, True])
async def test_all_abandoned_symbol_failures_reach_next_boundary(
    destination, callbacks_completed, caplog
):
    from passivbot import Passivbot
    from unittest.mock import AsyncMock

    release = asyncio.Event()
    started = {s: asyncio.Event() for s in ("A", "B")}
    failures = {"A": ValueError("private-A"), "B": RuntimeError("private-B")}
    calls = []

    async def fetch(symbols):
        symbol = symbols[0]
        calls.append(symbol)
        started[symbol].set()
        await release.wait()
        raise failures[symbol]

    provider = MarketSnapshotProvider(
        exchange_name="fake",
        fetch_tickers=None,
        fetch_tickers_for_symbols=fetch,
        ticker_strategy="symbols",
    )
    readers = [asyncio.create_task(provider.get_snapshots([s])) for s in ("A", "B")]
    await asyncio.gather(*(e.wait() for e in started.values()))
    for reader in readers:
        reader.cancel()
    await asyncio.gather(*readers, return_exceptions=True)
    owned = provider.pending_tasks()
    if destination == "cached_reader":
        provider._cache["A"] = provider._snapshot_from_ticker(
            "A", {"bid": 99.0, "ask": 101.0, "last": 100.0}, fetched_ms=int(utc_ms())
        )
    bot = Passivbot.__new__(Passivbot)
    bot.market_snapshot_provider = provider
    bot.maintainers, bot.WS_ohlcvs_1m_tasks = {}, {}
    bot.cca = bot.ccp = bot.monitor_publisher = None
    bot._shutdown_in_progress = False
    bot.stop_signal_received = False
    bot._monitor_emit_stop = lambda *args, **kwargs: None
    bot._monitor_flush_snapshot = AsyncMock()
    bot._close_live_event_pipeline = lambda **kwargs: True
    bot._emit_shutdown_stage = lambda *args, **kwargs: None
    groups = []
    original_raise = provider.raise_pending_failure

    def observe_boundary():
        try:
            original_raise()
        except ExceptionGroup as exc:
            groups.append(exc)
            raise

    provider.raise_pending_failure = observe_boundary
    release.set()
    if callbacks_completed:
        await asyncio.wait(owned)
        await asyncio.sleep(0)
        assert len(provider._pending_failures) == 2

    async def consume():
        assert all(task.done() for task in owned)
        if not callbacks_completed:
            assert not provider._pending_failures  # deterministic callback race
        if destination in ("reader", "cached_reader"):
            await provider.get_snapshots(["A"])
        elif destination == "direct_close":
            await bot.close()
        elif destination == "restart":
            await bot.cleanup_for_restart()
        else:
            await bot.shutdown_gracefully()

    task = asyncio.create_task(consume())
    if destination in ("restart", "graceful"):
        await task  # lifecycle reports errors and continues cleanup
    else:
        with pytest.raises(ExceptionGroup) as raised:
            await task
        assert raised.value is groups[0]
    assert len(groups) == 1 and groups[0].exceptions == tuple(failures.values())
    assert calls == ["A", "B"]  # no replacement I/O before fatal delivery
    assert not provider._pending_failures
    await asyncio.sleep(0)
    provider.raise_pending_failure()  # no callback replay
    assert "failure_count=2" in caplog.text
    assert "RuntimeError" in caplog.text and "ValueError" in caplog.text
    assert "private-A" not in caplog.text and "private-B" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("same_exception", [False, True])
async def test_active_reader_does_not_consume_other_abandoned_failure(same_exception):
    release = asyncio.Event()
    started = {s: asyncio.Event() for s in ("A", "B")}
    first = ValueError("first")
    failures = {"A": first, "B": first if same_exception else ValueError("second")}

    async def fetch(symbols):
        symbol = symbols[0]
        started[symbol].set()
        await release.wait()
        raise failures[symbol]

    provider = MarketSnapshotProvider(
        exchange_name="fake",
        fetch_tickers=None,
        fetch_tickers_for_symbols=fetch,
        ticker_strategy="symbols",
    )
    active = asyncio.create_task(provider.get_snapshots(["A"]))
    abandoned = asyncio.create_task(provider.get_snapshots(["B"]))
    await asyncio.gather(*(e.wait() for e in started.values()))
    abandoned.cancel()
    with pytest.raises(asyncio.CancelledError):
        await abandoned
    release.set()
    with pytest.raises(ValueError) as raised:
        await active
    assert raised.value is failures["A"]
    assert list(provider._pending_failures.values()) == [failures["B"]]
    with pytest.raises(ValueError) as raised:
        await provider.get_snapshots(["A"])
    assert raised.value is failures["B"]
    assert not provider._pending_failures
    provider.raise_pending_failure()


@pytest.mark.asyncio
@pytest.mark.parametrize("read_kind", ["cached", "same_key", "other_key"])
@pytest.mark.parametrize("callbacks_completed", [False, True])
@pytest.mark.parametrize("waiter_count", [1, 2])
async def test_unrelated_read_does_not_drain_failure_with_active_waiters(
    read_kind, callbacks_completed, waiter_count
):
    started, release, callback_seen = asyncio.Event(), asyncio.Event(), asyncio.Event()
    failure = ValueError("request-A-failure")
    calls = []

    async def fetch(symbols):
        calls.append(tuple(symbols))
        if len(calls) == 1:
            started.set()
            await release.wait()
            raise failure
        return {s: {"bid": 99.0, "ask": 101.0, "last": 100.0} for s in symbols}

    provider = MarketSnapshotProvider(
        exchange_name="fake",
        fetch_tickers=None,
        fetch_tickers_for_symbols=fetch,
        ticker_strategy="symbols",
    )
    readers = [
        asyncio.create_task(provider.get_snapshots(["A"])) for _ in range(waiter_count)
    ]
    await started.wait()
    owned = provider.pending_tasks()[0]
    assert provider._active_readers[owned] == waiter_count
    owned.add_done_callback(lambda _: callback_seen.set())
    if read_kind == "cached":
        provider._cache["B"] = provider._snapshot_from_ticker(
            "B", {"bid": 99.0, "ask": 101.0, "last": 100.0}, fetched_ms=int(utc_ms())
        )
    release.set()

    async def read_during_delivery():
        assert owned.done()
        if callbacks_completed:
            # One loop turn executes task callbacks, before original waiters resume.
            await asyncio.sleep(0)
            assert callback_seen.is_set()
        assert provider._active_readers[owned] == waiter_count
        symbol = "A" if read_kind == "same_key" else "B"
        return (await provider.get_snapshots([symbol]))[symbol]

    unrelated = asyncio.create_task(read_during_delivery())
    assert (await unrelated).last == 100.0
    for reader in readers:
        with pytest.raises(ValueError) as raised:
            await reader
        assert raised.value is failure
    assert not provider._pending_failures and not provider._active_readers
    provider.raise_pending_failure()
    assert len(calls) == (1 if read_kind == "cached" else 2)


@pytest.mark.asyncio
async def test_cancellation_after_fetch_completion_retains_undelivered_failure():
    started, release = asyncio.Event(), asyncio.Event()
    failure = ValueError("abandoned-at-completion")

    async def fetch():
        started.set()
        await release.wait()
        raise failure

    provider = MarketSnapshotProvider(exchange_name="fake", fetch_tickers=fetch)
    reader = asyncio.create_task(provider.get_snapshots(["A"]))
    await started.wait()
    owned = provider.pending_tasks()[0]
    release.set()

    async def abandon_before_resume():
        assert owned.done() and not reader.done()
        reader.cancel()

    await asyncio.create_task(abandon_before_resume())
    with pytest.raises(asyncio.CancelledError):
        await reader
    assert not provider._active_readers
    with pytest.raises(ValueError) as raised:
        await provider.get_snapshots(["A"])
    assert raised.value is failure
    assert not provider._pending_failures
    provider.raise_pending_failure()


@pytest.mark.asyncio
async def test_per_symbol_ticker_fallback_ccxt_binance_bitget_and_weex(monkeypatch):
    """Bulk/batch failures fall back to bounded per-symbol tickers with per-response timestamps and identity checks."""
    from types import SimpleNamespace
    from ccxt.base.errors import NetworkError
    from exchanges.binance import BinanceBot
    from exchanges.ccxt_bot import CCXTBot
    from exchanges.weex import WeexBot
    from live import market_snapshot as ms_mod
    import utils as utils_mod

    assert WeexBot.fetch_fallback_tickers_for_symbols is None

    sym_a, sym_b = "BTC/USDT:USDT", "ETH/USDT:USDT"
    markets = {
        sym_a: {"id": "BTCUSDT", "symbol": sym_a, "active": True},
        sym_b: {"id": "ETHUSDT", "symbol": sym_b, "active": True},
    }
    now_clock = [1_700_000_000_000]
    monkeypatch.setattr(utils_mod, "utc_ms", lambda: now_clock[0])
    monkeypatch.setattr(ms_mod, "utc_ms", lambda: now_clock[0])
    monkeypatch.setattr("exchanges.binance.utc_ms", lambda: now_clock[0])

    async def _bulk_down():
        raise NetworkError("bulk timeout")

    # 1. CCXT bounded per-symbol fallback succeeds and rejects mismatched returned symbols.
    async def _ccxt_ok(sym: str):
        return {"symbol": sym, "bid": 100.0, "ask": 100.2, "last": 100.1}

    c_bot = CCXTBot.__new__(CCXTBot)
    c_bot.exchange = "gateio"
    c_bot.markets_dict = markets
    c_bot.cca = SimpleNamespace(has={"fetchTicker": True}, fetch_ticker=_ccxt_ok)
    c_provider = MarketSnapshotProvider(
        exchange_name="gateio",
        fetch_tickers=_bulk_down,
        fetch_fallback_tickers_for_symbols=c_bot.fetch_fallback_tickers_for_symbols,
    )
    snaps = await c_provider.get_snapshots([sym_a, sym_b], max_age_ms=10_000)
    assert snaps[sym_a].last == pytest.approx(100.1)
    assert snaps[sym_b].last == pytest.approx(100.1)

    # Mismatched symbol is ignored.
    c_bot.cca = SimpleNamespace(
        has={"fetchTicker": True},
        fetch_ticker=lambda _s: asyncio.sleep(
            0, result={"symbol": sym_b, "bid": 200.0, "ask": 200.2, "last": 200.1}
        ),
    )
    assert await c_bot.fetch_fallback_tickers_for_symbols([sym_a]) == {}

    # 2. Per-response receipt timestamp prevents a slow sibling from making an expired quote look fresh.
    async def _ccxt_skew(sym: str):
        if sym == sym_b:
            await asyncio.sleep(0)
            now_clock[0] += 11_000
        return {"symbol": sym, "bid": 100.0, "ask": 100.2, "last": 100.1}

    c_bot.cca = SimpleNamespace(has={"fetchTicker": True}, fetch_ticker=_ccxt_skew)
    skew_provider = MarketSnapshotProvider(
        exchange_name="gateio",
        fetch_tickers=None,
        fetch_fallback_tickers_for_symbols=c_bot.fetch_fallback_tickers_for_symbols,
    )
    with pytest.raises(MarketSnapshotUnavailable):
        await skew_provider.get_snapshots([sym_a, sym_b], max_age_ms=10_000, prefer_symbols=True)

    # 3. Binance bookTicker fallback succeeds and respects per-response timestamps.
    now_clock[0] = 1_700_000_100_000

    async def _binance_ok(params: dict):
        return {"symbol": params["symbol"], "bidPrice": "50.0", "askPrice": "50.2"}

    b_bot = BinanceBot.__new__(BinanceBot)
    b_bot.exchange = "binance"
    b_bot.markets_dict = markets
    b_bot.symbol_ids = {sym_a: "BTCUSDT", sym_b: "ETHUSDT"}
    b_bot.cca = SimpleNamespace(fapipublic_get_ticker_bookticker=_binance_ok)
    b_provider = MarketSnapshotProvider(
        exchange_name="binance",
        fetch_tickers=_bulk_down,
        fetch_fallback_tickers_for_symbols=b_bot.fetch_fallback_tickers_for_symbols,
    )
    b_snaps = await b_provider.get_snapshots([sym_a, sym_b], max_age_ms=10_000)
    assert b_snaps[sym_a].last == pytest.approx(50.1)

    # 4. Bitget (ticker_strategy="symbols") falls back when symbol-batch times out.
    fb_calls: list[list[str]] = []

    async def _batch_down(_syms):
        raise NetworkError("batch timeout")

    async def _single_ok(syms):
        fb_calls.append(list(syms))
        return {s: {"bid": 75.0, "ask": 75.2, "last": 75.1} for s in syms}

    bg_provider = MarketSnapshotProvider(
        exchange_name="bitget",
        fetch_tickers=None,
        fetch_tickers_for_symbols=_batch_down,
        fetch_fallback_tickers_for_symbols=_single_ok,
        ticker_strategy="symbols",
    )
    bg_snaps = await bg_provider.get_snapshots([sym_a], max_age_ms=10_000)
    assert bg_snaps[sym_a].last == pytest.approx(75.1)
    assert fb_calls == [[sym_a]]


@pytest.mark.asyncio
async def test_retry_after_gating_dominant_backoff_not_supported_and_refresh_semantics():
    """Verify dominant Retry-After selection, backoff gating, primary NotSupported preservation, and refresh cutoffs."""
    from types import SimpleNamespace
    from ccxt.base.errors import ExchangeNotAvailable, NetworkError, NotSupported
    from exchanges.binance import BinanceBot
    from exchanges.ccxt_bot import CCXTBot
    from live import hsl_live, market_data
    from live.market_snapshot import MarketSnapshot
    from passivbot import Passivbot

    def _ra(delay: float) -> ExchangeNotAvailable:
        e = ExchangeNotAvailable(f"503 retry {delay}s")
        e.retry_after_seconds = delay
        return e

    # 1. Active CCXT, Binance, partition_market_quotes, HSL acquire_quotes, and raise_pending_failure
    #    all propagate the longest Retry-After (45s over 10s).
    syms = ["A/USDT:USDT", "B/USDT:USDT"]
    markets = {s: {"id": s.split("/")[0] + "USDT", "symbol": s, "active": True} for s in syms}
    ids = {s: s.split("/")[0] + "USDT" for s in syms}

    for kind in ("ccxt", "binance", "partition", "hsl"):
        both = asyncio.Event()
        started = 0

        async def _call(arg, **_kw):
            nonlocal started
            started += 1
            if started == 2:
                both.set()
            await both.wait()
            key = arg[0] if isinstance(arg, list) else (arg["symbol"] if isinstance(arg, dict) else arg)
            raise _ra(10.0 if key in (syms[0], "AUSDT") else 45.0)

        if kind == "ccxt":
            from live.market_snapshot import FallbackRequestGate

            ad = CCXTBot.__new__(CCXTBot)
            ad.exchange = "gateio"
            ad.markets_dict = markets
            ad.cca = SimpleNamespace(has={"fetchTicker": True}, fetch_ticker=_call)
            with pytest.raises(ExchangeNotAvailable) as exc:
                await ad.fetch_fallback_tickers_for_symbols(
                    syms, request_gate=FallbackRequestGate(max_concurrency=2)
                )
        elif kind == "binance":
            from live.market_snapshot import FallbackRequestGate

            ad = BinanceBot.__new__(BinanceBot)
            ad.exchange = "binance"
            ad.markets_dict = markets
            ad.symbol_ids = ids
            ad.cca = SimpleNamespace(fapipublic_get_ticker_bookticker=_call)
            with pytest.raises(ExchangeNotAvailable) as exc:
                await ad.fetch_fallback_tickers_for_symbols(
                    syms, request_gate=FallbackRequestGate(max_concurrency=2)
                )
        elif kind == "partition":
            async def _part_read(group):
                if len(group) > 1:
                    raise MarketSnapshotUnavailable("bulk failed")
                return await _call(group)

            with pytest.raises(ExchangeNotAvailable) as exc:
                await market_data.partition_market_quotes(syms, _part_read, max_age_ms=10_000)
        else:
            owner = hsl_live.Owner.__new__(hsl_live.Owner)
            owner.bot = SimpleNamespace(_get_orchestrator_market_snapshots=_call)
            owner.quotes = {}
            owner._quote_tasks = {}
            owner._quote_started = {}
            owner._discard_quote_tasks = set()
            owner._quote_cursor = 0
            with pytest.raises(ExchangeNotAvailable) as exc:
                await owner.acquire_quotes(syms)
        assert getattr(exc.value, "retry_after_seconds", None) == 45.0

    # Concurrent abandoned Retry-After failures raise dominant typed backoff (not ExceptionGroup).
    p_pend = MarketSnapshotProvider(exchange_name="gateio", fetch_tickers=None)
    t1, t2 = asyncio.create_task(asyncio.sleep(0)), asyncio.create_task(asyncio.sleep(0))
    await asyncio.gather(t1, t2)
    err_long = _ra(45.0)
    p_pend._pending_failures[t1] = _ra(10.0)
    p_pend._pending_failures[t2] = err_long
    with pytest.raises(ExchangeNotAvailable) as exc_pend:
        p_pend.raise_pending_failure()
    assert exc_pend.value is err_long

    # 2. Primary bulk/symbol-batch NotSupported still surfaces after reader cancellation.
    for strategy in ("bulk", "symbols"):
        gate = asyncio.Event()

        async def _ns(*_a):
            await gate.wait()
            raise NotSupported("disabled")

        p_ns = MarketSnapshotProvider(
            exchange_name="gateio",
            fetch_tickers=_ns if strategy == "bulk" else None,
            fetch_tickers_for_symbols=_ns if strategy == "symbols" else None,
            ticker_strategy=strategy,
        )
        p_ns._cache[syms[0]] = MarketSnapshot(
            symbol=syms[0], bid=10.0, ask=10.2, last=10.1, fetched_ms=int(utc_ms()), source="fetch_tickers"
        )
        task = asyncio.create_task(p_ns.get_snapshots([syms[1]], max_age_ms=10_000))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        gate.set()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        with pytest.raises(NotSupported):
            await p_ns.get_snapshots([syms[0]], max_age_ms=10_000)

    # 3. Forced refresh rejects pre-refresh cache for unreturned symbols, keeps Bitunix WS receipts,
    #    and split forced refresh preserves fresh held quotes from the bulk pass.
    now_real = int(utc_ms())
    p_ref = MarketSnapshotProvider(
        exchange_name="gateio",
        fetch_tickers=lambda: asyncio.sleep(0, result={syms[0]: {"bid": 10.0, "ask": 10.2, "last": 10.1}}),
    )
    p_ref._cache[syms[1]] = MarketSnapshot(
        symbol=syms[1], bid=20.0, ask=20.2, last=20.1, fetched_ms=now_real - 4_000, source="fetch_tickers"
    )
    with pytest.raises(MarketSnapshotUnavailable):
        await p_ref.get_snapshots(syms, max_age_ms=15_000, refresh=True)

    ws_ts = int(utc_ms()) - 1_500
    p_bu = MarketSnapshotProvider(
        exchange_name="bitunix",
        fetch_tickers=None,
        fetch_market_tickers_for_symbols=lambda ss, *, max_age_ms: asyncio.sleep(
            0, result={s: {"bid": 100.0, "ask": 100.2, "last": 100.1, "snapshot_received_ms": ws_ts} for s in ss}
        ),
        ticker_strategy="symbols",
    )
    bu = await p_bu.get_snapshots(syms, max_age_ms=5_000, refresh=True)
    assert bu[syms[0]].fetched_ms == ws_ts

    split_p = MarketSnapshotProvider(
        exchange_name="gateio",
        fetch_tickers=lambda: asyncio.sleep(0, result={syms[0]: {"bid": 50.0, "ask": 50.2, "last": 50.1}}),
        fetch_fallback_tickers_for_symbols=lambda _s: (_ for _ in ()).throw(NetworkError("down")),
    )
    bot = SimpleNamespace(
        exchange="gateio",
        market_snapshot_provider=split_p,
        positions={syms[0]: {"long": {"size": 1.0}}},
        open_orders={},
        _live_market_snapshot_max_age_ms=lambda: 10_000,
        _live_market_snapshot_fetch_max_age_ms=lambda: 5_000,
        _log_symbols=lambda ss, limit=12: ",".join(list(ss)[:limit]),
        _record_market_snapshot_surface=lambda ss, snaps: None,
        _emit_live_event=lambda *a, **k: None,
    )
    bot._get_orchestrator_market_snapshots = (
        lambda ss, record_surface=True, refresh=False, prefer_symbols=False: market_data.get_orchestrator_market_snapshots(
            bot, ss, refresh=refresh, prefer_symbols=prefer_symbols
        )
    )
    split_out = await Passivbot._get_ordinary_market_snapshots(bot, syms, refresh=True, record_surface=False)
    assert syms[0] in split_out and syms[1] not in split_out


@pytest.mark.asyncio
async def test_r12_protective_budget_prefer_fallback_same_ms_refresh_and_missing_batch(monkeypatch):
    """Verify cohort fallback budget/backoff, prefer_symbols primary retry, generation refresh, and missing-symbol batch fallback."""
    from types import SimpleNamespace
    from ccxt.base.errors import NetworkError, RateLimitExceeded
    from live import hsl_live, market_data, market_snapshot as ms_mod
    from passivbot import Passivbot
    import passivbot as pb_mod

    def _rl(delay: float) -> RateLimitExceeded:
        err = RateLimitExceeded(f"rl-{delay}")
        err.retry_after_seconds = delay
        return err

    # 1a. >20 symbols in protective split must NOT fan out single-symbol fallback requests
    syms24 = [f"S{i}/USDT:USDT" for i in range(24)]
    fb24_calls = []
    bulk24_calls = 0

    async def bulk24():
        nonlocal bulk24_calls
        bulk24_calls += 1
        raise NetworkError("bulk down")

    async def fb24(ss):
        fb24_calls.append(tuple(ss))
        return {}

    p24 = MarketSnapshotProvider(
        exchange_name="binance",
        fetch_tickers=bulk24,
        fetch_fallback_tickers_for_symbols=fb24,
    )
    bot24 = SimpleNamespace(
        exchange="binance",
        market_snapshot_provider=p24,
        positions={s: {"long": {"size": 1.0}} for s in syms24},
        _live_market_snapshot_max_age_ms=lambda: 10_000,
        _live_market_snapshot_fetch_max_age_ms=lambda: 5_000,
        _log_symbols=lambda ss, limit=12: ",".join(list(ss)[:limit]),
        _hsl_protective_unavailable_symbols=set(),
        _record_market_snapshot_surface=lambda ss, snaps: None,
    )
    bot24._get_orchestrator_market_snapshots = (
        lambda ss, record_surface=True, refresh=False, prefer_symbols=False, allow_symbol_fallback=True: (
            market_data.get_orchestrator_market_snapshots(
                bot24,
                ss,
                refresh=refresh,
                prefer_symbols=prefer_symbols,
                allow_symbol_fallback=allow_symbol_fallback,
            )
        )
    )
    with pytest.raises(Exception):
        await Passivbot.calc_protective_panic_ideal_orders_orchestrator(
            bot24,
            target_psides_by_symbol={s: {"long"} for s in syms24},
        )
    assert fb24_calls == []
    assert bulk24_calls == 2

    # 1b. <=20 symbols in protective split: serialized wire fallback stops immediately on first backoff,
    #     and concurrent in-flight split backoffs propagate the dominant 45s delay.
    syms8 = [f"P{i}/USDT:USDT" for i in range(8)]
    in_flight = 0
    max_in_flight = 0
    fb8_calls = []
    bulk8_calls = 0

    async def bulk8():
        nonlocal bulk8_calls
        bulk8_calls += 1
        if bulk8_calls == 1:
            return {syms8[0]: {"bid": 10.0, "ask": 10.2, "last": 10.1}}
        raise NetworkError("bulk down")

    async def fb8(ss):
        nonlocal in_flight, max_in_flight
        sym = ss[0]
        fb8_calls.append(sym)
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        try:
            await asyncio.sleep(0.01)
            raise _rl(45.0)
        finally:
            in_flight -= 1

    p8 = MarketSnapshotProvider(
        exchange_name="binance",
        fetch_tickers=bulk8,
        fetch_fallback_tickers_for_symbols=fb8,
    )
    bot8 = SimpleNamespace(
        exchange="binance",
        market_snapshot_provider=p8,
        positions={s: {"long": {"size": 1.0}} for s in syms8},
        _live_market_snapshot_max_age_ms=lambda: 10_000,
        _live_market_snapshot_fetch_max_age_ms=lambda: 5_000,
        _log_symbols=lambda ss, limit=12: ",".join(list(ss)[:limit]),
        _hsl_protective_unavailable_symbols=set(),
        _record_market_snapshot_surface=lambda ss, snaps: None,
    )
    bot8._get_orchestrator_market_snapshots = (
        lambda ss, record_surface=True, refresh=False, prefer_symbols=False, allow_symbol_fallback=True: (
            market_data.get_orchestrator_market_snapshots(
                bot8,
                ss,
                refresh=refresh,
                prefer_symbols=prefer_symbols,
                allow_symbol_fallback=allow_symbol_fallback,
            )
        )
    )
    with pytest.raises(RateLimitExceeded) as exc8:
        await Passivbot.calc_protective_panic_ideal_orders_orchestrator(
            bot8,
            target_psides_by_symbol={s: {"long"} for s in syms8},
        )
    assert max_in_flight == 1
    assert len(fb8_calls) == 1
    assert getattr(exc8.value, "retry_after_seconds", None) == 45.0

    # Dominant backoff selection across concurrent in-flight protective split tasks
    gate_dom = asyncio.Event()

    async def dom_orch(ss, record_surface=True, refresh=False, prefer_symbols=False, allow_symbol_fallback=True):
        if len(ss) > 1:
            raise MarketSnapshotUnavailable("cohort fail")
        if ss[0] == syms8[0]:
            await asyncio.sleep(0.01)
            gate_dom.set()
            raise _rl(10.0)
        if ss[0] == syms8[1]:
            await gate_dom.wait()
            await asyncio.sleep(0.01)
            raise _rl(45.0)
        await asyncio.sleep(0.02)
        return {}

    bot_dom = SimpleNamespace(
        exchange="binance",
        positions={s: {"long": {"size": 1.0}} for s in syms8[:4]},
        _live_market_snapshot_max_age_ms=lambda: 10_000,
        _live_market_snapshot_fetch_max_age_ms=lambda: 5_000,
        _log_symbols=lambda ss, limit=12: ",".join(list(ss)[:limit]),
        _hsl_protective_unavailable_symbols=set(),
        _record_market_snapshot_surface=lambda ss, snaps: None,
        _get_orchestrator_market_snapshots=dom_orch,
    )
    with pytest.raises(RateLimitExceeded) as exc_dom:
        await Passivbot.calc_protective_panic_ideal_orders_orchestrator(
            bot_dom,
            target_psides_by_symbol={s: {"long"} for s in syms8[:4]},
        )
    assert getattr(exc_dom.value, "retry_after_seconds", None) == 45.0

    # 1c. 8-slot HSL quote owner stops starting fallback requests after first rate limit
    hsl_fb_calls = []

    async def hsl_bulk():
        raise NetworkError("bulk down")

    async def hsl_fb(ss):
        hsl_fb_calls.append(ss[0])
        raise _rl(20.0)

    p_hsl = MarketSnapshotProvider(
        exchange_name="binance",
        fetch_tickers=hsl_bulk,
        fetch_fallback_tickers_for_symbols=hsl_fb,
    )
    bot_hsl = SimpleNamespace(
        exchange="binance",
        market_snapshot_provider=p_hsl,
        _live_market_snapshot_max_age_ms=lambda: 10_000,
        _live_market_snapshot_fetch_max_age_ms=lambda: 5_000,
        _log_symbols=lambda ss, limit=12: ",".join(list(ss)[:limit]),
        _record_market_snapshot_surface=lambda ss, snaps: None,
    )
    bot_hsl._get_orchestrator_market_snapshots = (
        lambda ss, record_surface=True, refresh=False, prefer_symbols=False, allow_symbol_fallback=True: (
            market_data.get_orchestrator_market_snapshots(
                bot_hsl,
                ss,
                refresh=refresh,
                prefer_symbols=prefer_symbols,
                allow_symbol_fallback=allow_symbol_fallback,
            )
        )
    )
    owner = hsl_live.Owner.__new__(hsl_live.Owner)
    owner.bot = bot_hsl
    owner._quote_tasks = {}
    owner._quote_started = {}
    owner._discard_quote_tasks = set()
    owner._quote_cursor = 0
    with pytest.raises(RateLimitExceeded) as exc_hsl:
        await owner.acquire_quotes(syms8)
    assert len(hsl_fb_calls) == 1
    assert getattr(exc_hsl.value, "retry_after_seconds", None) == 20.0

    # 2. prefer_symbols returning no usable row falls through to primary bulk retry
    bulk_retry_calls = 0

    async def bulk_recovers():
        nonlocal bulk_retry_calls
        bulk_retry_calls += 1
        return {"HELD/USDT:USDT": {"bid": 99.0, "ask": 101.0, "last": 100.0}}

    p_pref = MarketSnapshotProvider(
        exchange_name="binance",
        fetch_tickers=bulk_recovers,
        fetch_fallback_tickers_for_symbols=lambda _s: asyncio.sleep(0, result={}),
    )
    got = await p_pref.get_snapshots(["HELD/USDT:USDT"], max_age_ms=5_000, prefer_symbols=True)
    assert bulk_retry_calls == 1
    assert got["HELD/USDT:USDT"].last == 100.0

    # 3. Same-millisecond forced Bitunix split must NOT reuse pre-existing cached held quote
    fixed_now = 1_700_000_000_000
    monkeypatch.setattr(ms_mod, "utc_ms", lambda: fixed_now)
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: fixed_now)
    targeted_calls = []

    async def bitunix_targeted(ss, *, max_age_ms=10_000):
        targeted_calls.append(tuple(ss))
        if len(targeted_calls) == 1:
            return {"HELD/USDT:USDT": {"bid": 50.0, "ask": 50.2, "last": 50.1, "snapshot_received_ms": fixed_now}}
        if "FLAT/USDT:USDT" in ss:
            return {"FLAT/USDT:USDT": {"bid": 10.0, "ask": 10.2, "last": 10.1, "snapshot_received_ms": fixed_now - 2_000}}
        return {}

    p_same_ms = MarketSnapshotProvider(
        exchange_name="bitunix",
        fetch_tickers=None,
        fetch_market_tickers_for_symbols=bitunix_targeted,
        ticker_strategy="symbols",
    )
    await p_same_ms.get_snapshots(["HELD/USDT:USDT"], max_age_ms=5_000)
    bot_bu = SimpleNamespace(
        exchange="bitunix",
        market_snapshot_provider=p_same_ms,
        positions={"HELD/USDT:USDT": {"long": {"size": 1.0}}},
        open_orders={},
        _live_market_snapshot_max_age_ms=lambda: 10_000,
        _live_market_snapshot_fetch_max_age_ms=lambda: 5_000,
        _log_symbols=lambda ss, limit=12: ",".join(list(ss)[:limit]),
        _record_market_snapshot_surface=lambda ss, snaps: None,
        _emit_live_event=lambda *a, **k: None,
    )
    bot_bu._get_orchestrator_market_snapshots = (
        lambda ss, record_surface=True, refresh=False, prefer_symbols=False, allow_symbol_fallback=True: (
            market_data.get_orchestrator_market_snapshots(
                bot_bu,
                ss,
                refresh=refresh,
                prefer_symbols=prefer_symbols,
                allow_symbol_fallback=allow_symbol_fallback,
            )
        )
    )
    with pytest.raises(MarketSnapshotUnavailable):
        await Passivbot._get_ordinary_market_snapshots(
            bot_bu, ["HELD/USDT:USDT", "FLAT/USDT:USDT"], refresh=True, record_surface=False
        )
    assert ("HELD/USDT:USDT",) in targeted_calls
    assert ("FLAT/USDT:USDT",) not in targeted_calls

    # 4. Successful bulk omitting B falls back to per-symbol when missing-symbol batch fails transiently
    p_miss = MarketSnapshotProvider(
        exchange_name="bitget",
        fetch_tickers=lambda: asyncio.sleep(0, result={"A/USDT:USDT": {"bid": 10.0, "ask": 10.2, "last": 10.1}}),
        fetch_tickers_for_symbols=lambda _s: (_ for _ in ()).throw(NetworkError("batch down")),
        fetch_fallback_tickers_for_symbols=lambda ss: asyncio.sleep(
            0, result={s: {"bid": 20.0, "ask": 20.2, "last": 20.1} for s in ss}
        ),
    )
    got_miss = await p_miss.get_snapshots(["A/USDT:USDT", "B/USDT:USDT"], max_age_ms=5_000)
    assert got_miss["A/USDT:USDT"].last == 10.1
    assert got_miss["B/USDT:USDT"].last == 20.1


@pytest.mark.asyncio
async def test_r13_shared_wire_gate_lighter_opt_out_and_structured_fallback_events():
    """Verify shared wire-level gate across overlapping cohorts, Lighter opt-out, and structured fallback events."""
    from types import SimpleNamespace
    from ccxt.base.errors import NetworkError, RateLimitExceeded
    from exchanges.binance import BinanceBot
    from exchanges.ccxt_bot import CCXTBot
    from exchanges.lighter import LighterBot
    from live.event_bus import EventTypes, LiveEvent, ReasonCodes, format_console_event
    from passivbot import Passivbot

    def _rl(delay: float) -> RateLimitExceeded:
        err = RateLimitExceeded(f"rl-{delay}")
        err.retry_after_seconds = delay
        return err

    # 1. Overlapping 8-symbol cohorts on ONE provider stay <=4 concurrent wire calls
    #    and start 0 new wire calls after the first 45s backoff (Binance + generic CCXT/Bybit).
    for exchange in ("binance", "bybit"):
        c1 = [f"A{i}/USDT:USDT" for i in range(8)]
        c2 = [f"B{i}/USDT:USDT" for i in range(8)]
        all_syms = c1 + c2
        in_flight = 0
        max_in_flight = 0
        started_after_rl = 0
        rl_seen = False
        first_rl_sent = asyncio.Event()

        async def _wire(sym_id):
            nonlocal in_flight, max_in_flight, started_after_rl, rl_seen
            if rl_seen:
                started_after_rl += 1
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            try:
                if not rl_seen:
                    await asyncio.sleep(0.01)
                    rl_seen = True
                    first_rl_sent.set()
                    raise _rl(45.0)
                await first_rl_sent.wait()
                await asyncio.sleep(0.02)
                if exchange == "binance":
                    return {"symbol": sym_id, "bidPrice": "10.0", "askPrice": "10.2"}
                return {"symbol": sym_id, "bid": 10.0, "ask": 10.2, "last": 10.1}
            finally:
                in_flight -= 1

        if exchange == "binance":
            bot = BinanceBot.__new__(BinanceBot)
            bot.exchange = "binance"
            bot.markets_dict = {s: {"id": s.split("/")[0] + "USDT"} for s in all_syms}
            bot.symbol_ids = {s: s.split("/")[0] + "USDT" for s in all_syms}
            bot.cca = SimpleNamespace(
                fapipublic_get_ticker_bookticker=lambda params: _wire(params["symbol"])
            )
            fb_fn = bot.fetch_fallback_tickers_for_symbols
        else:
            bot = CCXTBot.__new__(CCXTBot)
            bot.exchange = "bybit"
            bot.markets_dict = {s: {"id": s} for s in all_syms}
            bot.cca = SimpleNamespace(
                has={"fetchTicker": True},
                fetch_ticker=lambda sym: _wire(sym),
            )
            fb_fn = bot.fetch_fallback_tickers_for_symbols

        prov = MarketSnapshotProvider(
            exchange_name=exchange,
            fetch_tickers=lambda: (_ for _ in ()).throw(NetworkError("bulk down")),
            fetch_fallback_tickers_for_symbols=fb_fn,
        )
        res1, res2 = await asyncio.gather(
            prov.get_snapshots(c1, max_age_ms=5_000),
            prov.get_snapshots(c2, max_age_ms=5_000),
            return_exceptions=True,
        )
        assert max_in_flight <= 4, f"{exchange} peak concurrency {max_in_flight} > 4"
        assert started_after_rl == 0, f"{exchange} started {started_after_rl} wire calls after 45s RL"
        assert isinstance(res1, RateLimitExceeded) and getattr(res1, "retry_after_seconds", None) == 45.0
        assert isinstance(res2, RateLimitExceeded) and getattr(res2, "retry_after_seconds", None) == 45.0

    # 2. Lighter opts out of ticker-only fallback
    assert LighterBot.fetch_fallback_tickers_for_symbols is None
    lighter_bot = LighterBot.__new__(LighterBot)
    assert getattr(lighter_bot, "fetch_fallback_tickers_for_symbols", None) is None

    # 3. Structured market.snapshot_fallback events distinguish used, blocked, and recovered
    emitted_events: list[LiveEvent] = []

    def _emit_live_event(event_type, *, level="info", component="", tags=(), cycle_id=None, status=None, reason_code=None, data=None, **kw):
        ev = LiveEvent(
            event_type=event_type,
            level=level,
            component=component,
            tags=tuple(tags),
            cycle_id=cycle_id,
            status=status,
            reason_code=reason_code,
            data=dict(data or {}),
        )
        emitted_events.append(ev)
        return ev

    obs_bot = SimpleNamespace(
        exchange="gateio",
        _emit_live_event=_emit_live_event,
        _current_live_event_cycle_id="c1",
    )
    obs_bot._handle_market_snapshot_fallback_event = (
        lambda payload: Passivbot._handle_market_snapshot_fallback_event(obs_bot, payload)
    )

    bulk_mode = {"fail": True}
    fb_mode = {"empty": False}

    async def _bulk():
        if bulk_mode["fail"]:
            raise NetworkError("bulk down")
        return {
            "A/USDT:USDT": {"bid": 10.0, "ask": 10.2, "last": 10.1},
            "B/USDT:USDT": {"bid": 20.0, "ask": 20.2, "last": 20.1},
        }

    async def _fb(ss):
        if fb_mode["empty"]:
            return {}
        return {s: {"bid": 10.0, "ask": 10.2, "last": 10.1} for s in ss}

    p_ev = MarketSnapshotProvider(
        exchange_name="gateio",
        fetch_tickers=_bulk,
        fetch_fallback_tickers_for_symbols=_fb,
    )
    p_ev.set_fallback_observer(obs_bot._handle_market_snapshot_fallback_event)

    # 3a. >20 symbols blocked
    with pytest.raises(MarketSnapshotUnavailable):
        await p_ev.get_snapshots([f"X{i}/USDT:USDT" for i in range(21)], max_age_ms=5_000)
    assert len(emitted_events) == 1
    assert emitted_events[-1].event_type == EventTypes.MARKET_SNAPSHOT_FALLBACK
    assert emitted_events[-1].status == "skipped"
    assert emitted_events[-1].reason_code == ReasonCodes.MARKET_SNAPSHOT_FALLBACK_BLOCKED
    assert emitted_events[-1].data["budget_limit"] == 20
    assert "[market] snapshot_fallback status=skipped" in format_console_event(emitted_events[-1])

    # 3b. Empty/unusable fallback must NOT emit a "used" event
    fb_mode["empty"] = True
    with pytest.raises(MarketSnapshotUnavailable):
        await p_ev.get_snapshots(["A/USDT:USDT"], max_age_ms=5_000)
    assert len(emitted_events) == 1

    # 3c. Successful fallback use emits degraded/used with incrementing consecutive_count
    fb_mode["empty"] = False
    await p_ev.get_snapshots(["A/USDT:USDT", "B/USDT:USDT"], max_age_ms=5_000, refresh=True)
    assert len(emitted_events) == 2
    assert emitted_events[-1].status == "degraded"
    assert emitted_events[-1].reason_code == ReasonCodes.MARKET_SNAPSHOT_FALLBACK_USED
    assert emitted_events[-1].data["recovered_count"] == 2
    assert emitted_events[-1].data["consecutive_count"] == 1
    assert "[market] snapshot_fallback status=degraded" in format_console_event(emitted_events[-1])

    await p_ev.get_snapshots(["A/USDT:USDT"], max_age_ms=5_000, refresh=True)
    assert len(emitted_events) == 3
    assert emitted_events[-1].data["consecutive_count"] == 2

    # 3d. Primary recovery emits recovered once and resets consecutive_count
    bulk_mode["fail"] = False
    await p_ev.get_snapshots(["A/USDT:USDT", "B/USDT:USDT"], max_age_ms=5_000, refresh=True)
    assert len(emitted_events) == 4
    assert emitted_events[-1].status == "recovered"
    assert emitted_events[-1].level == "info"
    assert emitted_events[-1].reason_code == ReasonCodes.MARKET_SNAPSHOT_FALLBACK_RECOVERED
    assert emitted_events[-1].data["consecutive_count"] == 2
    assert "[market] snapshot_fallback status=recovered" in format_console_event(emitted_events[-1])

    # Second primary success does NOT emit duplicate recovery event
    await p_ev.get_snapshots(["A/USDT:USDT"], max_age_ms=5_000, refresh=True)
    assert len(emitted_events) == 4


@pytest.mark.asyncio
async def test_r14_embargo_preserved_on_primary_success_shared_event_once_crossed_quote_and_native_last():
    """Verify primary success preserves active backoff embargo, crossed quote skips recovery, shared fallback counts once, and generic fallback rejects missing native last."""
    from types import SimpleNamespace
    from ccxt.base.errors import NetworkError, RateLimitExceeded
    from exchanges.ccxt_bot import CCXTBot
    from live.event_bus import EventTypes, LiveEvent, LiveEventPipeline, ReasonCodes

    def _rl(delay: float) -> RateLimitExceeded:
        err = RateLimitExceeded(f"rl-{delay}")
        err.retry_after_seconds = delay
        return err

    # 1. An already-in-flight primary bulk success during an active 45s embargo must NOT clear the embargo
    bulk_started = asyncio.Event()
    bulk_release = asyncio.Event()
    bulk_call_n = 0
    fb_wire_calls = 0

    async def _bulk_emb():
        nonlocal bulk_call_n
        bulk_call_n += 1
        if bulk_call_n == 1:
            raise NetworkError("bulk down")
        bulk_started.set()
        await bulk_release.wait()
        return {"A/USDT:USDT": {"bid": 10.0, "ask": 10.2, "last": 10.1}}

    fb_in_flight = asyncio.Event()
    fb_release = asyncio.Event()

    async def _fb_emb(ss):
        nonlocal fb_wire_calls
        fb_wire_calls += 1
        fb_in_flight.set()
        await fb_release.wait()
        raise _rl(45.0)

    p_emb = MarketSnapshotProvider(
        exchange_name="bybit",
        fetch_tickers=_bulk_emb,
        fetch_fallback_tickers_for_symbols=_fb_emb,
    )
    t_fb_emb = asyncio.create_task(p_emb.get_snapshots(["A/USDT:USDT"], max_age_ms=5_000))
    await fb_in_flight.wait()
    # Start an unrelated primary bulk request BEFORE the 45s backoff arrives
    t_bulk_emb = asyncio.create_task(p_emb.get_snapshots(["A/USDT:USDT"], max_age_ms=5_000, refresh=True))
    await bulk_started.wait()
    # Now the fallback returns 45s 429, then the already-in-flight primary bulk completes cleanly
    fb_release.set()
    with pytest.raises(RateLimitExceeded):
        await t_fb_emb
    assert fb_wire_calls == 1
    bulk_release.set()
    got_ok = await t_bulk_emb
    assert got_ok["A/USDT:USDT"].last == 10.1
    # Embargo remains active after the already-in-flight primary succeeded -> 0 new wire calls!
    with pytest.raises(RateLimitExceeded) as exc_emb:
        await p_emb.get_snapshots(["B/USDT:USDT"], max_age_ms=5_000, refresh=True)
    assert fb_wire_calls == 1
    assert getattr(exc_emb.value, "retry_after_seconds", None) == 45.0

    # 2. Shared fallback awaited by 3 concurrent readers emits ONCE (consecutive=1),
    #    and crossed primary quote (bid > ask) does NOT emit a recovery event.
    events_seen = []
    batch_mode = {"state": "fail"}

    async def _batch_fn(ss):
        if batch_mode["state"] == "fail":
            raise NetworkError("batch down")
        if batch_mode["state"] == "crossed":
            return {"A/USDT:USDT": {"bid": 102.0, "ask": 100.0, "last": 101.0}}
        return {"A/USDT:USDT": {"bid": 100.0, "ask": 102.0, "last": 101.0}}

    async def _slow_fb(ss):
        await asyncio.sleep(0.02)
        return {s: {"bid": 100.0, "ask": 102.0, "last": 101.0} for s in ss}

    p_shared = MarketSnapshotProvider(
        exchange_name="bitget",
        fetch_tickers=None,
        fetch_tickers_for_symbols=_batch_fn,
        fetch_fallback_tickers_for_symbols=_slow_fb,
        ticker_strategy="symbols",
        fallback_observer=lambda payload: events_seen.append(payload),
    )
    r1, r2, r3 = await asyncio.gather(
        p_shared.get_snapshots(["A/USDT:USDT"], max_age_ms=5_000, refresh=True),
        p_shared.get_snapshots(["A/USDT:USDT"], max_age_ms=5_000, refresh=True),
        p_shared.get_snapshots(["A/USDT:USDT"], max_age_ms=5_000, refresh=True),
    )
    assert r1["A/USDT:USDT"].last == r2["A/USDT:USDT"].last == r3["A/USDT:USDT"].last == 101.0
    assert len(events_seen) == 1
    assert events_seen[0]["status"] == "degraded"
    assert events_seen[0]["consecutive_count"] == 1

    # Crossed quote on primary fails closed and must NOT emit recovery
    batch_mode["state"] = "crossed"
    with pytest.raises(MarketSnapshotUnavailable):
        await p_shared.get_snapshots(["A/USDT:USDT"], max_age_ms=5_000, refresh=True)
    assert len(events_seen) == 1

    # Valid primary quote emits recovery once
    batch_mode["state"] = "valid"
    await p_shared.get_snapshots(["A/USDT:USDT"], max_age_ms=5_000, refresh=True)
    assert len(events_seen) == 2
    assert events_seen[1]["status"] == "recovered"

    # 3. Console throttle suppresses unchanged repeated degraded events within 60s
    #    while projecting status transitions (recovered) immediately.
    console_seen = []

    class _Sink:
        def write(self, event):
            console_seen.append(event)

    pipe = LiveEventPipeline(console_sink=_Sink(), start=False)
    base_ts = 1_700_000_000_000
    ev1 = LiveEvent(
        event_type=EventTypes.MARKET_SNAPSHOT_FALLBACK,
        level="warning",
        status="degraded",
        reason_code=ReasonCodes.MARKET_SNAPSHOT_FALLBACK_USED,
        ts_ms=base_ts,
        data={"primary_source": "fetch_tickers", "consecutive_count": 1},
    )
    ev2 = LiveEvent(
        event_type=EventTypes.MARKET_SNAPSHOT_FALLBACK,
        level="warning",
        status="degraded",
        reason_code=ReasonCodes.MARKET_SNAPSHOT_FALLBACK_USED,
        ts_ms=base_ts + 5_000,
        data={"primary_source": "fetch_tickers", "consecutive_count": 2},
    )
    ev3 = LiveEvent(
        event_type=EventTypes.MARKET_SNAPSHOT_FALLBACK,
        level="info",
        status="recovered",
        reason_code=ReasonCodes.MARKET_SNAPSHOT_FALLBACK_RECOVERED,
        ts_ms=base_ts + 10_000,
        data={"primary_source": "fetch_tickers", "consecutive_count": 2},
    )
    route = pipe.routes[EventTypes.MARKET_SNAPSHOT_FALLBACK]
    assert pipe._should_emit_throttled_sink("console", ev1, route) is True
    assert pipe._should_emit_throttled_sink("console", ev2, route) is False
    assert pipe._should_emit_throttled_sink("console", ev3, route) is True

    # 4. Generic CCXT fallback (e.g. Bybit) rejects missing native last trade (never substitutes bid)
    bybit_bot = CCXTBot.__new__(CCXTBot)
    bybit_bot.exchange = "bybit"
    bybit_bot.markets_dict = {"BTC/USDT:USDT": {"id": "BTCUSDT"}}
    bybit_bot.cca = SimpleNamespace(
        has={"fetchTicker": True},
        fetch_ticker=lambda sym: asyncio.sleep(
            0, result={"symbol": sym, "bid": 100.0, "ask": 102.0, "last": None}
        ),
    )
    native_events = []
    p_bybit = MarketSnapshotProvider(
        exchange_name="bybit",
        fetch_tickers=lambda: (_ for _ in ()).throw(NetworkError("bulk down")),
        fetch_fallback_tickers_for_symbols=bybit_bot.fetch_fallback_tickers_for_symbols,
        fallback_observer=lambda payload: native_events.append(payload),
    )
    with pytest.raises(MarketSnapshotUnavailable):
        await p_bybit.get_snapshots(["BTC/USDT:USDT"], max_age_ms=5_000)
    assert native_events == []


@pytest.mark.asyncio
async def test_r15_native_market_id_primary_backoff_embargo_and_symbol_scoped_recovery():
    """Verify native market ID validation with real CCXT Bybit parse_ticker, primary 429 stopping queued fallback, and symbol-scoped recovery."""
    import ccxt
    from ccxt.base.errors import NetworkError, RateLimitExceeded
    from exchanges.ccxt_bot import CCXTBot
    from live.event_bus import EventTypes, LiveEvent, LiveEventPipeline, ReasonCodes

    def _rl(delay: float) -> RateLimitExceeded:
        err = RateLimitExceeded(f"rl-{delay}")
        err.retry_after_seconds = delay
        return err

    # 1. Native market ID check via real CCXT Bybit parse_ticker:
    #    reject wrong known ID, wrong unknown ID, and missing ID; accept matching ID.
    ccxt_bybit = ccxt.bybit({"enableRateLimit": False})
    btc_market = {
        "id": "BTCUSDT",
        "symbol": "BTC/USDT:USDT",
        "base": "BTC",
        "quote": "USDT",
        "settle": "USDT",
        "linear": True,
        "swap": True,
        "contract": True,
        "active": True,
    }
    eth_market = {
        "id": "ETHUSDT",
        "symbol": "ETH/USDT:USDT",
        "base": "ETH",
        "quote": "USDT",
        "settle": "USDT",
        "linear": True,
        "swap": True,
        "contract": True,
        "active": True,
    }
    ccxt_bybit.markets = {"BTC/USDT:USDT": btc_market, "ETH/USDT:USDT": eth_market}
    ccxt_bybit.markets_by_id = {"BTCUSDT": [btc_market], "ETHUSDT": [eth_market]}

    raw_rows = [
        {"symbol": "ETHUSDT", "bid1Price": "100.0", "ask1Price": "101.0", "lastPrice": "100.5"},
        {"symbol": "UNKNOWNUSDT", "bid1Price": "100.0", "ask1Price": "101.0", "lastPrice": "100.5"},
        {"bid1Price": "100.0", "ask1Price": "101.0", "lastPrice": "100.5"},
        {"symbol": "BTCUSDT", "bid1Price": "100.0", "ask1Price": "101.0", "lastPrice": "100.5"},
    ]
    row_idx = {"i": 0}

    async def _bybit_fetch_ticker(sym):
        row = raw_rows[row_idx["i"]]
        row_idx["i"] += 1
        return ccxt_bybit.parse_ticker(row, btc_market)

    ccxt_bybit.fetch_ticker = _bybit_fetch_ticker
    bot_id = CCXTBot.__new__(CCXTBot)
    bot_id.exchange = "bybit"
    bot_id.markets_dict = {"BTC/USDT:USDT": btc_market, "ETH/USDT:USDT": eth_market}
    bot_id.cca = ccxt_bybit

    # Wrong known, wrong unknown, and missing ID must all be rejected
    for _ in range(3):
        out = await bot_id.fetch_fallback_tickers_for_symbols(["BTC/USDT:USDT"])
        assert out == {}
    # Matching ID accepted
    out = await bot_id.fetch_fallback_tickers_for_symbols(["BTC/USDT:USDT"])
    assert "BTC/USDT:USDT" in out and out["BTC/USDT:USDT"]["last"] == 100.5

    # 2. Primary bulk 429 Retry-After: 45 stops queued fallback requests immediately
    fb_started = asyncio.Event()
    fb_release = asyncio.Event()
    bulk_calls = 0
    fb_calls = []

    async def _primary_bulk():
        nonlocal bulk_calls
        bulk_calls += 1
        if bulk_calls == 1:
            raise NetworkError("bulk transient")
        raise _rl(45.0)

    async def _queued_fb(ss, *, request_gate=None):
        from live.market_snapshot import FallbackRequestGate

        gate = request_gate or FallbackRequestGate(max_concurrency=1)

        async def _one(sym):
            if gate.active_backoff() is not None:
                return sym, None
            async def _req():
                fb_calls.append(sym)
                if len(fb_calls) == 1:
                    fb_started.set()
                    await fb_release.wait()
                return {"bid": 10.0, "ask": 10.2, "last": 10.1}
            return sym, await gate.run(_req)

        res = await asyncio.gather(*(_one(s) for s in ss), return_exceptions=True)
        out_map = {}
        for item in res:
            if isinstance(item, BaseException):
                raise item
            sym, val = item
            if val is not None:
                out_map[sym] = val
        return out_map

    p_pri = MarketSnapshotProvider(
        exchange_name="binance",
        fetch_tickers=_primary_bulk,
        fetch_fallback_tickers_for_symbols=_queued_fb,
    )
    t_fb = asyncio.create_task(
        p_pri.get_snapshots([f"S{i}/USDT:USDT" for i in range(4)], max_age_ms=5_000)
    )
    await fb_started.wait()
    with pytest.raises(RateLimitExceeded) as exc_pri:
        await p_pri.get_snapshots(["Z/USDT:USDT"], max_age_ms=5_000)
    assert getattr(exc_pri.value, "retry_after_seconds", None) == 45.0
    fb_release.set()
    with pytest.raises(RateLimitExceeded) as exc_fb:
        await t_fb
    assert getattr(exc_fb.value, "retry_after_seconds", None) == 45.0
    assert fb_calls == ["S0/USDT:USDT"]

    # 3. Partial primary success (A from bulk, B still needing fallback) preserves streak and avoids console flapping
    seen = []
    b_mode = {"bulk_has_b": False}

    async def _bulk_ab():
        rows = {"A/USDT:USDT": {"bid": 10.0, "ask": 10.2, "last": 10.1}}
        if b_mode["bulk_has_b"]:
            rows["B/USDT:USDT"] = {"bid": 20.0, "ask": 20.2, "last": 20.1}
        return rows

    p_ab = MarketSnapshotProvider(
        exchange_name="bitget",
        fetch_tickers=_bulk_ab,
        fetch_tickers_for_symbols=lambda _s: (_ for _ in ()).throw(NetworkError("batch down")),
        fetch_fallback_tickers_for_symbols=lambda ss: asyncio.sleep(
            0, result={s: {"bid": 20.0, "ask": 20.2, "last": 20.1} for s in ss}
        ),
        fallback_observer=lambda payload: seen.append(payload),
    )
    for expected_streak in (1, 2, 3):
        got = await p_ab.get_snapshots(["A/USDT:USDT", "B/USDT:USDT"], max_age_ms=5_000, refresh=True)
        assert got["A/USDT:USDT"].last == 10.1 and got["B/USDT:USDT"].last == 20.1
        assert [e["status"] for e in seen] == ["degraded"] * expected_streak
        assert seen[-1]["consecutive_count"] == expected_streak

    # Verify console throttle projects only the first degraded event during the 3-read streak
    pipe = LiveEventPipeline(start=False)
    route = pipe.routes[EventTypes.MARKET_SNAPSHOT_FALLBACK]
    base_ts = 1_700_000_000_000
    projected = []
    for idx, payload in enumerate(seen):
        ev = LiveEvent(
            event_type=EventTypes.MARKET_SNAPSHOT_FALLBACK,
            level="warning",
            status=payload["status"],
            reason_code=ReasonCodes.MARKET_SNAPSHOT_FALLBACK_USED,
            ts_ms=base_ts + idx * 1_000,
            data=payload,
        )
        projected.append(pipe._should_emit_throttled_sink("console", ev, route))
    assert projected == [True, False, False]

    # Once primary returns B validly, recovery emits once with prior streak 3
    b_mode["bulk_has_b"] = True
    await p_ab.get_snapshots(["A/USDT:USDT", "B/USDT:USDT"], max_age_ms=5_000, refresh=True)
    assert [e["status"] for e in seen] == ["degraded", "degraded", "degraded", "recovered"]
    assert seen[-1]["consecutive_count"] == 3


@pytest.mark.asyncio
async def test_r16_ccxt_post_throttle_embargo_and_anchored_deadline(monkeypatch):
    """Verify fallback queued inside CCXT throttle aborts before transport on primary 429, and embargo deadline stays anchored to original response."""
    import ccxt.async_support as ccxt_async
    from ccxt.base.errors import NetworkError, RateLimitExceeded
    from exchanges.binance import BinanceBot
    from exchanges.ccxt_bot import CCXTBot
    from live import market_snapshot as ms_mod

    def _rl(delay: float) -> RateLimitExceeded:
        err = RateLimitExceeded(f"rl-{delay}")
        err.retry_after_seconds = delay
        return err

    # 1. Real CCXT async binanceusdm & bybit with enableRateLimit=True + maxRetriesOnFailure=2:
    #    fallback queued inside throttle() must NOT reach transport after primary 429.
    for venue in ("binance", "bybit"):
        throttle_entered = asyncio.Event()
        throttle_release = asyncio.Event()
        transport_calls = []

        if venue == "binance":
            client = ccxt_async.binanceusdm({"enableRateLimit": True, "options": {"maxRetriesOnFailure": 2}})
            market = {
                "id": "BTCUSDT", "symbol": "BTC/USDT:USDT", "base": "BTC", "quote": "USDT",
                "settle": "USDT", "linear": True, "swap": True, "contract": True, "active": True,
                "type": "swap",
            }
            bot = BinanceBot.__new__(BinanceBot)
            bot.exchange = "binance"
            bot.markets_dict = {"BTC/USDT:USDT": market}
            bot.symbol_ids = {"BTC/USDT:USDT": "BTCUSDT"}
            bot.cca = client
        else:
            client = ccxt_async.bybit({"enableRateLimit": True, "options": {"maxRetriesOnFailure": 2}})
            market = {
                "id": "BTCUSDT", "symbol": "BTC/USDT:USDT", "base": "BTC", "quote": "USDT",
                "settle": "USDT", "linear": True, "swap": True, "contract": True, "active": True,
                "type": "swap",
            }
            bot = CCXTBot.__new__(CCXTBot)
            bot.exchange = "bybit"
            bot.markets_dict = {"BTC/USDT:USDT": market}
            bot.cca = client

        client.markets = {"BTC/USDT:USDT": market}
        client.markets_by_id = {"BTCUSDT": [market]}

        async def _fake_throttle(cost=1):
            throttle_entered.set()
            await throttle_release.wait()

        async def _fake_fetch(url, method="GET", headers=None, body=None):
            transport_calls.append((method, url))
            return {}

        client.throttle = _fake_throttle
        client.fetch = _fake_fetch

        bulk_count = 0

        async def _bulk():
            nonlocal bulk_count
            bulk_count += 1
            if bulk_count == 1:
                raise NetworkError("bulk transient")
            raise _rl(45.0)

        prov = MarketSnapshotProvider(
            exchange_name=venue,
            fetch_tickers=_bulk,
            fetch_fallback_tickers_for_symbols=bot.fetch_fallback_tickers_for_symbols,
        )
        try:
            t_fb = asyncio.create_task(prov.get_snapshots(["BTC/USDT:USDT"], max_age_ms=5_000))
            await throttle_entered.wait()
            with pytest.raises(RateLimitExceeded) as exc_pri:
                await prov.get_snapshots(["BTC/USDT:USDT"], max_age_ms=5_000)
            assert getattr(exc_pri.value, "retry_after_seconds", None) == 45.0
            throttle_release.set()
            with pytest.raises(RateLimitExceeded) as exc_fb:
                await t_fb
            assert getattr(exc_fb.value, "retry_after_seconds", None) == 45.0
            assert transport_calls == [], f"{venue} dispatched fallback to transport after primary 429: {transport_calls}"
        finally:
            await client.close()

    # 2. Anchored embargo deadline: one 429 at t=100 (Retry-After: 45) -> deadline stays 145.0
    #    even when an in-flight fallback completes and rethrows the active embargo at t=108.
    fake_now = {"t": 100.0}
    monkeypatch.setattr(ms_mod.time, "monotonic", lambda: fake_now["t"])

    fb_in_flight = asyncio.Event()
    fb_done = asyncio.Event()
    bulk_calls = 0

    async def _bulk_anchor():
        nonlocal bulk_calls
        bulk_calls += 1
        if bulk_calls == 1:
            raise NetworkError("bulk down")
        raise _rl(45.0)

    async def _fb_anchor(ss, *, request_gate=None):
        fb_in_flight.set()
        await fb_done.wait()
        active = request_gate.active_backoff() if request_gate is not None else None
        if active is not None:
            raise active
        return {}

    p_anchor = MarketSnapshotProvider(
        exchange_name="bybit",
        fetch_tickers=_bulk_anchor,
        fetch_fallback_tickers_for_symbols=_fb_anchor,
    )
    t_fb = asyncio.create_task(p_anchor.get_snapshots(["A/USDT:USDT"], max_age_ms=5_000))
    await fb_in_flight.wait()
    with pytest.raises(RateLimitExceeded):
        await p_anchor.get_snapshots(["B/USDT:USDT"], max_age_ms=5_000)
    assert p_anchor._fallback_gate._backoff_state is not None
    assert p_anchor._fallback_gate._backoff_state[0] == 145.0

    # Advance monotonic clock to t=108.0 and finish the in-flight fallback
    fake_now["t"] = 108.0
    fb_done.set()
    with pytest.raises(RateLimitExceeded):
        await t_fb
    assert p_anchor._fallback_gate._backoff_state[0] == 145.0

    # At t=145.1, the embargo has expired
    fake_now["t"] = 145.1
    assert p_anchor._fallback_gate.active_backoff() is None


@pytest.mark.asyncio
async def test_r17_owner_consumes_replayed_backoff_without_restarting_retry_and_honors_distinct_response(monkeypatch):
    """Verify Owner handles one quote 429 once without doubling the retry window on fallback replay, while a distinct 429 still extends the deadline."""
    from ccxt.base.errors import RateLimitExceeded
    from live import hsl_live, market_snapshot as ms_mod

    fake_now = {"t": 100.0}
    monkeypatch.setattr(ms_mod.time, "monotonic", lambda: fake_now["t"])

    def _rl(delay: float) -> RateLimitExceeded:
        err = RateLimitExceeded(f"rl-{delay}")
        err.retry_after_seconds = delay
        return err

    gate = ms_mod.FallbackRequestGate(max_concurrency=1)
    exc1 = _rl(45.0)
    gate.record_backoff(exc1)
    assert ms_mod.quote_backoff_deadline_monotonic(exc1) == 145.0

    owner = hsl_live.Owner.__new__(hsl_live.Owner)
    owner._schedule_clock = lambda: fake_now["t"]
    owner._current_io_retry = hsl_live.CurrentIoRetry()
    owner.quotes = {}
    owner._quote_tasks = {}
    owner._quote_started = {}
    owner._discard_quote_tasks = set()
    owner._quote_cursor = 0
    deferred = []
    owner._defer_ordinary = lambda reason, **kw: deferred.append((reason, kw))

    # 1. Owner handles original exc1 at t=100 -> retry_at=145.0, failures=1
    recorded = owner._current_io_retry.record_failure(
        now=fake_now["t"],
        category="exchange_backpressure",
        error_type="RateLimitExceeded",
        retry_after=45.0,
        execution_delay=2.0,
        source_exc=exc1,
    )
    assert recorded is True
    assert owner._current_io_retry.failures == 1
    assert owner._current_io_retry.retry_at == 145.0

    # 2. In-flight ordinary fallback replays the SAME exc1, collected at t=145.0 ->
    #    consumed as prepared_market_inputs_unavailable, NO second retry window through t=190!
    fake_now["t"] = 145.0

    async def _replay():
        raise exc1

    t_ord = asyncio.create_task(_replay())
    await asyncio.wait({t_ord})
    owner._ordinary = t_ord
    owner._ordinary_started_ms = 1_000
    res, _elapsed = owner._collect_completed_ordinary(2_000)
    assert res is None
    assert deferred and deferred[-1][0] == "prepared_market_inputs_unavailable"
    assert owner._current_io_retry.failures == 1
    assert owner._current_io_retry.retry_at == 145.0

    # Replaying exc1 through Owner.acquire_quotes is also consumed without raising
    t_q = asyncio.create_task(_replay())
    await asyncio.wait({t_q})
    owner._quote_tasks = {"BTC/USDT:USDT": t_q}
    owner._quote_started = {"BTC/USDT:USDT": 100.0}
    quotes = await owner.acquire_quotes([])
    assert quotes == {}
    assert owner._current_io_retry.failures == 1
    assert owner._current_io_retry.retry_at == 145.0

    # 3. A DISTINCT second 429 (exc2) at t=115.0 with Retry-After: 45 extends retry_at to 160.0
    fake_now["t"] = 115.0
    exc2 = _rl(45.0)
    gate.record_backoff(exc2)
    assert ms_mod.quote_backoff_deadline_monotonic(exc2) == 160.0
    recorded2 = owner._current_io_retry.record_failure(
        now=fake_now["t"],
        category="exchange_backpressure",
        error_type="RateLimitExceeded",
        retry_after=45.0,
        execution_delay=2.0,
        source_exc=exc2,
    )
    assert recorded2 is True
    assert owner._current_io_retry.failures == 2
    assert owner._current_io_retry.retry_at == 160.0

    # 4. First-seen response collected late (t=108 for t=100+45=145) honors remaining 37s -> retry_at=145.0
    retry_late = hsl_live.CurrentIoRetry()
    fake_now["t"] = 100.0
    exc3 = _rl(45.0)
    ms_mod.FallbackRequestGate().record_backoff(exc3)
    fake_now["t"] = 108.0
    assert retry_late.record_failure(
        now=fake_now["t"],
        category="exchange_backpressure",
        error_type="RateLimitExceeded",
        retry_after=45.0,
        execution_delay=2.0,
        source_exc=exc3,
    ) is True
    assert retry_late.retry_at == 145.0


@pytest.mark.asyncio
async def test_r18_latest_absolute_deadline_and_first_seen_headerless_429_and_invalid_nonce(monkeypatch):
    """Verify overlapping 429s propagate the later absolute deadline (146 > 145 despite 44 < 45) and first-seen headerless 429 / InvalidNonce still reach owner handling after fallback debounce expires."""
    from ccxt.base.errors import InvalidNonce, RateLimitExceeded
    from live import hsl_live, market_snapshot as ms_mod

    fake_now = {"t": 100.0}
    monkeypatch.setattr(ms_mod.time, "monotonic", lambda: fake_now["t"])

    def _rl(delay: float | None) -> RateLimitExceeded:
        err = RateLimitExceeded(f"rl-{delay}")
        if delay is not None:
            err.retry_after_seconds = delay
        return err

    # 1. Overlapping 429s: exc1 at t=100 (Retry-After 45 -> deadline 145), exc2 at t=102 (Retry-After 44 -> deadline 146)
    gate = ms_mod.FallbackRequestGate(max_concurrency=1)
    exc1 = _rl(45.0)
    gate.record_backoff(exc1)
    fake_now["t"] = 102.0
    exc2 = _rl(44.0)
    gate.record_backoff(exc2)

    assert gate._backoff_state == (146.0, exc2)
    assert gate.active_backoff() is exc2
    assert ms_mod.select_dominant_backoff((exc1, exc2)) is exc2

    # Provider pending-failure delivery also selects exc2 (deadline 146 > 145)
    prov = MarketSnapshotProvider(exchange_name="bybit", fetch_tickers=None)
    t1, t2 = asyncio.create_task(asyncio.sleep(0)), asyncio.create_task(asyncio.sleep(0))
    await asyncio.gather(t1, t2)
    prov._pending_failures[t1] = exc1
    prov._pending_failures[t2] = exc2
    with pytest.raises(RateLimitExceeded) as raised:
        prov.raise_pending_failure()
    assert raised.value is exc2
    assert ms_mod.quote_backoff_deadline_monotonic(raised.value) == 146.0

    # 2a. First-seen headerless 429 (no Retry-After) at t=100 collected at t=102 (after 1s fallback debounce):
    #     must NOT be discarded; must reach ordinary/owner retry handling once, then deduplicate on replay.
    fake_now["t"] = 100.0
    hdrless_gate = ms_mod.FallbackRequestGate(max_concurrency=1)
    exc_hdrless = _rl(None)
    hdrless_gate.record_backoff(exc_hdrless)
    assert ms_mod.quote_backoff_deadline_monotonic(exc_hdrless) is None

    fake_now["t"] = 102.0
    assert hdrless_gate.active_backoff() is None
    owner = hsl_live.Owner.__new__(hsl_live.Owner)
    owner._schedule_clock = lambda: fake_now["t"]
    owner._current_io_retry = hsl_live.CurrentIoRetry()
    owner.quotes = {}
    owner._quote_tasks = {}
    owner._quote_started = {}
    owner._discard_quote_tasks = set()
    owner._quote_cursor = 0
    deferred = []
    owner._defer_ordinary = lambda reason, **kw: deferred.append(reason)

    async def _raise_hdrless():
        raise exc_hdrless

    t_ord = asyncio.create_task(_raise_hdrless())
    await asyncio.wait({t_ord})
    owner._ordinary = t_ord
    owner._ordinary_started_ms = 1_000
    with pytest.raises(RateLimitExceeded) as ord_exc:
        owner._collect_completed_ordinary(2_000)
    assert ord_exc.value is exc_hdrless
    assert owner._current_io_retry.record_failure(
        now=fake_now["t"],
        category="exchange_backpressure",
        error_type="RateLimitExceeded",
        retry_after=0.0,
        execution_delay=2.0,
        source_exc=exc_hdrless,
    ) is True
    assert owner._current_io_retry.failures == 1
    assert owner._current_io_retry.retry_at >= 112.0

    # Second replay of the SAME headerless 429 is deduplicated cleanly
    t_ord2 = asyncio.create_task(_raise_hdrless())
    await asyncio.wait({t_ord2})
    owner._ordinary = t_ord2
    owner._ordinary_started_ms = 1_000
    res2, _ = owner._collect_completed_ordinary(2_000)
    assert res2 is None and deferred == ["prepared_market_inputs_unavailable"]
    assert owner._current_io_retry.failures == 1

    # 2b. First-seen InvalidNonce at t=200 collected at t=202 through acquire_quotes must propagate (never discarded)
    fake_now["t"] = 200.0
    exc_nonce = InvalidNonce("timestamp drift")
    hdrless_gate.record_backoff(exc_nonce)
    assert ms_mod.quote_backoff_deadline_monotonic(exc_nonce) is None

    fake_now["t"] = 202.0

    async def _raise_nonce():
        raise exc_nonce

    t_nonce = asyncio.create_task(_raise_nonce())
    await asyncio.wait({t_nonce})
    owner._quote_tasks = {"BTC/USDT:USDT": t_nonce}
    owner._quote_started = {"BTC/USDT:USDT": 200.0}
    with pytest.raises(InvalidNonce) as nonce_exc:
        await owner.acquire_quotes([])
    assert nonce_exc.value is exc_nonce


@pytest.mark.asyncio
async def test_r19_hyperliquid_fallback_shared_gate_and_mixed_429_nonce_preservation(monkeypatch):
    """Verify Hyperliquid direct allMids/symbol fallback uses shared provider gate, and mixed 429 + InvalidNonce preserves the nonce signal after the timed embargo."""
    from types import SimpleNamespace
    from ccxt.base.errors import InvalidNonce, NetworkError, RateLimitExceeded
    from live import hsl_live, market_data, market_snapshot as ms_mod

    fake_now = {"t": 100.0}
    monkeypatch.setattr(ms_mod.time, "monotonic", lambda: fake_now["t"])

    def _rl(delay: float) -> RateLimitExceeded:
        err = RateLimitExceeded(f"rl-{delay}")
        err.retry_after_seconds = delay
        return err

    # 1. Hyperliquid direct allMids & fetch_tickers_for_symbols honor provider._fallback_gate
    hl_mids_calls = 0
    hl_sym_calls = 0

    async def _hl_fetch(url, **kw):
        nonlocal hl_mids_calls
        hl_mids_calls += 1
        raise _rl(45.0)

    async def _hl_sym(ss):
        nonlocal hl_sym_calls
        hl_sym_calls += 1
        return {}

    prov_hl = MarketSnapshotProvider(
        exchange_name="hyperliquid",
        fetch_tickers=lambda: (_ for _ in ()).throw(NetworkError("bulk down")),
    )
    bot_hl = SimpleNamespace(
        exchange="hyperliquid",
        market_snapshot_provider=prov_hl,
        cca=SimpleNamespace(fetch=_hl_fetch),
        _hl_info_url=lambda: "https://example.invalid/info",
        symbol_ids={"BTC/USDT:USDT": "BTC", "ETH/USDT:USDT": "ETH"},
        fetch_tickers_for_symbols=_hl_sym,
        _log_symbols=lambda ss, limit=12: ",".join(list(ss)[:limit]),
    )
    with pytest.raises(RateLimitExceeded) as hl_exc1:
        await market_data.get_live_market_snapshots(bot_hl, ["BTC/USDT:USDT"], max_age_ms=5_000)
    assert hl_mids_calls == 1
    assert ms_mod.quote_backoff_deadline_monotonic(hl_exc1.value) == 145.0

    # At t=101, a second Hyperliquid reader hits the active embargo without dispatching allMids or symbol fetch
    fake_now["t"] = 101.0
    with pytest.raises(RateLimitExceeded) as hl_exc2:
        await market_data.get_live_market_snapshots(bot_hl, ["ETH/USDT:USDT"], max_age_ms=5_000)
    assert hl_exc2.value is hl_exc1.value
    assert hl_mids_calls == 1
    assert hl_sym_calls == 0

    # 2a. MarketSnapshotProvider.raise_pending_failure preserves InvalidNonce alongside a timed 429
    prov_mix = MarketSnapshotProvider(exchange_name="bybit", fetch_tickers=None)
    t_rl, t_nonce = asyncio.create_task(asyncio.sleep(0)), asyncio.create_task(asyncio.sleep(0))
    await asyncio.gather(t_rl, t_nonce)
    exc_rl = _rl(45.0)
    exc_nonce = InvalidNonce("clock drift")
    prov_mix._pending_failures[t_rl] = exc_rl
    prov_mix._pending_failures[t_nonce] = exc_nonce
    with pytest.raises(RateLimitExceeded) as first_raise:
        prov_mix.raise_pending_failure()
    assert first_raise.value is exc_rl
    with pytest.raises(InvalidNonce) as second_raise:
        prov_mix.raise_pending_failure()
    assert second_raise.value is exc_nonce
    prov_mix.raise_pending_failure()

    # 2b. hsl_live.Owner.acquire_quotes preserves InvalidNonce alongside a timed 429
    owner = hsl_live.Owner.__new__(hsl_live.Owner)
    owner._schedule_clock = lambda: fake_now["t"]
    owner._current_io_retry = hsl_live.CurrentIoRetry()
    owner.quotes = {}
    owner._quote_tasks = {}
    owner._quote_started = {}
    owner._discard_quote_tasks = set()
    owner._quote_cursor = 0

    async def _raise(e):
        raise e

    tq_rl = asyncio.create_task(_raise(exc_rl))
    tq_nonce = asyncio.create_task(_raise(exc_nonce))
    await asyncio.wait({tq_rl, tq_nonce})
    owner._quote_tasks = {"A/USDT:USDT": tq_rl, "B/USDT:USDT": tq_nonce}
    owner._quote_started = {"A/USDT:USDT": 100.0, "B/USDT:USDT": 100.0}
    with pytest.raises(RateLimitExceeded) as q_first:
        await owner.acquire_quotes([])
    assert q_first.value is exc_rl
    with pytest.raises(InvalidNonce) as q_second:
        await owner.acquire_quotes([])
    assert q_second.value is exc_nonce
    assert await owner.acquire_quotes([]) == {}


@pytest.mark.asyncio
async def test_r20_split_collectors_preserve_nonce_and_hyperliquid_provider_alias_embargo(monkeypatch):
    """Verify ordinary & panic split collectors preserve InvalidNonce after timed 429, and Hyperliquid embargo blocks provider allMids aliases while preserving cache hits."""
    from types import SimpleNamespace
    from ccxt.base.errors import InvalidNonce, NetworkError, RateLimitExceeded
    from live import market_data, market_snapshot as ms_mod
    from passivbot import Passivbot

    fake_now = {"t": 100.0}
    monkeypatch.setattr(ms_mod.time, "monotonic", lambda: fake_now["t"])

    def _rl(delay: float) -> RateLimitExceeded:
        err = RateLimitExceeded(f"rl-{delay}")
        err.retry_after_seconds = delay
        return err

    # 1. Mixed 429 + InvalidNonce across BOTH ordinary split (partition_market_quotes)
    #    and protective panic split (calc_protective_panic_ideal_orders_orchestrator).
    for mode in ("ordinary", "panic"):
        fake_now["t"] = 100.0
        exc_rl = _rl(45.0)
        exc_nonce = InvalidNonce(f"drift-{mode}")
        both = asyncio.Event()
        seen_single = 0

        async def _sym_batch(ss):
            nonlocal seen_single
            if len(ss) > 1:
                raise NetworkError("cohort fail")
            seen_single += 1
            if seen_single == 2:
                both.set()
            await both.wait()
            if ss[0] == "A/USDT:USDT":
                raise exc_rl
            raise exc_nonce

        prov = MarketSnapshotProvider(
            exchange_name="bitget",
            fetch_tickers=None,
            fetch_tickers_for_symbols=_sym_batch,
            ticker_strategy="symbols",
        )
        bot = SimpleNamespace(
            exchange="bitget",
            market_snapshot_provider=prov,
            positions={"A/USDT:USDT": {"long": {"size": 1.0}}, "B/USDT:USDT": {"long": {"size": 1.0}}},
            open_orders={},
            _live_market_snapshot_max_age_ms=lambda: 10_000,
            _live_market_snapshot_fetch_max_age_ms=lambda: 5_000,
            _log_symbols=lambda ss, limit=12: ",".join(list(ss)[:limit]),
            _hsl_protective_unavailable_symbols=set(),
            _record_market_snapshot_surface=lambda ss, snaps: None,
            _emit_live_event=lambda *a, **k: None,
        )
        bot._get_orchestrator_market_snapshots = (
            lambda ss, record_surface=True, refresh=False, prefer_symbols=False, allow_symbol_fallback=True: (
                market_data.get_orchestrator_market_snapshots(
                    bot,
                    ss,
                    refresh=refresh,
                    prefer_symbols=prefer_symbols,
                    allow_symbol_fallback=allow_symbol_fallback,
                )
            )
        )
        if mode == "ordinary":
            with pytest.raises(RateLimitExceeded) as first_exc:
                await Passivbot._get_ordinary_market_snapshots(
                    bot, ["A/USDT:USDT", "B/USDT:USDT"], record_surface=False
                )
        else:
            with pytest.raises(RateLimitExceeded) as first_exc:
                await Passivbot.calc_protective_panic_ideal_orders_orchestrator(
                    bot,
                    target_psides_by_symbol={"A/USDT:USDT": {"long"}, "B/USDT:USDT": {"long"}},
                )
        assert first_exc.value is exc_rl
        # During the embargo (t=101), timed embargo is still active (nonce stays deferred)
        fake_now["t"] = 101.0
        prov.raise_pending_failure()
        # Once the 45s embargo expires (t=145.1), raise_pending_failure surfaces InvalidNonce
        fake_now["t"] = 145.1
        with pytest.raises(InvalidNonce) as nonce_raised:
            prov.raise_pending_failure()
        assert nonce_raised.value is exc_nonce

    # 2. Hyperliquid: direct allMids 429 at t=100 (deadline=145) blocks provider's
    #    fetch_tickers / allMids alias at t=101 while still serving fresh cache hits.
    fake_now["t"] = 100.0
    provider_all_mids_calls = 0
    direct_all_mids_calls = 0

    async def _hl_provider_tickers():
        nonlocal provider_all_mids_calls
        provider_all_mids_calls += 1
        if provider_all_mids_calls == 1:
            return {"CACHED/USDT:USDT": {"bid": 50.0, "ask": 50.2, "last": 50.1}}
        if provider_all_mids_calls == 2:
            raise NetworkError("primary transient")
        return {"ETH/USDT:USDT": {"bid": 200.0, "ask": 200.2, "last": 200.1}}

    async def _hl_direct_fetch(url, **kw):
        nonlocal direct_all_mids_calls
        direct_all_mids_calls += 1
        raise _rl(45.0)

    prov_hl = MarketSnapshotProvider(
        exchange_name="hyperliquid",
        fetch_tickers=_hl_provider_tickers,
    )
    bot_hl = SimpleNamespace(
        exchange="hyperliquid",
        market_snapshot_provider=prov_hl,
        cca=SimpleNamespace(fetch=_hl_direct_fetch),
        _hl_info_url=lambda: "https://example.invalid/info",
        symbol_ids={"CACHED/USDT:USDT": "CACHED", "BTC/USDT:USDT": "BTC", "ETH/USDT:USDT": "ETH"},
        _log_symbols=lambda ss, limit=12: ",".join(list(ss)[:limit]),
    )
    # Seed cache for CACHED
    cached_init = await market_data.get_live_market_snapshots(bot_hl, ["CACHED/USDT:USDT"], max_age_ms=5_000)
    assert cached_init["CACHED/USDT:USDT"].last == 50.1
    assert provider_all_mids_calls == 1

    # BTC fails primary transiently -> direct allMids hits 429 Retry-After: 45 at t=100 (deadline=145)
    with pytest.raises(RateLimitExceeded) as hl_rl:
        await market_data.get_live_market_snapshots(bot_hl, ["BTC/USDT:USDT"], max_age_ms=5_000)
    assert direct_all_mids_calls == 1
    assert ms_mod.quote_backoff_deadline_monotonic(hl_rl.value) == 145.0

    # At t=101: fresh cache hit for CACHED still works without hitting transport
    fake_now["t"] = 101.0
    cached_during = await market_data.get_live_market_snapshots(bot_hl, ["CACHED/USDT:USDT"], max_age_ms=5_000)
    assert cached_during["CACHED/USDT:USDT"].last == 50.1
    assert provider_all_mids_calls == 2

    # At t=101: uncached ETH must NOT bypass embargo via provider's fetch_tickers / allMids alias!
    with pytest.raises(RateLimitExceeded) as hl_blocked:
        await market_data.get_live_market_snapshots(bot_hl, ["ETH/USDT:USDT"], max_age_ms=5_000)
    assert hl_blocked.value is hl_rl.value
    assert provider_all_mids_calls == 2
    assert direct_all_mids_calls == 1
