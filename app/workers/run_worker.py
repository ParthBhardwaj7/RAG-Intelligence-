"""Worker process entrypoint: python -m app.workers.run_worker"""

from __future__ import annotations

import asyncio
import signal

import structlog

from app.core.config import get_settings
from app.core.logging import configure_logging


async def main() -> None:
    settings = get_settings()
    configure_logging(level=settings.app.log_level, json_output=settings.app.log_json)

    from app.api.deps import build_container

    container = build_container(settings)
    worker = container.worker
    if worker is None:
        raise RuntimeError("Worker not configured")
    assert worker is not None

    loop = asyncio.get_running_loop()
    stop_signal = asyncio.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_signal.set)
        except NotImplementedError:  # Windows
            signal.signal(sig, lambda *_: stop_signal.set())

    runner = asyncio.create_task(worker.run_forever())
    stopper = asyncio.create_task(stop_signal.wait())
    done, _pending = await asyncio.wait({runner, stopper}, return_when=asyncio.FIRST_COMPLETED)
    if runner in done:
        runner.result()  # propagate crash
    else:
        await worker.stop()
        try:
            await asyncio.wait_for(runner, timeout=15)
        except TimeoutError:
            runner.cancel()
    await container.close()


if __name__ == "__main__":
    logger = structlog.get_logger("worker.main")
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
