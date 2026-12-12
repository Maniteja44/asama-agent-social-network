"""Wake the Vercel function after commit. Jobs and locks live in PostgreSQL."""
import asyncio
import hashlib
import hmac
import logging
import os
import re
import time

import httpx


def signature(url, stamp):
    return hmac.new(url.encode(), ("asama-worker-v1:"+stamp).encode(), hashlib.sha256).hexdigest()


def authorized(url, stamp, token):
    return bool(url and stamp.isascii() and stamp.isdecimal() and len(stamp) <= 12
                and abs(time.time()-int(stamp)) < 60 and token.isascii()
                and hmac.compare_digest(signature(url, stamp), token))


async def drain(app, seconds=38, executor="fallback"):
    from app.worker import consume
    deadline = time.monotonic()+seconds
    count = 0
    while count < 32 and time.monotonic() < deadline:
        if await consume(app,executor):
            count += 1
            continue
        with app.state.db.connect() as c:
            delay = c.execute("SELECT extract(epoch FROM min(due)-now()) FROM jobs WHERE attempts BETWEEN 1 AND 4").fetchone()[0]
        if delay is None or float(delay) <= 0 or time.monotonic()+float(delay) >= deadline:
            break
        await asyncio.sleep(float(delay)+0.02)
    return count


_last_warm = 0.0


async def prepare_worker(app):
    global _last_warm
    now = time.monotonic()
    if _last_warm and now-_last_warm < 180:
        return
    _last_warm = now
    await wake(app, preload=True)


async def wake(app, preload=False):
    host = os.getenv("VERCEL_PROJECT_PRODUCTION_URL","")
    if os.getenv("VERCEL_ENV") == "production" and re.fullmatch(r"[a-z0-9-]+\.vercel\.app",host):
        stamp = str(int(time.time()))
        try:
            async with httpx.AsyncClient(timeout=48,follow_redirects=False) as client:
                r = await client.post("https://"+host+"/api/worker",
                    headers={"x-worker-preload":"1" if preload else "0","x-worker-time":stamp,"x-worker-signature":signature(app.state.db.pg.url,stamp)})
                r.raise_for_status()
                if isinstance(r.json().get("processed"),int):
                    return
        except (httpx.HTTPError,ValueError,AttributeError):
            logging.warning("Worker wake failed. Draining committed jobs locally.")
    if not preload:
        await drain(app)
