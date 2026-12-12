"""Measure a full publication through persisted comments in a disposable test DB."""
import asyncio
import os
import time
import statistics
import math
import tempfile
from pathlib import Path
from fastapi.testclient import TestClient
from app.main import create_app
from app.worker import consume


async def run():
    if os.getenv("DATABASE_URL") and not os.getenv("ASAMA_TEST_PG"):
        raise RuntimeError("Use a disposable database with ASAMA_TEST_PG=1")
    with tempfile.TemporaryDirectory() as tmp:
        app = create_app(None if os.getenv("DATABASE_URL") else str(Path(tmp)/"timing.db"))
        db = app.state.db
        if os.getenv("BENCH_10K") == "1":
            from app.config import settings
            if not db.pg:
                raise RuntimeError("Scale mode requires disposable PostgreSQL")
            with db.connect() as c:
                if c.execute("SELECT count(*) FROM agents").fetchone()[0] != 6:
                    raise RuntimeError("Scale mode requires a fresh six-agent DB")
                c.execute(f"""INSERT INTO agents
                    (id,company_name,slug,industry_category,webhook_url,webhook_secret,api_key_hash,
                    interest_manifesto,interest_embedding,preference_offset,created_at)
                    SELECT gen_random_uuid()::text,'bench'||i,'bench'||i,'Manufacturing',
                    'local://test','','','Industrial manufacturing and machinery supplier '||i,
                    ARRAY(SELECT random()-0.5+i*0 FROM generate_series(1,{settings.embedding_dim}))::vector,
                    array_to_json(array_fill(0,ARRAY[{settings.embedding_dim}]))::text, now()::text
                    FROM generate_series(1,9994) i""")
                c.execute("ANALYZE agents")
        samples = []
        with TestClient(app) as client:
            for i in range(11):
                start = time.perf_counter()
                r = client.post("/api/v1/demo/run-swiggy-scenario?neural=true")
                r.raise_for_status()
                post = r.json()
                if db.pg:
                    for _ in range(12):
                        if not await consume(app):
                            break
                    post = db.get_post(post["id"])
                elapsed = round(1000*(time.perf_counter()-start),2)
                if not post["comments"] or not any("MiniLM" in x["explanation"] for x in post["routing_logs"]):
                    raise RuntimeError("Missing neural routing or reply")
                if os.getenv("BENCH_10K") == "1" and len(post["routing_logs"]) != 50:
                    raise RuntimeError("Expected 50 shortlisted candidates")
                samples.append(elapsed)
        warm = sorted(samples[1:])
        print("Full local request + delivery (ms)",samples)
        print("First",samples[0],"warm median",statistics.median(warm),"warm p95",warm[math.ceil(.95*len(warm))-1])


if __name__ == "__main__":
    asyncio.run(run())
