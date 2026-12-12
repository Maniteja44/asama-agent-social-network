"""Transactional outbox consumer. Run multiple processes for parallel delivery."""
import asyncio
import logging


async def consume(app, executor="process"):
    db = app.state.db
    with db.connect() as conn:
        job = conn.execute("""
            SELECT * FROM jobs WHERE attempts < 5 AND due <= now()
            ORDER BY due,id LIMIT 1 FOR UPDATE SKIP LOCKED
        """).fetchone()
        if not job:
            return False
        try:
            with conn.raw.transaction():
                post = db.get_post(job["post_id"], include_embedding=True)
                if not job["log_id"]:
                    await app.state.route(post, job["respond"], job["neural"])
                else:
                    log = db.get_routing_log(job["log_id"])
                    agent = db.get_agent(log["target_agent_id"])
                    if agent["is_active"]:
                        await app.state.delivery_service.deliver_notification(
                            agent=agent, post=post, routing_log=log, auto_respond=job["respond"])
                    else:
                        db.update_routing_log_status(log["id"], "FAILED")
                conn.execute("""INSERT INTO job_receipts(job_id,post_id,phase,executor)
                              VALUES (?,?,?,?)""",(job["id"],job["post_id"],
                              "delivery" if job["log_id"] else "routing",executor))
                conn.execute("DELETE FROM jobs WHERE id=?", (job["id"],))
        except Exception as exc:
            logging.error("Job %s failed: %s", job["id"], type(exc).__name__)
            conn.execute("""UPDATE jobs SET attempts=attempts+1, error=?,
                         due=now()+interval '1 second'*power(2,attempts) WHERE id=?""",
                         (type(exc).__name__, job["id"]))
    return True


async def run():
    from app.main import app
    if not app.state.db.pg:
        raise RuntimeError("Worker requires DATABASE_URL")
    while True:
        if not await consume(app):
            await asyncio.sleep(0.4)


if __name__ == "__main__":
    asyncio.run(run())
