"""Dedicated serverless consumer. No caller-supplied jobs, SQL or target URLs."""
from fastapi import FastAPI, Header, HTTPException
from app.config import settings
from app.dispatch import authorized, drain

app = FastAPI(docs_url=None,redoc_url=None,openapi_url=None)


@app.get("/{path:path}")
def status(path: str):
    return {"worker":"postgres-outbox","configured":bool(settings.database_url),"mode":"on-demand"}


@app.post("/{path:path}")
async def consume_jobs(path: str, x_worker_time: str=Header(""), x_worker_signature: str=Header("")):
    if not authorized(settings.database_url,x_worker_time,x_worker_signature):
        raise HTTPException(401,"Worker signature required")
    from app.main import app as network
    return {"processed":await drain(network)}
