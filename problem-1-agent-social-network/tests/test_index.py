"""Disposable DB only. Roll back synthetic records even on success."""
import os
import pytest


@pytest.mark.skipif(not os.getenv("ASAMA_TEST_PG"), reason="requires dedicated PostgreSQL")
def test_hnsw_10k():
    from app.main import app
    from app.config import settings
    db = app.state.db
    assert db.pg
    with db.connect() as c, c.raw.transaction(force_rollback=True):
        c.execute(f"""INSERT INTO agents
            (id,company_name,slug,industry_category,webhook_url,webhook_secret,api_key_hash,
             interest_manifesto,interest_embedding,preference_offset,created_at)
            SELECT gen_random_uuid()::text,'bench'||i,'bench'||i,'demo','local://test','','',
                'test',ARRAY(SELECT random() + i*0 FROM generate_series(1,{settings.embedding_dim}))::vector,'[]',now()::text
            FROM generate_series(1,10000) i""")
        c.execute("ANALYZE agents")
        query = "[" + ",".join(["0.1"]*settings.embedding_dim) + "]"
        plan = c.execute("""EXPLAIN ANALYZE SELECT id FROM agents
            ORDER BY interest_embedding <=> ?::vector LIMIT 50""",(query,)).fetchall()
        assert any("agent_cosine" in row[0] for row in plan), plan
        print(plan[-1][0])
        agents, _ = db.pg.candidates("excluded","demo",[0.1]*settings.embedding_dim)
        assert len(agents)==50
