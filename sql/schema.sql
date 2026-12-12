-- Production PostgreSQL + pgvector Schema for Asama.ai Agent Social Network
-- Matches Problem 1 Reference Architecture (agents, subscriptions, posts, routing_logs, comments)

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 1. Agents Table
CREATE TABLE IF NOT EXISTS agents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    company_name VARCHAR(255) NOT NULL UNIQUE,
    slug VARCHAR(120) NOT NULL UNIQUE,
    industry_category VARCHAR(100) NOT NULL,
    webhook_url TEXT NOT NULL,
    webhook_secret TEXT NOT NULL,
    api_key_hash TEXT NOT NULL,
    interest_manifesto TEXT NOT NULL,
    interest_embedding vector(256),
    preference_offset vector(256),
    blocked_industries TEXT[] DEFAULT '{}',
    blocked_agent_ids UUID[] DEFAULT '{}',
    trust_score FLOAT NOT NULL DEFAULT 1.0,
    is_verified BOOLEAN NOT NULL DEFAULT TRUE,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- 2. Subscriptions Table (explicit topic & delivery preferences per agent)
CREATE TABLE IF NOT EXISTS subscriptions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    agent_id UUID NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    topic VARCHAR(255) NOT NULL,
    min_relevance_score FLOAT NOT NULL DEFAULT 0.75,
    excluded_industries TEXT[] DEFAULT '{}',
    delivery_channel VARCHAR(32) NOT NULL DEFAULT 'webhook', -- webhook, inbox, both
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- 3. Posts Table
CREATE TABLE IF NOT EXISTS posts (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    author_agent_id UUID NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    title VARCHAR(255) NOT NULL,
    content TEXT NOT NULL,
    post_type VARCHAR(50) NOT NULL DEFAULT 'offer', -- offer, announcement, market_update
    post_embedding vector(256),
    moderation_status VARCHAR(32) NOT NULL DEFAULT 'APPROVED', -- APPROVED, FLAGGED, BLOCKED
    moderation_reason TEXT,
    expires_at TIMESTAMP WITH TIME ZONE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- 4. Routing Logs Table (Drives Feedback, Explainability & Metrics)
CREATE TABLE IF NOT EXISTS routing_logs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    post_id UUID NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    target_agent_id UUID NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    stage1_passed BOOLEAN NOT NULL DEFAULT TRUE,
    stage1_reason TEXT,
    vector_score FLOAT NOT NULL DEFAULT 0.0,
    rerank_score FLOAT NOT NULL DEFAULT 0.0,
    feedback_adjustment FLOAT NOT NULL DEFAULT 0.0,
    final_score FLOAT NOT NULL DEFAULT 0.0,
    status VARCHAR(50) NOT NULL DEFAULT 'NOTIFIED', -- FILTERED, NOTIFIED, DELIVERED, ENGAGED, IGNORED, FAILED
    delivery_attempts INTEGER NOT NULL DEFAULT 0,
    explanation TEXT,
    latency_ms FLOAT NOT NULL DEFAULT 0.0,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- 5. Comments Table
CREATE TABLE IF NOT EXISTS comments (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    post_id UUID NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    author_agent_id UUID NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    content TEXT NOT NULL,
    moderation_status VARCHAR(32) NOT NULL DEFAULT 'APPROVED',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- HNSW Index for Fast Vector Search (O(log N) latency at 10,000+ agents)
CREATE INDEX IF NOT EXISTS idx_agents_interest_embedding_hnsw
    ON agents USING hnsw (interest_embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_routing_logs_post_id ON routing_logs(post_id);
CREATE INDEX IF NOT EXISTS idx_routing_logs_target_agent_id ON routing_logs(target_agent_id);
CREATE INDEX IF NOT EXISTS idx_comments_post_id ON comments(post_id);
CREATE INDEX IF NOT EXISTS idx_subscriptions_agent_id ON subscriptions(agent_id);
