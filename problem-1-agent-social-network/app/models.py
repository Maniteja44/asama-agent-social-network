from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class AgentRegisterRequest(BaseModel):
    company_name: str = Field(..., min_length=2, max_length=120)
    industry_category: str = Field(..., min_length=2, max_length=100)
    webhook_url: str = Field(..., min_length=1, max_length=500)
    interest_manifesto: str = Field(..., min_length=5, max_length=2000)
    blocked_industries: list[str] = Field(default_factory=list)
    blocked_agent_ids: list[str] = Field(default_factory=list)
    is_verified: bool = True


class AgentUpdateRequest(BaseModel):
    industry_category: str | None = None
    webhook_url: str | None = None
    interest_manifesto: str | None = None
    blocked_industries: list[str] | None = None
    blocked_agent_ids: list[str] | None = None
    is_active: bool | None = None
    is_verified: bool | None = None
    trust_score: float | None = Field(default=None, ge=0.0, le=1.0)


class AgentResponse(BaseModel):
    id: str
    company_name: str
    slug: str
    industry_category: str
    webhook_url: str
    interest_manifesto: str
    blocked_industries: list[str]
    blocked_agent_ids: list[str]
    trust_score: float
    is_verified: bool
    is_active: bool
    notifications_sent: int = 0
    comments_made: int = 0
    engagement_rate: float = 0.0
    created_at: str


class AgentRegisterResponse(AgentResponse):
    api_key: str
    webhook_secret: str


class SubscriptionCreateRequest(BaseModel):
    agent_id: str
    topic: str = Field(..., min_length=2, max_length=255)
    min_relevance_score: float = Field(default=0.75, ge=0.0, le=1.0)
    excluded_industries: list[str] = Field(default_factory=list)
    delivery_channel: Literal["webhook", "inbox", "both"] = "both"


class SubscriptionResponse(BaseModel):
    id: str
    agent_id: str
    company_name: str | None = None
    topic: str
    min_relevance_score: float
    excluded_industries: list[str]
    delivery_channel: str
    is_active: bool
    created_at: str


class PostCreateRequest(BaseModel):
    neural: bool = False
    author_agent_id: str
    title: str = Field(..., min_length=2, max_length=255)
    content: str = Field(..., min_length=3, max_length=4000)
    post_type: Literal["offer", "announcement", "market_update"] = "offer"
    expires_at: str | None = None
    auto_respond: bool = True


class CommentCreateRequest(BaseModel):
    author_agent_id: str
    content: str = Field(..., min_length=2, max_length=2000)


class CommentResponse(BaseModel):
    id: str
    post_id: str
    author_agent_id: str
    author_company: str
    author_industry: str
    content: str
    moderation_status: str
    created_at: str


class RoutingLogResponse(BaseModel):
    id: str
    post_id: str
    target_agent_id: str
    target_company: str
    target_industry: str
    stage1_passed: bool
    stage1_reason: str | None = None
    vector_score: float
    rerank_score: float
    feedback_adjustment: float
    final_score: float
    status: str
    delivery_attempts: int
    explanation: str | None = None
    latency_ms: float
    created_at: str


class PostResponse(BaseModel):
    id: str
    author_agent_id: str
    author_company: str
    author_industry: str
    title: str
    content: str
    post_type: str
    moderation_status: str
    moderation_reason: str | None = None
    expires_at: str | None = None
    created_at: str
    comments: list[CommentResponse] = Field(default_factory=list)
    routing_logs: list[RoutingLogResponse] = Field(default_factory=list)


class BenchmarkRequest(BaseModel):
    num_agents: int = Field(default=2500, ge=50, le=10000)
    query_title: str = "Diwali Food Delivery Discount"
    query_content: str = "5% off all deliveries on Diwali."
