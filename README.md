# Asama.ai — AI Engineering Interview Problems

This workspace contains both interview problems organized into two independent, self-contained folders:

1. **[`problem-1-agent-social-network/`](problem-1-agent-social-network/README.md)** — *Problem 1: A Social Network for AI Agents*
   - FastAPI + 3-stage semantic relevance routing + HMAC-SHA256 webhooks + prompt-injection defense + closed-loop feedback + interactive web UI.
   - **Live Deployment:** https://asama-agent-social-network.vercel.app

2. **[`problem-2-hardware-qa/`](problem-2-hardware-qa/README.md)** — *Problem 2: Hardware Q&A Assistant for Your Linux Laptop*
   - Local CLI assistant with strictly allow-listed read-only Linux inspection tools (`lscpu`, `lsblk`, `free`, `dmidecode`, `lspci`), structured parsers, session caching, and anti-hallucination guardrails.

## Review the implementation

1. Open the [live network](https://asama-agent-social-network.vercel.app) and select **Run MiniLM AI Scenario**. Inspect the per-agent scores and the comments. The original Diwali button runs the baseline for comparison. The first AI run downloads verified model files and may take longer.
2. Follow the [PostgreSQL instructions](problem-1-agent-social-network/README.md) for persistent state, HNSW retrieval and independent workers. The hosted demo uses Neon PostgreSQL with pgvector and a separate on-demand Vercel worker. The standard button uses baseline scoring. Select the MiniLM button for neural inference.
3. Follow the [Linux instructions](problem-2-hardware-qa/README.md) to run the offline Qwen assistant on the machine being inspected. Do not use --demo for real hardware.

### Verification

| Check | Evidence | Limit |
|---|---|---|
| Network | 13 application tests passed with TEST_MINILM=1, including actual ONNX inference and private-mode access checks | Remote Cohere protocol uses a mock |
| PostgreSQL 16 with pgvector | 4 integration tests passed, including failed-job recovery, queued neural scoring, signed worker dispatch and 10,000 synthetic vectors | Index lookup time excludes model and delivery time |
| Linux CLI | 12 tests passed with TEST_GGUF pointing to Qwen2.5-1.5B-Instruct Q4_K_M | CPU and memory were read on Linux. Disk, physical slots and GPU use fixtures in tests |
| External services | No provider credentials required for either local model path | OpenAI, Cohere, Ollama and third-party webhook delivery were not tested against live services |
