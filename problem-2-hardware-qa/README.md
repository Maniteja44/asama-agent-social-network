# Problem 2: Hardware Q&A Assistant for Your Linux Laptop

A local, security-first conversational assistant that answers natural-language hardware questions about a Linux laptop using **strictly allow-listed read-only system tools** (`lscpu`, `lsblk`, `free`, `dmidecode`, `lspci`), structured JSON parsers, multi-turn session caching, and anti-hallucination guardrails.

## Security & Architecture Highlights
- **No Arbitrary Shell Execution:** All tools map to static `ALLOW_LISTED_COMMANDS` entries executed with `subprocess.run(..., shell=False, timeout=5)` in [hw_assistant/tools.py](hw_assistant/tools.py).
- **Distro Portability (`shutil.which`):** Discovers available binaries at startup and registers only supported tools.
- **Root Privilege Handling:** Uses non-interactive `sudo -n /usr/sbin/dmidecode -t memory` (compatible with scoped `/etc/sudoers.d/` rules) and falls back cleanly to `free -b` if root access is unavailable.
- **Privacy & Local LLM Support:** Supports offline local models via Ollama (`OLLAMA_MODEL=qwen2.5:7b` or `llama3.2:3b`), optional `OPENAI_API_KEY`, or deterministic grounded synthesis.
- **Anti-Hallucination:** Never guesses missing specs; reports `"I cannot determine this hardware detail from system data"` when a tool or field is unavailable.

## Quick Start

```bash
cd problem-2-hardware-qa
pip install -r requirements.txt

# Interactive mode on Linux
python -m hw_assistant.cli

# Demo mode (works on Linux, macOS, and Windows using realistic Linux fixtures)
python -m hw_assistant.cli --demo --ask "Can I add more RAM, and how much?"
```

## Run Tests

```bash
cd problem-2-hardware-qa
pytest -v
```
