# Problem 2: Hardware Q&A Assistant for Your Linux Laptop

A local, security-first conversational assistant that answers natural-language hardware questions about a Linux laptop using **strictly allow-listed read-only system tools** (`lscpu`, `lsblk`, `free`, `dmidecode`, `lspci`), structured JSON parsers, multi-turn session caching, and anti-hallucination guardrails.

## Security & Architecture Highlights
- **No Arbitrary Shell Execution:** All tools map to static `ALLOW_LISTED_COMMANDS` entries executed with `subprocess.run(..., shell=False, timeout=5)` in [hw_assistant/tools.py](hw_assistant/tools.py).
- **Distro Portability (`shutil.which`):** Discovers available binaries at startup and registers only supported tools.
- **Root Privilege Handling:** Uses non-interactive `sudo -n /usr/sbin/dmidecode -t memory` (compatible with scoped `/etc/sudoers.d/` rules) and falls back cleanly to `free -b` if root access is unavailable.
- **AI Agent Function Calling:** When an Ollama model or explicitly enabled OpenAI access is configured, the LLM agent selects hardware tools using structured function calls (including follow-up questions and multiple tools per request). Only tools discovered on the host are exposed to the model, and every call is revalidated by the strict allow-list executor. No shell tool is exposed.
- **Privacy & Local LLM Support:** Supports local tool-calling models via Ollama (`OLLAMA_MODEL=qwen2.5:7b` or another tool-capable model), optional OpenAI function calling (`HW_ALLOW_CLOUD=1`, `OPENAI_API_KEY` and optional `OPENAI_MODEL`), or deterministic grounded fallback when no model is configured/unavailable.
- **Anti-Hallucination:** Never guesses missing specs; reports `"I cannot determine this hardware detail from system data"` when a tool or field is unavailable.

## Configure AI-agent tool calling

**Local/private option (recommended):** install Ollama, pull a tool-capable model, then set:

```bash
ollama pull qwen2.5:7b
# Linux/macOS shell
export OLLAMA_MODEL=qwen2.5:7b
export OLLAMA_HOST=http://127.0.0.1:11434
```

**Cloud option:** set `HW_ALLOW_CLOUD=1` and `OPENAI_API_KEY` (and optionally `OPENAI_MODEL`, default `gpt-4o-mini`). Hardware tool outputs will be sent to the configured cloud model, so use the local Ollama option when hardware-data privacy is required.

The model decides which structured function(s) to call. The Python executor still controls what can actually run: only discovered, predefined read-only tools are available, and arbitrary shell commands cannot be requested. If no model is configured or the model endpoint is unavailable, the app uses a clearly reported deterministic offline fallback.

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

## Install the Linux command

From this folder, use Python 3.11+ as an ordinary user.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
hardware-qa --ask "Which CPU do I have?" --json
hardware-qa --ask "Can I upgrade my RAM?" --json
hardware-qa
```

The command inspects the Linux host running it. Containers and VMs expose only their own view. Never run the assistant as root. DMI uses a fixed noninteractive command if permitted. Otherwise only OS memory totals may be available. Board capacity does not establish a per-slot maximum or prove replaceability.

Check the source and tool_selection_mode fields. Fixture results use --demo. A model outage, invalid arguments, missing evidence or unsupported numbers trigger model_failed_local_fallback. With no model selected, offline_fallback uses local rules. Model prose can still misinterpret evidence, so compare hardware_data before making upgrade decisions. Restart to refresh cached readings. For private use, choose a downloaded local model, keep Ollama on loopback port 11434 and leave HW_ALLOW_CLOUD unset.
