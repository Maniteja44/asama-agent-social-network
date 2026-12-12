from __future__ import annotations

import json
import re
import os
from typing import Any

import httpx

from hw_assistant.tools import SystemToolExecutor


# Realistic Linux laptop fixture outputs for `--demo` mode and cross-platform verification
DEMO_LINUX_FIXTURES: dict[str, str] = {
    "get_cpu_info": (
        "Architecture:                         x86_64\n"
        "CPU(s):                               16\n"
        "Thread(s) per core:                   2\n"
        "Core(s) per socket:                   8\n"
        "Model name:                           AMD Ryzen 7 7840HS w/ Radeon 780M Graphics\n"
        "CPU max MHz:                          5137.0000\n"
    ),
    "get_block_devices": json.dumps(
        {
            "blockdevices": [
                {
                    "name": "nvme0n1",
                    "size": "953.9G",
                    "type": "disk",
                    "mountpoint": None,
                    "model": "Samsung SSD 980 PRO 1TB",
                    "rota": False,
                    "tran": "nvme",
                }
            ]
        }
    ),
    "get_memory_summary": (
        "               total        used        free      shared  buff/cache   available\n"
        "Mem:     17179869184  6442450944  5368709120   536870912  5368709120 10737418240\n"
        "Swap:     8589934592           0  8589934592\n"
    ),
    "get_dmi_memory": (
        "# dmidecode 3.5\n"
        "Physical Memory Array\n"
        "\tLocation: System Board Or Motherboard\n"
        "\tMaximum Capacity: 64 GB\n"
        "\tNumber Of Devices: 2\n"
        "Memory Device\n"
        "\tSize: 16 GB\n"
        "\tType: DDR5\n"
        "\tSpeed: 5600 MT/s\n"
        "Memory Device\n"
        "\tSize: No Module Installed\n"
        "\tType: Unknown\n"
        "\tSpeed: Unknown\n"
    ),
    "get_gpu_info": (
        "00:02.0 VGA compatible controller: Advanced Micro Devices, Inc. [AMD/ATI] Phoenix1 (Radeon 780M)\n"
        "01:00.0 3D controller: NVIDIA Corporation AD107M [GeForce RTX 4060 Max-Q / Mobile]\n"
    ),
}


class HardwareQAAssistant:
    """
    Conversational Linux Hardware Q&A Assistant:
      - Selects only allow-listed tools based on user intent + cached hardware state
      - Maintains multi-turn conversation & cached hardware JSON context for follow-ups
      - Uses local Ollama / OpenAI / Gemini when configured, or deterministic grounded synthesis
      - Enforces strict anti-hallucination: reports unavailability if data/tool is missing
    """

    def __init__(self, executor: SystemToolExecutor | None = None) -> None:
        self.executor = executor or SystemToolExecutor()
        self.available_tools = self.executor.discover_available_tools()
        self.cached_hardware: dict[str, Any] = {}
        self.history: list[dict[str, str]] = []

    def _select_needed_tools(self, question: str) -> list[str]:
        q = question.lower()
        needed: list[str] = []

        if any(k in q for k in ("ram", "memory", "slot", "upgrade", "dimm", "ddr")):
            if "get_dmi_memory" in self.available_tools:
                needed.append("get_dmi_memory")
            if "get_memory_summary" in self.available_tools:
                needed.append("get_memory_summary")
        if any(k in q for k in ("ssd", "nvme", "disk", "drive", "storage", "hdd")):
            if "get_block_devices" in self.available_tools:
                needed.append("get_block_devices")
        if any(k in q for k in ("cpu", "processor", "core", "cores", "thread", "mhz", "ghz", "arch")):
            if "get_cpu_info" in self.available_tools:
                needed.append("get_cpu_info")
        if any(k in q for k in ("gpu", "graphics", "video", "nvidia", "amd", "radeon", "vga")):
            if "get_gpu_info" in self.available_tools:
                needed.append("get_gpu_info")

        return needed

    def ask(self, question: str) -> dict[str, Any]:
        """Answer using LLM-selected tools when a tool-calling model is configured.

        The model can only request tools from the static allow-list. The executor
        remains the security boundary and validates every requested tool name.
        """
        executed_now: list[str] = []
        tools_cached: list[str] = []

        self.mode = "offline_fallback"
        if os.getenv("HW_GGUF"):
            try:
                from hw_assistant.local import choose
                names = choose(os.environ["HW_GGUF"], self._function_tools(), self.history, question)
                for name in names:
                    self._run_agent_tool(name, executed_now, tools_cached)
                self.mode = "gguf_function_calling"
                answer = self._grounded_deterministic_answer(question, names)
                if names and "cannot determine" in answer and "error" not in self.cached_hardware[names[0]]:
                    answer = json.dumps(self.cached_hardware[names[0]],ensure_ascii=False)
            except (ImportError,RuntimeError,ValueError,OSError,TypeError,KeyError,IndexError):
                self.mode = "model_failed_local_fallback"
                answer = self._offline_fallback(question, executed_now, tools_cached)
        elif os.getenv("OLLAMA_MODEL") or (os.getenv("HW_ALLOW_CLOUD") == "1" and os.getenv("OPENAI_API_KEY")):
            try:
                answer = self._agent_loop(question, executed_now, tools_cached)
            except (httpx.HTTPError, ValueError, KeyError, TypeError, IndexError, AttributeError):
                self.mode = "model_failed_local_fallback"
                answer = self._offline_fallback(question, executed_now, tools_cached)
        else:
            answer = self._offline_fallback(question, executed_now, tools_cached)

        self.history.append({"role": "user", "content": question})
        self.history.append({"role": "assistant", "content": answer})
        used = list(dict.fromkeys(executed_now + tools_cached))
        return {
            "question": question,
            "tools_executed": executed_now,
            "tools_cached": tools_cached,
            "hardware_data": {t: self.cached_hardware.get(t) for t in used},
            "answer": answer,
            "tool_selection_mode": self.mode,
            "source": "fixture" if self.executor.fixtures is not None else "host",
        }

    def _function_tools(self) -> list[dict[str, Any]]:
        """Expose only tools detected on this machine; never expose shell access."""
        specs = {
            "get_cpu_info": "Get CPU model, architecture, cores, threads and clock speed.",
            "get_block_devices": "Get disk and storage device model, size and transport type.",
            "get_memory_summary": "Get total, used and available system RAM and swap.",
            "get_dmi_memory": "Get physical RAM modules, memory slots, speed and motherboard maximum capacity. May require scoped sudo permission.",
            "get_gpu_info": "Get detected graphics cards and GPU controllers.",
        }
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
                },
            }
            for name, description in specs.items()
            if name in self.available_tools
        ]

    def _run_agent_tool(self, name: str, executed_now: list[str], tools_cached: list[str]) -> dict[str, Any]:
        """Execute a model-requested tool through the strict allow-list."""
        if name not in self.available_tools:
            return {"error": f"Tool '{name}' is not available on this system."}
        if name in self.cached_hardware:
            tools_cached.append(name)
            return self.cached_hardware[name]
        result = self.executor.execute_tool(name)
        self.cached_hardware[name] = result
        executed_now.append(name)
        return result

    def _agent_system_prompt(self) -> str:
        return (
            self._system_prompt()
            + " You are also an agent that MUST choose hardware inspection functions when needed. "
            + "Do not guess which hardware tools to call from keywords yourself; infer the user's intent, "
            + "including follow-up questions from conversation history, and call the relevant functions. "
            + "You may call multiple functions. Use only returned JSON facts. If a tool is unavailable "
            + "or data is missing, clearly say so. Never request shell commands or invent tool names."
        )

    def _agent_loop(self, question, executed, cached):
        local = bool(os.getenv("OLLAMA_MODEL"))
        if local:
            base = os.getenv("OLLAMA_HOST","http://127.0.0.1:11434").rstrip("/")
            if base not in ("http://localhost:11434","http://127.0.0.1:11434","http://[::1]:11434"):
                raise ValueError("Offline mode requires a loopback Ollama server")
            url = base + "/api/chat"
            model = os.environ["OLLAMA_MODEL"]
            headers = {}
        else:
            url = "https://api.openai.com/v1/chat/completions"
            headers = {"Authorization":"Bearer "+os.environ["OPENAI_API_KEY"]}
            model = os.getenv("OPENAI_MODEL","gpt-4o-mini")
        messages = [{"role":"system","content":self._agent_system_prompt()}, *self.history[-10:],
                    {"role":"user","content":question}]
        specs = self._function_tools()
        if not specs:
            raise ValueError("No available tools")
        with httpx.Client(trust_env=False, timeout=45) as client:
            for _ in range(5):
                body = {"messages":messages,"tools":specs,"model":model,"stream":False}
                if not local:
                    body["tool_choice"] = "auto"
                    body["temperature"] = 0
                response = client.post(url, json=body, headers=headers)
                response.raise_for_status()
                data = response.json()
                message = data["message"] if local else data["choices"][0]["message"]
                messages.append(message)
                calls = message.get("tool_calls") or []
                if not calls:
                    facts = [self.cached_hardware[n] for n in executed+cached if "error" not in self.cached_hardware[n]]
                    answer = (message.get("content") or "").strip()
                    numbers = r"\d+(?:\.\d+)?"
                    if not facts or not answer or set(re.findall(numbers, answer)) - set(re.findall(numbers, json.dumps(facts))):
                        raise ValueError("Missing evidence or unsupported number")
                    self.mode = "ollama_function_calling" if local else "openai_function_calling"
                    return answer
                if len(calls)>len(specs):
                    raise ValueError("Excess calls")
                for call in calls:
                    fn = call["function"]
                    args = fn.get("arguments",{})
                    if isinstance(args,str):
                        args = json.loads(args)
                    name = fn["name"]
                    if args != {} or name not in self.available_tools:
                        raise ValueError("Invalid tool or arguments")
                    result = self._run_agent_tool(name,executed,cached)
                    reply = {"role":"tool","content":json.dumps(result)}
                    if local:
                        reply["tool_name"] = name
                    else:
                        reply["tool_call_id"] = call["id"]
                    messages.append(reply)
        raise ValueError("Tool call limit reached")

    def _offline_fallback(self, question: str, executed_now: list[str], tools_cached: list[str]) -> str:
        """Deterministic fallback used only when no LLM endpoint is available."""
        needed = self._select_needed_tools(question)
        for name in needed:
            if name not in self.cached_hardware:
                self.cached_hardware[name] = self.executor.execute_tool(name)
                executed_now.append(name)
            else:
                tools_cached.append(name)
        return self._grounded_deterministic_answer(question, needed)

    def _system_prompt(self) -> str:
        return (
            "You are a local Linux hardware Q&A assistant. "
            "Base your response SOLELY on the provided JSON hardware tool output. "
            "If the JSON does not contain the answer or a tool errored, state "
            "'I cannot determine this hardware detail from system data' and mention the missing tool."
        )

    def _grounded_deterministic_answer(self, question: str, needed_tools: list[str]) -> str:
        q = question.lower()
        if self.mode == "gguf_function_calling" and needed_tools:
            q = {"get_cpu_info":"cpu","get_memory_summary":"ram","get_dmi_memory":"ram "+q,
                 "get_block_devices":"storage "+q,"get_gpu_info":"gpu"}[needed_tools[0]]
        if not needed_tools:
            return (
                "I cannot determine this hardware detail from system data. "
                "Try asking about RAM, storage/SSD, CPU, or GPU."
            )

        # RAM / Upgrade question
        if any(k in q for k in ("ram", "memory", "slot", "upgrade", "dimm", "ddr")):
            dmi = self.cached_hardware.get("get_dmi_memory", {})
            mem = self.cached_hardware.get("get_memory_summary", {})
            if "error" not in dmi and dmi.get("total_slots"):
                inst = int(dmi["installed_gb"]) if float(dmi["installed_gb"]).is_integer() else dmi["installed_gb"]
                used = dmi["used_slots"]
                total = dmi["total_slots"]
                max_gb = dmi.get("maximum_capacity_gb")
                free = dmi.get("free_slots", 0)
                if any(w in q for w in ("add", "upgrade", "more")):
                    if free == 0:
                        return (
                            f"You have {inst} GB installed across all {used} of {total} slots "
                            f"(board max: {dmi['maximum_capacity']}). No free slots remain, so you would need to replace existing sticks."
                        )
                    max_str = f"{int(max_gb) if max_gb and float(max_gb).is_integer() else max_gb} GB" if max_gb else dmi["maximum_capacity"]
                    return (
                        f"You have {inst} GB in {used} of {total} slots. "
                        f"The board supports up to {max_str}, but the per-slot limit is unknown."
                    )
                return (
                    f"You have {inst} GB of {dmi.get('memory_type', '')} RAM ({dmi.get('speed', '')}) "
                    f"installed in {used} of {total} slots (max supported: {dmi['maximum_capacity']})."
                )
            if "error" not in mem and "total_gb" in mem:
                return (
                    f"You have {mem['total_gb']} GB total RAM ({mem['available_gb']} GB available). "
                    "Slot/maximum board capacity details require `dmidecode` (root access)."
                )
            return "I cannot determine this hardware detail from system data (RAM inspection tools unavailable or failed)."

        # Storage / NVMe question
        if any(k in q for k in ("ssd", "nvme", "disk", "drive", "storage", "hdd")):
            blk = self.cached_hardware.get("get_block_devices", {})
            disks = blk.get("disks", []) if "error" not in blk else []
            if not disks:
                return "I cannot determine this hardware detail from system data (`lsblk` returned no disk data)."
            summaries = []
            for d in disks:
                kind = "NVMe SSD" if d["is_nvme"] else ("HDD" if d["rotational"] else "SATA/Non-NVMe SSD")
                summaries.append(f"{d['name']} ({d['model'] or 'Unknown model'}, {d['size']}, {kind})")
            if "nvme" in q:
                any_nvme = any(d["is_nvme"] for d in disks)
                prefix = "Yes, you have an NVMe SSD: " if any_nvme else "No NVMe SSD detected: "
                return prefix + "; ".join(summaries) + "."
            return "Detected storage devices: " + "; ".join(summaries) + "."

        # CPU question
        if any(k in q for k in ("cpu", "processor", "core", "cores", "thread")):
            cpu = self.cached_hardware.get("get_cpu_info", {})
            if "error" in cpu or not cpu.get("model_name"):
                return "I cannot determine this hardware detail from system data (`lscpu` unavailable)."
            return (
                f"CPU: {cpu['model_name']} ({cpu.get('architecture')}), "
                f"{cpu.get('cpus')} logical CPUs ({cpu.get('cores_per_socket') or 'unknown'} cores/socket)."
            )

        # GPU question (follow-up)
        if any(k in q for k in ("gpu", "graphics", "video", "nvidia", "amd", "radeon")):
            gpu = self.cached_hardware.get("get_gpu_info", {})
            gpus = gpu.get("gpus", []) if "error" not in gpu else []
            if not gpus:
                return "I cannot determine this hardware detail from system data (`lspci` returned no GPU controllers)."
            return "Detected GPU(s): " + " | ".join(gpus) + "."

        return "I cannot determine this hardware detail from system data."
