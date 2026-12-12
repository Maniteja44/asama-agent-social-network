from __future__ import annotations

import json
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
        needed_tools = self._select_needed_tools(question)
        executed_now: list[str] = []

        for tool in needed_tools:
            if tool not in self.cached_hardware:
                self.cached_hardware[tool] = self.executor.execute_tool(tool)
                executed_now.append(tool)

        answer = self._synthesize_answer(question, needed_tools)
        self.history.append({"role": "user", "content": question})
        self.history.append({"role": "assistant", "content": answer})
        return {
            "question": question,
            "tools_executed": executed_now,
            "tools_cached": [t for t in needed_tools if t not in executed_now],
            "hardware_data": {t: self.cached_hardware.get(t) for t in needed_tools},
            "answer": answer,
        }

    def _synthesize_answer(self, question: str, needed_tools: list[str]) -> str:
        ollama_model = os.getenv("OLLAMA_MODEL")
        if ollama_model:
            llm_ans = self._call_ollama(ollama_model, question)
            if llm_ans:
                return llm_ans
        if os.getenv("OPENAI_API_KEY"):
            llm_ans = self._call_openai(question)
            if llm_ans:
                return llm_ans
        return self._grounded_deterministic_answer(question, needed_tools)

    def _system_prompt(self) -> str:
        return (
            "You are a local Linux hardware Q&A assistant. "
            "Base your response SOLELY on the provided JSON hardware tool output. "
            "If the JSON does not contain the answer or a tool errored, state "
            "'I cannot determine this hardware detail from system data' and mention the missing tool."
        )

    def _call_ollama(self, model: str, question: str) -> str | None:
        base_url = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
        try:
            resp = httpx.post(
                f"{base_url}/api/chat",
                timeout=10.0,
                json={
                    "model": model,
                    "stream": False,
                    "messages": [
                        {"role": "system", "content": self._system_prompt()},
                        {
                            "role": "user",
                            "content": f"Hardware JSON:\n{json.dumps(self.cached_hardware)}\n\nQuestion: {question}",
                        },
                    ],
                },
            )
            if resp.status_code == 200:
                return resp.json()["message"]["content"].strip()
        except Exception:
            return None
        return None

    def _call_openai(self, question: str) -> str | None:
        try:
            resp = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                timeout=10.0,
                headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
                json={
                    "model": "gpt-4o-mini",
                    "temperature": 0.1,
                    "messages": [
                        {"role": "system", "content": self._system_prompt()},
                        {
                            "role": "user",
                            "content": f"Hardware JSON:\n{json.dumps(self.cached_hardware)}\n\nQuestion: {question}",
                        },
                    ],
                },
            )
            if resp.status_code == 200:
                return resp.json()["choices"][0]["message"]["content"].strip()
        except Exception:
            return None
        return None

    def _grounded_deterministic_answer(self, question: str, needed_tools: list[str]) -> str:
        q = question.lower()
        if not needed_tools:
            return (
                "I cannot determine this hardware detail from system data. "
                "Try asking about RAM, storage/SSD, CPU, or GPU."
            )

        # RAM / Upgrade question
        if any(k in q for k in ("ram", "memory", "slot", "upgrade", "dimm")):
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
                    stick = dmi.get("max_stick_per_slot_gb")
                    stick_str = f"{int(stick) if stick and float(stick).is_integer() else stick} GB" if stick else "an additional module"
                    max_str = f"{int(max_gb) if max_gb and float(max_gb).is_integer() else max_gb} GB" if max_gb else dmi["maximum_capacity"]
                    return (
                        f"You have {inst} GB in {used} of {total} slots. "
                        f"The board supports up to {max_str}, so you can add a stick of up to {stick_str}."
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
        if any(k in q for k in ("ssd", "nvme", "disk", "drive", "storage")):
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
                f"{cpu.get('cpus')} logical CPUs ({cpu.get('cores_per_socket')} cores/socket)."
            )

        # GPU question (follow-up)
        if any(k in q for k in ("gpu", "graphics", "video", "nvidia", "amd", "radeon")):
            gpu = self.cached_hardware.get("get_gpu_info", {})
            gpus = gpu.get("gpus", []) if "error" not in gpu else []
            if not gpus:
                return "I cannot determine this hardware detail from system data (`lspci` returned no GPU controllers)."
            return "Detected GPU(s): " + " | ".join(gpus) + "."

        return "I cannot determine this hardware detail from system data."
