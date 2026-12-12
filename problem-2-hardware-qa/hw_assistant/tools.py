from __future__ import annotations

import json
import re
import platform
import shutil
from pathlib import Path

import subprocess
from dataclasses import dataclass
from typing import Any, Callable


SYSTEM_PATH = "/usr/bin:/bin:/usr/sbin:/sbin"


def proc_cpu():
    try:
        text = Path("/proc/cpuinfo").read_text()
        models = re.findall(r"^model name\s*:\s*(.+)", text, re.M)
        count = len(re.findall(r"^processor\s*:", text, re.M))
        if models and count:
            return {"model_name": models[0],"cpus": count, "architecture":platform.machine(),
                    "source":"/proc/cpuinfo"}
    except OSError:
        pass
    return {"error":"CPU details unavailable"}


# Strict static allow-list: LLM never generates shell strings.
ALLOW_LISTED_COMMANDS: dict[str, dict[str, Any]] = {
    "get_cpu_info": {
        "binary": "lscpu",
        "cmd": ["lscpu"],
        "description": "Retrieve CPU model, architecture, cores, threads, and clock speeds.",
        "requires_root": False,
    },
    "get_block_devices": {
        "binary": "lsblk",
        "cmd": ["lsblk", "-J", "-o", "NAME,SIZE,TYPE,MOUNTPOINT,MODEL,ROTA,TRAN"],
        "description": "Retrieve disks, partitions, transport type (nvme/sata/usb), and rotational flag.",
        "requires_root": False,
    },
    "get_memory_summary": {
        "binary": "free",
        "cmd": ["free", "-b"],
        "description": "Retrieve total, used, and available RAM and swap in bytes.",
        "requires_root": False,
    },
    "get_dmi_memory": {
        "binary": "dmidecode",
        "cmd": ["sudo", "-n", "/usr/sbin/dmidecode", "-t", "memory"],
        "description": "Retrieve physical RAM slots, installed modules, speed, and max motherboard capacity.",
        "requires_root": True,
    },
    "get_gpu_info": {
        "binary": "lspci",
        "cmd": ["lspci"],
        "description": "Retrieve PCI devices including VGA/3D GPU controllers and NVMe controllers.",
        "requires_root": False,
    },
}


class UnauthorizedToolError(ValueError):
    """Raised when an LLM or caller attempts to run a non-allow-listed tool or shell command."""


def parse_lscpu(stdout: str) -> dict[str, Any]:
    data: dict[str, str] = {}
    for line in stdout.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            data[k.strip()] = v.strip()
    return {
        "architecture": data.get("Architecture", "Unknown"),
        "model_name": data.get("Model name", "Unknown"),
        "cpus": int(data["CPU(s)"]) if data.get("CPU(s)", "").isdigit() else None,
        "cores_per_socket": int(data["Core(s) per socket"]) if data.get("Core(s) per socket", "").isdigit() else None,
        "threads_per_core": int(data["Thread(s) per core"]) if data.get("Thread(s) per core", "").isdigit() else None,
        "max_mhz": data.get("CPU max MHz"),
    }


def parse_lsblk(stdout: str) -> dict[str, Any]:
    raw = json.loads(stdout)
    disks = []
    for dev in raw.get("blockdevices", []):
        if dev.get("type") == "disk":
            tran = (dev.get("tran") or "").lower()
            name = dev.get("name") or ""
            is_nvme = tran == "nvme" or "nvme" in name.lower()
            disks.append(
                {
                    "name": name,
                    "size": dev.get("size"),
                    "model": (dev.get("model") or "").strip(),
                    "transport": tran or ("nvme" if is_nvme else "unknown"),
                    "is_nvme": is_nvme,
                    "rotational": bool(dev.get("rota")),
                }
            )
    return {"disks": disks}


def parse_free(stdout: str) -> dict[str, Any]:
    for line in stdout.splitlines():
        if line.lower().startswith("mem:"):
            parts = line.split()
            if len(parts) >= 4:
                total_b = int(parts[1])
                used_b = int(parts[2])
                avail_b = int(parts[6]) if len(parts) >= 7 else int(parts[3])
                return {
                    "total_bytes": total_b,
                    "total_gb": round(total_b / (1024**3), 2),
                    "used_gb": round(used_b / (1024**3), 2),
                    "available_gb": round(avail_b / (1024**3), 2),
                }
    return {"raw_output": stdout}


def parse_dmidecode_memory(stdout: str) -> dict[str, Any]:
    max_cap_match = re.search(r"Maximum Capacity:\s*(.+)", stdout)
    num_devices_match = re.search(r"Number Of Devices:\s*(\d+)", stdout)
    sizes = re.findall(r"^\s*Size:\s*(.+)$", stdout, flags=re.MULTILINE)
    types = re.findall(r"^\s*Type:\s*(.+)$", stdout, flags=re.MULTILINE)
    speeds = re.findall(r"^\s*Speed:\s*(.+)$", stdout, flags=re.MULTILINE)

    installed_gb = 0.0
    installed_modules: list[str] = []
    for s in sizes:
        s_clean = s.strip()
        if "no module installed" in s_clean.lower():
            continue
        installed_modules.append(s_clean)
        m_gb = re.match(r"(\d+(?:\.\d+)?)\s*GB", s_clean, re.IGNORECASE)
        m_mb = re.match(r"(\d+(?:\.\d+)?)\s*MB", s_clean, re.IGNORECASE)
        if m_gb:
            installed_gb += float(m_gb.group(1))
        elif m_mb:
            installed_gb += float(m_mb.group(1)) / 1024.0

    total_slots = int(num_devices_match.group(1)) if num_devices_match else len(sizes)
    used_slots = len(installed_modules)
    free_slots = max(0, total_slots - used_slots)

    max_cap_str = max_cap_match.group(1).strip() if max_cap_match else "Unknown"
    max_cap_gb: float | None = None
    m_max = re.match(r"(\d+(?:\.\d+)?)\s*GB", max_cap_str, re.IGNORECASE)
    if m_max:
        max_cap_gb = float(m_max.group(1))

    if len(sizes) != total_slots or not sizes or any(not re.fullmatch(r"\d+(?:\.\d+)?\s*[MG]B",size,re.I) for size in installed_modules):
        return {"error":"Incomplete memory topology"}
    max_per_slot_gb = None
    remaining_headroom_gb = round(max(0.0, max_cap_gb - installed_gb), 2) if max_cap_gb is not None else None

    return {
        "maximum_capacity": max_cap_str,
        "maximum_capacity_gb": max_cap_gb,
        "total_slots": total_slots,
        "used_slots": used_slots,
        "free_slots": free_slots,
        "installed_gb": round(installed_gb, 2),
        "installed_modules": installed_modules,
        "max_stick_per_slot_gb": max_per_slot_gb,
        "remaining_headroom_gb": remaining_headroom_gb,
        "memory_type": next((t.strip() for t in types if t.strip() not in ("Unknown", "Error Correction Type")), "Unknown"),
        "speed": next((sp.strip() for sp in speeds if "unknown" not in sp.lower()), "Unknown"),
    }


def parse_lspci_gpu(stdout: str) -> dict[str, Any]:
    gpus: list[str] = []
    for line in stdout.splitlines():
        low = line.lower()
        if any(k in low for k in ("vga compatible controller", "3d controller", "display controller")):
            # Strip PCI bus prefix `00:02.0 `
            parts = line.split(" ", 1)
            gpus.append(parts[1].strip() if len(parts) > 1 else line.strip())
    return {"gpus": gpus}


PARSERS: dict[str, Callable[[str], dict[str, Any]]] = {
    "get_cpu_info": parse_lscpu,
    "get_block_devices": parse_lsblk,
    "get_memory_summary": parse_free,
    "get_dmi_memory": parse_dmidecode_memory,
    "get_gpu_info": parse_lspci_gpu,
}


@dataclass
class SystemToolExecutor:
    """
    Safe system inspection engine:
      - Discovers available binaries via `shutil.which` at startup (distro portability)
      - Rejects any tool name not in ALLOW_LISTED_COMMANDS
      - Executes with `shell=False` and strict 5-second timeout
      - Supports fixture injection for offline/cross-platform demos & testing
    """

    fixtures: dict[str, str] | None = None

    def discover_available_tools(self) -> dict[str, dict[str, Any]]:
        if self.fixtures is not None:
            return {
                name: spec
                for name, spec in ALLOW_LISTED_COMMANDS.items()
                if name in self.fixtures
            }
        available: dict[str, dict[str, Any]] = {}
        for name, spec in ALLOW_LISTED_COMMANDS.items():
            if shutil.which(spec["binary"], path=SYSTEM_PATH) and shutil.which(spec["cmd"][0], path=SYSTEM_PATH):
                available[name] = spec
        if Path("/proc/cpuinfo").is_file():
            available["get_cpu_info"] = ALLOW_LISTED_COMMANDS["get_cpu_info"]
        if Path("/proc/meminfo").is_file():
            available["get_memory_summary"] = ALLOW_LISTED_COMMANDS["get_memory_summary"]
        return available

    def execute_tool(self, tool_name: str) -> dict[str, Any]:
        if tool_name not in ALLOW_LISTED_COMMANDS:
            raise UnauthorizedToolError(
                f"Unauthorized tool execution attempt '{tool_name}'. Only allow-listed read-only tools are permitted."
            )

        if self.fixtures is not None:
            if tool_name not in self.fixtures:
                return {"error": f"Tool '{tool_name}' is not available on this system."}
            raw_out = self.fixtures[tool_name]
            return PARSERS[tool_name](raw_out)

        spec = ALLOW_LISTED_COMMANDS[tool_name]
        binary = shutil.which(spec["cmd"][0], path=SYSTEM_PATH)
        if tool_name == "get_cpu_info" and not binary:
            return proc_cpu()
        if tool_name == "get_memory_summary" and not binary:
            try:
                fields = dict(re.findall(r"^(MemTotal|MemAvailable):\s+(\d+) kB",Path("/proc/meminfo").read_text(),re.M))
                return {"total_gb":round(int(fields["MemTotal"])/1048576,2),
                        "available_gb":round(int(fields["MemAvailable"])/1048576,2)}
            except (KeyError,OSError,ValueError):
                return {"error":"Memory information unavailable"}
        if not binary or not shutil.which(spec["binary"], path=SYSTEM_PATH):
            return {"error": f"Binary '{spec['binary']}' not installed on this distro."}

        try:
            res = subprocess.run(
                [binary,*spec["cmd"][1:]],
                env={"PATH":SYSTEM_PATH,"LC_ALL":"C"},
                stdin=subprocess.DEVNULL,
                shell=False,
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
            )
            return PARSERS[tool_name](res.stdout)
        except subprocess.TimeoutExpired:
            return {"error": f"Tool '{tool_name}' timed out after 5 seconds."}
        except subprocess.CalledProcessError as exc:
            if tool_name == "get_cpu_info":
                return proc_cpu()
            err_msg = (exc.stderr or str(exc)).strip()
            if spec["requires_root"]:
                return {
                    "error": f"Root privileges required for '{tool_name}' ({err_msg}). Configure scoped sudoers or fallback to /proc/meminfo."
                }
            return {"error": f"Tool '{tool_name}' failed: {err_msg}"}
        except Exception as exc:
            return {"error": f"Unexpected error running '{tool_name}': {exc}"}
