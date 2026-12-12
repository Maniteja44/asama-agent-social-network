from __future__ import annotations

import pytest

from hw_assistant.assistant import DEMO_LINUX_FIXTURES, HardwareQAAssistant
from hw_assistant.tools import SystemToolExecutor, UnauthorizedToolError


def test_allow_list_blocks_arbitrary_shell():
    executor = SystemToolExecutor(fixtures=DEMO_LINUX_FIXTURES)
    with pytest.raises(UnauthorizedToolError):
        executor.execute_tool("dmidecode; rm -rf /")
    with pytest.raises(UnauthorizedToolError):
        executor.execute_tool("run_bash")


def test_canonical_ram_upgrade_question():
    executor = SystemToolExecutor(fixtures=DEMO_LINUX_FIXTURES)
    assistant = HardwareQAAssistant(executor=executor)

    res = assistant.ask("Can I add more RAM, and how much?")
    assert "get_dmi_memory" in res["tools_executed"]
    assert res["answer"] == (
        "You have 16 GB in 1 of 2 slots. The board supports up to 64 GB, so you can add a stick of up to 32 GB."
    )


def test_nvme_and_gpu_followup_and_caching():
    executor = SystemToolExecutor(fixtures=DEMO_LINUX_FIXTURES)
    assistant = HardwareQAAssistant(executor=executor)

    ssd = assistant.ask("Is my SSD NVMe?")
    assert "Yes, you have an NVMe SSD" in ssd["answer"]
    assert "Samsung SSD 980 PRO 1TB" in ssd["answer"]

    gpu = assistant.ask("and what about the GPU?")
    assert "get_gpu_info" in gpu["tools_executed"]
    assert "GeForce RTX 4060" in gpu["answer"]

    # Second RAM question should hit cache instead of re-executing
    ram1 = assistant.ask("How much RAM do I have?")
    assert "get_dmi_memory" in ram1["tools_executed"]
    ram2 = assistant.ask("How many RAM slots are used?")
    assert "get_dmi_memory" in ram2["tools_cached"]
    assert ram2["tools_executed"] == []


def test_anti_hallucination_when_tool_missing_or_root_denied():
    partial_fixtures = {
        "get_memory_summary": DEMO_LINUX_FIXTURES["get_memory_summary"],
    }
    executor = SystemToolExecutor(fixtures=partial_fixtures)
    assistant = HardwareQAAssistant(executor=executor)

    # GPU tool unavailable -> must not hallucinate
    gpu = assistant.ask("What GPU do I have?")
    assert "cannot determine" in gpu["answer"].lower()

    # Unknown hardware domain -> must not hallucinate
    unknown = assistant.ask("What is my battery cycle count?")
    assert "cannot determine" in unknown["answer"].lower()
