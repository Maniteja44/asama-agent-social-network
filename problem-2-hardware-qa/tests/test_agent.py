import httpx
import pytest
from hw_assistant.assistant import HardwareQAAssistant, DEMO_LINUX_FIXTURES
from hw_assistant.tools import SystemToolExecutor,parse_dmidecode_memory


@pytest.fixture
def agent(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL","test")
    monkeypatch.setenv("OLLAMA_HOST","http://127.0.0.1:11434")
    return HardwareQAAssistant(SystemToolExecutor(fixtures=DEMO_LINUX_FIXTURES))


@pytest.mark.parametrize("cloud",[True,False])
def test_function_protocol(monkeypatch,agent,cloud):
    if cloud:
        monkeypatch.delenv("OLLAMA_MODEL")
        monkeypatch.setenv("HW_ALLOW_CLOUD","1")
        monkeypatch.setenv("OPENAI_API_KEY","test")
    def post(self,url,json,headers):
        assert ("api.openai.com" in url) == cloud
        last = json["messages"][-1]
        if last["role"]=="user":
            msg = {"role":"assistant","tool_calls":[{"id":"abc","type":"function",
                    "function":{"name":"get_block_devices","arguments":"{}" if cloud else {}}}]}
        else:
            assert "Samsung" in last["content"]
            assert last.get("tool_call_id")=="abc" if cloud else last["tool_name"]=="get_block_devices"
            msg = {"role":"assistant","content":"Samsung SSD"}
        data = {"choices":[{"message":msg}]} if cloud else {"message":msg}
        return httpx.Response(200,json=data,request=httpx.Request("POST",url))
    monkeypatch.setattr(httpx.Client,"post",post)
    result = agent.ask("What stores my files?")
    assert result["answer"]=="Samsung SSD"
    assert result["tool_selection_mode"]==("openai" if cloud else "ollama")+"_function_calling"
    assert agent.ask("Which brand?")["tools_cached"]==["get_block_devices"]


@pytest.mark.parametrize("message",[
    {"content":"Invented device"},
    {"tool_calls":[{"function":{"name":"get_cpu_info","arguments":{"flags":"-a"}}}]},
    {"tool_calls":[{"function":{"name":"run_bash"}}]},
])
def test_reject_untrusted_response(monkeypatch,agent,message):
    monkeypatch.setattr(httpx.Client,"post",lambda self,url,**kw:httpx.Response(
        200,json={"message":message},request=httpx.Request("POST",url)))
    result = agent.ask("Battery health?")
    assert result["tools_executed"]==[]
    assert "cannot determine" in result["answer"]
    assert result["tool_selection_mode"]=="model_failed_local_fallback"


def test_private_mode(monkeypatch,agent):
    monkeypatch.setenv("OLLAMA_HOST","https://example.org")
    monkeypatch.setattr(httpx.Client,"post",lambda *a,**kw:pytest.fail("remote request"))
    assert agent.ask("SSD?")["tool_selection_mode"]=="model_failed_local_fallback"


def test_incomplete_topology():
    assert "error" in parse_dmidecode_memory("Number Of Devices: 2\nSize: Unknown")


def test_gguf_real_host(monkeypatch):
    import os
    path = os.getenv("TEST_GGUF")
    if not path:
        pytest.skip("Set TEST_GGUF to Qwen2.5-1.5B-Instruct Q4_K_M on Linux")
    monkeypatch.setenv("HW_GGUF",path)
    monkeypatch.setattr(httpx.Client,"post",lambda *a,**kw:pytest.fail("unexpected network call"))
    assistant = HardwareQAAssistant()
    cpu = assistant.ask("What processor powers this machine?")
    mem = assistant.ask("How much RAM is available?")
    repeat = assistant.ask("What CPU do I have?")
    assert all(r["tool_selection_mode"]=="gguf_function_calling" and r["source"]=="host"
               for r in (cpu,mem,repeat))
    assert cpu["tools_executed"]==["get_cpu_info"]
    assert mem["tools_executed"]==["get_memory_summary"]
    assert repeat["tools_cached"]==["get_cpu_info"]
    assert cpu["hardware_data"]["get_cpu_info"]["model_name"] in cpu["answer"]
    assert mem["hardware_data"]["get_memory_summary"]["total_gb"]>0
