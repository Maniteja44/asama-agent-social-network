"""Offline function selection. Constrain the model to available, zero-argument calls."""
import json
from functools import lru_cache


@lru_cache(maxsize=1)
def load(path):
    from llama_cpp import Llama
    return Llama(model_path=path, n_ctx=2048, n_threads=4, verbose=False, chat_format="chatml")


def choose(path, specs, history, question):
    if not specs:
        return []
    descriptions = {s["function"]["name"]:s["function"]["description"] for s in specs}
    schema = {"type":"object","properties":{
        "name":{"type":"string","enum":[*descriptions,"unavailable"]},
        "arguments":{"type":"object","properties":{},"additionalProperties":False}},
        "required":["name","arguments"],"additionalProperties":False}
    response = load(path).create_chat_completion(
        messages=[{"role":"system","content":
                   "Choose one function that answers the last question. Return its name and empty arguments. "
                   "Use unavailable if unrelated or unsupported. Functions: " + json.dumps(descriptions)},
                  *[{"role":m["role"],"content":m["content"][:200]} for m in history[-2:]],
                  {"role":"user","content":question[:1000]}],
        response_format={"type":"json_object","schema":schema}, temperature=0,max_tokens=50)
    call = json.loads(response["choices"][0]["message"]["content"])
    if set(call) != {"name","arguments"} or call["arguments"] != {}:
        raise ValueError("Invalid local tool request")
    name = call["name"]
    if name == "unavailable":
        return []
    if name not in descriptions:
        raise ValueError("Unknown tool")
    return [name]
