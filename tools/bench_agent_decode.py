"""Measure serial 20K+ chat decode and prefix reuse on a running Qwen4 HTTP server."""

import argparse
import hashlib
import json
import statistics
import time
import urllib.request
from pathlib import Path


MODULES = "catalog notes calendar exports search settings inbox attachments history themes views".split()
OPERATIONS = "create rename filter list render load save sort group export refresh merge copy".split()
OBSERVATIONS = [
    "Sorting uses the original row index as a tie breaker when timestamps are equal.",
    "The view retains the previous successful snapshot while an asynchronous read is pending.",
    "Cancelling a draft edit restores the earlier display name and preserves the selected row.",
    "Both an empty collection and a single entry are covered by the fixture.",
    "The layout derives text direction from the language stored on the current document.",
    "The public handler normalizes missing labels before exposing the collection to the view.",
    "The mobile layout collapses secondary controls but preserves the primary action and status text.",
    "When the display density changes, the active entry remains visible in the list.",
    "The data returned by the adapter contains a stable identifier and a user-visible caption.",
]
QUESTIONS = [
    "请为下一位维护者写六段具体的中文测试说明，谈排序和筛选、编辑状态以及移动布局。直接写正文，所需记录已经齐全。",
    "再用至少六段说明项目的不同视图如何保留选择状态，以及遇到读取延迟时可以怎样测试。依据已有资料直接写正文。",
    "请用连续的六段中文描述测试人员从打开笔记到导出结果的验证步骤，包含边界情况。直接写正文。",
    "依据上面的清单写六段完整的中文交接文档，重点是按模块安排回归检查，直接开始第一段。",
]
TOOL = {"type": "function", "function": {
    "name": "inspect_project",
    "description": "Read the project inventory and summarize observed behavior of the requested modules.",
    "parameters": {"type": "object", "properties": {
        "project": {"type": "string"}, "include_tests": {"type": "boolean"}}, "required": ["project"]},
}}


def inventory(count, directory=""):
    entries = []
    for i in range(count):
        module = MODULES[i % len(MODULES)]
        operation = OPERATIONS[(i // len(MODULES) + 3 * (i % len(MODULES))) % len(OPERATIONS)]
        name = f"{operation}_{i:03}"
        entries.append(
            f"\n## {directory}src/{module}/{name}.ts, lines {10 + i * 3}–{28 + i * 3}\n"
            f"export async function {module}_{name}(state: ViewState, items: ReadonlyArray<Entry>): Promise<ViewResult>\n"
            f"Observed behavior: {OBSERVATIONS[i % len(OBSERVATIONS)]} "
            f"{OBSERVATIONS[(i * 3 + 4) % len(OBSERVATIONS)]}\n"
            f"Test file: tests/{module}/{name}.test.ts. The fixture uses {i % 30 + 2} entries; "
            f"case {i + 1} completed in {(i * 17) % 260 + 15} ms.\n"
        )
    return "".join(entries)


def tool_exchange(call_id, arguments, result):
    return [{"role": "assistant", "content": "", "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": "inspect_project", "arguments": arguments}}
    ]}, {"role": "tool", "tool_call_id": call_id, "content": result}]


def first_request():
    result = ("Repository inspection results for the Atlas notebook application. "
              "All paths, test cases and module descriptions in this fixture are synthetic.\n"
              + inventory(174) + inventory(10, "companion/"))
    messages = [
        {"role": "system", "content": "你是协助维护笔记应用的开发助手。根据提供的项目和测试记录，给维护者写清晰、具体的中文交接说明。"},
        {"role": "user", "content": "先检查 Atlas 笔记应用的项目清单和测试结果，之后我会告诉你需要哪一类说明。"},
        *tool_exchange("call_atlas_inventory", json.dumps({"project": "atlas", "include_tests": True}), result),
        {"role": "user", "content": "依据刚才的结果，直接撰写一篇至少六段的中文交接说明，说明列表排序、异步读取、移动布局和测试覆盖。按段落展开，所有资料都已提供。"},
    ]
    return {"model": "qwen4-35b-a3b", "messages": messages, "tools": [TOOL], "temperature": 0,
            "max_tokens": 128, "cache_prompt": True, "stream": True, "stream_options": {"include_usage": True}}


def complete(url, request, expected_text=None):
    body = json.dumps(request, ensure_ascii=False).encode()
    post = urllib.request.Request(url + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    first = usage = finish = None
    parts = []
    with urllib.request.urlopen(post, timeout=720) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            for choice in event["choices"]:
                delta = choice["delta"]
                if delta.get("tool_calls"):
                    raise ValueError("unexpected tool call in the writing task")
                if delta.get("content"):
                    if first is None:
                        first = time.perf_counter()
                    parts.append(delta["content"])
                finish = choice["finish_reason"] or finish
        else:
            raise ValueError("incomplete SSE stream")
    end = time.perf_counter()
    text = "".join(parts)
    if first is None or not usage:
        raise ValueError("the server returned no content or usage")
    if expected_text is not None:
        if finish != "stop" or text.strip() != expected_text:
            raise ValueError(f"unexpected branch answer ({finish}, {text!r})")
    elif finish != "length" or usage["completion_tokens"] != request["max_tokens"]:
        raise ValueError(f"incomplete benchmark answer ({finish}, {usage})")
    with urllib.request.urlopen(url + "/metrics", timeout=10) as response:
        metrics = json.load(response)
    return {"input": usage["prompt_tokens"], "cached": usage["prompt_tokens_details"]["cached_tokens"],
            "n": usage["completion_tokens"], "decode": metrics["speed"]["averages"]["1"]["decode"],
            "client_decode": (usage["completion_tokens"] - 1) / (end - first), "ttft": first - start,
            "total": end - start, "text": text, "request_sha": hashlib.sha256(body).hexdigest(),
            "allocated_mib": (metrics["gpu"]["allocated_bytes"] or 0) // 1048576}


def run(args):
    reference = {}
    if args.reference:
        reference = {row["tag"]: row for row in map(json.loads, args.reference.read_text().splitlines())}
    request = first_request()
    url = args.url.rstrip("/")
    messages = request["messages"]
    previous_size = 0
    mismatches = []
    with args.output.open("x", buffering=1) as output:
        tiers = ["21k"] if args.only_21k or args.quick else ["21k", "33k"]
        if args.include_64k:
            tiers.append("64k")
        for tier in tiers:
            if tier == "33k":
                messages.extend([
                    {"role": "user", "content": "请再读取插件包清单，并准备交接说明。"},
                    *tool_exchange("call_atlas_plugins", '{"project":"atlas-plugins","include_tests":true}', inventory(101, "plugins/")),
                    {"role": "user", "content": "从刚才读取的插件和前面的清单中取具体例子，写一篇至少六段的中文交接说明，直接写正文。"},
                ])
            elif tier == "64k":
                messages.extend([
                    {"role": "user", "content": "请继续读取集成包的测试清单。"},
                    *tool_exchange("call_atlas_integrations", '{"project":"atlas-integrations","include_tests":true}',
                                   inventory(270, "integrations/")),
                    {"role": "user", "content": "从集成包和之前的清单各取具体例子，写至少六段面向维护者的中文测试说明。直接写正文。"},
                ])
            rates = []
            for i in range(2 if args.quick else 7):
                mode = "greedy" if i else "warmup"
                if i:
                    messages.append({"role": "user", "content": QUESTIONS[(i - 1) % len(QUESTIONS)]})
                request.update(temperature=0, top_p=1, seed=2027)
                tag = f"{tier}-{i}-{mode}"
                row = {"tag": tag, **complete(url, request)}
                if row["input"] < 20480 or row["cached"] < previous_size:
                    raise ValueError(f"{tag} failed to reuse the preceding prompt ({previous_size} tokens)")
                previous_size = row["input"]
                answer = row["text"]
                if reference:
                    if row["request_sha"] != reference[tag]["request_sha"]:
                        raise ValueError(f"{tag} received a different request")
                    answer = reference[tag]["text"]
                    row["same_text"] = row["text"] == answer
                    if not row["same_text"]:
                        mismatches.append(tag)
                messages.append({"role": "assistant", "content": answer})
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                if i:
                    rates.append(row["decode"])
                print(f"{tag}  {row['cached']}/{row['input']} cached  {row['ttft']:.3f} s  {row['decode']:.2f} tok/s",
                      flush=True)
            print(tier, {"greedy": statistics.median(rates)}, flush=True)
        if args.branch:
            branch = first_request()
            branch["messages"][-1]["content"] = "直接输出数字 271828，不要解释，也不要调用工具。"
            branch.update(temperature=0, top_p=1, seed=2027, max_tokens=16)
            row = {"tag": "tool-branch", **complete(url, branch, expected_text="271828")}
            if "tool-branch" in reference and row["request_sha"] != reference["tool-branch"]["request_sha"]:
                raise ValueError("the branch received a different request")
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"tool-branch  {row['cached']}/{row['input']} cached  {row['ttft']:.3f} s", flush=True)
            # A baseline run can record a miss. On the candidate, only the new question
            # and its chat-template markers should follow the retained tool result.
            if reference and not 0 <= row["input"] - row["cached"] < 40:
                raise ValueError("the earlier tool result was lost from the prompt cache")
    if mismatches:
        raise ValueError("response differs from reference for " + ", ".join(mismatches))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", required=True, type=Path, help="new JSONL file for individual turns")
    parser.add_argument("--reference", type=Path, help="feed the recorded answers back to both servers for a paired comparison")
    tiers = parser.add_mutually_exclusive_group()
    tiers.add_argument("--quick", action="store_true", help="run the 21K warmup and just the first greedy request")
    tiers.add_argument("--only-21k", action="store_true", help="stop after the first seven requests")
    tiers.add_argument("--include-64k", action="store_true", help="extend the same conversation with another tool result")
    parser.add_argument("--branch", action="store_true", help="retry from the first tool result after the last tier")
    parser.add_argument("--greedy-only", action="store_true", help="accepted for compatibility, greedy mode is always used")
    run(parser.parse_args())
