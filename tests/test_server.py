#!/usr/bin/env python3
"""Exercise a local qwen4_server process with the real model."""

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request


MODEL_ID = "qwen4-api-test"
TEST_KEY = "local-test-key"


def available_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Client:
    def __init__(self, port, timeout=90):
        self.base = f"http://127.0.0.1:{port}"
        self.timeout = timeout

    def open(self, path, body=None, authorized=True):
        headers = {"Content-Type": "application/json"}
        if authorized:
            headers["Authorization"] = f"Bearer {TEST_KEY}"
        data = json.dumps(body).encode() if body is not None else None
        return urllib.request.urlopen(urllib.request.Request(self.base + path, data=data, headers=headers), timeout=self.timeout)

    def get(self, path):
        with self.open(path) as response:
            return json.load(response)

    def complete(self, messages, **options):
        body = {"model": MODEL_ID, "messages": messages, "max_tokens": 12, **options}
        with self.open("/v1/chat/completions", body) as response:
            if not body.get("stream"):
                return json.load(response)
            assert response.headers.get_content_type() == "text/event-stream"
            events = []
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                data = line[6:].strip()
                if data == b"[DONE]":
                    return events
                events.append(json.loads(data))
            raise AssertionError("SSE finished without [DONE]")

    def expect_error(self, status, path, body=None, authorized=True):
        try:
            with self.open(path, body, authorized):
                raise AssertionError(f"expected HTTP {status}")
        except urllib.error.HTTPError as error:
            assert error.code == status, error.read()
            return json.load(error)["error"]


def output(result):
    return result["choices"][0]["message"]["content"]


def cached(result):
    return result["usage"]["prompt_tokens_details"]["cached_tokens"]


def test_chat(client):
    assert client.get("/health")["status"] == "ok"
    with client.open("/") as page:
        assert page.headers.get_content_type() == "text/html"
        assert "推理资源监控" in page.read().decode()
    metrics = client.get("/metrics")
    assert metrics["model"] == MODEL_ID
    assert metrics["backend"] in {"gpu", "cpu"}
    assert not metrics["generating"]
    assert metrics["memory"]["process_rss_bytes"] > 0
    assert metrics["memory"]["total_bytes"] >= metrics["memory"]["used_bytes"] > 0
    assert client.get("/v1/models")["data"][0]["id"] == MODEL_ID
    assert client.get(f"/v1/models/{MODEL_ID}")["id"] == MODEL_ID
    assert client.expect_error(401, "/v1/models", authorized=False)["code"] == "invalid_api_key"
    chat_path = "/v1/chat/completions"
    assert client.expect_error(400, chat_path, {"messages": []})["param"] == "messages"
    assert client.expect_error(404, chat_path, {"model": "unavailable"})["code"] == "model_not_found"

    system = {"role": "system", "content": "Give brief, direct answers in the user's language."}
    messages = [system, {"role": "user", "content": [{"type": "text", "text": "Say hello world."}]}]
    client.expect_error(400, chat_path, {"messages": messages, "temperature": "hot"})

    first = client.complete(messages)
    repeat = client.complete(messages, temperature=0)
    assert first["object"] == "chat.completion" and output(first)
    assert cached(first) == 0
    assert cached(repeat) == first["usage"]["prompt_tokens"]
    assert output(first) == output(repeat)
    capped = client.complete(messages, max_completion_tokens=262144)
    assert output(capped) and capped["choices"][0]["finish_reason"] == "stop"
    assert capped["usage"]["prompt_tokens"] + capped["usage"]["completion_tokens"] <= 8192

    chunks = client.complete(messages, stream=True, stream_options={"include_usage": True},
                             temperature=2, top_p=0.95, seed=91, frequency_penalty=2, presence_penalty=2)
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert all(event["id"] == chunks[0]["id"] for event in chunks)
    assert chunks[-2]["choices"][0]["finish_reason"] == repeat["choices"][0]["finish_reason"]
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"] == repeat["usage"]
    text = "".join(event["choices"][0]["delta"].get("content", "") for event in chunks[:-1])
    assert text == output(first)

    stop = output(first)[: min(2, len(output(first)))]
    stopped = client.complete(messages, stop=[stop])
    assert output(stopped) == "" and stopped["choices"][0]["finish_reason"] == "stop"

    conversation = messages + [first["choices"][0]["message"], {"role": "user", "content": "Say it in Chinese."}]
    followup = client.complete(conversation)
    assert cached(followup) >= first["usage"]["prompt_tokens"]
    branch = [system, {"role": "user", "content": "What is 2 + 2? Answer briefly."}]
    warm = client.complete(branch)
    cold = client.complete(branch, cache_prompt=False)
    assert 0 < cached(warm) < warm["usage"]["prompt_tokens"] and cached(cold) == 0
    assert output(warm) == output(cold)

    greedy = client.complete(branch, temperature=0, max_completion_tokens=6)
    compatible = client.complete(branch, temperature=2, top_p=1, seed=123, presence_penalty=-2,
                                 frequency_penalty=-2, max_completion_tokens=6)
    assert output(compatible) == output(greedy)
    assert compatible["usage"]["completion_tokens"] <= 6
    for name, value in (("seed", -1), ("top_p", 2), ("presence_penalty", 3), ("frequency_penalty", -3)):
        assert client.expect_error(400, chat_path, {"messages": messages, name: value})["param"] == name

    thinking = client.complete(branch, reasoning_effort="low", max_tokens=8)
    thinking_message = thinking["choices"][0]["message"]
    assert thinking_message.get("reasoning_content") or thinking_message["content"]

    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        first_request = pool.submit(client.complete, messages)
        second_request = pool.submit(client.complete, branch)
        assert output(first_request.result()) == output(first)
        assert output(second_request.result()) == output(cold)

    with client.open(chat_path, {"messages": conversation, "stream": True}) as response:
        assert response.readline().startswith(b"data: ")
    after_disconnect = client.complete(messages)
    fresh = client.complete(messages, cache_prompt=False)
    assert output(after_disconnect) == output(fresh)
    print("HTTP, SSE, auth, stop sequences, greedy-only decoding, concurrency, disconnect and prefix reuse passed")


def test_multilingual_cold_requests(client):
    messages = [{"role": "user", "content": "请原样输出这句话：我可以查看文件、执行命令和排查问题。"}]
    options = {"cache_prompt": False, "max_tokens": 64}
    first = client.complete(messages, **options)
    # llama.cpp counts 39 tokens with the Qwen4 chat template and this message.
    assert first["usage"]["prompt_tokens"] == 39
    assert cached(first) == 0
    unrelated = [{"role": "user", "content": "Explain why rainbows form in a few sentences."}]
    client.complete(unrelated, **options)
    repeat = client.complete(messages, **options)
    assert cached(repeat) == 0
    assert repeat["choices"][0]["message"] == first["choices"][0]["message"]
    print("Chinese token count and cold-request repeatability passed")


def test_sparse_prefix(client, deterministic):
    system = {"role": "system", "content": "A note about history and context. " * 400}
    a = [system, {"role": "user", "content": "Say hello."}]
    b = [system, {"role": "user", "content": "Say goodbye."}]
    first = client.complete(a)
    branch = client.complete(b)
    cold = client.complete(b, cache_prompt=False)
    assert 2052 < cached(branch) < first["usage"]["prompt_tokens"]
    assert output(branch) and output(cold)
    if not deterministic:
        # A warm expert cache can change the placement of nearly tied experts.
        print(f"Sparse prefix restored {cached(branch)} tokens")
        return
    assert output(branch) == output(cold)
    print(f"Sparse prefix restored {cached(branch)} tokens and matched cold inference")


def test_split_prefill(client, log):
    # First prefill borrows the head across multiple batches. The next two
    # requests only need the cached prefix or a short suffix.
    history = [{"role": "user", "content": " note" * 4500 + "\nReply with exactly 271828."}]
    before = os.fstat(log.fileno()).st_size
    first = client.complete(history)
    size = first["usage"]["prompt_tokens"]
    assert 4096 < size < 4608 and output(first).strip() == "271828"
    repeat = client.complete(history)
    assert cached(repeat) == size and output(repeat) == output(first)
    followup = history + [first["choices"][0]["message"], {"role": "user", "content": "Now reply with 314159."}]
    result = client.complete(followup)
    assert cached(result) >= size and output(result).strip() == "314159"
    end = os.fstat(log.fileno()).st_size
    restores = os.pread(log.fileno(), end - before, before).count(b"PREFILL: restored ")
    assert restores == 1, restores
    print("Bulk prefill restored the output head once, with no reload on short follow-ups")


def test_adaptive_mtp(client):
    history = [
        {"role": "system", "content": "Each inventory number is followed by its description. " * 300},
        {"role": "user", "content": "Count from one to one hundred in English, with a comma between words."},
    ]
    first = client.complete(history, max_tokens=31)
    prompt_size = first["usage"]["prompt_tokens"]
    assert 2052 < prompt_size < 4096 - 64
    assert first["usage"]["completion_tokens"] == 31
    continuation = history + [first["choices"][0]["message"], {"role": "user", "content": "Continue counting."}]
    warm = client.complete(continuation, max_tokens=13)
    assert cached(warm) >= prompt_size + 27
    cold = client.complete(continuation, max_tokens=13, cache_prompt=False)
    assert output(warm) == output(cold)
    stopped = client.complete(history, max_tokens=31, stop=[output(first)[:8]])
    assert output(stopped) == "" and stopped["choices"][0]["finish_reason"] == "stop"
    retry = client.complete(history, max_tokens=31)
    assert cached(retry) == prompt_size and output(retry) == output(first)
    print("Adaptive verification, partial final window, stop and prompt reuse passed")


def test_agent_branch_cache(client):
    history = [
        {"role": "user", "content": "Read the inventory."},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "inventory", "type": "function", "function": {"name": "list_files", "arguments": "{}"}}
        ]},
        {"role": "tool", "tool_call_id": "inventory", "content": "An inventory entry is available. " * 780},
    ]
    first = history + [{"role": "user", "content": "Reply with just the word blue."}]
    a = client.complete(first)
    followup = first + [a["choices"][0]["message"], {"role": "user", "content": "Now reply with just green."}]
    b = client.complete(followup, temperature=0.8, seed=7)
    assert cached(b) >= a["usage"]["prompt_tokens"]
    # The response to the tool now lies several messages back. Change the question
    # immediately after it and check both the retained state and the resulting answer.
    fork = history + [{"role": "user", "content": "Write exactly 271828."}]
    warm = client.complete(fork)
    cold = client.complete(fork, cache_prompt=False)
    assert 4096 < cached(warm) < warm["usage"]["prompt_tokens"]
    assert warm["usage"]["prompt_tokens"] - cached(warm) < 32
    assert cached(cold) == 0 and output(warm) == output(cold)
    print(f"Agent branch retained {cached(warm)} tool-prefix tokens across a follow-up turn")


def test_tools(client):
    schema = {"type": "function", "function": {
        "name": "lookup_code", "description": "Retrieve the secret code from the specified lookup table.",
        "parameters": {
            "type": "object",
            "properties": {"table": {"type": "string"}, "limit": {"type": "integer"}},
            "required": ["table", "limit"],
        },
    }}
    messages = [{"role": "user", "content": (
        'Use lookup_code with table "007" and limit 2. '
        "After the tool returns, reply with only the secret code it supplies."
    )}]
    options = {"tools": [schema], "max_tokens": 256, "parallel_tool_calls": False}
    result = client.complete(messages, tool_choice="required", **options)
    assert result["choices"][0]["finish_reason"] == "tool_calls", result
    assistant = result["choices"][0]["message"]
    call = assistant["tool_calls"][0]
    assert call["type"] == "function" and call["function"]["name"] == "lookup_code", call
    assert json.loads(call["function"]["arguments"]) == {"table": "007", "limit": 2}, call
    done = client.complete(messages + [
        assistant, {"role": "tool", "tool_call_id": call["id"], "content": "The secret code is 421619."}
    ], tool_choice="none", **options)
    assert output(done).strip() == "421619", done

    events = client.complete(messages, stream=True, stream_options={"include_usage": True},
                             tool_choice={"type": "function", "function": {"name": "lookup_code"}}, **options)
    calls = [tool for event in events for choice in event.get("choices", [])
             for tool in choice["delta"].get("tool_calls", [])]
    assert len(calls) == 1 and calls[0]["index"] == 0, events
    assert json.loads(calls[0]["function"]["arguments"]) == {"table": "007", "limit": 2}, calls
    assert events[-2]["choices"][0]["finish_reason"] == "tool_calls"
    assert events[-1]["usage"]["completion_tokens"] > 0

    streamed = client.complete(messages, stream=True, stream_options={"include_usage": True}, **options)
    calls = [tool for event in streamed for choice in event["choices"]
             for tool in choice["delta"].get("tool_calls", [])]
    assert len(calls) == 1
    usage = streamed[-1]["usage"]
    assistant = {"role": "assistant", "content": "".join(
        choice["delta"].get("content", "") for event in streamed for choice in event["choices"]
    ), "tool_calls": calls}
    followup = messages + [assistant, {"role": "tool", "tool_call_id": calls[0]["id"],
                                       "content": "The secret code is 421619."}]
    warm = client.complete(followup, **options)
    assert cached(warm) >= usage["prompt_tokens"] + usage["completion_tokens"] - 2
    cold = client.complete(followup, cache_prompt=False, **options)
    assert cached(cold) == 0 and output(warm) == output(cold)
    print(f"Streamed tool follow-up reused {cached(warm)} of {warm['usage']['prompt_tokens']} tokens")

    retry = client.complete(messages, **options)
    assert cached(retry) == 0
    changed = retry["choices"][0]["message"]
    changed_call = changed["tool_calls"][0]
    changed_call["function"]["arguments"] = json.dumps({"table": "008", "limit": 2})
    fork = client.complete(messages + [changed, {"role": "tool", "tool_call_id": changed_call["id"],
                                                 "content": "The secret code is 314159."}], **options)
    assert cached(fork) == retry["usage"]["prompt_tokens"]
    assert output(fork).strip() == "314159"
    client.expect_error(400, "/v1/chat/completions", {"messages": messages, "tool_choice": "required"})
    assert client.expect_error(400, "/v1/chat/completions", {"messages": [
        {"role": "tool", "tool_call_id": "missing", "content": "orphan result"}
    ]})["param"] == "messages"
    print("Non-stream and SSE tool calls, typed arguments, tool results and validation passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--device", choices=("cpu", "gpu", "auto"), default="auto")
    parser.add_argument("--mtp", action="store_true")
    parser.add_argument("--vram-cache-mb", type=int, help="use 0 for deterministic GPU expert placement")
    parser.add_argument("--long", action="store_true", help="exercise sparse QSA and long tool-result checkpoints")
    parser.add_argument("--adaptive", action="store_true", help="exercise four-row MTP and fallback beyond the GPU KV stage")
    parser.add_argument("--split-prefill", action="store_true", help="exercise GPU prefill workspace reuse")
    args = parser.parse_args()

    port = available_port()
    command = [str(args.binary.resolve()), "--port", str(port), "--model-id", MODEL_ID,
               "--device", args.device, "--max-ctx", "8192", "--qsa-ctx", "4096" if args.adaptive else "2048"]
    if args.model:
        command.extend(["--model", args.model])
    if args.mtp or args.adaptive:
        command.append("--mtp")
    if args.vram_cache_mb is not None:
        command.extend(["--vram-cache-mb", str(args.vram_cache_mb)])
    client = Client(port, timeout=600 if args.long or args.adaptive or args.split_prefill else 90)
    env = {**os.environ, "QWEN4_API_KEY": TEST_KEY}
    if args.split_prefill:
        command.extend(["--n-batch", "3072"])
        env.update(QWEN4_SPLIT_PREFILL="1", QWEN4_SPLIT_REPORT="1")
    if args.adaptive:
        env.update(QWEN4_MTP_ADAPT_MARGIN="0", QWEN4_MTP_REPORT="1")
    with tempfile.TemporaryFile(mode="w+") as log:
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            for _ in range(300):
                if server.poll() is not None:
                    raise RuntimeError(f"server exited with status {server.returncode}")
                try:
                    client.get("/health")
                    break
                except urllib.error.URLError:
                    time.sleep(0.1)
            else:
                raise RuntimeError("server did not start")
            test_multilingual_cold_requests(client)
            test_chat(client)
            test_tools(client)
            if args.split_prefill:
                test_split_prefill(client, log)
            if args.adaptive:
                test_adaptive_mtp(client)
            if args.long or args.adaptive:
                test_sparse_prefix(client, args.device == "cpu" or args.vram_cache_mb == 0)
                test_agent_branch_cache(client)
            if args.adaptive:
                log.seek(0)
                windows = [tuple(map(int, match)) for match in re.findall(
                    r"MTP input=(\d+) pairs=(\d+) wide=(\d+) full_wide=(\d+)", log.read())]
                assert any(wide and full for _, _, wide, full in windows)
                assert any(size > 4096 and pairs and not wide for size, pairs, wide, _ in windows)
        except Exception:
            log.seek(0)
            print(log.read())
            raise
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


if __name__ == "__main__":
    main()
