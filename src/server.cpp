#include "chat_tool_protocol.hpp"
#include "runtime_env.hpp"
#include "resource_monitor.hpp"
#include "serve_session.hpp"
#include "qwen4_dashboard.hpp"

#include "cpp-httplib/httplib.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace {

using json = nlohmann::json;
using namespace qwen4;

struct HttpError : std::runtime_error {
    HttpError(int status, std::string message, const char * code, std::string param = {})
        : std::runtime_error(std::move(message)), status(status), code(code), param(std::move(param)) {}

    int status;
    const char * code;
    std::string param;
};

[[noreturn]] void invalid(std::string message, std::string param = {}) {
    throw HttpError(400, std::move(message), "invalid_request", std::move(param));
}

json error_body(const HttpError & error) {
    const char * type = error.status == 401 ? "authentication_error" :
                        error.status >= 500 ? "server_error" : "invalid_request_error";
    return {{"error", {
        {"message", error.what()}, {"type", type}, {"code", error.code},
        {"param", error.param.empty() ? json(nullptr) : json(error.param)}
    }}};
}

template <typename Json>
std::string serialize(const Json & value) {
    return value.dump(-1, ' ', false, json::error_handler_t::replace);
}

void reply(httplib::Response & res, const json & body, int status = 200) {
    res.status = status;
    res.set_content(serialize(body), "application/json");
}

const json * field(const json & object, const char * name) {
    const auto it = object.find(name);
    return it == object.end() || it->is_null() ? nullptr : &*it;
}

std::string string_field(const json & object, const char * name, std::string fallback = {}) {
    if (const auto * value = field(object, name)) {
        if (!value->is_string()) invalid(std::string(name) + " must be a string", name);
        return value->get<std::string>();
    }
    return fallback;
}

bool bool_field(const json & object, const char * name, bool fallback) {
    if (const auto * value = field(object, name)) {
        if (!value->is_boolean()) invalid(std::string(name) + " must be a boolean", name);
        return value->get<bool>();
    }
    return fallback;
}

void validate_number_field(const json & object, const char * name, double min, double max) {
    const auto * value = field(object, name);
    if (!value) return;
    if (!value->is_number()) invalid(std::string(name) + " must be a number", name);
    const double n = value->get<double>();
    if (!std::isfinite(n) || n < min || n > max) invalid(std::string(name) + " is out of range", name);
}

uint64_t unsigned_int(const json & value, const char * name) {
    if (value.is_number_unsigned()) return value.get<uint64_t>();
    if (value.is_number_integer() && value.get<int64_t>() >= 0) return value.get<uint64_t>();
    invalid(std::string(name) + " must be a nonnegative integer", name);
}

std::string message_text(const json * content, const char * name) {
    if (!content) return {};
    if (content->is_string()) return content->get<std::string>();
    if (!content->is_array()) invalid(std::string(name) + " must be text or text parts", name);
    std::string text;
    for (const auto & part : *content) {
        if (!part.is_object() || string_field(part, "type") != "text" || !field(part, "text")) {
            invalid("only text message parts are supported", name);
        }
        text += string_field(part, "text");
    }
    return text;
}

std::string trim(std::string text) {
    const auto first = text.find_first_not_of(" \t\r\n\f\v");
    if (first == std::string::npos) return {};
    return text.substr(first, text.find_last_not_of(" \t\r\n\f\v") - first + 1);
}

bool valid_tool_name(std::string_view name) {
    return !name.empty() && name.size() <= 64 &&
           name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") ==
               std::string_view::npos;
}

ChatTools read_tools(const json & data) {
    ChatTools result;
    result.parallel = bool_field(data, "parallel_tool_calls", true);
    if (const auto * tools = field(data, "tools")) {
        if (!tools->is_array()) invalid("tools must be an array", "tools");
        std::unordered_set<std::string> names;
        for (const auto & tool : *tools) {
            if (!tool.is_object() || string_field(tool, "type") != "function" ||
                !tool.contains("function") || !tool["function"].is_object()) {
                invalid("each tool must have type function and a function definition", "tools");
            }
            const auto & function = tool["function"];
            const auto name = string_field(function, "name");
            if (!valid_tool_name(name) || !names.insert(name).second) {
                invalid("tool names must be valid and unique", "tools");
            }
            if (const auto * parameters = field(function, "parameters"); parameters && !parameters->is_object()) {
                invalid("function parameters must be a JSON Schema object", "tools");
            }
            result.definitions.push_back(tool);
        }
    }

    if (const auto * choice = field(data, "tool_choice")) {
        if (*choice == "none") {
            result.definitions.clear();
        } else if (*choice == "required") {
            result.required = true;
        } else if (choice->is_object() && string_field(*choice, "type") == "function" &&
                   choice->contains("function") && (*choice)["function"].is_object()) {
            const auto name = string_field((*choice)["function"], "name");
            const auto selected = std::find_if(result.definitions.begin(), result.definitions.end(),
                [&](const auto & tool) { return tool["function"]["name"] == name; });
            if (selected == result.definitions.end()) invalid("tool_choice names an undeclared tool", "tool_choice");
            result.definitions = json::array({*selected});
            result.required = true;
        } else if (*choice != "auto") {
            invalid("tool_choice must be none, auto, required or a named function", "tool_choice");
        }
    }
    if (result.required && !result.enabled()) invalid("tool_choice requires a declared tool", "tool_choice");
    return result;
}

ChatToolCall history_call(const json & call) {
    if (!call.is_object() || string_field(call, "type", "function") != "function" ||
        !call.contains("function") || !call["function"].is_object()) {
        invalid("assistant tool_calls must contain functions", "messages");
    }
    const auto & function = call["function"];
    ChatToolCall result{string_field(function, "name"), json::object()};
    if (!valid_tool_name(result.name)) invalid("invalid function name in tool_calls", "messages");
    if (const auto * args = field(function, "arguments")) {
        result.arguments = args->is_string()
            ? nlohmann::ordered_json::parse(args->get_ref<const std::string &>(), nullptr, false)
            : nlohmann::ordered_json(*args);
    }
    if (!result.arguments.is_object()) invalid("tool call arguments must be a JSON object", "messages");
    return result;
}

// Qwen4's text template writes tool results in the order of the assistant's calls.
std::vector<const json *> order_messages(const json & messages) {
    std::vector<const json *> ordered;
    ordered.reserve(messages.size());
    std::unordered_map<std::string, size_t> last_calls;
    for (size_t i = 0; i < messages.size();) {
        const auto & message = messages[i];
        if (!message.is_object()) invalid("each message must be an object", "messages");
        const auto role = string_field(message, "role");
        if (role == "assistant") {
            last_calls.clear();
            if (const auto * calls = field(message, "tool_calls"); calls && calls->is_array()) {
                for (const auto & call : *calls) {
                    if (call.is_object()) last_calls.emplace(string_field(call, "id"), last_calls.size());
                }
            }
        }
        if (role != "tool") {
            ordered.push_back(&message);
            ++i;
            continue;
        }

        const size_t start = ordered.size();
        bool all_resolved = true;
        do {
            all_resolved = all_resolved && last_calls.contains(string_field(messages[i], "tool_call_id"));
            ordered.push_back(&messages[i++]);
        } while (i < messages.size() && messages[i].is_object() && string_field(messages[i], "role") == "tool");
        if (all_resolved && ordered.size() - start > 1) {
            std::stable_sort(ordered.begin() + start, ordered.end(), [&](const json * a, const json * b) {
                return last_calls.at(string_field(*a, "tool_call_id")) < last_calls.at(string_field(*b, "tool_call_id"));
            });
        }
    }
    return ordered;
}

struct ChatMarkers {
    explicit ChatMarkers(const Tokenizer & tok)
        : start(marker(tok, "<|im_start|>")), end(marker(tok, "<|im_end|>")),
          think(marker(tok, "<think>")), end_think(marker(tok, "</think>")),
          tool(marker(tok, "<tool_call>")), end_tool(marker(tok, "</tool_call>")) {}

    int32_t start;
    int32_t end;
    int32_t think;
    int32_t end_think;
    int32_t tool;
    int32_t end_tool;

private:
    static int32_t marker(const Tokenizer & tok, const char * text) {
        const auto ids = tok.encode(text);
        if (ids.size() != 1 || tok.decode_token(ids[0]) != text) {
            throw std::runtime_error(std::string("missing Qwen4 chat token ") + text);
        }
        return ids[0];
    }
};

ChatPrompt make_prompt(const json & messages, const std::string & effort, const ChatTools & tools,
                       const Tokenizer & tok, const ChatMarkers & marker, int32_t max_ctx) {
    if (!messages.is_array() || messages.empty()) invalid("messages must be a nonempty array", "messages");
    ChatPrompt prompt;
    auto add_text = [&](const std::string & text) {
        const auto ids = tok.encode(text, false);
        prompt.tokens.insert(prompt.tokens.end(), ids.begin(), ids.end());
    };
    auto start = [&](const std::string & role) {
        prompt.tokens.push_back(marker.start);
        add_text(role + "\n");
    };
    auto end = [&] {
        prompt.tokens.push_back(marker.end);
        add_text("\n");
        if (prompt.tokens.size() >= static_cast<size_t>(max_ctx)) {
            throw HttpError(400, "prompt leaves no room for generation", "context_length_exceeded", "messages");
        }
        return static_cast<int32_t>(prompt.tokens.size());
    };

    // Chat and function calls from tokenizer.chat_template in the Qwen4 GGUF. Encode
    // message body as ordinary text and insert the control tokens separately.
    prompt.tokens.push_back(marker.start);
    add_text("system\nReasoning effort is set to " + effort + "." + tools.instructions());
    int32_t system_end = end();
    int32_t previous_message_end = 0;
    int32_t message_end = 0;
    int32_t first_long_tool_end = 0;
    std::array<int32_t, 2> recent_long_tool_ends{};
    bool leading_system = true;
    std::unordered_set<std::string> call_ids;
    for (const auto * entry : order_messages(messages)) {
        const size_t message_start = prompt.tokens.size();
        const auto & message = *entry;
        auto role = string_field(message, "role");
        if (role == "developer") role = "system";
        if (role != "system" && role != "user" && role != "assistant" && role != "tool") {
            invalid("message role must be system, developer, user, assistant or tool", "messages");
        }
        const auto * calls = field(message, "tool_calls");
        if (calls && (!calls->is_array() || role != "assistant")) invalid("tool_calls belong to assistant messages", "messages");
        if (role == "tool" && !call_ids.contains(string_field(message, "tool_call_id"))) {
            invalid("tool_call_id must refer to an earlier assistant call", "messages");
        }
        const auto * content = field(message, "content");
        if (!content && role != "assistant") invalid("message content is required", "messages");
        if (role == "assistant") {
            start(role);
            prompt.tokens.push_back(marker.think);
            const auto * reasoning = field(message, "reasoning_content");
            if (!reasoning) reasoning = field(message, "reasoning");
            add_text(trim(message_text(reasoning, "reasoning_content")));
            prompt.tokens.push_back(marker.end_think);
            add_text(trim(message_text(content, "content")));
            if (calls) {
                for (const auto & call : *calls) {
                    const auto function = history_call(call);
                    const auto id = string_field(call, "id");
                    if (id.empty() || !call_ids.insert(id).second) {
                        invalid("assistant tool call ids must be nonempty and unique", "messages");
                    }
                    prompt.tokens.push_back(marker.tool);
                    add_text(qwen_tool_body(function));
                    prompt.tokens.push_back(marker.end_tool);
                }
            }
        } else {
            prompt.tokens.push_back(marker.start);
            add_text(role + "\n" + message_text(content, "content") + (role == "tool" ? "\n" : ""));
        }
        previous_message_end = message_end;
        message_end = end();
        if (role == "tool" && prompt.tokens.size() - message_start >= 4096) {
            if (!first_long_tool_end) first_long_tool_end = message_end;
            recent_long_tool_ends[0] = recent_long_tool_ends[1];
            recent_long_tool_ends[1] = message_end;
        }
        leading_system = leading_system && role == "system";
        if (leading_system) system_end = message_end;
    }
    start("assistant");
    prompt.tokens.push_back(marker.think);
    if (effort == "off") {
        prompt.tokens.push_back(marker.end_think);
        // Required tool calls in a non-thinking turn continue inside the native call tag.
        if (tools.required) prompt.tokens.push_back(marker.tool);
    }
    // Keep the first large tool result when an agent rewinds to its initial investigation,
    // plus the two most recent results. Each distinct checkpoint owns a recurrent state.
    prompt.checkpoints = {system_end, first_long_tool_end, recent_long_tool_ends[0], recent_long_tool_ends[1],
                          previous_message_end, message_end, static_cast<int32_t>(prompt.tokens.size())};
    std::erase(prompt.checkpoints, 0);
    std::sort(prompt.checkpoints.begin(), prompt.checkpoints.end());
    prompt.checkpoints.erase(std::unique(prompt.checkpoints.begin(), prompt.checkpoints.end()),
                             prompt.checkpoints.end());
    return prompt;
}

struct ChatRequest {
    ChatPrompt prompt;
    GenerateOptions generate;
    std::vector<std::string> stops;
    ChatTools tools;
    bool stream = false;
    bool include_usage = false;
    bool thinking = false;
};

ChatRequest parse_request(const std::string & body, const std::string & model_id, int32_t max_ctx,
                          const Tokenizer & tok, const ChatMarkers & marker) {
    const auto data = json::parse(body, nullptr, false);
    if (!data.is_object()) invalid("request body must be a JSON object");
    if (string_field(data, "model", model_id) != model_id) {
        throw HttpError(404, "requested model is unavailable", "model_not_found", "model");
    }
    if (const auto * n = field(data, "n"); n && unsigned_int(*n, "n") != 1) {
        invalid("n must be 1", "n");
    }
    if (const auto * format = field(data, "response_format");
        format && (!format->is_object() || string_field(*format, "type") != "text")) {
        invalid("response_format must have type text", "response_format");
    }
    if (bool_field(data, "logprobs", false) || field(data, "top_logprobs")) {
        invalid("token log probabilities are unavailable", "logprobs");
    }
    const auto * messages = field(data, "messages");
    if (!messages) invalid("messages is required", "messages");

    std::string effort = string_field(data, "reasoning_effort");
    if (const auto * enabled = field(data, "enable_thinking")) {
        if (!enabled->is_boolean()) invalid("enable_thinking must be a boolean", "enable_thinking");
        const bool thinking = enabled->get<bool>();
        if (effort.empty()) effort = thinking ? "high" : "off";
        else if (thinking == (effort == "off")) invalid("thinking settings conflict", "reasoning_effort");
    }
    if (effort.empty()) effort = "off";
    if (effort != "off" && effort != "low" && effort != "high" && effort != "xhigh") {
        invalid("reasoning_effort must be off, low, high or xhigh", "reasoning_effort");
    }

    ChatRequest req;
    req.tools = read_tools(data);
    req.thinking = effort != "off";
    req.stream = bool_field(data, "stream", false);
    if (const auto * options = field(data, "stream_options")) {
        if (!options->is_object()) invalid("stream_options must be an object", "stream_options");
        req.include_usage = bool_field(*options, "include_usage", false);
    }
    validate_number_field(data, "temperature", 0.0, 2.0);
    validate_number_field(data, "top_p", 0.0, 1.0);
    validate_number_field(data, "frequency_penalty", -2.0, 2.0);
    validate_number_field(data, "presence_penalty", -2.0, 2.0);
    req.generate.cache_prompt = bool_field(data, "cache_prompt", true);
    if (const auto * seed = field(data, "seed")) unsigned_int(*seed, "seed");

    if (const auto * stop = field(data, "stop")) {
        if (stop->is_string()) {
            req.stops.push_back(stop->get<std::string>());
        } else if (stop->is_array() && stop->size() <= 4) {
            for (const auto & seq : *stop) {
                if (!seq.is_string()) invalid("each stop sequence must be a string", "stop");
                req.stops.push_back(seq.get<std::string>());
            }
        } else {
            invalid("stop must be a string or an array of up to four strings", "stop");
        }
        for (const auto & seq : req.stops) {
            if (seq.empty() || seq.size() > 4096) invalid("stop sequences must be 1 to 4096 bytes", "stop");
        }
    }

    req.prompt = make_prompt(*messages, effort, req.tools, tok, marker, max_ctx);
    const int32_t available = max_ctx - static_cast<int32_t>(req.prompt.tokens.size());
    if (available < 1) {
        throw HttpError(400, "prompt leaves no room for generation", "context_length_exceeded", "messages");
    }
    const char * limit_name = field(data, "max_completion_tokens") ? "max_completion_tokens" : "max_tokens";
    const auto * limit = field(data, limit_name);
    const uint64_t count = limit ? unsigned_int(*limit, limit_name) : std::min(512, available);
    if (count < 1) invalid(std::string(limit_name) + " must be positive", limit_name);
    // Clients often send a fixed output budget (up to the whole context window) without
    // knowing the prompt's token count. Generate until the context is full instead of
    // rejecting the request; the completion then ends with finish_reason "length".
    if (count > static_cast<uint64_t>(available)) {
        std::fprintf(stderr, "request: %s=%llu exceeds the %d tokens left after a %zu-token prompt; capped\n",
                     limit_name, static_cast<unsigned long long>(count), available, req.prompt.tokens.size());
    }
    req.generate.max_tokens = static_cast<int32_t>(std::min<uint64_t>(count, static_cast<uint64_t>(available)));
    return req;
}

// Keep an incomplete UTF-8 character buffered until the next token.
size_t complete_utf8_prefix(const std::string & bytes, size_t count) {
    if (count == 0) return 0;
    size_t lead = count - 1;
    while (lead > 0 && (static_cast<unsigned char>(bytes[lead]) & 0xC0u) == 0x80u) --lead;
    const auto byte = static_cast<unsigned char>(bytes[lead]);
    size_t width = 1;
    if (byte >= 0xC2 && byte < 0xE0) width = 2;
    else if (byte >= 0xE0 && byte < 0xF0) width = 3;
    else if (byte >= 0xF0 && byte <= 0xF4) width = 4;
    return count - lead < width ? lead : count;
}

class ChatOutput {
public:
    using Send = std::function<bool(const std::string &, bool)>;
    using SendCall = std::function<bool(const json &, size_t)>;

    ChatOutput(const Tokenizer & tok, const ChatMarkers & marker, const ChatRequest & req,
               std::string id, Send send = {}, SendCall send_call = {})
        : tok_(tok), marker_(marker), stops_(req.stops), tools_(req.tools), id_(std::move(id)),
          send_(std::move(send)), send_call_(std::move(send_call)), thinking_(req.thinking),
          in_tool_(req.tools.required && !req.thinking) {}

    bool token(int32_t id) {
        if (id == marker_.start || id == marker_.end) return false;
        if (in_tool_) {
            if (id == marker_.end_tool) {
                in_tool_ = false;
                add_tool_call();
                return connected && tools_.parallel;
            }
            tool_body_ += tok_.decode_token(id);
            return connected;
        }
        if (id == marker_.think || id == marker_.end_think) {
            flush(pending_.size());
            thinking_ = id == marker_.think;
            return connected;
        }
        if (!thinking_ && tools_.enabled() && id == marker_.tool) {
            flush(pending_.size());
            in_tool_ = true;
            return connected;
        }
        pending_ += tok_.decode_token(id);
        size_t stop_at = std::string::npos;
        size_t retain = 0;
        for (const auto & stop : stops_) {
            stop_at = std::min(stop_at, pending_.find(stop));
            const std::string_view view(pending_);
            const std::string_view sequence(stop);
            for (size_t len = std::min(view.size(), sequence.size() - 1); len > retain; --len) {
                if (view.ends_with(sequence.substr(0, len))) {
                    retain = len;
                    break;
                }
            }
        }
        if (stop_at != std::string::npos) {
            flush(stop_at);
            pending_.clear();
            return false;
        }
        flush(complete_utf8_prefix(pending_, pending_.size() - retain));
        return connected;
    }

    bool finish(FinishReason reason) {
        if (reason == FinishReason::stop && (in_tool_ || (tools_.required && tool_calls.empty()))) {
            throw std::runtime_error("the model ended without the expected tool call");
        }
        flush(pending_.size());
        return connected;
    }

    std::string content;
    std::string reasoning;
    json tool_calls = json::array();
    bool connected = true;

private:
    const Tokenizer & tok_;
    const ChatMarkers & marker_;
    const std::vector<std::string> & stops_;
    const ChatTools & tools_;
    std::string id_;
    Send send_;
    SendCall send_call_;
    std::string pending_;
    std::string tool_body_;
    bool thinking_;
    bool in_tool_ = false;

    void add_tool_call() {
        const auto call = tools_.parse(tool_body_);
        if (!call) throw std::runtime_error("the model produced a malformed tool call");
        tool_body_.clear();
        const size_t index = tool_calls.size();
        tool_calls.push_back({
            {"id", "call_" + id_ + "_" + std::to_string(index)}, {"type", "function"},
            {"function", {{"name", call->name}, {"arguments", serialize(call->arguments)}}}
        });
        if (send_call_) connected = send_call_(tool_calls.back(), index);
    }

    void flush(size_t size) {
        if (size == 0 || !connected) return;
        const auto part = pending_.substr(0, size);
        if (send_) connected = send_(part, thinking_);
        else (thinking_ ? reasoning : content) += part;
        pending_.erase(0, size);
    }
};

json usage(const GenerateResult & result) {
    return {
        {"prompt_tokens", result.prompt_tokens}, {"completion_tokens", result.completion_tokens},
        {"total_tokens", result.prompt_tokens + result.completion_tokens},
        {"prompt_tokens_details", {{"cached_tokens", result.cached_tokens}}}
    };
}

const char * finish_reason(const GenerateResult & result, const ChatOutput & output) {
    if (!output.tool_calls.empty()) return "tool_calls";
    return result.finish == FinishReason::length ? "length" : "stop";
}

bool send_event(httplib::DataSink & sink, const std::string & data) {
    const std::string frame = "data: " + data + "\n\n";
    return sink.write(frame.data(), frame.size());
}

void stream_chat(ServeSession & session, const ChatMarkers & marker, ChatRequest req, json base,
                 httplib::Response & res) {
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");
    base["object"] = "chat.completion.chunk";
    res.set_chunked_content_provider("text/event-stream", [
            &session, &marker, req = std::move(req), base = std::move(base)
        ](size_t, httplib::DataSink & sink) {
        using Clock = std::chrono::steady_clock;
        auto last_event = Clock::now();
        auto chunk = [&](json delta, json finish = nullptr) {
            auto event = base;
            event["choices"] = json::array({{
                {"index", 0}, {"delta", std::move(delta)}, {"finish_reason", std::move(finish)}
            }});
            if (req.include_usage) event["usage"] = nullptr;
            last_event = Clock::now();
            return send_event(sink, serialize(event));
        };
        try {
            if (!chunk({{"role", "assistant"}, {"content", ""}})) return false;
            ChatOutput output(session.tokenizer(), marker, req, base["id"].get<std::string>(),
                [&](const std::string & text, bool thinking) {
                    return chunk({{thinking ? "reasoning_content" : "content", text}});
                },
                [&](json call, size_t index) {
                    call["index"] = index;
                    return chunk({{"tool_calls", json::array({std::move(call)})}});
                });
            const auto result = session.generate(
                req.prompt, req.generate, [&](int32_t id) { return output.token(id); },
                [&] {
                    if (!output.connected || !sink.is_writable()) return false;
                    if (Clock::now() - last_event >= std::chrono::seconds(15)) {
                        constexpr std::string_view keepalive = ": keep-alive\n\n";
                        last_event = Clock::now();
                        output.connected = sink.write(keepalive.data(), keepalive.size());
                    }
                    return output.connected;
                });
            if (result.finish == FinishReason::cancelled || !output.finish(result.finish)) return false;
            if (!chunk(json::object(), finish_reason(result, output))) return false;
            if (req.include_usage) {
                auto event = base;
                event["choices"] = json::array();
                event["usage"] = usage(result);
                if (!send_event(sink, serialize(event))) return false;
            }
        } catch (const std::exception & e) {
            std::fprintf(stderr, "Streaming inference failed: %s\n", e.what());
            if (!send_event(sink, serialize(error_body(HttpError(500, "inference failed", "inference_error"))))) {
                return false;
            }
        }
        if (!send_event(sink, "[DONE]")) return false;
        sink.done();
        return true;
    });
}

struct ServerOptions {
    ServeOptions inference;
    std::string host = "127.0.0.1";
    std::string model_id = "qwen4-35b-a3b";
    int port = 8000;
};

void usage(const char * executable) {
    std::printf(
        "Usage: %s [--model path] [--model-id id] [--host address] [--port N]\n"
        "       [--device auto|gpu|cpu] [--max-ctx N] [--n-batch N] [--threads N]\n"
        "       [--qsa-ctx N] [--vram-cache-mb N]\n"
        "       Chat uses greedy decoding with MTP enabled.\n",
        executable);
}

int32_t parse_int(std::string_view value, std::string_view option, int32_t min, int32_t max) {
    int32_t n = 0;
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), n);
    if (error != std::errc{} || end != value.data() + value.size() || n < min || n > max) {
        throw std::runtime_error(std::string(option) + " must be between " +
                                 std::to_string(min) + " and " + std::to_string(max));
    }
    return n;
}

ServerOptions parse_options(int argc, char ** argv) {
    ServerOptions opts;
    opts.inference.model_path = model_path_from_env();
    opts.inference.mtp = true;
    for (int i = 1; i < argc; ++i) {
        const std::string_view option(argv[i]);
        if (option == "--mtp") {
            continue;
        }
        if (option == "--help" || option == "-h") {
            usage(argv[0]);
            std::exit(0);
        }
        if (i + 1 == argc) throw std::runtime_error("missing value for " + std::string(option));
        const std::string_view value(argv[++i]);
        if (option == "--model") opts.inference.model_path = value;
        else if (option == "--model-id") opts.model_id = value;
        else if (option == "--host") opts.host = value;
        else if (option == "--port") opts.port = parse_int(value, option, 1, 65535);
        else if (option == "--device") opts.inference.device = value;
        else if (option == "--max-ctx") opts.inference.max_ctx = parse_int(value, option, 1, DEFAULT_MAX_CTX);
        else if (option == "--n-batch") opts.inference.batch = parse_int(value, option, 1, DEFAULT_MAX_CTX);
        else if (option == "--threads") opts.inference.threads = parse_int(value, option, 1, INT32_MAX);
        else if (option == "--qsa-ctx") opts.inference.qsa_ctx = parse_int(value, option, 1, DEFAULT_MAX_CTX);
        else if (option == "--vram-cache-mb") opts.inference.vram_cache_mb = parse_int(value, option, 0, INT32_MAX);
        else throw std::runtime_error("unknown option " + std::string(option));
    }
    const auto & device = opts.inference.device;
    if (device != "auto" && device != "gpu" && device != "cpu") {
        throw std::runtime_error("--device must be auto, gpu or cpu");
    }
    if (opts.model_id.empty()) throw std::runtime_error("--model-id must not be empty");
    if (opts.inference.model_path.empty()) {
        throw std::runtime_error("Specify a GGUF model with --model or QWEN4_MODEL_PATH");
    }
    opts.inference.batch = std::min(opts.inference.batch, opts.inference.max_ctx);
    return opts;
}

} // namespace

int main(int argc, char ** argv) {
    configure_runtime_env();
    try {
        const auto opts = parse_options(argc, argv);
        ServeSession session(opts.inference);
        ResourceMonitor resources(session.gpu_pci_address(), session.gpu_memory_bytes() != 0);
        const ChatMarkers marker(session.tokenizer());
        const int64_t started = std::time(nullptr);
        std::atomic<uint64_t> request_id{0};
        httplib::Server server;
        server.new_task_queue = [] { return new httplib::ThreadPool(8, 8, 32); };
        server.set_tcp_nodelay(true);
        server.set_payload_max_length(8u << 20);
        const char * key = std::getenv("QWEN4_API_KEY");
        if (key && *key) {
            server.set_pre_routing_handler([bearer = std::string("Bearer ") + key](const auto & req, auto & res) {
                if (req.path.starts_with("/v1/") && req.get_header_value("Authorization") != bearer) {
                    res.set_header("WWW-Authenticate", "Bearer");
                    reply(res, error_body(HttpError(401, "a valid API key is required", "invalid_api_key")), 401);
                    return httplib::Server::HandlerResponse::Handled;
                }
                return httplib::Server::HandlerResponse::Unhandled;
            });
        }
        server.set_error_handler([](const auto &, auto & res) {
            if (res.body.empty()) {
                const int code = res.status;
                reply(res, error_body(HttpError(code, httplib::status_message(code), "http_error")), code);
            }
        });
        server.Get("/", [](const auto &, auto & res) {
            res.set_content(qwen4_dashboard, "text/html; charset=utf-8");
        });
        server.Get("/metrics", [&](const auto &, auto & res) {
            auto metrics = resources.snapshot();
            const auto vram = session.gpu_memory_bytes();
            metrics["gpu"] = {{"name", session.gpu_name()},
                              {"total_bytes", vram ? json(vram) : json(nullptr)},
                              {"allocated_bytes", vram ? json(session.vram_mib() * uint64_t(1048576)) : json(nullptr)}};
            metrics["model"] = opts.model_id;
            metrics["backend"] = session.backend();
            const auto speed = session.inference_speed();
            const auto rates = [](const InferenceRates & sample) {
                return json{{"prefill", sample.prefill ? json(*sample.prefill) : json(nullptr)},
                            {"decode", sample.decode ? json(*sample.decode) : json(nullptr)}};
            };
            json averages = json::object();
            for (size_t i = 0; i < speed.windows.size(); ++i) {
                const auto window = speed.windows[i];
                auto average = rates(speed.averages[i]);
                average["requests"] = std::min(window, speed.completed_requests);
                averages[std::to_string(window)] = std::move(average);
            }
            const char * phase = "idle";
            if (speed.phase == InferencePhase::prefill) phase = "prefill";
            if (speed.phase == InferencePhase::decode) phase = "decode";
            metrics["speed"] = {{"phase", phase}, {"live", rates(speed.live)},
                                {"averages", std::move(averages)}};
            metrics["generating"] = speed.phase != InferencePhase::idle;
            metrics["waiting_requests"] = session.waiting_requests();
            res.set_header("Cache-Control", "no-store");
            reply(res, metrics);
        });
        server.Get("/health", [](const auto &, auto & res) { reply(res, {{"status", "ok"}}); });
        auto model_info = [&]() -> json {
            return {{"id", opts.model_id}, {"object", "model"}, {"created", started}, {"owned_by", "local"}};
        };
        server.Get("/v1/models", [&](const auto &, auto & res) {
            reply(res, {{"object", "list"}, {"data", json::array({model_info()})}});
        });
        server.Get(R"(/v1/models/(.+))", [&](const auto & req, auto & res) {
            if (req.matches[1] == opts.model_id) reply(res, model_info());
            else reply(res, error_body(HttpError(404, "requested model is unavailable", "model_not_found")), 404);
        });
        server.Post("/v1/chat/completions", [&](const auto & req, auto & res) {
            try {
                auto chat = parse_request(req.body, opts.model_id, opts.inference.max_ctx, session.tokenizer(), marker);
                // Debug: QWEN4_DUMP_PROMPT=<path> writes the prompt token IDs as CSV for the CLI
                // (qwen4_engine --tokens-file ... --save-state ...).
                if (const char * dump = std::getenv("QWEN4_DUMP_PROMPT")) {
                    if (std::FILE * f = std::fopen(dump, "w")) {
                        for (size_t i = 0; i < chat.prompt.tokens.size(); ++i) {
                            std::fprintf(f, i ? ",%d" : "%d", chat.prompt.tokens[i]);
                        }
                        std::fclose(f);
                    }
                }
                const auto now = std::time(nullptr);
                const auto id = "chatcmpl-" + std::to_string(started) + "-" + std::to_string(++request_id);
                json base = {{"id", id}, {"created", now}, {"model", opts.model_id}};
                if (chat.stream) {
                    stream_chat(session, marker, std::move(chat), std::move(base), res);
                    return;
                }
                ChatOutput output(session.tokenizer(), marker, chat, id);
                const auto result = session.generate(
                    chat.prompt, chat.generate, [&](int32_t token) { return output.token(token); },
                    [&] { return !req.is_connection_closed(); });
                if (result.finish == FinishReason::cancelled) {
                    res.status = 499;
                    return;
                }
                output.finish(result.finish);
                json message = {{"role", "assistant"}, {"content", std::move(output.content)}};
                if (!output.tool_calls.empty()) {
                    if (message["content"] == "") message["content"] = nullptr;
                    message["tool_calls"] = output.tool_calls;
                }
                if (!output.reasoning.empty()) message["reasoning_content"] = std::move(output.reasoning);
                base["object"] = "chat.completion";
                base["choices"] = json::array({{
                    {"index", 0}, {"message", std::move(message)}, {"finish_reason", finish_reason(result, output)}
                }});
                base["usage"] = usage(result);
                reply(res, base);
            } catch (const HttpError & e) {
                reply(res, error_body(e), e.status);
            } catch (const std::exception & e) {
                std::fprintf(stderr, "Inference failed: %s\n", e.what());
                reply(res, error_body(HttpError(500, "inference failed", "inference_error")), 500);
            }
        });
        if (!server.bind_to_port(opts.host, opts.port)) throw std::runtime_error("could not bind the HTTP port");
        std::fprintf(stderr, "Qwen4 server listening on %s:%d with model %s (%s, context %d)\n",
                     opts.host.c_str(), opts.port, opts.model_id.c_str(), session.backend(),
                     opts.inference.max_ctx);
        return server.listen_after_bind() ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "Server error: %s\n", e.what());
        return 1;
    }
}
