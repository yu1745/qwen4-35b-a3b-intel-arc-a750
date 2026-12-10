#include "chat_tool_protocol.hpp"
#include "runtime_env.hpp"
#include "media_processor.hpp"
#include "request_store.hpp"
#include "resource_monitor.hpp"
#include "vision_encoder.hpp" 
#include "serve_session.hpp"
#include "qwen4_dashboard.hpp"

#include "cpp-httplib/httplib.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <cctype>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string_view>
#include <thread>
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

std::string serialize(const json & value) {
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
        result.arguments = args->is_string() ? json::parse(args->get_ref<const std::string &>(), nullptr, false) : *args;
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

struct MultimodalStats {
    bool enabled = false;
    int32_t images = 0;
    int32_t videos = 0;
    int32_t frames = 0;
    int32_t vision_tokens = 0;
    double video_decode_ms = 0.0;
    double sample_ms = 0.0;
    double preprocess_ms = 0.0;
    double vision_encode_ms = 0.0;
    double embed_transfer_ms = 0.0;
};

VisionEncoder g_vision_encoder;

bool message_has_media(const json & messages) {
    if (!messages.is_array()) return false;
    for (const auto & msg : messages) {
        if (!msg.is_object()) continue;
        const auto * c = field(msg, "content");
        if (!c || !c->is_array()) continue;
        for (const auto & part : *c) {
            if (!part.is_object()) continue;
            const auto t = string_field(part, "type");
            if (t == "image_url" || t == "image" || t == "video_url" || t == "video" || t == "video_frames") {
                return true;
            }
        }
    }
    return false;
}

ChatPrompt make_prompt(const json & messages, const std::string & effort, const ChatTools & tools,
                       const Tokenizer & tok, const ChatMarkers & marker, int32_t max_ctx,
                       ServeSession * session = nullptr,
                       const MediaConfig * base_media_cfg = nullptr,
                       MultimodalStats * mm_stats = nullptr,
                       std::shared_ptr<std::vector<std::vector<float>>> * mm_embeds_out = nullptr) {
    if (!messages.is_array() || messages.empty()) invalid("messages must be a nonempty array", "messages");
    ChatPrompt prompt;
    const bool has_media = message_has_media(messages);
    int32_t mrope_cur_pos = 0;
    auto mm_embeds = has_media ? std::make_shared<std::vector<std::vector<float>>>() : nullptr;
    if (has_media) {
        if (!g_vision_encoder.is_loaded()) {
            throw HttpError(400, "multimodal input requested but no mmproj vision weights are loaded (use --mmproj or QWEN4_MMPROJ)", "vision_unavailable", "messages");
        }
        if (!session) {
            throw HttpError(503, "active session unavailable for vision encoding", "session_unavailable");
        }
        prompt.has_vision = true;
        if (mm_stats) mm_stats->enabled = true;
    }

    auto push_text_tok = [&](int32_t id) {
        prompt.tokens.push_back(id);
        if (has_media) {
            prompt.emb_overrides.push_back(nullptr);
            prompt.mrope_pos_thw.push_back(mrope_cur_pos);
            prompt.mrope_pos_thw.push_back(mrope_cur_pos);
            prompt.mrope_pos_thw.push_back(mrope_cur_pos);
            ++mrope_cur_pos;
        }
    };
    auto add_text = [&](const std::string & text) {
        const auto ids = tok.encode(text, false);
        for (int32_t id : ids) push_text_tok(id);
    };
    auto start = [&](const std::string & role) {
        push_text_tok(marker.start);
        add_text(role + "\n");
    };
    auto end = [&] {
        push_text_tok(marker.end);
        add_text("\n");
        if (prompt.tokens.size() >= static_cast<size_t>(max_ctx)) {
            throw HttpError(400, "prompt leaves no room for generation", "context_length_exceeded", "messages");
        }
        return static_cast<int32_t>(prompt.tokens.size());
    };

    auto append_visual_media = [&](const ProcessedMedia & pm, const std::vector<float> & emb_vec) {
        const int32_t llm_h = pm.grid_h / 2;
        const int32_t llm_w = pm.grid_w / 2;
        const int32_t frame_seqlen = llm_h * llm_w;
        const int32_t pad_id = pm.is_video ? VIDEO_PAD_ID : IMAGE_PAD_ID;
        for (int32_t t = 0; t < pm.grid_t; ++t) {
            if (pm.is_video) {
                char ts_buf[64];
                const double ts = (t < static_cast<int32_t>(pm.timestamps_s.size())) ? pm.timestamps_s[t] : 0.0;
                std::snprintf(ts_buf, sizeof(ts_buf), "<%.1f seconds>", ts);
                add_text(ts_buf);
            }
            push_text_tok(VISION_START_ID);
            const int32_t block_base = mrope_cur_pos;
            for (int32_t r = 0; r < llm_h; ++r) {
                for (int32_t c = 0; c < llm_w; ++c) {
                    const size_t tok_idx = static_cast<size_t>(t) * frame_seqlen + static_cast<size_t>(r) * llm_w + c;
                    prompt.tokens.push_back(pad_id);
                    prompt.emb_overrides.push_back(emb_vec.data() + tok_idx * D_MODEL);
                    prompt.mrope_pos_thw.push_back(block_base);
                    prompt.mrope_pos_thw.push_back(block_base + r);
                    prompt.mrope_pos_thw.push_back(block_base + c);
                }
            }
            mrope_cur_pos = block_base + std::max(llm_h, llm_w);
            push_text_tok(VISION_END_ID);
        }
    };

    // Chat and function calls from tokenizer.chat_template in the Qwen4 GGUF. Encode
    // message body as ordinary text and insert the control tokens separately.
    push_text_tok(marker.start);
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
            push_text_tok(marker.think);
            const auto * reasoning = field(message, "reasoning_content");
            if (!reasoning) reasoning = field(message, "reasoning");
            add_text(trim(message_text(reasoning, "reasoning_content")));
            push_text_tok(marker.end_think);
            add_text(trim(message_text(content, "content")));
            if (calls) {
                for (const auto & call : *calls) {
                    const auto function = history_call(call);
                    const auto id = string_field(call, "id");
                    if (id.empty() || !call_ids.insert(id).second) {
                        invalid("assistant tool call ids must be nonempty and unique", "messages");
                    }
                    push_text_tok(marker.tool);
                    add_text(qwen_tool_body(function));
                    push_text_tok(marker.end_tool);
                }
            }
        } else {
            push_text_tok(marker.start);
            add_text(role + "\n");
            if (has_media && content && content->is_array()) {
                MediaConfig base_cfg = base_media_cfg ? *base_media_cfg : MediaConfig{};
                for (const auto & part : *content) {
                    if (!part.is_object()) invalid("each content part must be an object", "content");
                    const auto ptype = string_field(part, "type");
                    if (ptype == "text" || ptype == "input_text") {
                        add_text(string_field(part, "text"));
                    } else if (ptype == "image_url" || ptype == "image") {
                        std::string uri;
                        MediaConfig mcfg = base_cfg;
                        if (const auto * iu = field(part, "image_url")) {
                            if (iu->is_string()) uri = iu->get<std::string>();
                            else if (iu->is_object()) {
                                uri = string_field(*iu, "url");
                                if (const auto * mp = field(*iu, "max_pixels"); mp && mp->is_number())
                                    mcfg.image_max_pixels = mp->get<int64_t>();
                            }
                        }
                        if (uri.empty()) uri = string_field(part, "image");
                        if (uri.empty()) uri = string_field(part, "url");
                        if (uri.empty()) uri = string_field(part, "path");
                        if (uri.empty()) invalid("image part missing url/path", "content");
                        if (const auto * mp = field(part, "max_pixels"); mp && mp->is_number())
                            mcfg.image_max_pixels = mp->get<int64_t>();
                        ProcessedMedia pm;
                        std::string merr;
                        if (!process_image_input(uri, mcfg, pm, merr)) {
                            throw HttpError(400, "image preprocessing failed: " + merr, "invalid_media", "content");
                        }
                        std::vector<float> emb;
                        VisionEncodeStats vstats;
                        if (!session->encode_vision(g_vision_encoder, pm, emb, vstats, merr)) {
                            throw HttpError(500, "vision encoding failed: " + merr, "vision_encode_error");
                        }
                        mm_embeds->push_back(std::move(emb));
                        append_visual_media(pm, mm_embeds->back());
                        if (mm_stats) {
                            mm_stats->images += 1;
                            mm_stats->frames += pm.sampled_frames;
                            mm_stats->vision_tokens += pm.total_vision_tokens();
                            mm_stats->video_decode_ms += pm.decode_ms;
                            mm_stats->preprocess_ms += pm.preprocess_ms;
                            mm_stats->vision_encode_ms += vstats.encode_ms;
                            mm_stats->embed_transfer_ms += vstats.h2d_ms + vstats.d2h_ms;
                        }
                    } else if (ptype == "video_url" || ptype == "video" || ptype == "video_frames") {
                        MediaConfig mcfg = base_cfg;
                        if (const auto * f = field(part, "fps"); f && f->is_number()) mcfg.video_fps = f->get<double>();
                        if (const auto * mf = field(part, "max_frames"); mf && mf->is_number()) mcfg.video_max_frames = mf->get<int32_t>();
                        if (const auto * mp = field(part, "max_pixels"); mp && mp->is_number()) mcfg.video_max_pixels = mp->get<int64_t>();
                        if (const auto * tp = field(part, "total_pixels"); tp && tp->is_number()) mcfg.video_total_pixels = tp->get<int64_t>();
                        if (const auto * vt = field(part, "max_vision_tokens"); vt && vt->is_number())
                            mcfg.video_total_pixels = vt->get<int64_t>() * 1024ll;

                        ProcessedMedia pm;
                        std::string merr;
                        bool ok = false;
                        const json * frames_arr = nullptr;
                        if (const auto * fa = field(part, "frames"); fa && fa->is_array()) frames_arr = fa;
                        else if (const auto * va = field(part, "video"); va && va->is_array()) frames_arr = va;
                        else if (const auto * vu = field(part, "video_url"); vu && vu->is_object()) {
                            if (const auto * f = field(*vu, "fps"); f && f->is_number()) mcfg.video_fps = f->get<double>();
                            if (const auto * mf = field(*vu, "max_frames"); mf && mf->is_number()) mcfg.video_max_frames = mf->get<int32_t>();
                            if (const auto * mp = field(*vu, "max_pixels"); mp && mp->is_number()) mcfg.video_max_pixels = mp->get<int64_t>();
                            if (const auto * tp = field(*vu, "total_pixels"); tp && tp->is_number()) mcfg.video_total_pixels = tp->get<int64_t>();
                            if (const auto * fa = field(*vu, "frames"); fa && fa->is_array()) frames_arr = fa;
                        }
                        if (frames_arr) {
                            std::vector<std::string> uris;
                            for (const auto & item : *frames_arr) {
                                if (item.is_string()) uris.push_back(item.get<std::string>());
                                else if (item.is_object()) {
                                    std::string u = string_field(item, "url");
                                    if (u.empty()) u = string_field(item, "image");
                                    if (!u.empty()) uris.push_back(u);
                                }
                            }
                            ok = process_video_frames_input(uris, mcfg.video_fps, mcfg, pm, merr);
                        } else {
                            std::string uri;
                            if (const auto * vu = field(part, "video_url")) {
                                if (vu->is_string()) uri = vu->get<std::string>();
                                else if (vu->is_object()) uri = string_field(*vu, "url");
                            }
                            if (uri.empty()) uri = string_field(part, "video");
                            if (uri.empty()) uri = string_field(part, "url");
                            if (uri.empty()) uri = string_field(part, "path");
                            if (uri.empty()) invalid("video part missing url/path/frames", "content");
                            ok = process_video_input(uri, mcfg, pm, merr);
                        }
                        if (!ok) {
                            throw HttpError(400, "video preprocessing failed: " + merr, "invalid_media", "content");
                        }
                        std::vector<float> emb;
                        VisionEncodeStats vstats;
                        if (!session->encode_vision(g_vision_encoder, pm, emb, vstats, merr)) {
                            throw HttpError(500, "video vision encoding failed: " + merr, "vision_encode_error");
                        }
                        mm_embeds->push_back(std::move(emb));
                        append_visual_media(pm, mm_embeds->back());
                        if (mm_stats) {
                            mm_stats->videos += 1;
                            mm_stats->frames += pm.sampled_frames;
                            mm_stats->vision_tokens += pm.total_vision_tokens();
                            mm_stats->video_decode_ms += pm.decode_ms;
                            mm_stats->sample_ms += pm.sample_ms;
                            mm_stats->preprocess_ms += pm.preprocess_ms;
                            mm_stats->vision_encode_ms += vstats.encode_ms;
                            mm_stats->embed_transfer_ms += vstats.h2d_ms + vstats.d2h_ms;
                        }
                    } else {
                        invalid("unsupported content part type: " + ptype, "content");
                    }
                }
                if (role == "tool") add_text("\n");
            } else {
                add_text(message_text(content, "content") + (role == "tool" ? "\n" : ""));
            }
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
    push_text_tok(marker.think);
    if (effort == "off") {
        push_text_tok(marker.end_think);
        // Required tool calls in a non-thinking turn continue inside the native call tag.
        if (tools.required) push_text_tok(marker.tool);
    }
    // Keep the first large tool result when an agent rewinds to its initial investigation,
    // plus the two most recent results. Each distinct checkpoint owns a recurrent state.
    prompt.checkpoints = {system_end, first_long_tool_end, recent_long_tool_ends[0], recent_long_tool_ends[1],
                          previous_message_end, message_end, static_cast<int32_t>(prompt.tokens.size())};
    std::erase(prompt.checkpoints, 0);
    std::sort(prompt.checkpoints.begin(), prompt.checkpoints.end());
    prompt.checkpoints.erase(std::unique(prompt.checkpoints.begin(), prompt.checkpoints.end()),
                             prompt.checkpoints.end());
    if (has_media) {
        prompt.mrope_delta = mrope_cur_pos - static_cast<int32_t>(prompt.tokens.size());
        if (mm_embeds_out) *mm_embeds_out = std::move(mm_embeds);
    }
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
    double parse_ms = 0.0;
    double tokenize_ms = 0.0;
    MultimodalStats mm_stats;
    std::shared_ptr<std::vector<std::vector<float>>> mm_embeds;
};

ChatRequest parse_request(const std::string & body, const std::string & model_id, int32_t max_ctx,
                          const Tokenizer & tok, const ChatMarkers & marker,
                          ServeSession * session = nullptr) {
    const auto t_parse0 = std::chrono::steady_clock::now();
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
    req.generate.temperature = 0.0;
    req.generate.cache_prompt = bool_field(data, "cache_prompt", true);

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

    MediaConfig mcfg;
    if (const auto * v = field(data, "mm_fps"); v && v->is_number()) mcfg.video_fps = v->get<double>();
    if (const auto * v = field(data, "video_fps"); v && v->is_number()) mcfg.video_fps = v->get<double>();
    if (const auto * v = field(data, "mm_max_frames"); v && v->is_number()) mcfg.video_max_frames = v->get<int32_t>();
    if (const auto * v = field(data, "max_frames"); v && v->is_number()) mcfg.video_max_frames = v->get<int32_t>();
    if (const auto * v = field(data, "mm_max_pixels"); v && v->is_number()) mcfg.image_max_pixels = mcfg.video_max_pixels = v->get<int64_t>();
    if (const auto * v = field(data, "mm_total_pixels"); v && v->is_number()) mcfg.video_total_pixels = v->get<int64_t>();
    if (const auto * v = field(data, "mm_max_vision_tokens"); v && v->is_number()) {
        const int64_t px = v->get<int64_t>() * 1024ll;
        mcfg.image_max_pixels = px;
        mcfg.video_total_pixels = px;
    }
    req.parse_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_parse0).count();
    const auto t_tok0 = std::chrono::steady_clock::now();
    req.prompt = make_prompt(*messages, effort, req.tools, tok, marker, max_ctx,
                             session, &mcfg, &req.mm_stats, &req.mm_embeds);
    req.tokenize_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_tok0).count()
                      - req.mm_stats.video_decode_ms - req.mm_stats.sample_ms
                      - req.mm_stats.preprocess_ms - req.mm_stats.vision_encode_ms;
    if (req.tokenize_ms < 0.0) req.tokenize_ms = 0.0;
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

// Best-effort per-request usage log: one JSON line per completed request, written to
// $HOME/logs/qwen4-usage-YYYYMM.jsonl. Never records prompt or completion text.
// All failures are swallowed so logging can never break an inference request.
std::mutex usage_log_mutex;
std::deque<json> recent_requests;

void log_usage(const std::string & model, bool streamed, bool thinking,
               const GenerateResult & result, const std::string & finish,
               double elapsed_ms, const InferenceSpeed & speed) {
    try {
        const char * home = std::getenv("HOME");
        if (!home || !*home) return;
        std::time_t now = std::time(nullptr);
        std::tm utc{};
        gmtime_r(&now, &utc);
        char ts[32], month[16];
        std::strftime(ts, sizeof(ts), "%Y-%m-%dT%H:%M:%SZ", &utc);
        std::strftime(month, sizeof(month), "%Y%m", &utc);
        const std::string path = std::string(home) + "/logs/qwen4-usage-" + month + ".jsonl";
        const auto & last = speed.averages.front();
        json entry = {
            {"ts", ts},
            {"model", model},
            {"stream", streamed},
            {"thinking", thinking},
            {"finish", finish},
            {"prompt_tokens", result.prompt_tokens},
            {"cached_tokens", result.cached_tokens},
            {"completion_tokens", result.completion_tokens},
            {"elapsed_ms", elapsed_ms},
            {"prefill_tps", last.prefill ? json(*last.prefill) : json(nullptr)},
            {"decode_tps", last.decode ? json(*last.decode) : json(nullptr)}
        };
        std::lock_guard<std::mutex> lock(usage_log_mutex);
        recent_requests.push_front(entry);
        if (recent_requests.size() > 10) recent_requests.pop_back();
        std::ofstream out(path, std::ios::app);
        if (out) out << entry.dump() << '\n';
    } catch (...) {
    }
}

json recent_requests_snapshot() {
    std::lock_guard<std::mutex> lock(usage_log_mutex);
    json arr = json::array();
    for (const auto & item : recent_requests) arr.push_back(item);
    return arr;
}

constexpr size_t MAX_REQUEST_TRACES = 30;

std::unique_ptr<RequestStore> g_request_store;
ResourceMonitor * g_resources_ptr = nullptr;
constexpr size_t MAX_TRACE_TEXT_BYTES = 262144; // 256 KiB cap per pane

struct RequestTrace {
    std::string id;
    std::string path;
    std::string state = "generating"; // queued, generating, completed, cancelled, error
    std::string model_name;
    std::string response_format = "text";
    std::string finish;
    bool stream = false;
    bool thinking = false;
    int64_t started_at = 0;
    double started_mono_s = 0.0;
    std::optional<double> wallclock_s;
    std::optional<double> queue_s;
    std::optional<double> first_token_s;
    std::optional<double> elapsed_ms;
    std::optional<double> prefill_tps;
    std::optional<double> decode_tps;
    int32_t prompt_tokens = 0;
    int32_t cached_tokens = 0;
    int32_t completion_tokens = 0;
    std::string input;
    bool input_truncated = false;
    std::string output;
    bool output_truncated = false;
    std::string reasoning;
    bool reasoning_truncated = false;
    std::string response;
    bool response_truncated = false;
    std::string error_message;
    std::string input_preview;
    bool has_vision = false;
    int32_t vision_tokens = 0;
    json telemetry;
};

std::mutex trace_mutex;
std::deque<RequestTrace> request_traces;

double mono_now_s() {
    using Clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

void append_capped(std::string & dst, bool & truncated, std::string_view chunk) {
    if (truncated || chunk.empty()) return;
    if (dst.size() >= MAX_TRACE_TEXT_BYTES) {
        truncated = true;
        return;
    }
    const size_t avail = MAX_TRACE_TEXT_BYTES - dst.size();
    if (chunk.size() > avail) {
        dst.append(chunk.data(), avail);
        truncated = true;
    } else {
        dst.append(chunk);
    }
}

void set_capped(std::string & dst, bool & truncated, std::string_view text) {
    dst.clear();
    truncated = false;
    append_capped(dst, truncated, text);
}

void trace_create(RequestTrace trace) {
    std::lock_guard<std::mutex> lk(trace_mutex);
    request_traces.push_front(std::move(trace));
    if (request_traces.size() > MAX_REQUEST_TRACES) request_traces.pop_back();
}

template <class Fn>
void trace_update(const std::string & id, Fn && fn) {
    std::lock_guard<std::mutex> lk(trace_mutex);
    for (auto & t : request_traces) {
        if (t.id == id) {
            fn(t);
            return;
        }
    }
}

json trace_summary_json(const RequestTrace & t) {
    const bool is_active = (t.state == "queued" || t.state == "generating");
    const std::optional<double> wall = t.wallclock_s.has_value()
        ? t.wallclock_s
        : (is_active ? std::optional<double>(std::max(0.0, mono_now_s() - t.started_mono_s)) : std::nullopt);
    return {
        {"id", t.id},
        {"path", t.path},
        {"state", t.state},
        {"model_name", t.model_name},
        {"stream", t.stream},
        {"thinking", t.thinking},
        {"response_format", t.response_format},
        {"finish", t.finish},
        {"started_at", t.started_at},
        {"wallclock_s", wall ? json(*wall) : json(nullptr)},
        {"queue_s", t.queue_s ? json(*t.queue_s) : json(nullptr)},
        {"first_token_s", t.first_token_s ? json(*t.first_token_s) : json(nullptr)},
        {"elapsed_ms", t.elapsed_ms ? json(*t.elapsed_ms) : json(nullptr)},
        {"prefill_tps", t.prefill_tps ? json(*t.prefill_tps) : json(nullptr)},
        {"decode_tps", t.decode_tps ? json(*t.decode_tps) : json(nullptr)},
        {"prompt_tokens", t.prompt_tokens},
        {"cached_tokens", t.cached_tokens},
        {"completion_tokens", t.completion_tokens},
        {"has_error", !t.error_message.empty()},
        {"has_vision", t.has_vision},
        {"vision_tokens", t.vision_tokens},
        {"input_preview", t.input_preview}
    };
}

json trace_detail_json(const RequestTrace & t) {
    json j = trace_summary_json(t);
    j["input"] = t.input;
    j["input_truncated"] = t.input_truncated;
    j["output"] = t.output;
    j["output_truncated"] = t.output_truncated;
    j["reasoning"] = t.reasoning;
    j["reasoning_truncated"] = t.reasoning_truncated;
    j["response"] = t.response;
    j["response_truncated"] = t.response_truncated;
    j["error"] = t.error_message.empty() ? json(nullptr) : json({{"message", t.error_message}});
    j["telemetry"] = t.telemetry.is_object() ? t.telemetry : json(nullptr);
    return j;
}

json build_request_telemetry(const GenerateResult & result,
                             const ChatRequest & chat,
                             double queue_s,
                             std::optional<double> first_token_s,
                             double wallclock_s,
                             const ServeSession * session,
                             const json & hw_snap,
                             const json & timeseries) {
    const auto & et = result.telemetry;
    const int32_t new_tokens = std::max(0, result.prompt_tokens - result.cached_tokens);
    const double pure_pf_ms = std::max(0.0, et.prefill_ms - et.save_prefix_ms);
    const double ttft_ms = first_token_s ? (*first_token_s * 1000.0) : (et.prefill_ms + queue_s * 1000.0);

    auto opt_rate = [](double num, double ms) -> json {
        return (num > 0.0 && ms > 0.01) ? json(num / (ms / 1000.0)) : json(nullptr);
    };
    auto opt_gbps = [](uint64_t bytes, double ms) -> json {
        return (bytes > 0 && ms > 0.01) ? json((static_cast<double>(bytes) / 1e9) / (ms / 1000.0)) : json(nullptr);
    };
    auto opt_ratio = [](uint64_t a, uint64_t b) -> json {
        return b > 0 ? json(static_cast<double>(a) / static_cast<double>(b)) : json(nullptr);
    };

    json gpu_vram = json::object();
    if (session && session->gpu_memory_bytes() > 0) {
        gpu_vram["allocated_bytes"] = session->vram_mib() * uint64_t(1048576);
        gpu_vram["total_bytes"] = session->gpu_memory_bytes();
    } else {
        gpu_vram["allocated_bytes"] = nullptr;
        gpu_vram["total_bytes"] = nullptr;
    }

    const uint64_t pf_tot_exp = et.prefill_gpu_experts + et.prefill_cpu_experts;
    const double overlap_denom = std::max(et.pf_stream_ms, et.pf_cpu_moe_ms);
    json overlap_val = (overlap_denom > 0.01 && et.pf_stream_ms > 0.0 && et.pf_cpu_moe_ms > 0.0)
        ? json(std::min(et.pf_stream_ms, et.pf_cpu_moe_ms) / overlap_denom)
        : json(nullptr);

    return {
        {"telemetry_level", telemetry_level()},
        {"hw_measured", {
            {"gpu", hw_snap.contains("gpu_hw") ? hw_snap["gpu_hw"] : json(nullptr)},
            {"gpu_engines", hw_snap.contains("gpu_engines") ? hw_snap["gpu_engines"] : json(nullptr)},
            {"gpu_vram", gpu_vram},
            {"cpu", hw_snap.contains("cpu") ? hw_snap["cpu"] : json(nullptr)},
            {"memory", hw_snap.contains("memory") ? hw_snap["memory"] : json(nullptr)},
            {"pcie", hw_snap.contains("pcie") ? hw_snap["pcie"] : json(nullptr)},
        }},
        {"engine_internal", {
            {"prompt_tokens", result.prompt_tokens},
            {"cached_tokens", result.cached_tokens},
            {"new_prompt_tokens", new_tokens},
            {"completion_tokens", result.completion_tokens},
            {"effective_n_batch", et.effective_n_batch},
            {"effective_n_ubatch", et.effective_n_ubatch > 0 ? json(et.effective_n_ubatch) : json(nullptr)},
            {"moe_hits", et.moe_hits},
            {"moe_lookups", et.moe_lookups},
            {"moe_hit_rate", opt_ratio(et.moe_hits, et.moe_lookups)},
            {"prefill_gpu_experts", et.prefill_gpu_experts},
            {"prefill_cpu_experts", et.prefill_cpu_experts},
            {"pf_stream_experts", et.pf_stream_experts},
            {"pf_stream_bytes", et.pf_stream_bytes},
            {"pf_stream_ms", et.pf_stream_ms},
            {"pf_cpu_moe_ms", et.pf_cpu_moe_ms},
            {"head_alias_restore_ms", et.head_alias_restore_ms},
            {"kv_grow_pages", et.used_gpu ? json(et.kv_grow_pages) : json(nullptr)},
            {"kv_grow_max_pages", et.used_gpu ? json(et.kv_grow_max_pages) : json(nullptr)},
            {"kv_host_pages", et.used_gpu ? json(et.kv_host_pages) : json(nullptr)},
            {"pinned_host_bytes", et.used_gpu ? json(et.pinned_host_bytes) : json(nullptr)},
            {"h2d_bytes", et.h2d_bytes},
            {"d2h_bytes", et.d2h_bytes},
            {"h2d_ms", et.h2d_ms},
            {"d2h_ms", et.d2h_ms},
            {"mtp_drafted", et.mtp_drafted},
            {"mtp_accepted", et.mtp_accepted},
            {"mtp_accept_rate", opt_ratio(et.mtp_accepted, et.mtp_drafted)},
        }},
        {"multimodal", {
            {"enabled", chat.mm_stats.enabled},
            {"images", chat.mm_stats.images},
            {"videos", chat.mm_stats.videos},
            {"frames", chat.mm_stats.frames},
            {"vision_tokens", chat.mm_stats.vision_tokens},
            {"video_decode_ms", chat.mm_stats.enabled ? json(chat.mm_stats.video_decode_ms) : json(nullptr)},
            {"sample_ms", chat.mm_stats.enabled ? json(chat.mm_stats.sample_ms) : json(nullptr)},
            {"preprocess_ms", chat.mm_stats.enabled ? json(chat.mm_stats.preprocess_ms) : json(nullptr)},
            {"vision_encode_ms", chat.mm_stats.enabled ? json(chat.mm_stats.vision_encode_ms) : json(nullptr)},
            {"embed_transfer_ms", chat.mm_stats.enabled ? json(chat.mm_stats.embed_transfer_ms) : json(nullptr)},
            {"llm_prefill_ms", chat.mm_stats.enabled ? json(et.prefill_ms) : json(nullptr)},
        }},
        {"lifecycle_ms", {
            {"queue_ms", queue_s * 1000.0},
            {"parse_ms", chat.parse_ms},
            {"tokenize_ms", chat.tokenize_ms},
            {"cache_match_ms", et.cache_match_ms},
            {"prefill_ms", et.prefill_ms},
            {"save_prefix_ms", et.save_prefix_ms},
            {"ttft_ms", ttft_ms},
            {"decode_ms", et.decode_ms},
            {"wallclock_ms", wallclock_s * 1000.0},
        }},
        {"derived", {
            {"pure_compute_prefill_tps", opt_rate(new_tokens, pure_pf_ms)},
            {"effective_new_prefill_tps", opt_rate(new_tokens, et.prefill_ms)},
            {"e2e_prefill_tps", opt_rate(new_tokens, ttft_ms)},
            {"effective_h2d_gbps", opt_gbps(et.h2d_bytes, et.h2d_ms)},
            {"effective_d2h_gbps", opt_gbps(et.d2h_bytes, et.d2h_ms)},
            {"gpu_expert_ratio", opt_ratio(et.prefill_gpu_experts, pf_tot_exp)},
            {"moe_stream_cpu_overlap", overlap_val},
        }},
        {"timeseries", timeseries.is_array() ? timeseries : json::array()},
    };
}

void persist_trace_by_id(const std::string & id) {
    if (!g_request_store || !g_request_store->is_enabled()) return;
    json sum, det;
    {
        std::lock_guard<std::mutex> lk(trace_mutex);
        for (const auto & t : request_traces) {
            if (t.id == id) {
                sum = trace_summary_json(t);
                det = trace_detail_json(t);
                break;
            }
        }
    }
    if (sum.is_object()) g_request_store->enqueue(std::move(sum), std::move(det));
}

struct ModelCandidate {
    std::string path;
    std::string name;
    uint64_t size_bytes = 0;
};

bool contains_icase(std::string_view hay, std::string_view needle) {
    if (needle.empty()) return true;
    auto it = std::search(hay.begin(), hay.end(), needle.begin(), needle.end(),
                          [](char a, char b) {
                              return std::tolower(static_cast<unsigned char>(a)) ==
                                     std::tolower(static_cast<unsigned char>(b));
                          });
    return it != hay.end();
}

std::string canonical_path_str(const std::filesystem::path & path) {
    std::error_code ec;
    auto c = std::filesystem::weakly_canonical(path, ec);
    return ec ? path.lexically_normal().string() : c.string();
}

std::string model_display_name(const std::filesystem::path & model_file,
                               const std::filesystem::path & models_dir) {
    std::error_code ec;
    auto rel = std::filesystem::relative(model_file, models_dir, ec);
    if (!ec && !rel.empty()) {
        auto first = *rel.begin();
        if (first != "." && first != ".." && rel.has_parent_path() && model_file.parent_path() != models_dir) {
            return first.string();
        }
    }
    return model_file.stem().string();
}

uint64_t model_total_size_bytes(const std::filesystem::path & model_file) {
    std::error_code ec;
    const auto name = model_file.filename().string();
    const auto pos = name.find("-00001-of-");
    if (pos == std::string::npos) {
        const auto sz = std::filesystem::file_size(model_file, ec);
        return ec ? 0 : sz;
    }
    const std::string prefix = name.substr(0, pos + 1);
    const std::string suffix = name.substr(pos + 10);
    uint64_t total = 0;
    for (const auto & entry : std::filesystem::directory_iterator(model_file.parent_path(), ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const auto fn = entry.path().filename().string();
        if (fn.rfind(prefix, 0) == 0 && fn.size() >= prefix.size() + 9 + suffix.size() &&
            fn.find("-of-" + suffix) != std::string::npos) {
            const auto sz = std::filesystem::file_size(entry.path(), ec);
            if (!ec) total += sz;
        }
    }
    if (total == 0) {
        const auto sz = std::filesystem::file_size(model_file, ec);
        return ec ? 0 : sz;
    }
    return total;
}

bool is_compatible_model_gguf(const std::filesystem::path & file_path) {
    const auto ext = file_path.extension().string();
    if (!contains_icase(ext, ".gguf") || ext.size() != 5) return false;
    const auto fn = file_path.filename().string();
    if (contains_icase(fn, "mmproj") || fn.rfind("mtp-", 0) == 0) return false;
    const auto of_pos = fn.find("-of-");
    if (of_pos != std::string::npos && fn.find("-00001-of-") == std::string::npos) return false;
    return contains_icase(fn, "UD-IQ4_XS") || contains_icase(file_path.parent_path().filename().string(), "UD-IQ4_XS");
}

std::vector<ModelCandidate> discover_models(const std::string & models_dir_str,
                                            const std::string & current_model_path) {
    namespace fs = std::filesystem;
    std::vector<ModelCandidate> out;
    std::unordered_set<std::string> seen;
    const fs::path models_dir(models_dir_str);
    std::error_code ec;

    auto add_file = [&](const fs::path & fp) {
        const std::string canon = canonical_path_str(fp);
        if (seen.count(canon)) return;
        seen.insert(canon);
        out.push_back({canon, model_display_name(fp, models_dir), model_total_size_bytes(fp)});
    };

    if (fs::exists(models_dir, ec) && fs::is_directory(models_dir, ec)) {
        for (const auto & entry : fs::directory_iterator(models_dir, ec)) {
            if (entry.is_regular_file(ec)) {
                if (is_compatible_model_gguf(entry.path())) add_file(entry.path());
            } else if (entry.is_directory(ec)) {
                std::error_code sub_ec;
                for (const auto & sub : fs::directory_iterator(entry.path(), sub_ec)) {
                    if (sub.is_regular_file(sub_ec) && is_compatible_model_gguf(sub.path())) {
                        add_file(sub.path());
                    }
                }
            }
        }
    }

    if (!current_model_path.empty()) {
        const std::string cur_canon = canonical_path_str(current_model_path);
        if (!seen.count(cur_canon) && fs::exists(cur_canon, ec)) {
            add_file(cur_canon);
        }
    }

    std::sort(out.begin(), out.end(), [](const ModelCandidate & a, const ModelCandidate & b) {
        return a.name < b.name;
    });
    return out;
}

std::string read_active_model_override(const char * state_file) {
    if (!state_file || !*state_file) return {};
    std::ifstream in(state_file);
    if (!in) return {};
    std::string line;
    std::getline(in, line);
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ' || line.back() == '\t')) {
        line.pop_back();
    }
    if (line.empty()) return {};
    std::error_code ec;
    if (!std::filesystem::is_regular_file(line, ec)) return {};
    return line;
}

void write_active_model_override(const char * state_file, const std::string & model_path) {
    if (!state_file || !*state_file) return;
    std::error_code ec;
    const std::filesystem::path target(state_file);
    if (target.has_parent_path()) {
        std::filesystem::create_directories(target.parent_path(), ec);
    }
    const std::filesystem::path tmp = target.string() + ".tmp";
    {
        std::ofstream out(tmp, std::ios::trunc);
        if (!out) return;
        out << model_path << '\n';
    }
    std::filesystem::rename(tmp, target, ec);
}

bool is_local_direct_request(const httplib::Request & req) {
    if (req.has_header("X-Forwarded-For") || req.has_header("X-Real-IP") || req.has_header("CF-Connecting-IP")) {
        return false;
    }
    std::string ip = req.remote_addr;
    if (ip.rfind("::ffff:", 0) == 0) ip = ip.substr(7);
    if (ip == "::1" || ip == "localhost" || ip.rfind("127.", 0) == 0 ||
        ip.rfind("10.", 0) == 0 || ip.rfind("192.168.", 0) == 0) {
        return true;
    }
    if (ip.rfind("172.", 0) == 0) {
        const auto dot = ip.find('.', 4);
        if (dot != std::string::npos) {
            const int b = std::atoi(ip.substr(4, dot - 4).c_str());
            if (b >= 16 && b <= 31) return true;
        }
    }
    if (ip.rfind("100.", 0) == 0) {
        const auto dot = ip.find('.', 4);
        if (dot != std::string::npos) {
            const int b = std::atoi(ip.substr(4, dot - 4).c_str());
            if (b >= 64 && b <= 127) return true; // Tailscale CGNAT 100.64.0.0/10
        }
    }
    return false;
}

bool send_event(httplib::DataSink & sink, const std::string & data) {
    const std::string frame = "data: " + data + "\n\n";
    return sink.write(frame.data(), frame.size());
}

void stream_chat(std::shared_ptr<ServeSession> session, std::shared_ptr<const ChatMarkers> marker,
                 std::shared_ptr<std::shared_lock<std::shared_mutex>> session_lock,
                 ChatRequest req, json base, std::string trace_id, double req_start_mono,
                 httplib::Response & res) {
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");
    base["object"] = "chat.completion.chunk";
    res.set_chunked_content_provider("text/event-stream", [
            session = std::move(session), marker = std::move(marker), session_lock = std::move(session_lock),
            req = std::move(req), base = std::move(base), trace_id = std::move(trace_id), req_start_mono
        ](size_t, httplib::DataSink & sink) {
        using Clock = std::chrono::steady_clock;
        auto last_event = Clock::now();
        std::string acc_content;
        bool acc_content_trunc = false;
        std::string acc_reasoning;
        bool acc_reasoning_trunc = false;
        json acc_tool_calls = json::array();
        bool first_tok_seen = false;
        std::optional<double> first_tok_s;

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
            ChatOutput output(session->tokenizer(), *marker, req, base["id"].get<std::string>(),
                [&](const std::string & text, bool thinking) {
                    if (!first_tok_seen && !text.empty()) {
                        first_tok_seen = true;
                        first_tok_s = std::max(0.0, mono_now_s() - req_start_mono);
                    }
                    if (thinking) append_capped(acc_reasoning, acc_reasoning_trunc, text);
                    else append_capped(acc_content, acc_content_trunc, text);
                    return chunk({{thinking ? "reasoning_content" : "content", text}});
                },
                [&](json call, size_t index) {
                    if (!first_tok_seen) {
                        first_tok_seen = true;
                        first_tok_s = std::max(0.0, mono_now_s() - req_start_mono);
                    }
                    call["index"] = index;
                    if (acc_tool_calls.size() < 64) acc_tool_calls.push_back(call);
                    return chunk({{"tool_calls", json::array({std::move(call)})}});
                });
            const auto gen_start = Clock::now();
            const double queue_s = std::max(0.0, mono_now_s() - req_start_mono);
            if (g_resources_ptr) g_resources_ptr->begin_request_trace(req_start_mono);
            trace_update(trace_id, [&](RequestTrace & t) {
                t.state = "generating";
                t.queue_s = queue_s;
            });
            const auto result = session->generate(
                req.prompt, req.generate, [&](int32_t id) {
                    if (!first_tok_seen) {
                        first_tok_seen = true;
                        first_tok_s = std::max(0.0, mono_now_s() - req_start_mono);
                        trace_update(trace_id, [&](RequestTrace & t) { t.first_token_s = first_tok_s; });
                    }
                    return output.token(id);
                },
                [&] {
                    if (!output.connected || !sink.is_writable()) return false;
                    if (Clock::now() - last_event >= std::chrono::seconds(15)) {
                        constexpr std::string_view keepalive = ": keep-alive\n\n";
                        last_event = Clock::now();
                        output.connected = sink.write(keepalive.data(), keepalive.size());
                    }
                    return output.connected;
                });
            const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - gen_start).count();
            const auto speed = session->inference_speed();
            const auto fin = result.finish == FinishReason::cancelled
                ? std::string("cancelled")
                : std::string(finish_reason(result, output));
            log_usage(base.value("model", std::string()), true, req.thinking, result, fin, elapsed_ms, speed);

            json resp_summary = {
                {"id", base.value("id", std::string())},
                {"object", "chat.completion"},
                {"created", base.value("created", 0)},
                {"model", base.value("model", std::string())},
                {"choices", json::array({{
                    {"index", 0},
                    {"message", {
                        {"role", "assistant"},
                        {"content", acc_content.empty() && !acc_tool_calls.empty() ? json(nullptr) : json(acc_content)}
                    }},
                    {"finish_reason", fin}
                }})},
                {"usage", usage(result)}
            };
            if (!acc_reasoning.empty()) resp_summary["choices"][0]["message"]["reasoning_content"] = acc_reasoning;
            if (!acc_tool_calls.empty()) resp_summary["choices"][0]["message"]["tool_calls"] = acc_tool_calls;

            const auto & last = speed.averages.front();
            trace_update(trace_id, [&](RequestTrace & t) {
                t.state = result.finish == FinishReason::cancelled ? "cancelled" : "completed";
                t.finish = fin;
                t.wallclock_s = std::max(0.0, mono_now_s() - req_start_mono);
                t.first_token_s = first_tok_s;
                t.elapsed_ms = elapsed_ms;
                t.prefill_tps = last.prefill;
                t.decode_tps = last.decode;
                t.prompt_tokens = result.prompt_tokens;
                t.cached_tokens = result.cached_tokens;
                t.completion_tokens = result.completion_tokens;
                t.output = acc_content;
                t.output_truncated = acc_content_trunc;
                t.reasoning = acc_reasoning;
                t.reasoning_truncated = acc_reasoning_trunc;
                set_capped(t.response, t.response_truncated, resp_summary.dump(2));
                const json ts = g_resources_ptr ? g_resources_ptr->finish_request_trace() : json::array();
                const json hw = g_resources_ptr ? g_resources_ptr->snapshot() : json::object();
                t.telemetry = build_request_telemetry(result, req, queue_s, first_tok_s,
                                                      t.wallclock_s.value_or(0.0), session.get(), hw, ts);
            });
            persist_trace_by_id(trace_id);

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
            if (g_resources_ptr) (void)g_resources_ptr->finish_request_trace();
            trace_update(trace_id, [&](RequestTrace & t) {
                t.state = "error";
                t.wallclock_s = std::max(0.0, mono_now_s() - req_start_mono);
                t.error_message = e.what();
            });
            persist_trace_by_id(trace_id);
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
    std::string mmproj_path;
    std::string request_log_dir;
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
        else if (option == "--cache-slots") opts.inference.cache_slots = static_cast<size_t>(parse_int(value, option, 1, 16));
        else if (option == "--mmproj") opts.mmproj_path = value;
        else if (option == "--request-log-dir") opts.request_log_dir = value;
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
        auto opts = parse_options(argc, argv);
        const char * state_file = std::getenv("QWEN4_ACTIVE_MODEL_FILE");
        if (const auto saved_model = read_active_model_override(state_file); !saved_model.empty()) {
            opts.inference.model_path = saved_model;
        }
        const char * models_dir_env = std::getenv("QWEN4_MODELS_DIR");
        const std::string models_dir = (models_dir_env && *models_dir_env)
            ? std::string(models_dir_env)
            : std::filesystem::path(opts.inference.model_path).parent_path().parent_path().string();

        std::shared_mutex session_rw_mutex;
        std::mutex state_mutex;
        auto active_session = std::make_shared<ServeSession>(opts.inference);
        auto active_markers = std::make_shared<const ChatMarkers>(active_session->tokenizer());
        std::string active_model_path = canonical_path_str(opts.inference.model_path);
        std::string active_model_name = model_display_name(active_model_path, models_dir);
        std::string switch_target_name;
        std::string switch_error;
        std::atomic<bool> switching{false};
        std::thread switch_thread;
        struct ThreadJoinGuard {
            std::thread & t;
            ~ThreadJoinGuard() { if (t.joinable()) t.join(); }
        } switch_join_guard{switch_thread};

        ResourceMonitor resources(active_session->gpu_pci_address(), active_session->gpu_memory_bytes() != 0);
        g_resources_ptr = &resources;

        {
            RequestStoreOptions rs_opts;
            if (!opts.request_log_dir.empty()) rs_opts.dir = opts.request_log_dir;
            else if (const char * env = std::getenv("QWEN4_REQUEST_LOG_DIR"); env && *env) rs_opts.dir = env;
            else rs_opts.dir = "/mnt/models/linux/cache/qwen4/requests";
            if (const char * env = std::getenv("QWEN4_REQUEST_LOG_MAX_COUNT"); env && *env)
                rs_opts.max_count = static_cast<size_t>(std::max(10, std::atoi(env)));
            if (const char * env = std::getenv("QWEN4_REQUEST_LOG_MAX_MB"); env && *env)
                rs_opts.max_bytes = static_cast<size_t>(std::max(16, std::atoi(env))) * 1024ull * 1024ull;
            if (const char * env = std::getenv("QWEN4_NO_REQUEST_PERSIST"); env && *env)
                rs_opts.enabled = false;
            g_request_store = std::make_unique<RequestStore>(rs_opts);
        }

        {
            std::string mm_path = opts.mmproj_path;
            if (mm_path.empty()) {
                const char * mdir = std::getenv("QWEN4_MODELS_DIR");
                mm_path = discover_mmproj_path(opts.inference.model_path, mdir ? mdir : "");
            }
            if (!mm_path.empty()) {
                std::string verr;
                if (!g_vision_encoder.load(mm_path, verr)) {
                    std::fprintf(stderr, "[vision] WARN: failed to load %s: %s\n", mm_path.c_str(), verr.c_str());
                }
            }
        }
        const std::string initial_backend = active_session->backend();
        const int64_t started = std::time(nullptr);
        std::atomic<uint64_t> request_id{0};
        httplib::Server server;
        server.new_task_queue = [] { return new httplib::ThreadPool(8, 8, 32); };
        server.set_tcp_nodelay(true);
        server.set_payload_max_length(8u << 20);
        const char * key = std::getenv("QWEN4_API_KEY");
        const bool auth_enabled = (key && *key);
        const bool auth_exempt_local = auth_enabled && std::getenv("QWEN4_API_KEY_EXEMPT_LOCAL") != nullptr &&
                                       std::string_view(std::getenv("QWEN4_API_KEY_EXEMPT_LOCAL")) != "0";
        auto authorize = [&](const httplib::Request & req, httplib::Response & res) -> bool {
            if (!auth_enabled) return true;
            if (auth_exempt_local && is_local_direct_request(req)) return true;
            const auto auth = req.get_header_value("Authorization");
            const auto xkey = req.get_header_value("x-api-key");
            if (auth != std::string("Bearer ") + key && xkey != key) {
                res.set_header("WWW-Authenticate", "Bearer");
                reply(res, error_body(HttpError(401, "a valid API key is required", "invalid_api_key")), 401);
                return false;
            }
            return true;
        };
        if (auth_enabled) {
            server.set_pre_routing_handler(
                [&](const auto & req, auto & res) {
                    if (!req.path.starts_with("/v1/")) return httplib::Server::HandlerResponse::Unhandled;
                    return authorize(req, res) ? httplib::Server::HandlerResponse::Unhandled
                                               : httplib::Server::HandlerResponse::Handled;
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
        server.Get("/api/models", [&](const auto &, auto & res) {
            std::string cur_path;
            std::string cur_name;
            std::string tgt_name;
            std::string err;
            bool loaded = false;
            {
                std::lock_guard<std::mutex> lk(state_mutex);
                cur_path = active_model_path;
                cur_name = active_model_name;
                tgt_name = switch_target_name;
                err = switch_error;
                loaded = static_cast<bool>(active_session);
            }
            const auto candidates = discover_models(models_dir, cur_path);
            json list = json::array();
            for (const auto & item : candidates) {
                list.push_back({
                    {"path", item.path},
                    {"name", item.name},
                    {"size_bytes", item.size_bytes},
                    {"active", item.path == cur_path}
                });
            }
            res.set_header("Cache-Control", "no-store");
            reply(res, {
                {"models", std::move(list)},
                {"active_path", cur_path},
                {"active_name", cur_name},
                {"loaded", loaded},
                {"switching", switching.load()},
                {"target_name", tgt_name},
                {"error", err}
            });
        });
        auto start_model_task = [&](const std::string & target_path, const std::string & target_name, bool unload_only, httplib::Response & res) {
            bool expected = false;
            if (!switching.compare_exchange_strong(expected, true)) {
                reply(res, error_body(HttpError(409, "a model operation is already in progress", "switch_in_progress")), 409);
                return;
            }
            {
                std::lock_guard<std::mutex> lk(state_mutex);
                switch_target_name = target_name;
                switch_error.clear();
            }
            if (switch_thread.joinable()) switch_thread.join();
            switch_thread = std::thread([&, target_path, target_name, unload_only]() {
                std::string old_path;
                bool had_session = false;
                try {
                    std::unique_lock<std::shared_mutex> wlock(session_rw_mutex);
                    std::shared_ptr<ServeSession> old_session;
                    {
                        std::lock_guard<std::mutex> lk(state_mutex);
                        old_path = active_model_path;
                        had_session = static_cast<bool>(active_session);
                        old_session = std::move(active_session);
                        active_markers.reset();
                    }
                    old_session.reset();

                    if (unload_only) {
                        std::lock_guard<std::mutex> lk(state_mutex);
                        switch_target_name.clear();
                        switch_error.clear();
                        std::fprintf(stderr, "Unloaded active model %s\n", old_path.c_str());
                    } else {
                        ServeOptions next_opts = opts.inference;
                        next_opts.model_path = target_path;
                        auto next_session = std::make_shared<ServeSession>(next_opts);
                        auto next_markers = std::make_shared<const ChatMarkers>(next_session->tokenizer());
                        {
                            std::lock_guard<std::mutex> lk(state_mutex);
                            active_session = std::move(next_session);
                            active_markers = std::move(next_markers);
                            active_model_path = target_path;
                            active_model_name = target_name;
                            switch_target_name.clear();
                            switch_error.clear();
                        }
                        write_active_model_override(state_file, target_path);
                        std::fprintf(stderr, "Loaded active model %s (%s)\n",
                                     target_name.c_str(), target_path.c_str());
                    }
                } catch (const std::exception & e) {
                    const std::string err_msg = e.what();
                    std::fprintf(stderr, "Model operation (%s) failed: %s\n", target_path.c_str(), err_msg.c_str());
                    std::shared_ptr<ServeSession> fallback_session;
                    std::shared_ptr<const ChatMarkers> fallback_markers;
                    if (had_session && !old_path.empty() && old_path != target_path) {
                        try {
                            ServeOptions fallback_opts = opts.inference;
                            fallback_opts.model_path = old_path;
                            fallback_session = std::make_shared<ServeSession>(fallback_opts);
                            fallback_markers = std::make_shared<const ChatMarkers>(fallback_session->tokenizer());
                        } catch (const std::exception & fe) {
                            std::fprintf(stderr, "Fallback reload of %s failed: %s\n", old_path.c_str(), fe.what());
                        }
                    }
                    std::lock_guard<std::mutex> lk(state_mutex);
                    if (fallback_session) {
                        active_session = std::move(fallback_session);
                        active_markers = std::move(fallback_markers);
                    }
                    switch_target_name.clear();
                    switch_error = err_msg;
                }
                switching.store(false);
            });
            reply(res, {{"status", unload_only ? "unloading" : "loading"},
                        {"target_path", target_path},
                        {"target_name", target_name}}, 202);
        };
        server.Post("/api/model/switch", [&](const auto & req, auto & res) {
            if (!authorize(req, res)) return;
            std::string target_path;
            try {
                const auto body = json::parse(req.body);
                if (!body.is_object() || !body.contains("path") || !body["path"].is_string()) {
                    reply(res, error_body(HttpError(400, "missing model path", "invalid_request", "path")), 400);
                    return;
                }
                const std::string raw_path = body["path"];
                target_path = canonical_path_str(raw_path);
            } catch (const std::exception &) {
                reply(res, error_body(HttpError(400, "invalid JSON body", "invalid_request")), 400);
                return;
            }
            std::string cur_path;
            bool loaded = false;
            {
                std::lock_guard<std::mutex> lk(state_mutex);
                cur_path = active_model_path;
                loaded = static_cast<bool>(active_session);
            }
            const auto candidates = discover_models(models_dir, cur_path);
            auto it = std::find_if(candidates.begin(), candidates.end(),
                                   [&](const ModelCandidate & c) { return c.path == target_path; });
            if (it == candidates.end()) {
                reply(res, error_body(HttpError(404, "requested model is not in allowed models list", "model_not_found", "path")), 404);
                return;
            }
            if (loaded && target_path == cur_path && !switching.load()) {
                reply(res, {{"status", "already_active"}, {"active_path", cur_path}, {"active_name", it->name}});
                return;
            }
            start_model_task(target_path, it->name, false, res);
        });
        server.Post("/api/model/unload", [&](const auto & req, auto & res) {
            if (!authorize(req, res)) return;
            bool loaded = false;
            std::string cur_path;
            std::string cur_name;
            {
                std::lock_guard<std::mutex> lk(state_mutex);
                loaded = static_cast<bool>(active_session);
                cur_path = active_model_path;
                cur_name = active_model_name;
            }
            if (!loaded && !switching.load()) {
                reply(res, {{"status", "already_unloaded"}});
                return;
            }
            start_model_task(cur_path, cur_name, true, res);
        });
        server.Post("/api/model/load", [&](const auto & req, auto & res) {
            if (!authorize(req, res)) return;
            std::string cur_path;
            std::string cur_name;
            bool loaded = false;
            {
                std::lock_guard<std::mutex> lk(state_mutex);
                cur_path = active_model_path;
                cur_name = active_model_name;
                loaded = static_cast<bool>(active_session);
            }
            if (loaded && !switching.load()) {
                reply(res, {{"status", "already_loaded"}, {"active_path", cur_path}, {"active_name", cur_name}});
                return;
            }
            start_model_task(cur_path, cur_name, false, res);
        });
        server.Get("/api/requests", [&](const auto & req, auto & res) {
            if (!authorize(req, res)) return;
            res.set_header("Cache-Control", "no-store");
            if (req.has_param("id")) {
                const auto id = req.get_param_value("id");
                {
                    std::lock_guard<std::mutex> lk(trace_mutex);
                    for (const auto & t : request_traces) {
                        if (t.id == id) {
                            reply(res, trace_detail_json(t));
                            return;
                        }
                    }
                }
                if (g_request_store && g_request_store->is_enabled()) {
                    if (auto det = g_request_store->get_detail(id)) {
                        reply(res, *det);
                        return;
                    }
                }
                reply(res, error_body(HttpError(404, "request record not found", "not_found", "id")), 404);
                return;
            }
            size_t offset = 0;
            size_t limit = 50;
            if (req.has_param("offset")) offset = static_cast<size_t>(std::max(0, std::atoi(req.get_param_value("offset").c_str())));
            if (req.has_param("limit")) limit = static_cast<size_t>(std::clamp(std::atoi(req.get_param_value("limit").c_str()), 1, 200));
            const std::string state_f = req.has_param("state") ? req.get_param_value("state") : "";
            const std::string search_q = req.has_param("q") ? req.get_param_value("q") : "";

            bool loaded = false;
            {
                std::lock_guard<std::mutex> lk(state_mutex);
                loaded = static_cast<bool>(active_session);
            }

            std::vector<json> active_items;
            std::unordered_set<std::string> active_ids;
            {
                std::lock_guard<std::mutex> lk(trace_mutex);
                for (const auto & t : request_traces) {
                    if (true) {
                        if (!state_f.empty() && state_f != "all" && t.state != state_f) continue;
                        if (!search_q.empty() && !contains_icase(t.id, search_q) && !contains_icase(t.model_name, search_q)) continue;
                        active_items.push_back(trace_summary_json(t));
                        active_ids.insert(t.id);
                    }
                }
            }

            json arr = json::array();
            size_t total = active_items.size();
            size_t storage_bytes = 0;
            if (g_request_store && g_request_store->is_enabled()) {
                const auto qr = g_request_store->query(0, offset + limit + active_items.size(), state_f, search_q);
                total = active_items.size() + qr.total;
                storage_bytes = qr.storage_bytes;
                std::vector<json> merged = std::move(active_items);
                for (const auto & item : qr.items) {
                    const std::string iid = item.value("id", std::string{});
                    if (active_ids.contains(iid)) { --total; continue; }
                    merged.push_back(item);
                }
                for (size_t i = offset; i < merged.size() && arr.size() < limit; ++i) {
                    arr.push_back(std::move(merged[i]));
                }
            } else {
                for (size_t i = offset; i < active_items.size() && arr.size() < limit; ++i) {
                    arr.push_back(std::move(active_items[i]));
                }
            }

            reply(res, {
                {"loaded", loaded},
                {"switching", switching.load()},
                {"total", total},
                {"offset", offset},
                {"limit", limit},
                {"persisted", g_request_store && g_request_store->is_enabled()},
                {"storage_bytes", storage_bytes},
                {"storage_dir", g_request_store ? g_request_store->dir() : std::string{}},
                {"telemetry_level", telemetry_level()},
                {"vision_loaded", g_vision_encoder.is_loaded()},
                {"requests", std::move(arr)}
            });
        });
        server.Get("/metrics", [&](const auto &, auto & res) {
            auto metrics = resources.snapshot();
            std::shared_ptr<ServeSession> session;
            std::string cur_path;
            std::string cur_name;
            std::string tgt_name;
            std::string sw_err;
            {
                std::lock_guard<std::mutex> lk(state_mutex);
                session = active_session;
                cur_path = active_model_path;
                cur_name = active_model_name;
                tgt_name = switch_target_name;
                sw_err = switch_error;
            }
            const bool loaded = static_cast<bool>(session);
            metrics["model"] = opts.model_id;
            metrics["loaded"] = loaded;
            metrics["model_switch"] = {
                {"switching", switching.load()},
                {"loaded", loaded},
                {"active_path", cur_path},
                {"active_name", cur_name},
                {"target_name", tgt_name},
                {"error", sw_err}
            };
            metrics["uptime_sec"] = std::max<int64_t>(0, std::time(nullptr) - started);
            metrics["auth"] = {{"enabled", auth_enabled}, {"exempt_local", auth_exempt_local}};
            metrics["recent_requests"] = recent_requests_snapshot();
            metrics["vision"] = {
                {"loaded", g_vision_encoder.is_loaded()},
                {"mmproj_path", g_vision_encoder.path()},
                {"vram_resident_bytes", 0}
            };
            metrics["request_store"] = {
                {"enabled", g_request_store && g_request_store->is_enabled()},
                {"dir", g_request_store ? g_request_store->dir() : std::string{}},
                {"persisted_count", g_request_store ? g_request_store->persisted_count() : 0},
                {"storage_bytes", g_request_store ? g_request_store->storage_bytes() : 0},
                {"avg_flush_ms", g_request_store ? g_request_store->avg_flush_ms() : 0.0}
            };

            if (session) {
                const auto vram = session->gpu_memory_bytes();
                metrics["gpu"] = {{"name", session->gpu_name()},
                                  {"total_bytes", vram ? json(vram) : json(nullptr)},
                                  {"allocated_bytes", vram ? json(session->vram_mib() * uint64_t(1048576)) : json(nullptr)}};
                metrics["backend"] = session->backend();
                const auto speed = session->inference_speed();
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
                metrics["waiting_requests"] = session->waiting_requests();
                const auto sm = session->session_metrics();
                json slots_json = json::array();
                for (const auto & sl : sm.slots) {
                    slots_json.push_back({{"id", sl.id}, {"tokens", sl.tokens},
                                          {"checkpoints", sl.checkpoints}, {"active", sl.active}});
                }
                metrics["session"] = {
                    {"max_ctx", sm.max_ctx},
                    {"batch", sm.batch},
                    {"mtp_enabled", sm.mtp_enabled},
                    {"cache_slots_total", sm.cache_slots_total},
                    {"cache_slots_used", sm.cache_slots_used},
                    {"active_slot", sm.active_slot},
                    {"active_context_tokens", sm.active_context_tokens},
                    {"active_checkpoints", sm.active_checkpoints},
                    {"vram_cache_slots", sm.vram_cache_slots},
                    {"moe_hits", sm.moe_hits},
                    {"moe_total", sm.moe_total},
                    {"total_requests", sm.total_requests},
                    {"total_prompt_tokens", sm.total_prompt_tokens},
                    {"total_cached_tokens", sm.total_cached_tokens},
                    {"total_completion_tokens", sm.total_completion_tokens},
                    {"slots", std::move(slots_json)}
                };
            } else {
                metrics["gpu"] = {{"name", nullptr}, {"total_bytes", nullptr}, {"allocated_bytes", nullptr}};
                metrics["backend"] = initial_backend;
                metrics["speed"] = nullptr;
                metrics["generating"] = false;
                metrics["waiting_requests"] = 0;
                metrics["session"] = json::object();
            }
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
            const auto now = std::time(nullptr);
            const double req_start_mono = mono_now_s();
            const auto id = "chatcmpl-" + std::to_string(started) + "-" + std::to_string(++request_id);
            RequestTrace initial_trace;
            initial_trace.id = id;
            initial_trace.path = req.path;
            initial_trace.state = "queued";
            initial_trace.started_at = now;
            initial_trace.started_mono_s = req_start_mono;
            set_capped(initial_trace.input, initial_trace.input_truncated, req.body);
            {
                std::lock_guard<std::mutex> lk(state_mutex);
                initial_trace.model_name = active_model_name;
            }
            trace_create(std::move(initial_trace));

            try {
                if (switching.load()) {
                    throw HttpError(503, "model is currently switching or loading", "model_switching");
                }
                auto session_lock = std::make_shared<std::shared_lock<std::shared_mutex>>(session_rw_mutex);
                std::shared_ptr<ServeSession> session;
                std::shared_ptr<const ChatMarkers> marker;
                std::string cur_model_name;
                {
                    std::lock_guard<std::mutex> lk(state_mutex);
                    session = active_session;
                    marker = active_markers;
                    cur_model_name = active_model_name;
                }
                if (switching.load() || !session || !marker) {
                    throw HttpError(503, "model is currently unloaded or switching", "model_unavailable");
                }
                auto chat = parse_request(req.body, opts.model_id, opts.inference.max_ctx, session->tokenizer(), *marker, session.get());
                trace_update(id, [&](RequestTrace & t) {
                    t.model_name = cur_model_name;
                    t.stream = chat.stream;
                    t.thinking = chat.thinking;
                    t.prompt_tokens = static_cast<int32_t>(chat.prompt.tokens.size());
                    t.has_vision = chat.prompt.has_vision;
                    t.vision_tokens = chat.mm_stats.vision_tokens;
                });
                if (const char * dump = std::getenv("QWEN4_DUMP_PROMPT")) {
                    if (std::FILE * f = std::fopen(dump, "w")) {
                        for (size_t i = 0; i < chat.prompt.tokens.size(); ++i) {
                            std::fprintf(f, i ? ",%d" : "%d", chat.prompt.tokens[i]);
                        }
                        std::fclose(f);
                    }
                }
                json base = {{"id", id}, {"created", now}, {"model", opts.model_id}};
                if (chat.stream) {
                    stream_chat(std::move(session), std::move(marker), std::move(session_lock),
                                std::move(chat), std::move(base), id, req_start_mono, res);
                    return;
                }
                ChatOutput output(session->tokenizer(), *marker, chat, id);
                using Clock = std::chrono::steady_clock;
                const auto gen_start = Clock::now();
                const double ns_queue_s = std::max(0.0, mono_now_s() - req_start_mono);
                if (g_resources_ptr) g_resources_ptr->begin_request_trace(req_start_mono);
                trace_update(id, [&](RequestTrace & t) {
                    t.state = "generating";
                    t.queue_s = ns_queue_s;
                });
                bool first_tok_seen = false;
                std::optional<double> first_tok_s;
                const auto result = session->generate(
                    chat.prompt, chat.generate, [&](int32_t token) {
                        if (!first_tok_seen) {
                            first_tok_seen = true;
                            first_tok_s = std::max(0.0, mono_now_s() - req_start_mono);
                            trace_update(id, [&](RequestTrace & t) { t.first_token_s = first_tok_s; });
                        }
                        return output.token(token);
                    },
                    [&] { return !req.is_connection_closed(); });
                const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - gen_start).count();
                const auto speed = session->inference_speed();
                const auto fin = result.finish == FinishReason::cancelled
                    ? std::string("cancelled")
                    : std::string(finish_reason(result, output));
                log_usage(opts.model_id, false, chat.thinking, result, fin, elapsed_ms, speed);
                if (result.finish == FinishReason::cancelled) {
                    trace_update(id, [&](RequestTrace & t) {
                        t.state = "cancelled";
                        t.finish = "cancelled";
                        t.wallclock_s = std::max(0.0, mono_now_s() - req_start_mono);
                        t.elapsed_ms = elapsed_ms;
                        t.prompt_tokens = result.prompt_tokens;
                        t.cached_tokens = result.cached_tokens;
                        t.completion_tokens = result.completion_tokens;
                        const json ts = g_resources_ptr ? g_resources_ptr->finish_request_trace() : json::array();
                        const json hw = g_resources_ptr ? g_resources_ptr->snapshot() : json::object();
                        t.telemetry = build_request_telemetry(result, chat, ns_queue_s, first_tok_s,
                                                              t.wallclock_s.value_or(0.0), session.get(), hw, ts);
                    });
                    persist_trace_by_id(id);
                    res.status = 499;
                    return;
                }
                output.finish(result.finish);
                json message = {{"role", "assistant"}, {"content", output.content}};
                if (!output.tool_calls.empty()) {
                    if (message["content"] == "") message["content"] = nullptr;
                    message["tool_calls"] = output.tool_calls;
                }
                if (!output.reasoning.empty()) message["reasoning_content"] = output.reasoning;
                base["object"] = "chat.completion";
                base["choices"] = json::array({{
                    {"index", 0}, {"message", std::move(message)}, {"finish_reason", fin}
                }});
                base["usage"] = usage(result);
                const std::string body_str = serialize(base);
                const auto & last = speed.averages.front();
                trace_update(id, [&](RequestTrace & t) {
                    t.state = "completed";
                    t.finish = fin;
                    t.wallclock_s = std::max(0.0, mono_now_s() - req_start_mono);
                    t.first_token_s = first_tok_s;
                    t.elapsed_ms = elapsed_ms;
                    t.prefill_tps = last.prefill;
                    t.decode_tps = last.decode;
                    t.prompt_tokens = result.prompt_tokens;
                    t.cached_tokens = result.cached_tokens;
                    t.completion_tokens = result.completion_tokens;
                    set_capped(t.output, t.output_truncated, output.content);
                    set_capped(t.reasoning, t.reasoning_truncated, output.reasoning);
                    set_capped(t.response, t.response_truncated, body_str);
                    const json ts = g_resources_ptr ? g_resources_ptr->finish_request_trace() : json::array();
                    const json hw = g_resources_ptr ? g_resources_ptr->snapshot() : json::object();
                    t.telemetry = build_request_telemetry(result, chat, ns_queue_s, first_tok_s,
                                                          t.wallclock_s.value_or(0.0), session.get(), hw, ts);
                });
                persist_trace_by_id(id);
                res.set_content(body_str, "application/json; charset=utf-8");
            } catch (const HttpError & e) {
                if (g_resources_ptr) (void)g_resources_ptr->finish_request_trace();
                trace_update(id, [&](RequestTrace & t) {
                    t.state = "error";
                    t.wallclock_s = std::max(0.0, mono_now_s() - req_start_mono);
                    t.error_message = e.what();
                });
                persist_trace_by_id(id);
                reply(res, error_body(e), e.status);
            } catch (const std::exception & e) {
                std::fprintf(stderr, "Inference failed: %s\n", e.what());
                if (g_resources_ptr) (void)g_resources_ptr->finish_request_trace();
                trace_update(id, [&](RequestTrace & t) {
                    t.state = "error";
                    t.wallclock_s = std::max(0.0, mono_now_s() - req_start_mono);
                    t.error_message = e.what();
                });
                persist_trace_by_id(id);
                reply(res, error_body(HttpError(500, "inference failed", "inference_error")), 500);
            }
        });
        if (!server.bind_to_port(opts.host, opts.port)) throw std::runtime_error("could not bind the HTTP port");
        std::fprintf(stderr, "Qwen4 server listening on %s:%d with model %s (%s, context %d)\n",
                     opts.host.c_str(), opts.port, opts.model_id.c_str(), initial_backend.c_str(),
                     opts.inference.max_ctx);
        return server.listen_after_bind() ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "Server error: %s\n", e.what());
        return 1;
    }
}
