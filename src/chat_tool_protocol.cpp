#include "chat_tool_protocol.hpp"

namespace qwen4 {

namespace {

using json = nlohmann::json;

std::string_view trim(std::string_view text) {
    const auto first = text.find_first_not_of(" \t\r\n\f\v");
    if (first == std::string_view::npos) return {};
    return text.substr(first, text.find_last_not_of(" \t\r\n\f\v") - first + 1);
}

bool take_tag(std::string_view & text, std::string_view prefix, std::string & name) {
    if (!text.starts_with(prefix)) return false;
    const auto end = text.find('>', prefix.size());
    if (end == std::string_view::npos || end == prefix.size()) return false;
    name = text.substr(prefix.size(), end - prefix.size());
    text.remove_prefix(end + 1);
    return true;
}

const json * find_function(const json & definitions, std::string_view name) {
    for (const auto & definition : definitions) {
        const auto & function = definition["function"];
        if (function["name"].get_ref<const std::string &>() == name) return &function;
    }
    return nullptr;
}

std::optional<ChatToolCall> parse_json_call(std::string_view text, const json & definitions) {
    const auto object = nlohmann::ordered_json::parse(text, nullptr, false);
    if (!object.is_object() || !object.contains("name") || !object["name"].is_string() ||
        !object.contains("arguments")) return std::nullopt;
    ChatToolCall call{object["name"].get<std::string>(), object["arguments"]};
    if (call.arguments.is_string()) {
        call.arguments = nlohmann::ordered_json::parse(call.arguments.get_ref<const std::string &>(), nullptr, false);
    }
    if (!call.arguments.is_object() || !find_function(definitions, call.name)) return std::nullopt;
    return call;
}

// Strip the newlines introduced by the native template, preserving whitespace inside values.
std::string_view parameter_text(std::string_view value) {
    if (value.starts_with("\r\n")) value.remove_prefix(2);
    else if (value.starts_with("\n")) value.remove_prefix(1);
    if (value.ends_with("\r\n")) value.remove_suffix(2);
    else if (value.ends_with("\n")) value.remove_suffix(1);
    return value;
}

json parameter_value(const json & function, const std::string & name, std::string_view value) {
    const auto parameters = function.find("parameters");
    if (parameters != function.end() && parameters->is_object()) {
        const auto properties = parameters->find("properties");
        if (properties != parameters->end() && properties->is_object()) {
            const auto schema = properties->find(name);
            if (schema != properties->end() && schema->is_object() &&
                schema->contains("type") && (*schema)["type"] == "string") {
                return std::string(value);
            }
        }
    }
    auto parsed = json::parse(trim(value), nullptr, false);
    if (parsed.is_discarded()) return std::string(value);
    return parsed;
}

} // namespace

std::string ChatTools::instructions() const {
    if (!enabled()) return {};
    std::string text =
        "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
    for (const auto & definition : definitions) text += definition.dump() + "\n";
    text += "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
            "<tool_call>\n<function={function-name}>\n"
            "<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n"
            "</function>\n</tool_call>";
    if (required) text += "\nCall a function in your next response.";
    if (!parallel) text += "\nCall at most one function per response.";
    return text;
}

std::optional<ChatToolCall> ChatTools::parse(std::string_view body) const {
    body = trim(body);
    if (body.starts_with('{')) return parse_json_call(body, definitions);
    ChatToolCall call{std::string(), json::object()};
    if (!take_tag(body, "<function=", call.name)) return std::nullopt;
    const json * function = find_function(definitions, call.name);
    if (!function) return std::nullopt;
    body = trim(body);
    while (body.starts_with("<parameter=")) {
        std::string name;
        if (!take_tag(body, "<parameter=", name) || call.arguments.contains(name)) return std::nullopt;
        constexpr std::string_view tag = "</parameter>";
        size_t end = body.find(tag);
        while (end != std::string_view::npos) {
            const auto rest = trim(body.substr(end + tag.size()));
            if (rest.starts_with("<parameter=") || rest.starts_with("</function>")) break;
            end = body.find(tag, end + tag.size());
        }
        if (end == std::string_view::npos) return std::nullopt;
        call.arguments[name] = parameter_value(*function, name, parameter_text(body.substr(0, end)));
        body = trim(body.substr(end + tag.size()));
    }
    if (body != "</function>") return std::nullopt;
    return call;
}

std::string qwen_tool_body(const ChatToolCall & call) {
    std::string body = "\n<function=" + call.name + ">\n";
    for (auto it = call.arguments.begin(); it != call.arguments.end(); ++it) {
        body += "<parameter=" + it.key() + ">\n";
        body += it->is_string() ? it->get_ref<const std::string &>() : it->dump();
        body += "\n</parameter>\n";
    }
    body += "</function>\n";
    return body;
}

} // namespace qwen4
