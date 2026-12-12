#pragma once

#include "nlohmann/json.hpp"

#include <optional>
#include <string>
#include <string_view>

namespace qwen4 {

struct ChatToolCall {
    std::string name;
    nlohmann::ordered_json arguments;
};

struct ChatTools {
    nlohmann::json definitions = nlohmann::json::array();
    bool required = false;
    bool parallel = true;

    bool enabled() const { return !definitions.empty(); }
    std::string instructions() const;
    std::optional<ChatToolCall> parse(std::string_view body) const;
};

// The text between the Qwen4 <tool_call> and </tool_call> control tokens.
std::string qwen_tool_body(const ChatToolCall & call);

} // namespace qwen4
