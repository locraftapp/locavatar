//! Offline replies for desktop. Keep triggers and wording aligned with
//! apps/web/server/vidu_live.py::reply_plan; rendering remains native here.

use chrono::{Local, Timelike};
use regex::Regex;
use std::sync::LazyLock;

static CHINESE_CAPABILITIES: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^你+们?(?:能|会|可以)?(?:做什么|干什么|做些什么|帮我做什么)(?:呀|啊|呢|吗)?$").unwrap()
});

pub fn reply(input: &str, language: &str) -> String {
    let now = Local::now();
    reply_at(input, language, now.hour(), now.minute())
}

fn reply_at(input: &str, language: &str, hour: u32, minute: u32) -> String {
    let compact: String = input
        .chars()
        .flat_map(char::to_lowercase)
        .filter(|c| c.is_alphanumeric() || *c == '_')
        .collect();
    let contains = |s: &str, phrases: &[&str]| phrases.iter().any(|p| s.contains(p));

    if language == "zh" {
        let text = ["洛洛", "落落", "珞珞", "洛罗", "罗罗"]
            .iter()
            .find_map(|p| compact.strip_prefix(p))
            .unwrap_or(&compact);
        let canned = if CHINESE_CAPABILITIES.is_match(text) {
            "我可以陪你聊天，也能帮你想点子。"
        } else if contains(text, &["你是谁", "你的名字", "叫什么", "介绍自己"]) {
            "我叫洛洛，是通过本地显卡生成的数字人。"
        } else if contains(text, &["几点", "什么时间"]) {
            return format!("现在是{hour}点{minute}分。");
        } else if matches!(text, "你好" | "您好" | "嗨" | "哈喽") {
            "你好，很高兴见到你。"
        } else if matches!(text, "谢谢" | "谢谢你" | "感谢") {
            "不客气。"
        } else {
            "你能多说一点吗？"
        };
        return canned.into();
    }

    let text = compact.as_str();
    let canned = if matches!(text, "whatcanyoudo" | "howcanyouhelp" | "whatcanyouhelpwith") {
        "I can chat, brainstorm ideas, or help you think things through."
    } else if contains(text, &["whatsyourname", "whatisyourname", "whoareyou", "introduceyourself"]) {
        "I'm Lola, an avatar generated on a local graphics card."
    } else if contains(text, &["whattime", "currenttime"]) {
        let clock_hour = (hour + 11) % 12 + 1;
        let period = if hour < 12 { "AM" } else { "PM" };
        return format!("It's {clock_hour:02}:{minute:02} {period}.");
    } else if matches!(text, "hi" | "hello" | "heythere" | "helloagain") {
        "Hi, it's nice to see you."
    } else if matches!(text, "thanks" | "thankyou") {
        "You're welcome."
    } else {
        "Could you tell me a little more?"
    };
    canned.into()
}

#[cfg(test)]
mod tests {
    use super::reply_at;

    #[test]
    fn chinese_web_template_parity() {
        for (input, expected) in [
            ("你好", "你好，很高兴见到你。"),
            ("洛洛，嗨！", "你好，很高兴见到你。"),
            ("你 好 —！", "你好，很高兴见到你。"),
            ("感谢", "不客气。"),
            ("谢谢你！", "不客气。"),
            ("你们可以帮我做什么吗？", "我可以陪你聊天，也能帮你想点子。"),
            ("落落，你叫什么？", "我叫洛洛，是通过本地显卡生成的数字人。"),
            ("现在几点了？", "现在是13点4分。"),
            ("你好啊", "你能多说一点吗？"),
            ("再见", "你能多说一点吗？"),
            ("今天天气怎么样", "你能多说一点吗？"),
            ("你好，这是其他问题", "你能多说一点吗？"),
        ] {
            assert_eq!(reply_at(input, "zh", 13, 4), expected, "{input}");
        }
    }

    #[test]
    fn english_web_template_parity() {
        for (input, expected) in [
            ("Hello!", "Hi, it's nice to see you."),
            ("Hey there", "Hi, it's nice to see you."),
            ("Thank you!", "You're welcome."),
            ("What can you do?", "I can chat, brainstorm ideas, or help you think things through."),
            ("What's your name?", "I'm Lola, an avatar generated on a local graphics card."),
            ("What time is it?", "It's 01:04 PM."),
            ("Good morning", "Could you tell me a little more?"),
            ("Hello world", "Could you tell me a little more?"),
        ] {
            assert_eq!(reply_at(input, "en", 13, 4), expected, "{input}");
        }
        assert_eq!(reply_at("What time is it?", "en", 0, 7), "It's 12:07 AM.");
        assert_eq!(reply_at("What time is it?", "en", 12, 0), "It's 12:00 PM.");
    }
}
