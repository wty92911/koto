//! Built-in host-application style classes derived from macOS bundle identifiers.

/// Coarse writing style of a host application.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppStyle {
    /// IDEs, editors and terminals: English / technical tokens are favoured.
    Code,
    /// Instant messengers: natural Chinese prose is favoured.
    Chat,
    /// Everything else.
    Neutral,
}

const CODE_PREFIXES: &[&str] = &[
    "com.microsoft.VSCode",
    "com.todesktop.",
    "com.apple.dt.Xcode",
    "com.jetbrains.",
    "com.googlecode.iterm2",
    "com.apple.Terminal",
    "com.mitchellh.ghostty",
    "dev.warp.",
    "net.kovidgoyal.kitty",
    "io.alacritty",
    "org.alacritty",
    "com.sublimetext.",
    "dev.zed.",
    "com.neovide.",
    "org.vim.MacVim",
    "co.zeit.hyper",
    "com.github.GitHubClient",
    "com.visualstudio.code.oss",
    "com.exafunction.windsurf",
    "com.panic.Nova",
];

const CHAT_PREFIXES: &[&str] = &[
    "com.tencent.xinWeChat",
    "com.tencent.qq",
    "com.tencent.QQ",
    "com.tencent.WeWorkMac",
    "com.alibaba.DingTalkMac",
    "com.bytedance.lark",
    "com.electron.lark",
    "com.apple.MobileSMS",
    "ru.keepcoder.Telegram",
    "org.telegram.",
    "net.whatsapp.",
    "com.hnc.Discord",
];

/// Classifies a bundle identifier (prefix match).
pub fn classify_bundle(bundle_id: &str) -> AppStyle {
    if CODE_PREFIXES.iter().any(|p| bundle_id.starts_with(p)) {
        AppStyle::Code
    } else if CHAT_PREFIXES.iter().any(|p| bundle_id.starts_with(p)) {
        AppStyle::Chat
    } else {
        AppStyle::Neutral
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies() {
        assert_eq!(classify_bundle("com.microsoft.VSCode"), AppStyle::Code);
        assert_eq!(
            classify_bundle("com.todesktop.230313mzl4w4u92"),
            AppStyle::Code
        );
        assert_eq!(classify_bundle("com.mitchellh.ghostty"), AppStyle::Code);
        assert_eq!(classify_bundle("com.tencent.xinWeChat"), AppStyle::Chat);
        assert_eq!(classify_bundle("com.apple.Safari"), AppStyle::Neutral);
    }
}
