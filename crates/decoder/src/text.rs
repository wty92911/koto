//! Script classification and Pangu spacing.

/// True for CJK ideographs and CJK punctuation / full-width forms.
pub fn is_cjk(c: char) -> bool {
    matches!(c,
        '\u{4E00}'..='\u{9FFF}'
        | '\u{3400}'..='\u{4DBF}'
        | '\u{F900}'..='\u{FAFF}'
        | '\u{20000}'..='\u{2A6DF}')
}

/// True for CJK punctuation (never spaced).
pub fn is_cjk_punct(c: char) -> bool {
    matches!(c, '\u{3000}'..='\u{303F}' | '\u{FF00}'..='\u{FFEF}' | '\u{2018}'..='\u{201F}' | '\u{2026}' | '\u{2014}')
}

/// True for ASCII letters/digits and the symbols that stick to Latin words.
pub fn is_latin(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '+' | '#' | '/' | '.' | '_' | '-' | '%' | '@' | '&')
}

/// Whether a space belongs between `a` (end of left text) and `b` (start of right text).
pub fn needs_space(a: char, b: char, pangu: bool) -> bool {
    if a.is_whitespace() || b.is_whitespace() {
        return false;
    }
    let (la, lb) = (is_latin(a), is_latin(b));
    if la && lb {
        // Two Latin tokens are separate words (`review PR`).
        return true;
    }
    pangu && ((is_cjk(a) && lb) || (la && is_cjk(b)))
}

/// Joins tokens, inserting spaces between Latin words and (if `pangu`) at CJK↔Latin boundaries.
pub fn join_tokens<'a>(tokens: impl IntoIterator<Item = &'a str>, pangu: bool) -> String {
    let mut out = String::new();
    for t in tokens {
        if t.is_empty() {
            continue;
        }
        if let (Some(a), Some(b)) = (out.chars().last(), t.chars().next())
            && needs_space(a, b, pangu)
        {
            out.push(' ');
        }
        out.push_str(t);
    }
    out
}

/// Applies Pangu spacing to arbitrary text (`用Rust写demo` → `用 Rust 写 demo`).
pub fn pangu_space(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 8);
    let mut prev: Option<char> = None;
    for c in text.chars() {
        if let Some(p) = prev
            && ((is_cjk(p) && is_latin(c)) || (is_latin(p) && is_cjk(c)))
        {
            out.push(' ');
        }
        out.push(c);
        prev = Some(c);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joins_with_pangu() {
        assert_eq!(
            join_tokens(["帮", "我", "review", "这个", "PR"], true),
            "帮我 review 这个 PR"
        );
        assert_eq!(join_tokens(["帮", "我", "review"], false), "帮我review");
        assert_eq!(join_tokens(["open", "PR"], false), "open PR");
        assert_eq!(join_tokens(["今天", "，", "Rust"], true), "今天，Rust");
    }

    #[test]
    fn spaces_free_text() {
        assert_eq!(pangu_space("用Rust写demo"), "用 Rust 写 demo");
        assert_eq!(pangu_space("在macOS上"), "在 macOS 上");
    }
}
