//! Chinese punctuation mapping.

/// Alternation state for paired quotes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PunctState {
    double_open: bool,
    single_open: bool,
}

/// Maps an ASCII punctuation key to its Chinese form. Returns `None` to let the key pass through.
/// After a digit, `.` `,` `:` stay ASCII (`3.14`, `1,000`, `10:30`).
pub fn map_punct(c: char, after_digit: bool, st: &mut PunctState) -> Option<String> {
    if after_digit && matches!(c, '.' | ',' | ':') {
        return None;
    }
    let s = match c {
        ',' => "，",
        '.' => "。",
        '?' => "？",
        '!' => "！",
        ';' => "；",
        ':' => "：",
        '\\' => "、",
        '(' => "（",
        ')' => "）",
        '[' => "【",
        ']' => "】",
        '{' => "｛",
        '}' => "｝",
        '<' => "《",
        '>' => "》",
        '^' => "……",
        '_' => "——",
        '$' => "￥",
        '~' => "～",
        '"' => {
            st.double_open = !st.double_open;
            if st.double_open { "“" } else { "”" }
        }
        '\'' => {
            st.single_open = !st.single_open;
            if st.single_open { "‘" } else { "’" }
        }
        _ => return None,
    };
    Some(s.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_and_alternates() {
        let mut st = PunctState::default();
        assert_eq!(map_punct(',', false, &mut st).as_deref(), Some("，"));
        assert_eq!(map_punct('"', false, &mut st).as_deref(), Some("“"));
        assert_eq!(map_punct('"', false, &mut st).as_deref(), Some("”"));
        assert_eq!(map_punct('.', true, &mut st), None);
        assert_eq!(map_punct('@', false, &mut st), None);
    }
}
