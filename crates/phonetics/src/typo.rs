//! Bounded QWERTY typo tolerance for a single syllable span.

use crate::syllable::{SylId, syllable_id};

/// QWERTY neighbours (same row and diagonal) used for single-key slips.
fn neighbours(c: u8) -> &'static [u8] {
    match c {
        b'q' => b"wa",
        b'w' => b"qeas",
        b'e' => b"wrsd",
        b'r' => b"etdf",
        b't' => b"ryfg",
        b'y' => b"tugh",
        b'u' => b"yihj",
        b'i' => b"uojk",
        b'o' => b"ipkl",
        b'p' => b"ol",
        b'a' => b"qwsz",
        b's' => b"awedxz",
        b'd' => b"serfcx",
        b'f' => b"drtgvc",
        b'g' => b"ftyhbv",
        b'h' => b"gyujnb",
        b'j' => b"huikmn",
        b'k' => b"jiolm",
        b'l' => b"kop",
        b'z' => b"asx",
        b'x' => b"zsdc",
        b'c' => b"xdfv",
        b'v' => b"cfgb",
        b'b' => b"vghn",
        b'n' => b"bhjm",
        b'm' => b"njk",
        _ => b"",
    }
}

/// Kind of a typo repair, ordered by plausibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypoKind {
    /// Two adjacent keys typed in swapped order (`hoa` → `hao`).
    Transposition,
    /// A key repeated by accident (`zhhong` → `zhong`).
    Doubled,
    /// A neighbouring key was hit instead (`xjang` → `xiang`).
    Neighbour,
}

/// Returns the syllables reachable from `span` with exactly one bounded typo repair.
///
/// `span` must be lowercase ASCII and should itself not be a valid syllable. Only spans of length
/// 3..=7 are considered so that short inputs never explode into noise.
pub fn typo_repairs(span: &str) -> Vec<(SylId, TypoKind)> {
    let bytes = span.as_bytes();
    let n = bytes.len();
    let mut out: Vec<(SylId, TypoKind)> = Vec::new();
    if !(3..=7).contains(&n) || !bytes.iter().all(u8::is_ascii_lowercase) {
        return out;
    }
    let push = |cand: &[u8], kind: TypoKind, out: &mut Vec<(SylId, TypoKind)>| {
        if let Ok(text) = std::str::from_utf8(cand)
            && let Some(id) = syllable_id(text)
            && !out.iter().any(|(s, _)| *s == id)
        {
            out.push((id, kind));
        }
    };
    let mut buf = bytes.to_vec();
    for i in 0..n - 1 {
        if bytes[i] != bytes[i + 1] {
            buf.swap(i, i + 1);
            push(&buf, TypoKind::Transposition, &mut out);
            buf.swap(i, i + 1);
        } else {
            let mut del = bytes.to_vec();
            del.remove(i);
            push(&del, TypoKind::Doubled, &mut out);
        }
    }
    for i in 0..n {
        for &nb in neighbours(bytes[i]) {
            buf[i] = nb;
            push(&buf, TypoKind::Neighbour, &mut out);
        }
        buf[i] = bytes[i];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::syllable::syllable_text;

    fn repaired(s: &str) -> Vec<&'static str> {
        typo_repairs(s)
            .into_iter()
            .map(|(id, _)| syllable_text(id))
            .collect()
    }

    #[test]
    fn repairs_common_slips() {
        assert!(repaired("hoa").contains(&"hao"));
        assert!(repaired("xain").contains(&"xian"));
        assert!(repaired("zhhong").contains(&"zhong"));
        assert!(repaired("xjang").contains(&"xiang"));
        assert!(repaired("ab").is_empty());
    }
}
