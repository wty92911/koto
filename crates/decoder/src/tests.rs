use super::*;

fn top(input: &str) -> String {
    Decoder::default()
        .decode(input, &DecodeContext::default(), &NoPersonalizer)
        .first()
        .map(|c| c.text.clone())
        .unwrap_or_default()
}

#[test]
fn headline_examples() {
    assert_eq!(top("bangworeviewzhegepr"), "帮我 review 这个 PR");
    assert_eq!(top("yongrustxieyigedemo"), "用 Rust 写一个 demo");
    assert_eq!(top("wsm"), "为什么");
    assert_eq!(top("jintianxiawusandiankaihui"), "今天下午三点开会");
}

#[test]
fn canonical_casing() {
    assert_eq!(top("github"), "GitHub");
    assert_eq!(top("macos"), "macOS");
    assert_eq!(top("k8s"), "K8s");
}
