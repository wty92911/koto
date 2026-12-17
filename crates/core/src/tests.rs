use std::sync::Arc;

use super::*;

fn engine() -> Arc<Engine> {
    Arc::new(Engine::new(
        EngineConfig::default(),
        Some(Profile::open_in_memory().unwrap()),
    ))
}

fn type_str(s: &mut Session, text: &str) {
    for c in text.chars() {
        assert!(s.handle_key(Key::Char(c)), "key {c} not handled");
    }
}

#[test]
fn mixed_sentence_commits_with_pangu() {
    let mut s = Session::new(engine());
    type_str(&mut s, "bangworeviewzhegepr");
    assert_eq!(s.view().candidates[0], "帮我 review 这个 PR");
    assert!(s.handle_key(Key::Space));
    assert_eq!(s.take_commit(), "帮我 review 这个 PR");
    assert!(!s.is_composing());
}

#[test]
fn shift_tap_toggles_and_commits_raw() {
    let mut s = Session::new(engine());
    type_str(&mut s, "hello");
    assert!(s.handle_key(Key::ShiftTap));
    assert_eq!(s.mode(), Mode::English);
    assert_eq!(s.take_commit(), "hello");
    assert!(!s.handle_key(Key::Char('a')));
    s.handle_key(Key::ShiftTap);
    assert_eq!(s.mode(), Mode::Chinese);
}

#[test]
fn uppercase_initial_is_direct_english() {
    let mut s = Session::new(engine());
    type_str(&mut s, "Kube");
    let v = s.view();
    assert_eq!(v.preedit, "Kube");
    assert_eq!(v.candidates[0], "Kube");
    assert!(v.candidates.contains(&"Kubernetes".to_owned()));
    s.handle_key(Key::Space);
    assert_eq!(s.take_commit(), "Kube");
}

#[test]
fn punctuation_and_digits() {
    let mut s = Session::new(engine());
    assert!(s.handle_key(Key::Char(',')));
    assert_eq!(s.take_commit(), "，");
    assert!(!s.handle_key(Key::Char('3')));
    assert!(!s.handle_key(Key::Char('.')));
    type_str(&mut s, "nihao");
    assert!(s.handle_key(Key::Char('!')));
    assert_eq!(s.take_commit(), "你好！");
    // Cross-commit Pangu spacing: Chinese followed by an English commit.
    type_str(&mut s, "github");
    s.handle_key(Key::Space);
    assert_eq!(s.take_commit(), "GitHub");
    type_str(&mut s, "zhongwen");
    s.handle_key(Key::Space);
    assert_eq!(s.take_commit(), " 中文");
}

#[test]
fn partial_selection_then_rest() {
    let mut s = Session::new(engine());
    type_str(&mut s, "jintianxiawu");
    let idx = s
        .candidates()
        .iter()
        .position(|c| c.text == "今天" && c.consumed == 7)
        .unwrap();
    s.select(idx);
    assert_eq!(s.view().preedit, "今天xiawu");
    s.handle_key(Key::Space);
    assert_eq!(s.take_commit(), "今天下午");
}

#[test]
fn non_top1_pick_becomes_top1() {
    let eng = engine();
    let mut s = Session::new(eng.clone());
    type_str(&mut s, "shishi");
    let wanted_idx = s
        .candidates()
        .iter()
        .position(|c| c.consumed == 6 && c.text != s.candidates()[0].text)
        .unwrap();
    let wanted = s.candidates()[wanted_idx].text.clone();
    s.select(wanted_idx);
    assert_eq!(s.take_commit(), wanted);
    s.focus_changed();
    type_str(&mut s, "shishi");
    assert_eq!(s.view().candidates[0], wanted);
}

#[test]
fn implicit_backspace_retype_is_a_correction() {
    let eng = engine();
    let mut s = Session::new(eng.clone());
    s.set_bundle_id(Some("com.apple.TextEdit"));
    type_str(&mut s, "shiyan");
    let first = s.view().candidates[0].clone();
    s.handle_key(Key::Space);
    assert_eq!(s.take_commit(), first);
    // The user deletes the commit in the host (keys pass through) and retypes the same keys.
    assert!(!s.handle_key(Key::Backspace));
    assert!(!s.handle_key(Key::Backspace));
    type_str(&mut s, "shiyan");
    let other = s
        .candidates()
        .iter()
        .position(|c| c.consumed == 6 && c.text != first)
        .unwrap();
    let wanted = s.candidates()[other].text.clone();
    s.select(other);
    assert_eq!(s.take_commit(), wanted);
    let prof = eng.profile().unwrap();
    let rows = prof.list(Some(koto_profile::Table::Corrections), 10);
    assert!(
        rows.iter()
            .any(|r| r.entry.contains(&wanted) && r.entry.contains(&first)),
        "{rows:?}"
    );
}

#[test]
fn backspace_undoes_partial_selection() {
    let mut s = Session::new(engine());
    type_str(&mut s, "jintianxiawu");
    let idx = s.candidates().iter().position(|c| c.consumed == 7).unwrap();
    s.select(idx);
    for _ in 0..5 {
        s.handle_key(Key::Backspace);
    }
    assert_eq!(s.view().preedit, "今天");
    s.handle_key(Key::Backspace);
    assert_eq!(s.view().preedit, "jintian");
    s.handle_key(Key::Backspace);
    assert_eq!(s.view().preedit, "jintia");
    s.handle_key(Key::Escape);
    assert!(!s.is_composing());
}

#[test]
fn punctuation_while_composing_always_terminates() {
    let mut s = Session::new(engine());
    type_str(&mut s, "a'");
    assert!(s.handle_key(Key::Char('.')));
    assert!(!s.is_composing());
    assert!(s.take_commit().ends_with('。'));
    type_str(&mut s, "Git");
    assert!(s.handle_key(Key::Char(',')));
    assert_eq!(s.take_commit(), "Git，");
}
