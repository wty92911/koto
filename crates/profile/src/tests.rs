use super::*;
use koto_decoder::{Decoder, DecoderConfig};

fn tok(key: &str, surface: &str) -> LearnToken {
    LearnToken {
        key: key.into(),
        surface: surface.into(),
    }
}

#[test]
fn recency_decay_halves_after_half_life() {
    let mut p = Profile::open_in_memory().unwrap();
    p.set_clock(Some(1_000_000));
    p.learn_commit(&[tok("shishi", "事实")], None, None)
        .unwrap();
    let ctx = DecodeContext::default();
    let fresh = p.token_bonus("shishi", "事实", false, &ctx);
    p.set_clock(Some(1_000_000 + 30 * 86_400));
    let old = p.token_bonus("shishi", "事实", false, &ctx);
    assert!((fresh - 2f32.ln()).abs() < 1e-4);
    assert!((old - 1.5f32.ln()).abs() < 1e-3, "old={old}");
}

#[test]
fn correction_promotes_to_top1_and_is_app_scoped() {
    let dec = Decoder::new(DecoderConfig::default());
    let mut p = Profile::open_in_memory().unwrap();
    let wechat = DecodeContext::with_bundle("com.tencent.xinWeChat");
    let base = dec.decode("shishi", &wechat, &p);
    let target = base[1..]
        .iter()
        .find(|c| c.consumed == 6 && c.text != base[0].text)
        .unwrap()
        .text
        .clone();
    p.learn_correction(
        "shishi",
        None,
        Some("com.tencent.xinWeChat"),
        &target,
        &base[0].text,
    )
    .unwrap();
    assert_eq!(dec.decode("shishi", &wechat, &p)[0].text, target);
}

#[test]
fn persistence_export_import_forget() {
    let dir = std::env::temp_dir().join(format!("koto-profile-test-{}", std::process::id()));
    let path = dir.join("profile.db");
    let _ = std::fs::remove_file(&path);
    {
        let mut p = Profile::open(&path).unwrap();
        p.learn_commit(
            &[tok("paoyixia", "跑一下"), tok("bench", "bench")],
            None,
            Some("com.mitchellh.ghostty"),
        )
        .unwrap();
        p.learn_correction("ci", None, Some("com.microsoft.VSCode"), "CI", "次")
            .unwrap();
    }
    let mut p = Profile::open(&path).unwrap();
    let s = p.stats().unwrap();
    assert_eq!(
        (s.unigrams, s.bigrams, s.app_affinity, s.corrections),
        (2, 1, 2, 1)
    );
    assert!(p.bigram_bonus("跑一下", "bench") > 0.0);
    let json = p.export_json().unwrap();
    let mut q = Profile::open_in_memory().unwrap();
    assert_eq!(q.import_json(&json).unwrap(), 6);
    assert_eq!(q.stats().unwrap().unigrams, 2);
    assert!(p.forget("bench").unwrap() >= 3);
    assert_eq!(p.stats().unwrap().bigrams, 0);
    assert!(p.list(None, 10).iter().all(|r| !r.entry.contains("bench")));
    drop(p);
    let _ = std::fs::remove_dir_all(&dir);
}
