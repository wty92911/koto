//! # koto-ffi
//!
//! A thin C ABI (`include/koto_ffi.h`) over [`koto_core`] for the Swift 6 InputMethodKit host.
//!
//! Memory rules:
//! * Every `*_new` has a matching `*_free`; passing NULL to any function is safe (no-op / empty).
//! * Strings returned as `char *` are heap-allocated UTF-8 and must be released with
//!   [`koto_string_free`]. Input strings are borrowed for the duration of the call only.
//! * Sessions hold their own reference to the engine, so free order does not matter.
//! * No panic ever crosses the boundary: each entry point is wrapped in `catch_unwind`.

#![warn(missing_docs)]

use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use koto_core::{
    Candidate, DecodeContext, Engine, EngineConfig, Key, Mode, Profile, Session, View,
};

/// Opaque engine handle.
pub struct KotoEngine {
    engine: Arc<Engine>,
}

/// Opaque asynchronously computed neural candidate list.
pub struct KotoNeuralResult {
    candidates: Vec<Candidate>,
}

/// Opaque session handle.
pub struct KotoSession {
    session: Session,
    view: View,
}

/// `key` codes for [`koto_session_handle_key`].
pub mod keys {
    /// A printable character in `ch`.
    pub const CHAR: u32 = 0;
    /// Space.
    pub const SPACE: u32 = 1;
    /// Return.
    pub const ENTER: u32 = 2;
    /// Backspace.
    pub const BACKSPACE: u32 = 3;
    /// Escape.
    pub const ESCAPE: u32 = 4;
    /// Tab.
    pub const TAB: u32 = 5;
    /// Left arrow.
    pub const LEFT: u32 = 6;
    /// Right arrow.
    pub const RIGHT: u32 = 7;
    /// Up arrow.
    pub const UP: u32 = 8;
    /// Down arrow.
    pub const DOWN: u32 = 9;
    /// Page up.
    pub const PAGE_UP: u32 = 10;
    /// Page down.
    pub const PAGE_DOWN: u32 = 11;
    /// Lone Left/Right Shift tap.
    pub const SHIFT_TAP: u32 = 12;
}

fn guard<T>(default: T, f: impl FnOnce() -> T) -> T {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(default)
}

/// # Safety
/// `p` must be NULL or a valid NUL-terminated string.
unsafe fn opt_str<'a>(p: *const c_char) -> Option<&'a str> {
    if p.is_null() {
        None
    } else {
        // SAFETY: caller guarantees a valid C string.
        unsafe { CStr::from_ptr(p) }.to_str().ok()
    }
}

fn to_c(s: &str) -> *mut c_char {
    CString::new(s.replace('\0', ""))
        .map(CString::into_raw)
        .unwrap_or(std::ptr::null_mut())
}

/// Library version (static string, do not free).
#[unsafe(no_mangle)]
pub extern "C" fn koto_version() -> *const c_char {
    c"0.1.0".as_ptr()
}

/// Creates an engine.
///
/// * `profile_path`: NULL → `~/Library/Application Support/Koto/profile.db`; `""` → no profile
///   (no learning); otherwise the SQLite file to use.
/// * `config_path`: NULL or a `key = value` config file (missing file = defaults).
///
/// Returns NULL on failure.
///
/// # Safety
/// Both arguments must be NULL or valid NUL-terminated strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn koto_engine_new(
    profile_path: *const c_char,
    config_path: *const c_char,
) -> *mut KotoEngine {
    // SAFETY: forwarded caller guarantees.
    let profile_path = unsafe { opt_str(profile_path) }.map(str::to_owned);
    // SAFETY: forwarded caller guarantees.
    let config_path = unsafe { opt_str(config_path) }.map(str::to_owned);
    guard(std::ptr::null_mut(), move || {
        let mut config = EngineConfig::default();
        if let Some(p) = config_path
            && let Ok(text) = std::fs::read_to_string(p)
        {
            let _ = config.apply_kv(&text);
        }
        let profile = match profile_path.as_deref() {
            Some("") => None,
            Some(p) => Profile::open(p).ok(),
            None => Profile::open(Profile::default_path()).ok(),
        };
        #[cfg(feature = "neural-candle")]
        let engine = {
            let mut eng = Engine::new(config, profile);
            if let Some((gguf, tok)) = koto_reranker::CandleReranker::default_model_paths()
                && let Ok(r) = koto_reranker::CandleReranker::load(&gguf, &tok)
            {
                eng = eng.with_reranker(Box::new(r));
            }
            Arc::new(eng)
        };
        #[cfg(not(feature = "neural-candle"))]
        let engine = Arc::new(Engine::new(config, profile));
        Box::into_raw(Box::new(KotoEngine { engine }))
    })
}

/// Frees an engine.
///
/// # Safety
/// `engine` must be NULL or a pointer from [`koto_engine_new`] not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn koto_engine_free(engine: *mut KotoEngine) {
    if !engine.is_null() {
        // SAFETY: pointer came from Box::into_raw in koto_engine_new.
        drop(unsafe { Box::from_raw(engine) });
    }
}

/// Creates a session on `engine` (returns NULL if `engine` is NULL).
///
/// # Safety
/// `engine` must be NULL or a live engine pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn koto_session_new(engine: *const KotoEngine) -> *mut KotoSession {
    // SAFETY: caller guarantees a live engine or NULL.
    let Some(e) = (unsafe { engine.as_ref() }) else {
        return std::ptr::null_mut();
    };
    let engine = e.engine.clone();
    guard(std::ptr::null_mut(), move || {
        Box::into_raw(Box::new(KotoSession {
            session: Session::new(engine),
            view: View::default(),
        }))
    })
}

/// Frees a session.
///
/// # Safety
/// `session` must be NULL or a pointer from [`koto_session_new`] not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn koto_session_free(session: *mut KotoSession) {
    if !session.is_null() {
        // SAFETY: pointer came from Box::into_raw in koto_session_new.
        drop(unsafe { Box::from_raw(session) });
    }
}

fn with_session<T>(
    session: *mut KotoSession,
    default: T,
    f: impl FnOnce(&mut KotoSession) -> T,
) -> T {
    // SAFETY: every exported function documents that `session` is NULL or live and not shared
    // across threads concurrently.
    let Some(s) = (unsafe { session.as_mut() }) else {
        return default;
    };
    let mut default = Some(default);
    let out = catch_unwind(AssertUnwindSafe(|| {
        let r = f(s);
        s.view = s.session.view();
        r
    }));
    match out {
        Ok(v) => v,
        Err(_) => default.take().expect("default"),
    }
}

/// Feeds a key. `key` is one of `KOTO_KEY_*`; for `KOTO_KEY_CHAR`, `ch` is the Unicode scalar.
/// Returns true if the IME consumed the key (the host must not insert it).
///
/// # Safety
/// `session` must be NULL or a live session pointer used from one thread at a time.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn koto_session_handle_key(
    session: *mut KotoSession,
    key: u32,
    ch: u32,
) -> bool {
    let k = match key {
        keys::CHAR => match char::from_u32(ch) {
            Some(c) => Key::Char(c),
            None => return false,
        },
        keys::SPACE => Key::Space,
        keys::ENTER => Key::Enter,
        keys::BACKSPACE => Key::Backspace,
        keys::ESCAPE => Key::Escape,
        keys::TAB => Key::Tab,
        keys::LEFT => Key::Left,
        keys::RIGHT => Key::Right,
        keys::UP => Key::Up,
        keys::DOWN => Key::Down,
        keys::PAGE_UP => Key::PageUp,
        keys::PAGE_DOWN => Key::PageDown,
        keys::SHIFT_TAP => Key::ShiftTap,
        _ => return false,
    };
    with_session(session, false, |s| s.session.handle_key(k))
}

/// Takes pending commit text (NULL if none). Free with [`koto_string_free`].
///
/// # Safety
/// `session` must be NULL or a live session pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn koto_session_take_commit(session: *mut KotoSession) -> *mut c_char {
    with_session(session, std::ptr::null_mut(), |s| {
        let text = s.session.take_commit();
        if text.is_empty() {
            std::ptr::null_mut()
        } else {
            to_c(&text)
        }
    })
}

/// Current pre-edit (marked) text; empty string when idle. Free with [`koto_string_free`].
///
/// # Safety
/// `session` must be NULL or a live session pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn koto_session_preedit(session: *mut KotoSession) -> *mut c_char {
    with_session(session, std::ptr::null_mut(), |s| to_c(&s.view.preedit))
}

/// Number of candidates on the current page.
///
/// # Safety
/// `session` must be NULL or a live session pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn koto_session_candidate_count(session: *mut KotoSession) -> u32 {
    with_session(session, 0, |s| s.view.candidates.len() as u32)
}

/// Candidate `index` on the current page (NULL if out of range). Free with [`koto_string_free`].
///
/// # Safety
/// `session` must be NULL or a live session pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn koto_session_candidate(
    session: *mut KotoSession,
    index: u32,
) -> *mut c_char {
    with_session(session, std::ptr::null_mut(), |s| {
        s.view
            .candidates
            .get(index as usize)
            .map(|c| to_c(c))
            .unwrap_or(std::ptr::null_mut())
    })
}

/// Highlighted index within the current page.
///
/// # Safety
/// `session` must be NULL or a live session pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn koto_session_highlighted(session: *mut KotoSession) -> u32 {
    with_session(session, 0, |s| s.view.highlighted as u32)
}

/// Paging flags: bit 0 = has previous page, bit 1 = has next page.
///
/// # Safety
/// `session` must be NULL or a live session pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn koto_session_page_flags(session: *mut KotoSession) -> u32 {
    with_session(session, 0, |s| {
        u32::from(s.view.has_prev) | (u32::from(s.view.has_next) << 1)
    })
}

/// Selects candidate `index` on the current page (mouse click). Returns false if out of range.
///
/// # Safety
/// `session` must be NULL or a live session pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn koto_session_select(session: *mut KotoSession, index: u32) -> bool {
    with_session(session, false, |s| {
        if (index as usize) >= s.view.candidates.len() {
            return false;
        }
        let page_size = s.session.engine().config().page_size.clamp(1, 9);
        s.session.select(s.view.page * page_size + index as usize)
    })
}

/// True while composing.
///
/// # Safety
/// `session` must be NULL or a live session pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn koto_session_is_composing(session: *mut KotoSession) -> bool {
    with_session(session, false, |s| s.session.is_composing())
}

/// Sets the active host bundle id (NULL clears).
///
/// # Safety
/// `session` must be NULL or live; `bundle_id` NULL or a valid C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn koto_session_set_bundle_id(
    session: *mut KotoSession,
    bundle_id: *const c_char,
) {
    // SAFETY: forwarded caller guarantee.
    let b = unsafe { opt_str(bundle_id) }.map(str::to_owned);
    with_session(session, (), |s| s.session.set_bundle_id(b.as_deref()));
}

/// Forgets cross-commit context (focus/cursor moved, client switched).
///
/// # Safety
/// `session` must be NULL or a live session pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn koto_session_focus_changed(session: *mut KotoSession) {
    with_session(session, (), |s| s.session.focus_changed());
}

/// Mode: 0 = `中` (Chinese), 1 = `En`.
///
/// # Safety
/// `session` must be NULL or a live session pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn koto_session_mode(session: *mut KotoSession) -> u32 {
    with_session(session, 0, |s| u32::from(s.session.mode() == Mode::English))
}

/// Sets the mode (0 = `中`, 1 = `En`), committing any composition as typed.
///
/// # Safety
/// `session` must be NULL or a live session pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn koto_session_set_mode(session: *mut KotoSession, mode: u32) {
    let m = if mode == 1 {
        Mode::English
    } else {
        Mode::Chinese
    };
    with_session(session, (), |s| s.session.set_mode(m));
}

/// Commits the composition as typed (e.g. on deactivation).
///
/// # Safety
/// `session` must be NULL or a live session pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn koto_session_commit_raw(session: *mut KotoSession) {
    with_session(session, (), |s| s.session.commit_raw());
}

/// Discards the composition.
///
/// # Safety
/// `session` must be NULL or a live session pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn koto_session_reset(session: *mut KotoSession) {
    with_session(session, (), |s| s.session.reset());
}

/// Returns `true` when the engine has a neural model loaded.
///
/// # Safety
/// `engine` must be NULL or a live pointer from [`koto_engine_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn koto_engine_has_neural(engine: *const KotoEngine) -> bool {
    if engine.is_null() {
        return false;
    }
    guard(false, || {
        // SAFETY: caller guarantees valid engine pointer.
        unsafe { &*engine }.engine.has_neural()
    })
}

/// Cooperatively cancels any in-flight background neural decode (safe to call on keystrokes).
///
/// # Safety
/// `engine` must be NULL or a live pointer from [`koto_engine_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn koto_engine_cancel_neural(engine: *const KotoEngine) {
    if engine.is_null() {
        return;
    }
    guard((), || {
        // SAFETY: caller guarantees valid engine pointer.
        unsafe { &*engine }.engine.cancel_neural();
    });
}

/// Runs neural decoding on a background thread without locking any session.
/// Returns NULL if cancelled or empty; otherwise pass to [`koto_session_apply_neural`] or
/// [`koto_neural_result_free`].
///
/// # Safety
/// `engine` must be NULL or live; string arguments must be NULL or valid NUL-terminated UTF-8.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn koto_engine_decode_neural_async(
    engine: *const KotoEngine,
    input: *const c_char,
    left_context: *const c_char,
    bundle_id: *const c_char,
) -> *mut KotoNeuralResult {
    if engine.is_null() || input.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: caller guarantees valid pointers for duration of call.
    let eng = Arc::clone(&unsafe { &*engine }.engine);
    let inp = unsafe { opt_str(input) }.map(str::to_owned);
    let left = unsafe { opt_str(left_context) }.map(str::to_owned);
    let bid = unsafe { opt_str(bundle_id) }.map(str::to_owned);
    guard(std::ptr::null_mut(), move || {
        let Some(inp) = inp else {
            return std::ptr::null_mut();
        };
        let ctx = DecodeContext {
            left_context: left,
            bundle_id: bid,
        };
        let cands = eng.decode(&inp, &ctx);
        if cands.is_empty() {
            return std::ptr::null_mut();
        }
        Box::into_raw(Box::new(KotoNeuralResult { candidates: cands }))
    })
}

/// Frees a [`KotoNeuralResult`] not consumed by [`koto_session_apply_neural`].
///
/// # Safety
/// `res` must be NULL or an unconsumed pointer from [`koto_engine_decode_neural_async`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn koto_neural_result_free(res: *mut KotoNeuralResult) {
    if !res.is_null() {
        // SAFETY: pointer came from Box::into_raw.
        drop(unsafe { Box::from_raw(res) });
    }
}

/// Enables Frame-0 fast sync decoding so the GUI host can run neural decoding asynchronously.
///
/// # Safety
/// `session` must be NULL or a live session pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn koto_session_set_async_neural(session: *mut KotoSession, enabled: bool) {
    with_session(session, (), |s| s.session.set_async_neural(enabled));
}

/// Returns the current unfixed input slice eligible for async neural refinement, or NULL.
///
/// # Safety
/// `session` must be NULL or a live session pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn koto_session_rest(session: *mut KotoSession) -> *mut c_char {
    with_session(session, std::ptr::null_mut(), |s| {
        match s.session.neural_target() {
            Some((rest, _)) => to_c(&rest),
            None => std::ptr::null_mut(),
        }
    })
}

/// Returns the effective left context for the current neural target, or NULL.
///
/// # Safety
/// `session` must be NULL or a live session pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn koto_session_left_context(session: *mut KotoSession) -> *mut c_char {
    with_session(session, std::ptr::null_mut(), |s| {
        match s.session.neural_target() {
            Some((_, Some(left))) => to_c(&left),
            _ => std::ptr::null_mut(),
        }
    })
}

/// Applies and consumes `res` if the session is still on `expected_rest`.
///
/// # Safety
/// `session` must be NULL or live; `expected_rest` NULL or NUL-terminated; `res` NULL or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn koto_session_apply_neural(
    session: *mut KotoSession,
    expected_rest: *const c_char,
    res: *mut KotoNeuralResult,
) -> bool {
    if res.is_null() {
        return false;
    }
    // Always consume & free `res`.
    // SAFETY: caller transfers ownership of `res`.
    let boxed = unsafe { Box::from_raw(res) };
    let expected = unsafe { opt_str(expected_rest) }.map(str::to_owned);
    with_session(session, false, |s| {
        let Some(exp) = expected else {
            return false;
        };
        let changed = s.session.apply_neural_candidates(&exp, boxed.candidates);
        if changed {
            s.view = s.session.view();
        }
        changed
    })
}

/// Frees a string returned by this library.
///
/// # Safety
/// `s` must be NULL or a pointer returned by this library and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn koto_string_free(s: *mut c_char) {
    if !s.is_null() {
        // SAFETY: pointer came from CString::into_raw.
        drop(unsafe { CString::from_raw(s) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe fn take(p: *mut c_char) -> String {
        assert!(!p.is_null());
        let s = unsafe { CStr::from_ptr(p) }.to_str().unwrap().to_owned();
        unsafe { koto_string_free(p) };
        s
    }

    #[test]
    fn round_trip_through_c_abi() {
        unsafe {
            let engine = koto_engine_new(c"".as_ptr(), std::ptr::null());
            assert!(!engine.is_null());
            let s = koto_session_new(engine);
            koto_engine_free(engine); // the session keeps the engine alive
            koto_session_set_bundle_id(s, c"com.apple.TextEdit".as_ptr());
            for c in "wsm".chars() {
                assert!(koto_session_handle_key(s, keys::CHAR, c as u32));
            }
            assert!(koto_session_is_composing(s));
            assert_eq!(take(koto_session_preedit(s)), "wsm");
            assert!(koto_session_candidate_count(s) > 0);
            assert_eq!(take(koto_session_candidate(s, 0)), "为什么");
            assert!(koto_session_candidate(s, 999).is_null());
            assert!(koto_session_handle_key(s, keys::SPACE, 0));
            assert_eq!(take(koto_session_take_commit(s)), "为什么");
            assert!(koto_session_take_commit(s).is_null());
            assert!(koto_session_handle_key(s, keys::SHIFT_TAP, 0));
            assert_eq!(koto_session_mode(s), 1);
            assert!(!koto_session_handle_key(s, keys::CHAR, 'a' as u32));
            koto_session_free(s);
            // NULL safety.
            assert!(!koto_session_handle_key(
                std::ptr::null_mut(),
                keys::SPACE,
                0
            ));
            koto_string_free(std::ptr::null_mut());
        }
    }
}
