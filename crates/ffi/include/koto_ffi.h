/*
 * koto_ffi.h — C ABI of libkoto_ffi.a (Koto bilingual Pinyin IME engine).
 *
 * Memory rules:
 *   - Every *_new has a matching *_free. Passing NULL to any function is safe.
 *   - `char *` results are heap UTF-8 strings: release them with koto_string_free().
 *   - Input strings are only borrowed for the duration of the call.
 *   - A session keeps its engine alive; free order does not matter.
 *   - Use a session from one thread at a time (the IMK main thread).
 */
#ifndef KOTO_FFI_H
#define KOTO_FFI_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct KotoEngine KotoEngine;
typedef struct KotoSession KotoSession;

/* Key codes for koto_session_handle_key(). */
enum {
    KOTO_KEY_CHAR = 0,      /* printable character in `ch` */
    KOTO_KEY_SPACE = 1,
    KOTO_KEY_ENTER = 2,
    KOTO_KEY_BACKSPACE = 3,
    KOTO_KEY_ESCAPE = 4,
    KOTO_KEY_TAB = 5,
    KOTO_KEY_LEFT = 6,
    KOTO_KEY_RIGHT = 7,
    KOTO_KEY_UP = 8,
    KOTO_KEY_DOWN = 9,
    KOTO_KEY_PAGE_UP = 10,
    KOTO_KEY_PAGE_DOWN = 11,
    KOTO_KEY_SHIFT_TAP = 12 /* lone Left/Right Shift press+release */
};

/* Mode values for koto_session_mode()/koto_session_set_mode(). */
enum { KOTO_MODE_CHINESE = 0, KOTO_MODE_ENGLISH = 1 };

/* Static version string; do not free. */
const char *koto_version(void);

/* profile_path: NULL = ~/Library/Application Support/Koto/profile.db, "" = no profile.
 * config_path: NULL or a `key = value` file (scheme, fuzzy, typo, pangu, page_size, learn). */
KotoEngine *koto_engine_new(const char *profile_path, const char *config_path);
void koto_engine_free(KotoEngine *engine);

KotoSession *koto_session_new(const KotoEngine *engine);
void koto_session_free(KotoSession *session);

/* Returns true when the IME consumed the key. */
bool koto_session_handle_key(KotoSession *session, uint32_t key, uint32_t ch);

char *koto_session_take_commit(KotoSession *session); /* NULL when nothing to commit */
char *koto_session_preedit(KotoSession *session);     /* "" when idle */
uint32_t koto_session_candidate_count(KotoSession *session);
char *koto_session_candidate(KotoSession *session, uint32_t index); /* index within page */
uint32_t koto_session_highlighted(KotoSession *session);
uint32_t koto_session_page_flags(KotoSession *session); /* bit0 prev, bit1 next */
bool koto_session_select(KotoSession *session, uint32_t index);
bool koto_session_is_composing(KotoSession *session);

void koto_session_set_bundle_id(KotoSession *session, const char *bundle_id);
void koto_session_focus_changed(KotoSession *session);
uint32_t koto_session_mode(KotoSession *session);
void koto_session_set_mode(KotoSession *session, uint32_t mode);
void koto_session_commit_raw(KotoSession *session);
void koto_session_reset(KotoSession *session);

void koto_string_free(char *s);

#ifdef __cplusplus
}
#endif

#endif /* KOTO_FFI_H */
