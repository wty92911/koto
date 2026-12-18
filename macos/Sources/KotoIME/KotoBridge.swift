import CKotoFFI
import Foundation

/// Wrapper to transfer an owned FFI pointer from the background neural queue back to MainActor.
struct SendableNeuralResult: @unchecked Sendable {
    let ptr: OpaquePointer

    func release() {
        koto_neural_result_free(ptr)
    }
}

/// Swift wrapper around the Rust engine (shared by every input controller).
final class KotoEngine: @unchecked Sendable {
    static let shared = KotoEngine()

    let handle: OpaquePointer?
    let hasNeural: Bool
    let neuralQueue = DispatchQueue(
        label: "io.github.wty92911.koto.neural",
        qos: .userInitiated
    )

    private init() {
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)
            .first?
            .appendingPathComponent("Koto", isDirectory: true)
        if let support {
            try? FileManager.default.createDirectory(at: support, withIntermediateDirectories: true)
        }
        let profile = support?.appendingPathComponent("profile.db").path
        let config = support?.appendingPathComponent("config.txt").path
        handle = koto_engine_new(profile, config)
        hasNeural = koto_engine_has_neural(handle)
        if handle == nil {
            NSLog("Koto: engine failed to start; falling back to a profile-less engine")
        }
    }

    deinit {
        koto_engine_free(handle)
    }

    func cancelNeural() {
        if hasNeural {
            koto_engine_cancel_neural(handle)
        }
    }

    func decodeNeuralAsync(input: String, leftContext: String?, bundleID: String?) -> SendableNeuralResult? {
        guard hasNeural, let handle else { return nil }
        guard let res = koto_engine_decode_neural_async(handle, input, leftContext, bundleID) else {
            return nil
        }
        return SendableNeuralResult(ptr: res)
    }
}

/// Converts and frees a `char *` returned by the engine.
private func takeString(_ p: UnsafeMutablePointer<CChar>?) -> String? {
    guard let p else { return nil }
    defer { koto_string_free(p) }
    return String(cString: p)
}

/// One IME session per input controller (text client).
final class KotoSession {
    private let handle: OpaquePointer?

    init() {
        let engine = KotoEngine.shared.handle ?? koto_engine_new("", nil)
        handle = koto_session_new(engine)
        if KotoEngine.shared.hasNeural {
            koto_session_set_async_neural(handle, true)
        }
    }

    deinit {
        koto_session_free(handle)
    }

    enum SpecialKey: UInt32 {
        case space = 1, enter, backspace, escape, tab, left, right, up, down, pageUp, pageDown, shiftTap
    }

    func handle(char: Character) -> Bool {
        guard let scalar = char.unicodeScalars.first, char.unicodeScalars.count == 1 else { return false }
        return koto_session_handle_key(handle, UInt32(KOTO_KEY_CHAR), scalar.value)
    }

    func handle(_ key: SpecialKey) -> Bool {
        koto_session_handle_key(handle, key.rawValue, 0)
    }

    func takeCommit() -> String? { takeString(koto_session_take_commit(handle)) }
    var preedit: String { takeString(koto_session_preedit(handle)) ?? "" }
    var isComposing: Bool { koto_session_is_composing(handle) }
    var highlighted: Int { Int(koto_session_highlighted(handle)) }
    var hasPrevPage: Bool { koto_session_page_flags(handle) & 1 != 0 }
    var hasNextPage: Bool { koto_session_page_flags(handle) & 2 != 0 }

    var neuralRest: String? { takeString(koto_session_rest(handle)) }
    var neuralLeftContext: String? { takeString(koto_session_left_context(handle)) }

    var candidates: [String] {
        let n = koto_session_candidate_count(handle)
        return (0..<n).compactMap { takeString(koto_session_candidate(handle, $0)) }
    }

    @discardableResult
    func applyNeural(expectedRest: String, result: SendableNeuralResult) -> Bool {
        koto_session_apply_neural(handle, expectedRest, result.ptr)
    }

    @discardableResult
    func select(_ index: Int) -> Bool { koto_session_select(handle, UInt32(index)) }

    var isEnglish: Bool {
        get { koto_session_mode(handle) == UInt32(KOTO_MODE_ENGLISH) }
        set { koto_session_set_mode(handle, UInt32(newValue ? KOTO_MODE_ENGLISH : KOTO_MODE_CHINESE)) }
    }

    func setBundleID(_ id: String?) { koto_session_set_bundle_id(handle, id) }
    func focusChanged() { koto_session_focus_changed(handle) }
    func commitRaw() { koto_session_commit_raw(handle) }
    func reset() { koto_session_reset(handle) }
}
