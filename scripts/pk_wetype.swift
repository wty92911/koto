import AppKit
import ApplicationServices
import Carbon
import Foundation

// Usage:
//   swift scripts/pk_wetype.swift [input_tsv] [output_tsv] [--limit N]
//
// Runs a real black-box benchmark against the locally installed WeChat IME (WeType)
// by opening a dedicated NSTextView window and posting real OS HID key events via CGEvent
// so WeType processes them identically to human typing.

struct TestCase {
    let id: String
    let category: String
    let keys: String
    let expected: String
}

let keyCodes: [Character: CGKeyCode] = [
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9,
    "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19,
    "3": 20, "4": 21, "6": 22, "5": 23, "9": 25, "7": 26, "8": 28, "0": 29, "o": 31,
    "u": 32, "i": 34, "p": 35, "l": 37, "j": 38, "k": 40, "n": 45, "m": 46, " ": 49,
]

func findInputSource(id targetID: String) -> TISInputSource? {
    let filter = [kTISPropertyInputSourceCategory as String: kTISCategoryKeyboardInputSource as Any] as CFDictionary
    guard let list = TISCreateInputSourceList(filter, false)?.takeRetainedValue() as? [TISInputSource] else {
        return nil
    }
    for src in list {
        if let ptr = TISGetInputSourceProperty(src, kTISPropertyInputSourceID) {
            let id = Unmanaged<CFString>.fromOpaque(ptr).takeUnretainedValue() as String
            if id == targetID {
                return src
            }
        }
    }
    return nil
}

func currentInputSourceID() -> String? {
    let cur = TISCopyCurrentKeyboardInputSource().takeRetainedValue()
    guard let ptr = TISGetInputSourceProperty(cur, kTISPropertyInputSourceID) else { return nil }
    return Unmanaged<CFString>.fromOpaque(ptr).takeUnretainedValue() as String
}

func loadCases(path: String, limit: Int?) -> [TestCase] {
    guard let text = try? String(contentsOfFile: path, encoding: .utf8) else {
        fputs("ERROR: Cannot read \(path)\n", stderr)
        exit(1)
    }
    var out: [TestCase] = []
    for line in text.split(separator: "\n", omittingEmptySubsequences: true) {
        let s = String(line)
        if s.hasPrefix("#") { continue }
        let parts = s.split(separator: "\t", omittingEmptySubsequences: false).map(String.init)
        if parts.count >= 4 {
            out.append(TestCase(id: parts[0], category: parts[1], keys: parts[2], expected: parts[3]))
            if let lim = limit, out.count >= lim { break }
        }
    }
    return out
}

@MainActor
final class PkRunner: NSObject, NSApplicationDelegate {
    let cases: [TestCase]
    let outPath: String
    let targetInputSourceID = "com.tencent.inputmethod.wetype.pinyin"
    var originalSourceID: String?
    var window: NSWindow!
    var textView: NSTextView!
    var statusLabel: NSTextField!

    init(cases: [TestCase], outPath: String) {
        self.cases = cases
        self.outPath = outPath
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        if !AXIsProcessTrusted() {
            fputs(
                "ERROR: 需要辅助功能权限才能向微信输入法发送真实系统按键。\n" +
                "请打开：系统设置 → 隐私与安全性 → 辅助功能，勾选当前终端（如 Ghostty/Terminal/Cursor），然后重试。\n",
                stderr
            )
            NSApp.terminate(nil)
            return
        }

        originalSourceID = currentInputSourceID()

        let rect = NSRect(x: 0, y: 0, width: 540, height: 150)
        window = NSWindow(
            contentRect: rect,
            styleMask: [.titled, .closable],
            backing: .buffered,
            defer: false
        )
        window.title = "Koto vs 微信输入法 PK Runner（约 25-35 秒，请勿触碰键盘）"
        window.center()

        let content = NSView(frame: rect)
        statusLabel = NSTextField(labelWithString: "正在初始化微信输入法...")
        statusLabel.frame = NSRect(x: 16, y: 112, width: 508, height: 24)
        content.addSubview(statusLabel)

        textView = NSTextView(frame: NSRect(x: 16, y: 16, width: 508, height: 84))
        textView.font = NSFont.systemFont(ofSize: 18)
        content.addSubview(textView)

        window.contentView = content
        NSApp.activate(ignoringOtherApps: true)
        window.makeKeyAndOrderFront(nil)
        window.makeFirstResponder(textView)

        DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) {
            self.runAll()
        }
    }

    func pump(_ seconds: TimeInterval) {
        RunLoop.current.run(until: Date(timeIntervalSinceNow: seconds))
    }

    func postHIDKey(_ kc: CGKeyCode, shift: Bool = false) {
        let src = CGEventSource(stateID: .hidSystemState)
        if let down = CGEvent(keyboardEventSource: src, virtualKey: kc, keyDown: true),
           let up = CGEvent(keyboardEventSource: src, virtualKey: kc, keyDown: false)
        {
            if shift {
                down.flags = .maskShift
                up.flags = .maskShift
            }
            down.post(tap: .cghidEventTap)
            pump(0.004)
            up.post(tap: .cghidEventTap)
        }
    }

    func postShiftTap() {
        let src = CGEventSource(stateID: .hidSystemState)
        if let down = CGEvent(keyboardEventSource: src, virtualKey: 56, keyDown: true),
           let up = CGEvent(keyboardEventSource: src, virtualKey: 56, keyDown: false)
        {
            down.type = .flagsChanged
            down.flags = .maskShift
            up.type = .flagsChanged
            up.flags = []
            down.post(tap: .cghidEventTap)
            pump(0.04)
            up.post(tap: .cghidEventTap)
            pump(0.20)
        }
    }

    func typeAndCommit(_ rawKeys: String) -> (String, Double) {
        if textView.hasMarkedText() {
            postHIDKey(53) // Escape
            pump(0.04)
        }
        textView.string = ""
        window.makeFirstResponder(textView)
        pump(0.03)

        let t0 = CFAbsoluteTimeGetCurrent()
        for ch in rawKeys {
            let lower = Character(String(ch).lowercased())
            if let kc = keyCodes[lower] {
                postHIDKey(kc, shift: ch.isUppercase)
                pump(0.010)
            }
        }
        // Wait for WeType's neural ranker to stabilize before committing Top-1 with Space.
        pump(0.09)
        postHIDKey(49) // Space
        pump(0.08)

        var guardLoops = 0
        while textView.hasMarkedText() && guardLoops < 8 {
            postHIDKey(49)
            pump(0.06)
            guardLoops += 1
        }
        let elapsedMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        let committed = textView.string.trimmingCharacters(in: .whitespacesAndNewlines)
        if textView.hasMarkedText() {
            postHIDKey(53)
            pump(0.03)
        }
        return (committed, elapsedMs)
    }

    func runAll() {
        if let src = findInputSource(id: targetInputSourceID) {
            TISSelectInputSource(src)
            pump(0.45)
        } else {
            fputs("ERROR: WeType input source \(targetInputSourceID) not found/enabled.\n", stderr)
            NSApp.terminate(nil)
            return
        }

        statusLabel.stringValue = "自检微信输入法中文模式 (nihao -> 你好)..."
        pump(0.05)
        var (probe, _) = typeAndCommit("nihao")
        if probe != "你好" {
            statusLabel.stringValue = "检测到英文态 (got='\(probe)')，按 Shift 切回中文..."
            postShiftTap()
            (probe, _) = typeAndCommit("nihao")
        }
        if probe != "你好" {
            fputs("ERROR: WeType probe failed: expected '你好', got '\(probe)'. Please switch WeType to Chinese Pinyin mode and retry.\n", stderr)
            restoreInputSource()
            NSApp.terminate(nil)
            return
        }

        var lines: [String] = ["# WeType PK results\n# id\tcategory\traw_keys\texpected\twetype_top1\telapsed_ms"]
        for (idx, tc) in cases.enumerated() {
            statusLabel.stringValue = "正在评测 [\(idx + 1)/\(cases.count)] \(tc.category): \(tc.keys)"
            pump(0.01)
            let (got, ms) = typeAndCommit(tc.keys)
            let cleanGot = got.replacingOccurrences(of: "\t", with: " ").replacingOccurrences(of: "\n", with: "")
            lines.append("\(tc.id)\t\(tc.category)\t\(tc.keys)\t\(tc.expected)\t\(cleanGot)\t\(String(format: "%.1f", ms))")
        }

        do {
            try (lines.joined(separator: "\n") + "\n").write(toFile: outPath, atomically: true, encoding: .utf8)
            print("Saved \(cases.count) WeType results to \(outPath)")
        } catch {
            fputs("ERROR writing \(outPath): \(error)\n", stderr)
        }

        restoreInputSource()
        NSApp.terminate(nil)
    }

    func restoreInputSource() {
        if let orig = originalSourceID, let src = findInputSource(id: orig) {
            TISSelectInputSource(src)
        }
    }
}

var inPath = "benchmarks/pk_cn_en_100.tsv"
var outPath = "benchmarks/wetype_results.tsv"
var limit: Int? = nil

var args = Array(CommandLine.arguments.dropFirst())
var positional: [String] = []
var i = 0
while i < args.count {
    if args[i] == "--limit", i + 1 < args.count {
        limit = Int(args[i + 1])
        i += 2
    } else {
        positional.append(args[i])
        i += 1
    }
}
if positional.count >= 1 { inPath = positional[0] }
if positional.count >= 2 { outPath = positional[1] }

let cases = loadCases(path: inPath, limit: limit)
MainActor.assumeIsolated {
    let app = NSApplication.shared
    app.setActivationPolicy(.regular)
    let runner = PkRunner(cases: cases, outPath: outPath)
    app.delegate = runner
    app.run()
}
