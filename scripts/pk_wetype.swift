import AppKit
import Carbon
import Foundation

// Usage:
//   swift scripts/pk_wetype.swift [input_tsv] [output_tsv] [--limit N]
//
// Runs a real black-box benchmark against the locally installed WeChat IME (WeType)
// by opening a small dedicated NSTextView window and dispatching key events through
// NSTextInputContext (no Accessibility permission required).

struct TestCase {
    let id: String
    let category: String
    let keys: String
    let expected: String
}

let keyCodes: [Character: UInt16] = [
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
        originalSourceID = currentInputSourceID()

        let rect = NSRect(x: 0, y: 0, width: 520, height: 140)
        window = NSWindow(
            contentRect: rect,
            styleMask: [.titled, .closable],
            backing: .buffered,
            defer: false
        )
        window.title = "Koto vs 微信输入法 PK Runner（约 15-25 秒，请勿触碰键盘）"
        window.center()

        let content = NSView(frame: rect)
        statusLabel = NSTextField(labelWithString: "正在初始化微信输入法...")
        statusLabel.frame = NSRect(x: 16, y: 102, width: 488, height: 24)
        content.addSubview(statusLabel)

        textView = NSTextView(frame: NSRect(x: 16, y: 16, width: 488, height: 78))
        textView.font = NSFont.systemFont(ofSize: 18)
        content.addSubview(textView)

        window.contentView = content
        NSApp.activate(ignoringOtherApps: true)
        window.makeKeyAndOrderFront(nil)
        window.makeFirstResponder(textView)

        DispatchQueue.main.asyncAfter(deadline: .now() + 0.4) {
            self.runAll()
        }
    }

    func pump(_ seconds: TimeInterval) {
        RunLoop.current.run(until: Date(timeIntervalSinceNow: seconds))
    }

    func sendKey(_ ch: Character) {
        let lower = Character(String(ch).lowercased())
        let isUpper = ch.isUppercase
        let kc = keyCodes[lower] ?? 0
        let mods: NSEvent.ModifierFlags = isUpper ? [.shift] : []
        guard let ev = NSEvent.keyEvent(
            with: .keyDown,
            location: .zero,
            modifierFlags: mods,
            timestamp: ProcessInfo.processInfo.systemUptime,
            windowNumber: window.windowNumber,
            context: nil,
            characters: String(ch),
            charactersIgnoringModifiers: String(lower),
            isARepeat: false,
            keyCode: kc
        ) else { return }
        textView.inputContext?.handleEvent(ev)
    }

    func sendEscape() {
        guard let ev = NSEvent.keyEvent(
            with: .keyDown,
            location: .zero,
            modifierFlags: [],
            timestamp: ProcessInfo.processInfo.systemUptime,
            windowNumber: window.windowNumber,
            context: nil,
            characters: "\u{1b}",
            charactersIgnoringModifiers: "\u{1b}",
            isARepeat: false,
            keyCode: 53
        ) else { return }
        textView.inputContext?.handleEvent(ev)
    }

    func sendShiftTap() {
        guard let down = NSEvent.keyEvent(
            with: .flagsChanged,
            location: .zero,
            modifierFlags: [.shift],
            timestamp: ProcessInfo.processInfo.systemUptime,
            windowNumber: window.windowNumber,
            context: nil,
            characters: "",
            charactersIgnoringModifiers: "",
            isARepeat: false,
            keyCode: 56
        ), let up = NSEvent.keyEvent(
            with: .flagsChanged,
            location: .zero,
            modifierFlags: [],
            timestamp: ProcessInfo.processInfo.systemUptime + 0.02,
            windowNumber: window.windowNumber,
            context: nil,
            characters: "",
            charactersIgnoringModifiers: "",
            isARepeat: false,
            keyCode: 56
        ) else { return }
        textView.inputContext?.handleEvent(down)
        pump(0.03)
        textView.inputContext?.handleEvent(up)
        pump(0.15)
    }

    func typeAndCommit(_ rawKeys: String) -> (String, Double) {
        textView.inputContext?.discardMarkedText()
        textView.string = ""
        pump(0.02)

        let t0 = CFAbsoluteTimeGetCurrent()
        for ch in rawKeys {
            sendKey(ch)
            pump(0.008)
        }
        // Let WeType finish ranking whole sentence before Space commit
        pump(0.06)
        sendKey(" ")
        pump(0.06)
        // If multi-segment composition still has marked text, commit remaining segments with Space
        var guardLoops = 0
        while textView.hasMarkedText() && guardLoops < 8 {
            sendKey(" ")
            pump(0.05)
            guardLoops += 1
        }
        let elapsedMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        let committed = textView.string.trimmingCharacters(in: .whitespacesAndNewlines)
        if textView.hasMarkedText() {
            sendEscape()
            textView.inputContext?.discardMarkedText()
        }
        return (committed, elapsedMs)
    }

    func runAll() {
        if let src = findInputSource(id: targetInputSourceID) {
            TISSelectInputSource(src)
            textView.inputContext?.selectedKeyboardInputSource = targetInputSourceID
            pump(0.35)
        } else {
            fputs("ERROR: WeType input source \(targetInputSourceID) not found/enabled.\n", stderr)
            NSApp.terminate(nil)
            return
        }

        // Self-check Chinese mode with "nihao" -> "你好"
        statusLabel.stringValue = "自检微信输入法中文模式 (nihao -> 你好)..."
        pump(0.05)
        var (probe, _) = typeAndCommit("nihao")
        if probe != "你好" {
            statusLabel.stringValue = "检测到英文态 (got='\(probe)')，尝试按 Shift 切回中文..."
            sendShiftTap()
            (probe, _) = typeAndCommit("nihao")
        }
        if probe != "你好" {
            fputs("ERROR: WeType probe failed: expected '你好', got '\(probe)'. Please ensure WeType is in Chinese Pinyin mode and retry.\n", stderr)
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
