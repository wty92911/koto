// Registers Koto.app with Text Input Sources and enables its Pinyin mode.
//
// Usage: swift macos/Scripts/register_ime.swift <path/to/Koto.app> [--select]
//
// On recent macOS versions a newly installed third-party input method may still need one manual
// "+" in System Settings → Keyboard → Input Sources before it can be enabled programmatically.
import Carbon
import Foundation

let args = CommandLine.arguments
guard args.count >= 2 else {
    fputs("Usage: swift register_ime.swift <path/to/Koto.app> [--select]\n", stderr)
    exit(1)
}

let bundleID = "io.github.wty92911.inputmethod.Koto"
let modeID = "io.github.wty92911.inputmethod.Koto.Pinyin"
let select = args.contains("--select")
let url = URL(fileURLWithPath: args[1], isDirectory: true)

guard FileManager.default.fileExists(atPath: url.appendingPathComponent("Contents/Info.plist").path) else {
    fputs("error: \(url.path) is not an app bundle\n", stderr)
    exit(1)
}

let status = TISRegisterInputSource(url as CFURL)
print("TISRegisterInputSource(\(url.path)) = \(status)")
Thread.sleep(forTimeInterval: 0.5)

func source(_ id: String) -> TISInputSource? {
    let filter = [kTISPropertyInputSourceID as String: id] as CFDictionary
    let list = TISCreateInputSourceList(filter, true)?.takeRetainedValue() as? [TISInputSource]
    return list?.first
}

func isEnabled(_ s: TISInputSource) -> Bool {
    guard let p = TISGetInputSourceProperty(s, kTISPropertyInputSourceIsEnabled) else { return false }
    return CFBooleanGetValue(Unmanaged<CFBoolean>.fromOpaque(p).takeUnretainedValue())
}

if let parent = source(bundleID), !isEnabled(parent) {
    print("enable \(bundleID): \(TISEnableInputSource(parent))")
}
guard let mode = source(modeID) else {
    print("Registered. If Koto does not appear yet, add it in System Settings → Keyboard → Input Sources.")
    exit(0)
}
if !isEnabled(mode) {
    print("enable \(modeID): \(TISEnableInputSource(mode))")
}
if select {
    print("select \(modeID): \(TISSelectInputSource(mode))")
}
print("Koto is registered\(isEnabled(mode) ? " and enabled" : ""). Switch to it with the input menu or Ctrl-Space.")
