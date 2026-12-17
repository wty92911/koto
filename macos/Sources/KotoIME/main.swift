import AppKit
import InputMethodKit

// Koto.app — a background (LSUIElement) InputMethodKit server.
let connectionName =
    Bundle.main.object(forInfoDictionaryKey: "InputMethodConnectionName") as? String
    ?? "io.github.wty92911.inputmethod.Koto_Connection"

guard let server = IMKServer(name: connectionName, bundleIdentifier: Bundle.main.bundleIdentifier)
else {
    NSLog("Koto: failed to create IMKServer \(connectionName)")
    exit(1)
}

// Warm the engine (lexicon is embedded; this only opens the profile database).
_ = KotoEngine.shared

withExtendedLifetime(server) {
    NSApplication.shared.setActivationPolicy(.accessory)
    NSApplication.shared.run()
}
