import AppKit
import Carbon
import InputMethodKit

/// The InputMethodKit controller: one per text client. All IMK callbacks arrive on the main thread.
@objc(KotoInputController)
final class KotoInputController: IMKInputController {
    private let session = KotoSession()
    private var shiftTapArmed = false
    private var markedVisible = false
    private var shiftDownAt = Date.distantPast

    private static let shiftKeyCodes: Set<UInt16> = [56, 60]  // left / right Shift

    override func recognizedEvents(_ sender: Any!) -> Int {
        Int(NSEvent.EventTypeMask([.keyDown, .flagsChanged]).rawValue)
    }

    override func activateServer(_ sender: Any!) {
        super.activateServer(sender)
        let client = sender as? IMKTextInput
        session.setBundleID(client?.bundleIdentifier())
        session.focusChanged()
    }

    override func deactivateServer(_ sender: Any!) {
        flush(commitRaw: true, client: sender)
        hidePanel()
        super.deactivateServer(sender)
    }

    override func commitComposition(_ sender: Any!) {
        flush(commitRaw: true, client: sender)
        hidePanel()
    }

    override func handle(_ event: NSEvent!, client sender: Any!) -> Bool {
        guard let event, let client = sender as? IMKTextInput else { return false }

        // Hardware secure input (password fields): never see, buffer or learn keystrokes.
        if IsSecureEventInputEnabled() {
            if session.isComposing {
                session.reset()
                render(client)
            }
            return false
        }

        if event.type == .flagsChanged {
            return handleFlags(event, client: client)
        }
        guard event.type == .keyDown else { return false }
        shiftTapArmed = false

        let mods = event.modifierFlags.intersection(.deviceIndependentFlagsMask)
        if !mods.intersection([.command, .control, .option]).isEmpty {
            return false
        }
        session.setBundleID(client.bundleIdentifier())

        let handled: Bool
        switch event.keyCode {
        case 49: handled = session.handle(.space)
        case 36, 76: handled = session.handle(.enter)
        case 51: handled = session.handle(.backspace)
        case 53: handled = session.handle(.escape)
        case 48: handled = session.handle(.tab)
        case 123: handled = session.handle(.left)
        case 124: handled = session.handle(.right)
        case 125: handled = session.handle(.down)
        case 126: handled = session.handle(.up)
        case 116: handled = session.handle(.pageUp)
        case 121: handled = session.handle(.pageDown)
        default:
            guard let chars = event.characters, chars.count == 1, let ch = chars.first else {
                return session.isComposing
            }
            handled = session.handle(char: ch)
        }
        if handled || markedVisible {
            render(client)
        }
        return handled
    }

    /// A lone Left/Right Shift press+release toggles 中/En inline.
    private func handleFlags(_ event: NSEvent, client: IMKTextInput) -> Bool {
        guard Self.shiftKeyCodes.contains(event.keyCode) else {
            shiftTapArmed = false
            return false
        }
        let shiftDown = event.modifierFlags.contains(.shift)
        let others = event.modifierFlags.intersection([.command, .control, .option])
        if shiftDown, others.isEmpty {
            shiftTapArmed = true
            shiftDownAt = Date()
            return false
        }
        if !shiftDown, shiftTapArmed, Date().timeIntervalSince(shiftDownAt) < 0.5 {
            shiftTapArmed = false
            _ = session.handle(.shiftTap)
            render(client)
            let english = session.isEnglish
            let caret = caretRect(client)
            MainActor.assumeIsolated {
                ModeIndicator.shared.flash(english: english, near: caret)
            }
            return true
        }
        shiftTapArmed = false
        return false
    }

    private func flush(commitRaw: Bool, client sender: Any!) {
        if commitRaw, session.isComposing {
            session.commitRaw()
        }
        if let client = sender as? IMKTextInput {
            insertPendingCommit(client)
            if markedVisible {
                client.setMarkedText(
                    "", selectionRange: NSRange(location: 0, length: 0),
                    replacementRange: NSRange(location: NSNotFound, length: 0))
            }
        }
        markedVisible = false
        session.focusChanged()
    }

    private func insertPendingCommit(_ client: IMKTextInput) {
        if let text = session.takeCommit(), !text.isEmpty {
            client.insertText(text, replacementRange: NSRange(location: NSNotFound, length: 0))
        }
    }

    private func caretRect(_ client: IMKTextInput) -> NSRect {
        var rect = NSRect.zero
        _ = client.attributes(forCharacterIndex: 0, lineHeightRectangle: &rect)
        return rect
    }

    private func render(_ client: IMKTextInput) {
        insertPendingCommit(client)
        let preedit = session.preedit
        // Only touch the client's marked text while (or right after) composing, so pass-through
        // keys never disturb the host's selection.
        if !preedit.isEmpty || markedVisible {
            let attrs: [NSAttributedString.Key: Any] = [
                .underlineStyle: NSUnderlineStyle.single.rawValue,
                .markedClauseSegment: 0,
            ]
            client.setMarkedText(
                NSAttributedString(string: preedit, attributes: attrs),
                selectionRange: NSRange(location: (preedit as NSString).length, length: 0),
                replacementRange: NSRange(location: NSNotFound, length: 0))
            markedVisible = !preedit.isEmpty
        }
        let candidates = session.candidates
        let highlighted = session.highlighted
        let hasPrev = session.hasPrevPage
        let hasNext = session.hasNextPage
        let english = session.isEnglish
        let caret = caretRect(client)
        MainActor.assumeIsolated {
            if preedit.isEmpty {
                CandidatePanel.shared.hide()
            } else {
                CandidatePanel.shared.show(
                    candidates: candidates, highlighted: highlighted, hasPrev: hasPrev,
                    hasNext: hasNext, english: english, caret: caret)
            }
        }
    }

    private func hidePanel() {
        MainActor.assumeIsolated { CandidatePanel.shared.hide() }
    }

    override func menu() -> NSMenu! {
        let menu = NSMenu(title: "Koto")
        let toggle = NSMenuItem(
            title: session.isEnglish ? "Switch to 中 (Shift)" : "Switch to En (Shift)",
            action: #selector(toggleMode(_:)), keyEquivalent: "")
        toggle.target = self
        menu.addItem(toggle)
        menu.addItem(.separator())
        let profile = NSMenuItem(
            title: "Profile: ~/Library/Application Support/Koto/profile.db", action: nil,
            keyEquivalent: "")
        profile.isEnabled = false
        menu.addItem(profile)
        return menu
    }

    @objc private func toggleMode(_ sender: Any?) {
        session.isEnglish.toggle()
    }
}
