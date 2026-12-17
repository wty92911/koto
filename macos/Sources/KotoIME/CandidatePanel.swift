import AppKit

/// A single-row, horizontal, non-activating candidate bar. One shared instance is reused for every
/// update (no window churn → no flicker) and clamped to the visible frame of the cursor's screen.
@MainActor
final class CandidatePanel {
    static let shared = CandidatePanel()

    private let panel: NSPanel
    private let stack: NSStackView
    private let modeLabel: NSTextField
    private let font = NSFont.systemFont(ofSize: 16)
    private let indexFont = NSFont.monospacedDigitSystemFont(ofSize: 12, weight: .regular)

    private init() {
        panel = NSPanel(
            contentRect: NSRect(x: 0, y: 0, width: 200, height: 34),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: true
        )
        panel.level = .popUpMenu
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.hidesOnDeactivate = false
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle]

        let background = NSVisualEffectView()
        background.material = .popover
        background.state = .active
        background.wantsLayer = true
        background.layer?.cornerRadius = 8
        background.layer?.masksToBounds = true

        modeLabel = NSTextField(labelWithString: "中")
        modeLabel.font = NSFont.systemFont(ofSize: 11, weight: .semibold)
        modeLabel.textColor = .secondaryLabelColor

        stack = NSStackView()
        stack.orientation = .horizontal
        stack.spacing = 10
        stack.edgeInsets = NSEdgeInsets(top: 5, left: 10, bottom: 5, right: 10)
        stack.alignment = .centerY

        background.addSubview(stack)
        stack.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            stack.leadingAnchor.constraint(equalTo: background.leadingAnchor),
            stack.trailingAnchor.constraint(equalTo: background.trailingAnchor),
            stack.topAnchor.constraint(equalTo: background.topAnchor),
            stack.bottomAnchor.constraint(equalTo: background.bottomAnchor),
        ])
        panel.contentView = background
    }

    private func item(_ index: Int, _ text: String, highlighted: Bool) -> NSView {
        let label = NSTextField(labelWithString: "")
        let s = NSMutableAttributedString(
            string: "\(index + 1) ",
            attributes: [.font: indexFont, .foregroundColor: NSColor.tertiaryLabelColor]
        )
        s.append(NSAttributedString(
            string: text,
            attributes: [
                .font: font,
                .foregroundColor: highlighted ? NSColor.white : NSColor.labelColor,
            ]
        ))
        label.attributedStringValue = s
        guard highlighted else { return label }
        let box = NSView()
        box.wantsLayer = true
        box.layer?.backgroundColor = NSColor.controlAccentColor.cgColor
        box.layer?.cornerRadius = 5
        box.addSubview(label)
        label.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            label.leadingAnchor.constraint(equalTo: box.leadingAnchor, constant: 5),
            label.trailingAnchor.constraint(equalTo: box.trailingAnchor, constant: -5),
            label.topAnchor.constraint(equalTo: box.topAnchor, constant: 2),
            label.bottomAnchor.constraint(equalTo: box.bottomAnchor, constant: -2),
        ])
        return box
    }

    /// Shows `candidates` below (or above) `caret` (screen coordinates).
    func show(
        candidates: [String],
        highlighted: Int,
        hasPrev: Bool,
        hasNext: Bool,
        english: Bool,
        caret: NSRect
    ) {
        guard !candidates.isEmpty else {
            hide()
            return
        }
        stack.arrangedSubviews.forEach { $0.removeFromSuperview() }
        modeLabel.stringValue = english ? "En" : "中"
        stack.addArrangedSubview(modeLabel)
        for (i, c) in candidates.enumerated() {
            stack.addArrangedSubview(item(i, c, highlighted: i == highlighted))
        }
        if hasPrev || hasNext {
            let arrows = NSTextField(labelWithString: "\(hasPrev ? "‹" : " ")\(hasNext ? "›" : " ")")
            arrows.textColor = .tertiaryLabelColor
            stack.addArrangedSubview(arrows)
        }
        let size = stack.fittingSize
        place(size: NSSize(width: max(size.width, 40), height: max(size.height, 30)), caret: caret)
        if !panel.isVisible {
            panel.orderFrontRegardless()
        }
    }

    private func place(size: NSSize, caret: NSRect) {
        let screen = NSScreen.screens.first { $0.frame.contains(caret.origin) } ?? NSScreen.main
        let visible = screen?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        var origin = NSPoint(x: caret.minX, y: caret.minY - size.height - 4)
        if origin.y < visible.minY {
            origin.y = caret.maxY + 4  // no room below: flip above the line
        }
        origin.x = min(max(origin.x, visible.minX), visible.maxX - size.width)
        origin.y = min(max(origin.y, visible.minY), visible.maxY - size.height)
        panel.setFrame(NSRect(origin: origin, size: size), display: true)
    }

    func hide() {
        if panel.isVisible {
            panel.orderOut(nil)
        }
    }
}

/// A brief `[中]` / `[En]` toast shown near the caret when the mode toggles.
@MainActor
final class ModeIndicator {
    static let shared = ModeIndicator()

    private let panel: NSPanel
    private let label: NSTextField
    private var generation = 0

    private init() {
        panel = NSPanel(
            contentRect: NSRect(x: 0, y: 0, width: 48, height: 26),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: true
        )
        panel.level = .popUpMenu
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.ignoresMouseEvents = true
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle]
        let bg = NSVisualEffectView(frame: NSRect(x: 0, y: 0, width: 48, height: 26))
        bg.material = .hudWindow
        bg.state = .active
        bg.wantsLayer = true
        bg.layer?.cornerRadius = 6
        label = NSTextField(labelWithString: "[中]")
        label.font = NSFont.systemFont(ofSize: 13, weight: .semibold)
        label.alignment = .center
        label.frame = NSRect(x: 0, y: 4, width: 48, height: 18)
        bg.addSubview(label)
        panel.contentView = bg
    }

    func flash(english: Bool, near caret: NSRect) {
        label.stringValue = english ? "[En]" : "[中]"
        panel.setFrameOrigin(NSPoint(x: caret.minX, y: caret.minY - 30))
        panel.orderFrontRegardless()
        generation += 1
        let current = generation
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.8) { [weak self] in
            MainActor.assumeIsolated {
                guard let self, self.generation == current else { return }
                self.panel.orderOut(nil)
            }
        }
    }
}
