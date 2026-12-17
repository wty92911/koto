// swift-tools-version: 6.0
import PackageDescription

// Koto.app — Swift 6 InputMethodKit host. Links the Rust engine `libkoto_ffi.a`; build through
// `make build-macos`, which passes `-Xlinker -L<repo>/target/release`.
let package = Package(
    name: "KotoIME",
    platforms: [.macOS(.v14)],
    products: [
        .executable(name: "Koto", targets: ["KotoIME"])
    ],
    targets: [
        .target(
            name: "CKotoFFI",
            path: "Sources/CKotoFFI",
            publicHeadersPath: "include"
        ),
        .executableTarget(
            name: "KotoIME",
            dependencies: ["CKotoFFI"],
            path: "Sources/KotoIME",
            swiftSettings: [.swiftLanguageMode(.v6)],
            linkerSettings: [
                .linkedLibrary("koto_ffi"),
                .linkedFramework("AppKit"),
                .linkedFramework("Carbon"),
                .linkedFramework("InputMethodKit"),
            ]
        ),
    ]
)
