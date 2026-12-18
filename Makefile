# Koto — build, test, bench and package the macOS input method.

CARGO        ?= cargo
SWIFT        ?= swift
APP_NAME     := Koto.app
DIST         := dist
APP          := $(DIST)/$(APP_NAME)
INSTALL_DIR  := $(HOME)/Library/Input Methods
RUST_TARGET  := $(CURDIR)/target/release
MACOS_MIN    := 14.0
SIGN_ID      ?= -

export MACOSX_DEPLOYMENT_TARGET := $(MACOS_MIN)

.PHONY: all fmt fmt-check lint test bench ffi ffi-neural build-macos build-macos-neural verify-macos install-macos install-macos-neural uninstall-macos clean

all: lint test build-macos

fmt:
	$(CARGO) fmt --all

fmt-check:
	$(CARGO) fmt --all -- --check

lint: fmt-check
	$(CARGO) clippy --workspace --all-targets -- -D warnings

test:
	$(CARGO) test --workspace

bench:
	$(CARGO) run --release -p koto-cli -- bench

ffi:
	$(CARGO) build --release -p koto-ffi

ffi-neural:
	$(CARGO) build --release -p koto-ffi --features neural-candle

build-macos: ffi
	$(SWIFT) build -c release --package-path macos -Xlinker -L$(RUST_TARGET)
	rm -rf "$(APP)"
	mkdir -p "$(APP)/Contents/MacOS" "$(APP)/Contents/Resources"
	cp "$$($(SWIFT) build -c release --package-path macos --show-bin-path)/Koto" "$(APP)/Contents/MacOS/Koto"
	cp macos/Resources/Info.plist "$(APP)/Contents/Info.plist"
	printf 'APPL????' > "$(APP)/Contents/PkgInfo"
	plutil -lint "$(APP)/Contents/Info.plist"
	codesign --force --sign "$(SIGN_ID)" --timestamp=none "$(APP)"
	$(MAKE) verify-macos

build-macos-neural: ffi-neural
	$(SWIFT) build -c release --package-path macos -Xlinker -L$(RUST_TARGET) -Xlinker -framework -Xlinker Metal -Xlinker -framework -Xlinker MetalPerformanceShaders -Xlinker -framework -Xlinker Accelerate
	rm -rf "$(APP)"
	mkdir -p "$(APP)/Contents/MacOS" "$(APP)/Contents/Resources"
	cp "$$($(SWIFT) build -c release --package-path macos --show-bin-path)/Koto" "$(APP)/Contents/MacOS/Koto"
	cp macos/Resources/Info.plist "$(APP)/Contents/Info.plist"
	printf 'APPL????' > "$(APP)/Contents/PkgInfo"
	plutil -lint "$(APP)/Contents/Info.plist"
	codesign --force --sign "$(SIGN_ID)" --timestamp=none "$(APP)"
	$(MAKE) verify-macos

verify-macos:
	codesign --verify --strict --verbose=2 "$(APP)"
	@test "$$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' "$(APP)/Contents/Info.plist")" = "io.github.wty92911.inputmethod.Koto"
	@file "$(APP)/Contents/MacOS/Koto"
	@echo "OK: $(APP) is a valid signed input method bundle"

# Installs to ~/Library/Input Methods and registers/enables the input source (does not select it;
# pass SELECT=1 to also switch to Koto). Re-running replaces the previous build.
install-macos: build-macos
	-pkill -x Koto
	mkdir -p "$(INSTALL_DIR)"
	rm -rf "$(INSTALL_DIR)/$(APP_NAME)"
	cp -R "$(APP)" "$(INSTALL_DIR)/"
	$(SWIFT) macos/Scripts/register_ime.swift "$(INSTALL_DIR)/$(APP_NAME)" $(if $(SELECT),--select,)

install-macos-neural: build-macos-neural
	-pkill -x Koto
	mkdir -p "$(INSTALL_DIR)"
	rm -rf "$(INSTALL_DIR)/$(APP_NAME)"
	cp -R "$(APP)" "$(INSTALL_DIR)/"
	$(SWIFT) macos/Scripts/register_ime.swift "$(INSTALL_DIR)/$(APP_NAME)" $(if $(SELECT),--select,)

uninstall-macos:
	-pkill -x Koto
	rm -rf "$(INSTALL_DIR)/$(APP_NAME)"
	@echo "Removed. Also remove Koto from System Settings → Keyboard → Input Sources if listed."

clean:
	$(CARGO) clean
	rm -rf $(DIST) macos/.build
