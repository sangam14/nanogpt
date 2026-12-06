# nanoGPT in Pure Mojo (Apple Silicon Metal)

A from-scratch rewrite of [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) in **Mojo** targeting **Apple Silicon Metal GPU kernels**, built and documented to explain every layer, kernel, and gradient step.

## Prerequisites (macOS Apple Silicon)

1. **macOS 15+** with **Xcode** installed and Metal Toolchain enabled:
   ```bash
   sudo xcode-select -s /Applications/Xcode.app/Contents/Developer
   sudo xcodebuild -license accept
   sudo xcodebuild -runFirstLaunch
   xcodebuild -downloadComponent MetalToolchain
   ```
2. **Pixi** package manager:
   ```bash
   curl -fsSL https://pixi.sh/install.sh | sh
   ```

## Setup & Smoke Test

```bash
pixi install
pixi run mojo --version
pixi run mojo tests/test_metal_smoke.mojo
```
