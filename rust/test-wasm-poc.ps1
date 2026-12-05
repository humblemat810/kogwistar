# test-wasm-poc.ps1
# End-to-end automation for kogwistar-wasm (core layer) WASM PGlite POC
# Self-contained: runs from kogwistar/rust/
#
# Run from: C:\Users\chanh\Documents\kogwistar-llm-wiki\kogwistar\rust
#   .\test-wasm-poc.ps1          # auto-skip if artifacts exist, otherwise build
#   .\test-wasm-poc.ps1 -SkipBuild  # force skip build even if artifacts missing
#   .\test-wasm-poc.ps1 -NoBrowser  # don't open browser tab

param(
    [switch]$SkipBuild,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path ".."

Write-Host "=== kogwistar-wasm (core layer) WASM PGlite POC ===" -ForegroundColor Cyan

function Install-WasmBindgenCli {
    param([string]$Version)
    Write-Host "`nInstalling wasm-bindgen-cli $Version..." -ForegroundColor Yellow
    cargo install -f wasm-bindgen-cli --version $Version
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Failed to install wasm-bindgen-cli $Version"
    }
}

# Core layer only (wasm-bindgen 0.2.126 per Cargo.lock)
Install-WasmBindgenCli -Version "0.2.126"

$wasm = "target/wasm32-unknown-unknown/debug/kogwistar_wasm.wasm"
$js   = "target/wasm32-unknown-unknown/debug/kogwistar_wasm.js"
$bg   = "target/wasm32-unknown-unknown/debug/kogwistar_wasm_bg.wasm"

$artifactsExist = (Test-Path $wasm) -and (Test-Path $js) -and (Test-Path $bg)

if ($SkipBuild) {
    Write-Host "`n=== -SkipBuild passed: skipping build ===" -ForegroundColor Yellow
    if (-not $artifactsExist) {
        Write-Error "Artifacts not found but -SkipBuild was passed. Run without -SkipBuild to build first."
    }
    Write-Host "Found existing artifacts: $wasm, $js, $bg" -ForegroundColor Gray
} elseif ($artifactsExist) {
    Write-Host "`n=== WASM artifacts already exist, auto-skipping build ===" -ForegroundColor Green
    Write-Host "Found: $wasm, $js, $bg" -ForegroundColor Gray
} else {
    Write-Host "`n--- Building kogwistar-wasm ---" -ForegroundColor Green
    cargo build --target wasm32-unknown-unknown -p kogwistar-wasm
    if ($LASTEXITCODE -ne 0) { Write-Error "Core cargo build failed" }

    wasm-bindgen $wasm --out-dir "target/wasm32-unknown-unknown/debug" --target web
    if ($LASTEXITCODE -ne 0) { Write-Error "Core wasm-bindgen failed" }

    if (-not (Test-Path $js) -or -not (Test-Path $bg)) {
        Write-Error "wasm-bindgen did not produce expected artifacts"
    }
}

# Copy artifacts next to browser_test.html so relative imports resolve
$dest = "$RepoRoot/rust/crates/kogwistar-wasm/tests"
Copy-Item $js -Destination $dest -Force
Copy-Item $bg -Destination $dest -Force

Write-Host "`nCore artifacts copied to $dest" -ForegroundColor Green

# ---- Start server ----
$testsDir = "$RepoRoot/rust/crates/kogwistar-wasm/tests"

Write-Host "`n--- Starting HTTP server ---" -ForegroundColor Green
Write-Host "Serve $testsDir on port 8000" -ForegroundColor Yellow

$proc = Start-Process python -ArgumentList "-m", "http.server", "8000", "--directory", $testsDir -PassThru -WindowStyle Hidden
Start-Sleep -Seconds 2

Write-Host "`n=== SERVER RUNNING ===" -ForegroundColor Cyan
Write-Host "Core PGlite POC: http://localhost:8000/browser_test.html" -ForegroundColor Green
Write-Host "" -ForegroundColor Gray
Write-Host "Proof sequence (click in order):" -ForegroundColor Yellow
Write-Host "  1. Load WASM" -ForegroundColor Yellow
Write-Host "  2. Bind database" -ForegroundColor Yellow
Write-Host "  3. Run workload" -ForegroundColor Yellow
Write-Host "  4. Server version" -ForegroundColor Yellow
Write-Host "All four buttons must report `pass`." -ForegroundColor Yellow

if (-not $NoBrowser) {
    Start-Process "http://localhost:8000/browser_test.html"
    Write-Host "`nBrowser page opened." -ForegroundColor Green
}

Write-Host "`nServer is running in the background. Press Ctrl+C to stop." -ForegroundColor Gray

try {
    while ($true) { Start-Sleep -Seconds 5 }
} catch {
    Write-Host "`nStopping server..."
    Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
    Write-Host "Server stopped." -ForegroundColor Gray
}
