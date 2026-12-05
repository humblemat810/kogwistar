# test-wasm-poc.ps1
#
# End-to-end automation for the kogwistar-wasm (core layer) WASM PGlite POC.
#
# This script is self-contained inside the kogwistar core repository: it never
# references the downstream kogwistar-llm-wiki checkout.
#
# Run from anywhere:
#   pwsh -File kogwistar/rust/test-wasm-poc.ps1
#
# Parameters:
#   -SkipBuild   never build; reuse the artifacts that are already present
#   -ForceBuild  rebuild even when the artifacts are current
#   -NoBrowser   do not open a browser tab
#   -NoServe     build and copy only, do not start the HTTP server
#   -Port        HTTP port for the browser proof page (default 8000)

param(
    [switch]$SkipBuild,
    [switch]$ForceBuild,
    [switch]$NoBrowser,
    [switch]$NoServe,
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
$RustRoot = $PSScriptRoot
$RepoRoot = Split-Path $RustRoot -Parent
. (Join-Path $RustRoot "wasm-tools.ps1")

$Package = "kogwistar-wasm"
$ArtifactName = "kogwistar_wasm"
$BindgenVersion = "0.2.126"
$CrateDir = Join-Path $RustRoot "crates\kogwistar-wasm"
$ServeDir = Join-Path $CrateDir "tests"
$ToolRoot = Get-WasmToolRoot -Root $RustRoot
$BuildDir = Join-Path $RustRoot "target\wasm32-unknown-unknown\debug"

$WatchPaths = @(
    (Join-Path $CrateDir "src"),
    (Join-Path $CrateDir "Cargo.toml"),
    (Join-Path $RustRoot "crates\kogwistar-store\src"),
    (Join-Path $RustRoot "crates\kogwistar-store-pglite\src"),
    (Join-Path $RustRoot "crates\kogwistar-store-sql\src"),
    (Join-Path $RustRoot "Cargo.toml"),
    (Join-Path $RustRoot "Cargo.lock")
)

Write-Host "=== kogwistar-wasm (core layer) WASM PGlite POC ===" -ForegroundColor Cyan

$state = Get-WasmArtifactState -ArtifactName $ArtifactName -BuildDir $BuildDir -ServeDir $ServeDir
$stale = Test-WasmArtifactStale -State $state -WatchPaths $WatchPaths

if ($SkipBuild) {
    Write-Host "`n[skip-build] build suppressed by -SkipBuild" -ForegroundColor Yellow
    if (-not ($state.BuildReady -or $state.ServeReady)) {
        Write-Host "  [warn] no artifacts found; run without -SkipBuild to build them" -ForegroundColor Yellow
    }
}
else {
    $state = Build-WasmCrate -Workspace $RustRoot -Package $Package -ArtifactName $ArtifactName `
        -BindgenVersion $BindgenVersion -ToolRoot $ToolRoot -ServeDir $ServeDir `
        -WatchPaths $WatchPaths -ForceBuild:$ForceBuild
}

if ($state.ServeReady) {
    Write-Host "  [ok] browser artifacts ready in $ServeDir" -ForegroundColor Green
}
else {
    Write-Host "  [warn] browser artifacts missing in $ServeDir" -ForegroundColor Yellow
}

if ($NoServe) {
    Write-Host "`nBuild and copy only; server not started." -ForegroundColor Gray
    return
}

$server = Start-WasmHttpServer -Directory $ServeDir -Port $Port
Write-Host "`n=== SERVER RUNNING ===" -ForegroundColor Cyan
Write-Host "Core PGlite POC: http://localhost:$Port/browser_test.html" -ForegroundColor Green
Write-Host "Proof sequence: Load WASM -> Bind database -> Run workload -> Server version" -ForegroundColor Yellow
Write-Host "All four buttons must report 'pass'." -ForegroundColor Yellow

if (-not $NoBrowser) {
    Start-Process "http://localhost:$Port/browser_test.html"
    Write-Host "`nBrowser page opened." -ForegroundColor Green
}

Write-Host "`nPress Ctrl+C to stop the server." -ForegroundColor Gray
try {
    while ($true) { Start-Sleep -Seconds 5 }
}
finally {
    Stop-WasmHttpServer -Process $server
}
