# test-wasm-poc-tui.ps1
#
# Interactive TUI for the kogwistar-wasm (core layer) WASM PGlite POC.
#
# Self-contained inside the kogwistar core repository: it never references the
# downstream kogwistar-llm-wiki checkout.
#
# Run from anywhere:
#   pwsh -File kogwistar/rust/test-wasm-poc-tui.ps1
#
# Parameters:
#   -SkipBuild   never build; reuse the artifacts that are already present
#   -ForceBuild  rebuild even when the artifacts are current
#   -NoBrowser   do not open browser tabs

param(
    [switch]$SkipBuild,
    [switch]$ForceBuild,
    [switch]$NoBrowser,
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
$RustRoot = $PSScriptRoot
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

$ServerProcess = $null

function Write-Section {
    param([string]$Title)
    Write-Host ""
    Write-Host "================================================" -ForegroundColor Cyan
    Write-Host " $Title" -ForegroundColor Cyan
    Write-Host "================================================" -ForegroundColor Cyan
}

function Write-Ok { param([string]$Message) Write-Host "  [ok] $Message" -ForegroundColor Green }
function Write-Warn { param([string]$Message) Write-Host "  [warn] $Message" -ForegroundColor Yellow }
function Write-Fail { param([string]$Message) Write-Host "  [fail] $Message" -ForegroundColor Red }

function Get-Status {
    $state = Get-WasmArtifactState -ArtifactName $ArtifactName -BuildDir $BuildDir -ServeDir $ServeDir
    $stale = Test-WasmArtifactStale -State $state -WatchPaths $WatchPaths
    return [PSCustomObject]@{ State = $state; Stale = $stale }
}

function Show-Status {
    $status = Get-Status
    $state = $status.State
    Write-Section "Artifact status"
    Write-Host "  build dir : $BuildDir" -ForegroundColor Gray
    Write-Host "  serve dir : $ServeDir" -ForegroundColor Gray
    Write-Host "  built     : $([string]$state.BuildReady)" -ForegroundColor Gray
    Write-Host "  served    : $([string]$state.ServeReady)" -ForegroundColor Gray
    Write-Host "  stale     : $([string]$status.Stale)" -ForegroundColor Gray
    if ($state.ServeReady) {
        Write-Host "  proof page: http://localhost:$Port/browser_test.html" -ForegroundColor Green
    }
}

function Invoke-Build {
    param([switch]$Force)
    Write-Section "Build kogwistar-wasm"
    try {
        $state = Build-WasmCrate -Workspace $RustRoot -Package $Package -ArtifactName $ArtifactName `
            -BindgenVersion $BindgenVersion -ToolRoot $ToolRoot -ServeDir $ServeDir `
            -WatchPaths $WatchPaths -ForceBuild:$Force
        if ($state.ServeReady) {
            Write-Ok "browser artifacts ready in $ServeDir"
        }
        else {
            Write-Warn "browser artifacts missing in $ServeDir"
        }
    }
    catch {
        Write-Fail $_.Exception.Message
    }
}

function Invoke-Copy {
    Write-Section "Copy artifacts to the serve directory"
    $state = Get-WasmArtifactState -ArtifactName $ArtifactName -BuildDir $BuildDir -ServeDir $ServeDir
    if ($state.BuildReady) {
        Install-WasmArtifacts -State $state | Out-Null
        Write-Ok "copied to $ServeDir"
    }
    elseif ($state.ServeReady) {
        Write-Ok "serve directory already holds the artifacts"
    }
    else {
        Write-Warn "no build artifacts found in $BuildDir"
    }
}

function Invoke-Serve {
    Write-Section "Start the HTTP server"
    $state = Get-WasmArtifactState -ArtifactName $ArtifactName -BuildDir $BuildDir -ServeDir $ServeDir
    if (-not $state.ServeReady) {
        Write-Fail "browser artifacts are missing; build or copy them first"
        return
    }
    Stop-WasmHttpServer -Process $ServerProcess
    $script:ServerProcess = Start-WasmHttpServer -Directory $ServeDir -Port $Port
    Write-Ok "serving $ServeDir on port $Port"
    Write-Host "  proof page: http://localhost:$Port/browser_test.html" -ForegroundColor Green
}

function Invoke-OpenBrowser {
    $state = Get-WasmArtifactState -ArtifactName $ArtifactName -BuildDir $BuildDir -ServeDir $ServeDir
    if (-not $state.ServeReady) {
        Write-Fail "browser artifacts are missing; build or copy them first"
        return
    }
    Start-Process "http://localhost:$Port/browser_test.html"
    Write-Ok "opened http://localhost:$Port/browser_test.html"
}

try {
    $running = $true
    while ($running) {
        Write-Section "kogwistar-wasm WASM PGlite POC TUI"
        Show-Status
        Write-Host ""
        Write-Host "  1. Build (reuse current artifacts)" -ForegroundColor White
        Write-Host "  2. Force rebuild" -ForegroundColor White
        Write-Host "  3. Copy artifacts to the serve directory" -ForegroundColor White
        Write-Host "  4. Start the HTTP server" -ForegroundColor White
        Write-Host "  5. Open the browser proof page" -ForegroundColor White
        Write-Host "  6. Full pipeline (build, serve, open)" -ForegroundColor Green
        Write-Host "  0. Exit" -ForegroundColor Gray
        Write-Host ""
        $choice = Read-Host "Select option"

        switch ($choice) {
            "1" {
                if ($SkipBuild) { Write-Warn "-SkipBuild is set; use option 2 to force a build" }
                else { Invoke-Build }
            }
            "2" { Invoke-Build -Force }
            "3" { Invoke-Copy }
            "4" { Invoke-Serve }
            "5" { Invoke-OpenBrowser }
            "6" {
                Invoke-Build -Force:$ForceBuild
                Invoke-Serve
                if (-not $NoBrowser) { Invoke-OpenBrowser }
            }
            "0" {
                Write-Host "Exiting." -ForegroundColor Gray
                $running = $false
                continue
            }
            default { Write-Fail "invalid option: $choice" }
        }

        if ($running) {
            Write-Host ""
            $null = Read-Host "Press Enter to continue"
        }
    }
}
catch {
    Write-Fail $_.Exception.Message
}
finally {
    Stop-WasmHttpServer -Process $ServerProcess
}
