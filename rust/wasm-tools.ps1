# wasm-tools.ps1
#
# Shared helpers for the kogwistar WASM PGlite POC.
#
# Owned by the kogwistar core repository. Downstream repositories that vendor
# kogwistar (for example kogwistar-llm-wiki) dot-source this file so that the
# core and the application build the same way.
#
# Design notes:
#   * wasm-bindgen-cli versions are installed side by side under <root>/.tools.
#     The core lock file pins 0.2.126 and the application lock file pins
#     0.2.130; a single global install would force a reinstall (and a full
#     rebuild) every time the other crate is built.
#   * Every path is derived from the caller's location, never from the current
#     working directory, so the scripts behave the same from any directory.
#   * Build freshness is decided by comparing the newest watched source file
#     against the newest artifact, so an existing build is reused instead of
#     being rebuilt on every invocation.

function Get-WasmToolRoot {
    param([Parameter(Mandatory = $true)][string]$Root)
    return (Join-Path $Root ".tools")
}

function Get-WasmBindgenExe {
    param(
        [Parameter(Mandatory = $true)][string]$Version,
        [Parameter(Mandatory = $true)][string]$ToolRoot
    )
    $installRoot = Join-Path $ToolRoot ("wasm-bindgen-" + $Version)
    $exe = Join-Path $installRoot "bin\wasm-bindgen.exe"
    if (-not (Test-Path $exe)) {
        if (-not (Test-Path $installRoot)) {
            New-Item -ItemType Directory -Path $installRoot -Force | Out-Null
        }
        Write-Host "  installing wasm-bindgen-cli $Version into $installRoot" -ForegroundColor Yellow
        cargo install --root $installRoot --version $Version wasm-bindgen-cli
        if ($LASTEXITCODE -ne 0) {
            throw "wasm-bindgen-cli $Version install failed"
        }
    }
    $reported = (& $exe --version)
    if ($reported -notmatch [regex]::Escape($Version)) {
        throw "wasm-bindgen at $exe reports '$reported' but $Version was requested"
    }
    return $exe
}

function Get-WasmSourceStamp {
    param([string[]]$WatchPaths)
    $stamp = [datetime]::MinValue
    foreach ($path in $WatchPaths) {
        if (-not (Test-Path $path)) { continue }
        $item = Get-Item $path
        if ($item.PSIsContainer) {
            $files = Get-ChildItem -Path $path -Recurse -File -ErrorAction SilentlyContinue |
                Where-Object { $_.Extension -in @(".rs", ".toml") }
            foreach ($file in $files) {
                if ($file.LastWriteTime -gt $stamp) { $stamp = $file.LastWriteTime }
            }
        }
        elseif ($item.LastWriteTime -gt $stamp) {
            $stamp = $item.LastWriteTime
        }
    }
    return $stamp
}

function Get-WasmArtifactState {
    param(
        [Parameter(Mandatory = $true)][string]$ArtifactName,
        [Parameter(Mandatory = $true)][string]$BuildDir,
        [Parameter(Mandatory = $true)][string]$ServeDir
    )
    $state = [ordered]@{
        ArtifactName = $ArtifactName
        BuildDir     = $BuildDir
        ServeDir     = $ServeDir
        Raw          = Join-Path $BuildDir "$ArtifactName.wasm"
        Js           = Join-Path $BuildDir "$ArtifactName.js"
        Bg           = Join-Path $BuildDir "${ArtifactName}_bg.wasm"
        ServeJs      = Join-Path $ServeDir "$ArtifactName.js"
        ServeBg      = Join-Path $ServeDir "${ArtifactName}_bg.wasm"
        BuildReady   = $false
        ServeReady   = $false
    }
    $state.BuildReady = (Test-Path $state.Raw) -and (Test-Path $state.Js) -and (Test-Path $state.Bg)
    $state.ServeReady = (Test-Path $state.ServeJs) -and (Test-Path $state.ServeBg)
    return [PSCustomObject]$state
}

function Get-WasmArtifactStamp {
    param($State)
    $times = @()
    foreach ($candidate in @($State.Raw, $State.Js, $State.Bg, $State.ServeJs, $State.ServeBg)) {
        if (Test-Path $candidate) { $times += (Get-Item $candidate).LastWriteTime }
    }
    if ($times.Count -eq 0) { return [datetime]::MinValue }
    return ($times | Sort-Object -Descending | Select-Object -First 1)
}

function Test-WasmArtifactStale {
    param(
        [Parameter(Mandatory = $true)]$State,
        [string[]]$WatchPaths = @()
    )
    $sourceStamp = Get-WasmSourceStamp -WatchPaths $WatchPaths
    if ($sourceStamp -eq [datetime]::MinValue) { return $false }
    $artifactStamp = Get-WasmArtifactStamp -State $State
    if ($artifactStamp -eq [datetime]::MinValue) { return $true }
    return $sourceStamp -gt $artifactStamp
}

function Install-WasmArtifacts {
    param([Parameter(Mandatory = $true)]$State)
    if (-not $State.BuildReady) { return $false }
    if (-not (Test-Path $State.ServeDir)) {
        New-Item -ItemType Directory -Path $State.ServeDir -Force | Out-Null
    }
    Copy-Item $State.Js -Destination $State.ServeJs -Force
    Copy-Item $State.Bg -Destination $State.ServeBg -Force
    return $true
}

function Build-WasmCrate {
    param(
        [Parameter(Mandatory = $true)][string]$Workspace,
        [Parameter(Mandatory = $true)][string]$Package,
        [Parameter(Mandatory = $true)][string]$ArtifactName,
        [Parameter(Mandatory = $true)][string]$BindgenVersion,
        [Parameter(Mandatory = $true)][string]$ToolRoot,
        [Parameter(Mandatory = $true)][string]$ServeDir,
        [string[]]$WatchPaths = @(),
        [switch]$ForceBuild
    )
    $buildDir = Join-Path $Workspace "target\wasm32-unknown-unknown\debug"
    $state = Get-WasmArtifactState -ArtifactName $ArtifactName -BuildDir $buildDir -ServeDir $ServeDir
    $stale = Test-WasmArtifactStale -State $state -WatchPaths $WatchPaths
    $ready = $state.BuildReady -or $state.ServeReady

    if ($ready -and -not $stale -and -not $ForceBuild) {
        Write-Host "  [skip] $ArtifactName artifacts are current" -ForegroundColor Green
        if ($state.BuildReady) {
            Install-WasmArtifacts -State $state | Out-Null
            $state = Get-WasmArtifactState -ArtifactName $ArtifactName -BuildDir $buildDir -ServeDir $ServeDir
        }
        return $state
    }

    if ($ready -and -not $ForceBuild) {
        Write-Host "  [stale] $ArtifactName sources changed, rebuilding" -ForegroundColor Yellow
    }

    $bindgen = Get-WasmBindgenExe -Version $BindgenVersion -ToolRoot $ToolRoot

    Push-Location $Workspace
    cargo build --target wasm32-unknown-unknown -p $Package
    $buildExit = $LASTEXITCODE
    Pop-Location
    if ($buildExit -ne 0) { throw "cargo build failed for $Package" }

    if (-not (Test-Path $state.Raw)) {
        throw "cargo build did not produce $Package artifact $($state.Raw)"
    }

    & $bindgen $state.Raw --out-dir $buildDir --target web
    if ($LASTEXITCODE -ne 0) { throw "wasm-bindgen failed for $ArtifactName" }

    $state = Get-WasmArtifactState -ArtifactName $ArtifactName -BuildDir $buildDir -ServeDir $ServeDir
    if (-not $state.BuildReady) {
        throw "wasm-bindgen did not produce the expected artifacts for $ArtifactName"
    }
    Install-WasmArtifacts -State $state | Out-Null
    $state = Get-WasmArtifactState -ArtifactName $ArtifactName -BuildDir $buildDir -ServeDir $ServeDir
    Write-Host "  [built] $ArtifactName" -ForegroundColor Green
    return $state
}

function Test-WasmServerHealthy {
    param([Parameter(Mandatory = $true)][int]$Port)
    try {
        $response = Invoke-WebRequest -Uri "http://localhost:$Port/browser_test.html" -UseBasicParsing -TimeoutSec 3
        return ($response.StatusCode -eq 200)
    }
    catch {
        return $false
    }
}

function Start-WasmHttpServer {
    param(
        [Parameter(Mandatory = $true)][string]$Directory,
        [Parameter(Mandatory = $true)][int]$Port
    )
    $existing = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    if ($existing) {
        if (Test-WasmServerHealthy -Port $Port) {
            Write-Host "  [reuse] port $Port already serves a proof page" -ForegroundColor Green
            return $null
        }
        throw "port $Port is already in use by another process; stop it before serving the proof page"
    }
    $process = Start-Process python -ArgumentList "-m", "http.server", "$Port", "--directory", $Directory -PassThru -WindowStyle Hidden
    Start-Sleep -Milliseconds 800
    return $process
}

function Stop-WasmHttpServer {
    param($Process)
    if ($null -eq $Process) { return }
    try { Stop-Process -Id $Process.Id -Force -ErrorAction SilentlyContinue } catch { }
}
