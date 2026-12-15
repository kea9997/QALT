[CmdletBinding()]
param(
    [switch]$Build,
    [switch]$SkipVenv,
    [string]$Python = "python",
    [switch]$DeepSeek1214
)

$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    if (-not $SkipVenv) {
        if (-not (Test-Path -LiteralPath ".venv\Scripts\python.exe" -PathType Leaf)) {
            & $Python -m venv .venv
            if ($LASTEXITCODE) { throw "Cannot create .venv. Check Python 3.10+ and the venv module." }
        }
        $Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
    }
    & $Python -m pip install --quiet --upgrade pip
    if ($LASTEXITCODE) { throw "pip upgrade failed." }
    & $Python -m pip install -r requirements.txt
    if ($LASTEXITCODE) { throw "Runtime dependency installation failed." }

    if ($DeepSeek1214) {
        & $Python src\install_1214.py
        if ($LASTEXITCODE) { throw "1214 acceleration asset installation failed." }
    }
    $config = Join-Path $PSScriptRoot "qalt.json"
    if (-not (Test-Path -LiteralPath $config)) {
        $example = Join-Path $PSScriptRoot "qalt.example.json"
        if ($DeepSeek1214) {
            $cfg = Get-Content -LiteralPath $example -Raw -Encoding UTF8 | ConvertFrom-Json
            $cfg | Add-Member -NotePropertyName default_model -NotePropertyValue "deepseek-v4.1-flash-1214-iq2-xxs" -Force
            $json = $cfg | ConvertTo-Json -Depth 16
            $stream = [IO.File]::Open($config, [IO.FileMode]::CreateNew)
            try {
                $bytes = [Text.Encoding]::UTF8.GetBytes($json)
                $stream.Write($bytes, 0, $bytes.Length)
            } finally { $stream.Dispose() }
        } else {
            [IO.File]::Copy($example, $config, $false)
        }
    } elseif ($DeepSeek1214) {
        Write-Host "Kept qalt.json. Check default_model, eagle_path and expert_rank against the 1214 example."
    }
    if ($Build) {
        & .\build.cmd --universal
        if ($LASTEXITCODE) { throw "Build failed. Run .\qalt.cmd doctor from Developer PowerShell for VS." }
    }
    & .\qalt.cmd doctor
    if ($LASTEXITCODE) { throw "Could not run QALT doctor." }
    Write-Host "1. Set the model paths and default_model in qalt.json (see README.md)."
    Write-Host "2. Run .\qalt-tray.cmd and open http://127.0.0.1:8089/."
} finally {
    Pop-Location
}
