# Headless tests for the wb Neovim plugin.
param([string]$Nvim)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '../../..')).Path
if (-not $Nvim) {
    $portable = Join-Path $env:LOCALAPPDATA 'nvim-portable/nvim-win64/bin/nvim.exe'
    $Nvim = 'nvim.exe'
    if (Test-Path -LiteralPath $portable -PathType Leaf) { $Nvim = $portable }
}
$Nvim = (Get-Command $Nvim -CommandType Application).Source
$previousWb = $env:WB_CMD
Push-Location (Join-Path $PSScriptRoot '..')
try {
    if (-not $env:WB_CMD) {
        $venvWb = Join-Path $root '.venv/Scripts/wb.exe'
        $env:WB_CMD = 'wb.exe'
        if (Test-Path -LiteralPath $venvWb -PathType Leaf) { $env:WB_CMD = $venvWb }
    }
    & $Nvim --headless --noplugin -i NONE -u tests/minimal_init.lua -c "lua require('wb_test').run()"
    $exitCode = $LASTEXITCODE
} finally {
    Pop-Location
    $env:WB_CMD = $previousWb
}
exit $exitCode
