[CmdletBinding()]
param(
    [ValidateSet("Global", "Workspace")]
    [string]$Scope = "Global",

    [string]$CdpUrl = "http://127.0.0.1:9222",

    [string]$BinaryPath = "",

    [string]$ModelsDir = "",

    [string]$GlobalConfigDir = (Join-Path $HOME ".gemini\config"),

    [string]$GlobalSkillDir = (Join-Path $HOME ".gemini\skills\h4-subframe-ui"),

    [string]$WorkspaceRoot = "",

    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = (Resolve-Path (Join-Path $ScriptDir "..")).Path

if ([string]::IsNullOrWhiteSpace($WorkspaceRoot)) {
    $WorkspaceRoot = $RepoRoot
}

$SourceSkillPath = Join-Path $RepoRoot "packaging\antigravity\SKILL.md"
if (-not (Test-Path -LiteralPath $SourceSkillPath)) {
    throw "Source SKILL.md not found at: $SourceSkillPath"
}

# Resolve h4-mcp.exe binary path
if ([string]::IsNullOrWhiteSpace($BinaryPath)) {
    $Candidates = @(
        "C:\cargo_target\h4-ui-fabric\release\h4-mcp.exe",
        (Join-Path $RepoRoot "target\release\h4-mcp.exe")
    )
    $Found = $Candidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    if ($Found) {
        $BinaryPath = (Resolve-Path -LiteralPath $Found).Path
    } else {
        $BinaryPath = $Candidates[0]
        Write-Warning "h4-mcp.exe not found on disk; defaulting to $BinaryPath (run 'cargo build --release -p h4_mcp' to build)."
    }
}

# Resolve models directory
if ([string]::IsNullOrWhiteSpace($ModelsDir)) {
    $ModelsDir = Join-Path $RepoRoot "models"
}

# Resolve target paths based on Scope
if ($Scope -eq "Global") {
    $TargetConfigPath = Join-Path $GlobalConfigDir "mcp_config.json"
    $TargetSkillPath = Join-Path $GlobalSkillDir "SKILL.md"
} else {
    $TargetConfigPath = Join-Path $WorkspaceRoot ".agents\mcp_config.json"
    $TargetSkillPath = Join-Path $WorkspaceRoot ".agents\skills\h4-subframe-ui\SKILL.md"
}

$BackupConfigPath = "$TargetConfigPath.bak"

$H4ServerEntry = [pscustomobject]@{
    command = $BinaryPath
    args    = @()
    env     = [pscustomobject]@{
        H4_MODELS_DIR = $ModelsDir
        H4_CDP_URL    = $CdpUrl
    }
}

# Load or initialize mcp_config.json
$ConfigExists = Test-Path -LiteralPath $TargetConfigPath
if ($ConfigExists) {
    $RawContent = Get-Content -LiteralPath $TargetConfigPath -Raw -Encoding UTF8
    if ([string]::IsNullOrWhiteSpace($RawContent)) {
        $ConfigObj = [pscustomobject]@{ mcpServers = [pscustomobject]@{} }
    } else {
        $ConfigObj = $RawContent | ConvertFrom-Json
        if ($null -eq $ConfigObj) {
            $ConfigObj = [pscustomobject]@{ mcpServers = [pscustomobject]@{} }
        } elseif ($null -eq $ConfigObj.PSObject.Properties["mcpServers"] -or $null -eq $ConfigObj.mcpServers) {
            $ConfigObj | Add-Member -MemberType NoteProperty -Name "mcpServers" -Value ([pscustomobject]@{}) -Force
        }
    }
} else {
    $ConfigObj = [pscustomobject]@{ mcpServers = [pscustomobject]@{} }
}

# Merge h4-subframe-ui while preserving all existing mcpServers keys
if ($null -ne $ConfigObj.mcpServers.PSObject.Properties["h4-subframe-ui"]) {
    $ConfigObj.mcpServers."h4-subframe-ui" = $H4ServerEntry
} else {
    $ConfigObj.mcpServers | Add-Member -MemberType NoteProperty -Name "h4-subframe-ui" -Value $H4ServerEntry
}

$EntryJson = ([pscustomobject]@{ "h4-subframe-ui" = $H4ServerEntry } | ConvertTo-Json -Depth 10)
$FullConfigJson = ($ConfigObj | ConvertTo-Json -Depth 10)

if ($DryRun) {
    Write-Output "[DryRun] Scope: $Scope"
    Write-Output "[DryRun] Target MCP config: $TargetConfigPath"
    if ($ConfigExists) {
        Write-Output "[DryRun] Backup plan: copy existing '$TargetConfigPath' -> '$BackupConfigPath'"
    } else {
        Write-Output "[DryRun] Backup plan: none (target mcp_config.json does not exist yet)"
    }
    Write-Output "[DryRun] Target SKILL.md: $TargetSkillPath (from $SourceSkillPath)"
    Write-Output "[DryRun] Resulting h4-subframe-ui config block:"
    Write-Output $EntryJson
    exit 0
}

# Ensure parent directories exist
$ConfigParent = Split-Path -Parent $TargetConfigPath
if (-not (Test-Path -LiteralPath $ConfigParent)) {
    New-Item -ItemType Directory -Path $ConfigParent -Force | Out-Null
}

$SkillParent = Split-Path -Parent $TargetSkillPath
if (-not (Test-Path -LiteralPath $SkillParent)) {
    New-Item -ItemType Directory -Path $SkillParent -Force | Out-Null
}

# Create .bak backup before modifying existing mcp_config.json
if ($ConfigExists) {
    Copy-Item -LiteralPath $TargetConfigPath -Destination $BackupConfigPath -Force
}

# Write UTF-8 without BOM
$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllText($TargetConfigPath, ($FullConfigJson + "`n"), $Utf8NoBom)

# Install SKILL.md
Copy-Item -LiteralPath $SourceSkillPath -Destination $TargetSkillPath -Force

Write-Output "Installed h4-subframe-ui ($Scope):"
Write-Output "  MCP config : $TargetConfigPath"
if ($ConfigExists) {
    Write-Output "  Backup     : $BackupConfigPath"
}
Write-Output "  Skill      : $TargetSkillPath"
