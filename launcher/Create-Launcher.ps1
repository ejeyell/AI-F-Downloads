$ErrorActionPreference = 'Stop'

$projectFolder = Split-Path -Parent $PSScriptRoot
$pythonWindowed = Join-Path $projectFolder '.venv\Scripts\pythonw.exe'
$entryPoint = Join-Path $projectFolder 'main.py'
$iconPath = Join-Path $PSScriptRoot 'AI Face Camera.ico'
$shortcutPath = Join-Path $projectFolder 'AI Face Camera.lnk'

foreach ($requiredFile in @($pythonWindowed, $entryPoint, $iconPath)) {
    if (-not (Test-Path -LiteralPath $requiredFile -PathType Leaf)) {
        throw "Missing required file: $requiredFile. Follow the setup in README.md."
    }
}

$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut($shortcutPath)
$shortcut.TargetPath = $pythonWindowed
$shortcut.Arguments = '"' + $entryPoint + '"'
$shortcut.WorkingDirectory = $projectFolder
$shortcut.IconLocation = "$iconPath,0"
$shortcut.Description = 'Open AI Face Camera'
$shortcut.Save()

Write-Output "Created $shortcutPath"
