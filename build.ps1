# Build Diktovka.exe (needs Python 3.12 x64):
#   powershell -ExecutionPolicy Bypass -File build.ps1
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$py = 'venv\Scripts\python.exe'
if (-not (Test-Path $py)) { python -m venv venv; if ($LASTEXITCODE) { exit 1 } }
& $py -m pip install -q -r requirements.txt pyinstaller; if ($LASTEXITCODE) { exit 1 }
& $py -m PyInstaller --noconfirm --windowed --onedir --name Diktovka --icon "$PSScriptRoot\src\icon.ico" `
  --distpath dist --workpath build --specpath build --collect-all sherpa_onnx --collect-all sounddevice `
  --hidden-import pystray._win32 --exclude-module faster_whisper --exclude-module ctranslate2 src\diktovka.py
if ($LASTEXITCODE) { exit 1 }
& $py get_model.py dist\Diktovka; if ($LASTEXITCODE) { exit 1 }
Copy-Item LICENSE, THIRD_PARTY.md, licenses dist\Diktovka -Recurse -Force
Write-Host 'Done: dist\Diktovka\Diktovka.exe'
