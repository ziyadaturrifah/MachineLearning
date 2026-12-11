# Menjalankan aplikasi dokter + tunnel HTTPS supaya bisa dibuka dari HP.
# Pakai:  .\jalankan_demo.ps1            (Ctrl+C untuk berhenti)
# Butuh: venv di ..\.venv, model di models\, tools\cloudflared.exe
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
$cf = Join-Path $PSScriptRoot "tools\cloudflared.exe"
$port = 8503
if (-not (Test-Path $py)) { throw "venv tidak ditemukan di $py" }
if (-not (Test-Path $cf)) { throw "tools\cloudflared.exe belum ada (lihat docs/hari-h-checklist.md)" }

# Kode undangan: orang asing tidak bisa daftar tanpa kode ini.
if (-not $env:DERMA_INVITE_CODE) { $env:DERMA_INVITE_CODE = "derma-" + (Get-Random -Minimum 1000 -Maximum 9999) }

& $py -m app.manage demo-user | Out-Null
$server = Start-Process -FilePath $py -PassThru -WindowStyle Hidden -ArgumentList @(
  "-m","streamlit","run","app_dokter.py","--server.headless","true","--server.port","$port",
  "--server.address","127.0.0.1","--browser.gatherUsageStats","false")
Write-Host "Menyalakan aplikasi (muat model beberapa detik)..."
for ($i = 0; $i -lt 60; $i++) {
  try { Invoke-WebRequest "http://127.0.0.1:$port/_stcore/health" -UseBasicParsing -TimeoutSec 2 | Out-Null; break } catch { Start-Sleep 1 }
}
Write-Host ""
Write-Host "Kode undangan pendaftaran : $env:DERMA_INVITE_CODE"
Write-Host "Akun demo                 : lihat instance\demo_login.txt"
Write-Host "Cari baris https://....trycloudflare.com di bawah ini, itu link untuk HP. Ctrl+C untuk berhenti."
Write-Host ""
try { & $cf tunnel --url "http://127.0.0.1:$port" --no-autoupdate }
finally { if ($server -and -not $server.HasExited) { Stop-Process -Id $server.Id -Force }; Write-Host "Server dihentikan." }
