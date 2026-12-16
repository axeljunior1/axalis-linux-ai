$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$wifi=Get-NetIPAddress -AddressFamily IPv4 -InterfaceAlias 'Wi-Fi' -ErrorAction SilentlyContinue | Where-Object {$_.AddressState -eq 'Preferred' -and $_.IPAddress -match '^(192\.168\.|10\.|172\.(1[6-9]|2\d|3[01])\.)'} | Select-Object -First 1
$params=@('-m','scripts.serve_ui')
if($wifi){$params+=@('--wifi',$wifi.IPAddress,'--prefix',$wifi.PrefixLength)}
$dir=Join-Path $PSScriptRoot '.axalis-local'
New-Item -ItemType Directory -Force $dir | Out-Null
if(Test-Path "$dir/server.pid"){
    $old=Get-CimInstance Win32_Process -Filter "ProcessId=$(Get-Content "$dir/server.pid")"
    if($old -and $old.CommandLine -match 'scripts\.serve_ui'){Write-Output 'AXALIS http://127.0.0.1:8765/';return}
}
$p=Start-Process -FilePath "$PSScriptRoot\.venv\Scripts\python.exe" -WorkingDirectory $PSScriptRoot -ArgumentList $params -WindowStyle Hidden -PassThru -RedirectStandardError "$dir/error.log" -RedirectStandardOutput "$dir/server.log"
Set-Content "$dir/server.pid" -Value $p.Id
for($i=0;$i -lt 60;$i++){
    if($p.HasExited){Get-Content "$dir/error.log";throw 'Erreur du serveur'}
    try{ $s=Invoke-RestMethod 'http://127.0.0.1:8765/status' -TimeoutSec 2; if($s.local){Write-Output "AXALIS http://127.0.0.1:8765/ Wi-Fi $($wifi.IPAddress)";return} }catch{}
    Start-Sleep -Milliseconds 500
}
throw 'Demarrage trop long, consulter .axalis-local/error.log'
