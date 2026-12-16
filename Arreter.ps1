$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$pidPath=Join-Path $PSScriptRoot '.axalis-local/server.pid'
if(!(Test-Path $pidPath)){Write-Output 'AXALIS est deja arrete.';return}
$idServeur=[int](Get-Content $pidPath)
$proc=Get-CimInstance Win32_Process -Filter "ProcessId=$idServeur"
if(!$proc){Write-Output 'Serveur inactif.';return}
if($proc.ExecutablePath -ne "$PSScriptRoot\.venv\Scripts\python.exe" -or $proc.CommandLine -notmatch 'scripts\.serve_ui'){throw 'Processus different, arret annule.'}
$children=Get-CimInstance Win32_Process -Filter "ParentProcessId=$idServeur"
foreach($child in $children){
 if($child.Name -eq 'python.exe' -and $child.CommandLine -match 'scripts\.serve_ui'){Stop-Process -Id $child.ProcessId}
}
if(Get-Process -Id $idServeur -ErrorAction SilentlyContinue){Stop-Process -Id $idServeur}
Write-Output 'AXALIS arrete.'
