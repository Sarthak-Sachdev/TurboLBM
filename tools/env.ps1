$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vsRoot = $null
if (Test-Path $vswhere) {
    $full = 'Microsoft.VisualStudio.Product.Enterprise', 'Microsoft.VisualStudio.Product.Professional', 'Microsoft.VisualStudio.Product.Community'
    $vsRoot = & $vswhere -latest -products $full -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vsRoot) {
        $vsRoot = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    }
}
if (-not $vsRoot) {
    Write-Error 'Visual Studio with the "MSVC C++ x64/x86 build tools" component was not found (vswhere). Install Visual Studio 2022 with the Desktop development with C++ workload.'
    return
}
$userVcpkg = $env:VCPKG_ROOT
$vcvars = Join-Path $vsRoot 'VC\Auxiliary\Build\vcvars64.bat'
$lines = cmd /c "`"$vcvars`" >nul 2>&1 && set"
foreach ($l in $lines) {
    $i = $l.IndexOf('=')
    if ($i -gt 0) { Set-Item -Path ('Env:' + $l.Substring(0, $i)) -Value $l.Substring($i + 1) }
}
$env:VCPKG_ROOT = $userVcpkg
$cm = Join-Path $vsRoot 'Common7\IDE\CommonExtensions\Microsoft\CMake'
$llvm = 'C:\Program Files\LLVM\bin'
$extra = (Join-Path $cm 'CMake\bin') + ';' + (Join-Path $cm 'Ninja')
if (Test-Path $llvm) { $extra += ';' + $llvm }
$env:PATH = $extra + ';' + $env:PATH

if (-not $env:VCPKG_ROOT) {
    foreach ($c in @((Join-Path $env:USERPROFILE 'vcpkg'), (Join-Path $vsRoot 'VC\vcpkg'))) {
        if (Test-Path (Join-Path $c 'scripts\buildsystems\vcpkg.cmake')) { $env:VCPKG_ROOT = $c.Replace('\', '/'); break }
    }
    if (-not $env:VCPKG_ROOT) { Write-Warning 'VCPKG_ROOT is not set and no vcpkg was found; set VCPKG_ROOT to a vcpkg checkout.' }
}

if (-not $env:TURBOLBM_PYTHON_EXE -and (Get-Command py -ErrorAction SilentlyContinue)) {
    $pyExe = & py -3.13 -c "import sys; print(sys.executable)" 2>$null
    if ($LASTEXITCODE -eq 0 -and $pyExe) { $env:TURBOLBM_PYTHON_EXE = ($pyExe | Select-Object -First 1).Replace('\', '/') }
}
