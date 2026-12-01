# Builds the SeedeXR Windows COLMAP used by GSplata (one CUDA build that also
# runs on PCs without an NVIDIA GPU). Recipe: gsplata docs/windows-port/PR7-PLAN.md
# section 2. Run from any PowerShell:
#   scripts/windows/build_seedexr.ps1 [-Root C:\b] [-Jobs 4]
# Needs Visual Studio 2022 (C++), CUDA toolkit 12.8 and a vcpkg clone at
# <Root>\vcpkg (bootstrapped). The source must sit at a path without spaces.
param(
    [string]$Root = "C:\b",
    [int]$Jobs = 4,
    [string]$Cuda = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
)
$ErrorActionPreference = "Stop"
$src = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$build = Join-Path $Root "build"
$install = Join-Path $Root "install"
$package = Join-Path $Root "package\colmap"
$vcpkg = Join-Path $Root "vcpkg"

function Step($name) {
    $c = (Get-PSDrive C).Free / 1GB
    $m = (Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB
    Write-Host ("[{0:HH:mm:ss}] {1} (C: {2:N1} GB free, commit {3:N1} GB free)" -f (Get-Date), $name, $c, $m)
    if ($c -lt 20) { throw "C: has under 20 GB free; stopping (PR7-PLAN section 2)." }
}

& (Join-Path $src "scripts\shell\enter_vs_dev_shell.ps1") | Out-Null
$env:VCPKG_ROOT = $vcpkg
$env:VCPKG_MAX_CONCURRENCY = "$Jobs"
$env:VCPKG_DISABLE_METRICS = "1"

Step "configure"
cmake -S $src -B $build -GNinja -DCMAKE_BUILD_TYPE=Release `
    "-DCMAKE_TOOLCHAIN_FILE=$vcpkg\scripts\buildsystems\vcpkg.cmake" `
    -DVCPKG_TARGET_TRIPLET=x64-windows-release -DVCPKG_USE_LEGACY_APPLOCAL=ON `
    "-DVCPKG_INSTALL_OPTIONS=--clean-buildtrees-after-build;--clean-packages-after-build" `
    -DCOLMAP_HASH_MAP_BACKEND=BOOST `
    -DCUDA_ENABLED=ON "-DCUDAToolkit_ROOT=$Cuda" `
    "-DCMAKE_CUDA_ARCHITECTURES=75;80;86;89;120" -DCASPAR_ENABLED=ON `
    -DGUI_ENABLED=OFF -DCGAL_ENABLED=OFF -DLSD_ENABLED=OFF -DMVS_ENABLED=OFF -DTESTS_ENABLED=OFF `
    "-DCMAKE_INSTALL_PREFIX=$install"
if ($LASTEXITCODE) { throw "configure failed ($LASTEXITCODE)" }

Step "build"
ninja -C $build -j $Jobs install
if ($LASTEXITCODE) { throw "build failed ($LASTEXITCODE)" }

Step "package"
if (Test-Path $package) { Remove-Item -Recurse -Force $package }
New-Item -ItemType Directory -Force $package | Out-Null
Copy-Item "$install\bin\*" $package
Copy-Item "$build\vcpkg_installed\x64-windows-release\bin\*.dll" $package -Force
Copy-Item "$Cuda\bin\cudart64_12.dll" $package
# The ONNX CUDA provider (337 MB) needs cuDNN, which is not shipped (PR7-PLAN D6).
Remove-Item -ErrorAction SilentlyContinue "$package\onnxruntime_providers_cuda.dll"
$size = (Get-ChildItem $package -Recurse | Measure-Object Length -Sum).Sum / 1MB
Step ("done: {0} files, {1:N0} MB in {2}" -f (Get-ChildItem $package).Count, $size, $package)
