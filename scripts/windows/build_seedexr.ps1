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
# Not "Stop": Windows PowerShell 5.1 turns a native tool's stderr line (a CMake
# warning) into a terminating error. Each native step checks $LASTEXITCODE.
$ErrorActionPreference = "Continue"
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
# Name the toolkit outright: an older nvcc earlier on PATH (12.5 here) wins
# otherwise, and it cannot build architecture 120.
$env:PATH = "$Cuda\bin;$env:PATH"
$env:CUDA_PATH = $Cuda

# ONNX Runtime: COLMAP fetches github.com/microsoft/onnxruntime release zips,
# but that repository answered 404 on 2026-12-02. Microsoft's NuGet package of
# the same version carries the same CPU DLLs and headers; it is laid out the way
# COLMAP's FetchContent expects (include/, lib/) and pinned by SHA-256. CPU only,
# as GSplata ships no ONNX CUDA provider (PR7-PLAN D6).
$ortVersion = "1.30.0"
$ortSha = "30df119bd9164eaa187666d93147448fdd4a9a1a3caf83f1505daf7af2d1c5d2"
$ort = Join-Path $Root "onnxruntime-win-x64-$ortVersion"
if (!(Test-Path "$ort\lib\onnxruntime.dll")) {
    Step "onnxruntime $ortVersion from NuGet"
    $dl = Join-Path $Root "downloads"
    New-Item -ItemType Directory -Force $dl | Out-Null
    $nupkg = Join-Path $dl "microsoft.ml.onnxruntime.$ortVersion.nupkg"
    if (!(Test-Path $nupkg)) {
        Invoke-WebRequest -UseBasicParsing -OutFile $nupkg `
            "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/$ortVersion/microsoft.ml.onnxruntime.$ortVersion.nupkg"
    }
    $got = (Get-FileHash -Algorithm SHA256 $nupkg).Hash.ToLower()
    if ($got -ne $ortSha) { throw "onnxruntime package hash $got, expected $ortSha" }
    $x = Join-Path $dl "ort-extract"
    if (Test-Path $x) { Remove-Item -Recurse -Force $x }
    New-Item -ItemType Directory -Force $x, "$ort\include", "$ort\lib" | Out-Null
    tar -xf $nupkg -C $x "runtimes/win-x64/native" "build/native/include"
    if ($LASTEXITCODE) { throw "could not unpack $nupkg" }
    Copy-Item "$x\build\native\include\*" "$ort\include"
    Copy-Item "$x\runtimes\win-x64\native\*" "$ort\lib"
}

Step "configure"
cmake -S $src -B $build -GNinja -DCMAKE_BUILD_TYPE=Release `
    "-DCMAKE_TOOLCHAIN_FILE=$vcpkg\scripts\buildsystems\vcpkg.cmake" `
    -DVCPKG_TARGET_TRIPLET=x64-windows-release -DVCPKG_USE_LEGACY_APPLOCAL=ON `
    "-DVCPKG_INSTALL_OPTIONS=--clean-buildtrees-after-build;--clean-packages-after-build" `
    -DCOLMAP_HASH_MAP_BACKEND=BOOST "-DFETCHCONTENT_SOURCE_DIR_ONNXRUNTIME=$ort" `
    -DCUDA_ENABLED=ON "-DCUDAToolkit_ROOT=$Cuda" "-DCMAKE_CUDA_COMPILER=$Cuda\bin\nvcc.exe" `
    "-DCMAKE_CUDA_ARCHITECTURES=75;80;86;89;120" -DCASPAR_ENABLED=ON `
    -DGUI_ENABLED=OFF -DCGAL_ENABLED=OFF -DLSD_ENABLED=OFF -DMVS_ENABLED=OFF -DTESTS_ENABLED=OFF `
    "-DCMAKE_INSTALL_PREFIX=$install"
if ($LASTEXITCODE) { throw "configure failed ($LASTEXITCODE)" }

Step "build"
# No `install` target: with CUDA on, it insists on the ONNX CUDA provider, which
# the CPU package does not have and GSplata does not ship (PR7-PLAN D6). The
# package step copies what `install` would put in bin: colmap.exe and the two
# ONNX Runtime DLLs.
ninja -C $build -j $Jobs colmap_main
if ($LASTEXITCODE) { throw "build failed ($LASTEXITCODE)" }

Step "package"
if (Test-Path $package) { Remove-Item -Recurse -Force $package }
New-Item -ItemType Directory -Force $package | Out-Null
Copy-Item "$build\src\colmap\exe\colmap.exe" $package
Copy-Item "$build\vcpkg_installed\x64-windows-release\bin\*.dll" $package
Copy-Item "$ort\lib\onnxruntime.dll", "$ort\lib\onnxruntime_providers_shared.dll" $package
Copy-Item "$Cuda\bin\cudart64_12.dll" $package
# The Visual C++ runtime, app-local (Microsoft's redistributable files), so the
# folder starts on a PC that never installed vc_redist. Exactly the six DLLs the
# exe and the vcpkg DLLs import (PR7-PLAN B2).
$redist = Join-Path $env:VCToolsRedistDir "x64"
foreach ($d in "msvcp140", "msvcp140_1", "msvcp140_2", "vcruntime140", "vcruntime140_1") {
    Copy-Item "$redist\Microsoft.VC143.CRT\$d.dll" $package
}
Copy-Item "$redist\Microsoft.VC143.OpenMP\vcomp140.dll" $package
# Licence texts of everything in the folder or compiled into colmap.exe:
# COLMAP, SiftGPU (non-commercial terms), every vcpkg port, ONNX Runtime and
# the CUDA EULA that allows redistributing cudart.
$lic = Join-Path $package "licenses"
New-Item -ItemType Directory -Force $lic | Out-Null
Copy-Item "$src\COPYING.txt" "$lic\COLMAP.txt"
Copy-Item "$src\src\thirdparty\SiftGPU\LICENSE" "$lic\SiftGPU.txt"
Get-ChildItem "$build\vcpkg_installed\x64-windows-release\share" -Directory | ForEach-Object {
    $c = Join-Path $_.FullName "copyright"
    if (Test-Path $c) { Copy-Item $c "$lic\$($_.Name).txt" }
}
tar -xf "$Root\downloads\microsoft.ml.onnxruntime.$ortVersion.nupkg" -C $lic LICENSE ThirdPartyNotices.txt
if ($LASTEXITCODE) { throw "could not unpack the ONNX Runtime licence" }
Move-Item -Force "$lic\LICENSE" "$lic\onnxruntime.txt"
Move-Item -Force "$lic\ThirdPartyNotices.txt" "$lic\onnxruntime-ThirdPartyNotices.txt"
Copy-Item "$Cuda\LICENSE" "$lic\CUDA.txt"
Set-Content -Encoding ascii "$lic\Microsoft-VC-runtime.txt" @(
    "msvcp140.dll, msvcp140_1.dll, msvcp140_2.dll, vcruntime140.dll, vcruntime140_1.dll and vcomp140.dll",
    "are Microsoft Visual C++ redistributable files from Visual Studio 2022 ($(Split-Path -Leaf $env:VCToolsRedistDir)),",
    "shipped under the Distributable Code terms of the Visual Studio licence:",
    "https://visualstudio.microsoft.com/license-terms/ and",
    "https://learn.microsoft.com/cpp/windows/redistributing-visual-cpp-files")
$size = (Get-ChildItem $package -Recurse | Measure-Object Length -Sum).Sum / 1MB
Step ("done: {0} files, {1:N0} MB in {2}" -f (Get-ChildItem $package).Count, $size, $package)
