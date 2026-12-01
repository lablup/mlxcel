@echo off
rem Copyright 2026 Lablup Inc.
rem
rem Licensed under the Apache License, Version 2.0 (the "License");
rem you may not use this file except in compliance with the License.
rem You may obtain a copy of the License at
rem
rem     http://www.apache.org/licenses/LICENSE-2.0
rem
rem Unless required by applicable law or agreed to in writing, software
rem distributed under the License is distributed on an "AS IS" BASIS,
rem WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
rem See the License for the specific language governing permissions and
rem limitations under the License.
rem
rem Build mlxcel with the `rocm` feature on native Windows (x86_64-pc-windows-msvc).
rem Windows has no make, so this runs the steps of "Windows with AMD ROCm" in
rem docs/installation.md: load the x64 MSVC environment when cl.exe is not on
rem PATH, point ROCM_PATH at the SDK, set the HIP targets, run cargo, and
rem optionally stage the runtime bundle with the binaries.

setlocal EnableExtensions

rem Resolve the repository root before parsing: shift also shifts %0.
set "REPO_ROOT=%~dp0.."

set "ROCM_ARG="
set "ARCH_ARG="
set "TARGET_DIR_ARG="
set "JOBS="
set "PROFILE=release"
set "STAGE_DIR="

:parse
if "%~1"=="" goto parsed
if /i "%~1"=="-h" goto usage
if /i "%~1"=="--help" goto usage
if /i "%~1"=="--debug" (
    set "PROFILE=debug"
    shift
    goto parse
)
if /i "%~1"=="--rocm-path" goto opt_rocm
if /i "%~1"=="--arch" goto opt_arch
if /i "%~1"=="--target-dir" goto opt_target_dir
if /i "%~1"=="--jobs" goto opt_jobs
if /i "%~1"=="--stage" goto opt_stage
echo error: unknown option %1 1>&2
goto usage_error

:opt_rocm
if "%~2"=="" goto missing_value
set "ROCM_ARG=%~2"
shift & shift
goto parse

:opt_arch
if "%~2"=="" goto missing_value
set "ARCH_ARG=%~2"
shift & shift
goto parse

:opt_target_dir
if "%~2"=="" goto missing_value
set "TARGET_DIR_ARG=%~2"
shift & shift
goto parse

:opt_jobs
if "%~2"=="" goto missing_value
set "JOBS=%~2"
shift & shift
goto parse

:opt_stage
if "%~2"=="" goto missing_value
set "STAGE_DIR=%~f2"
shift & shift
goto parse

:missing_value
echo error: %1 needs a value 1>&2
goto usage_error

:parsed
pushd "%REPO_ROOT%"

rem SDK: --rocm-path, then ROCM_PATH, then HIP_PATH (build.rs reads HIP_PATH
rem only when ROCM_PATH is unset), then the documented C:\rocm\10.1.0.
if not "%ROCM_ARG%"=="" set "ROCM_PATH=%ROCM_ARG%"
if "%ROCM_PATH%"=="" if "%HIP_PATH%"=="" if exist "C:\rocm\10.1.0\bin\hipcc.exe" set "ROCM_PATH=C:\rocm\10.1.0"
set "SDK=%ROCM_PATH%"
set "SDK_SOURCE=ROCM_PATH"
if "%SDK%"=="" set "SDK=%HIP_PATH%"
if "%ROCM_PATH%"=="" set "SDK_SOURCE=HIP_PATH"
if "%SDK%"=="" (
    echo error: no ROCm SDK. Pass --rocm-path ^<dir^> or set ROCM_PATH to a ROCm 10.x SDK. 1>&2
    goto fail
)
if not exist "%SDK%\bin\hipcc.exe" (
    echo error: %SDK%\bin\hipcc.exe not found; %SDK_SOURCE% must name a ROCm 10.x SDK root. 1>&2
    goto fail
)

rem HIP targets. cmd splits arguments on commas and semicolons, so a list must
rem be quoted; both separators are accepted and passed on as semicolons.
if not "%ARCH_ARG%"=="" set "MLX_ROCM_ARCHITECTURES=%ARCH_ARG:,=;%"
if not "%STAGE_DIR%"=="" if "%MLX_ROCM_ARCHITECTURES%"=="" (
    echo error: --stage needs the HIP targets; pass --arch or set MLX_ROCM_ARCHITECTURES. 1>&2
    goto fail
)

if not "%TARGET_DIR_ARG%"=="" set "CARGO_TARGET_DIR=%TARGET_DIR_ARG%"

rem MSVC x64 environment (cl.exe, lib.exe, CMake, Ninja).
where cl.exe >nul 2>&1
if not errorlevel 1 goto msvc_ready
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (
    echo error: cl.exe is not on PATH and vswhere.exe was not found. Install Visual Studio 2022 or newer with "Desktop development with C++". 1>&2
    goto fail
)
set "VSINSTALL="
for /f "usebackq delims=" %%I in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSINSTALL=%%I"
if "%VSINSTALL%"=="" (
    echo error: no Visual Studio install with the x64 C++ tools. Add the "Desktop development with C++" workload. 1>&2
    goto fail
)
echo Loading MSVC environment from %VSINSTALL%
rem vcvars64.bat runs vswhere.exe by name and changes the current directory
rem unless VSCMD_START_DIR is set, so give it both.
set "PATH=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer;%PATH%"
set "VSCMD_START_DIR=%CD%"
call "%VSINSTALL%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 (
    echo error: vcvars64.bat failed. 1>&2
    goto fail
)
cd /d "%REPO_ROOT%"

:msvc_ready
if not "%VSCMD_ARG_TGT_ARCH%"=="" if /i not "%VSCMD_ARG_TGT_ARCH%"=="x64" (
    echo error: this prompt targets %VSCMD_ARG_TGT_ARCH%; use the x64 Native Tools prompt or a plain prompt. 1>&2
    goto fail
)

echo ROCm SDK:  %SDK% (%SDK_SOURCE%)
if "%MLX_ROCM_ARCHITECTURES%"=="" (
    echo HIP targets: detected with amdgpu-arch ^(needs the GPU; pass --arch to build without one^)
) else (
    echo HIP targets: %MLX_ROCM_ARCHITECTURES%
)
if not "%CARGO_TARGET_DIR%"=="" echo Target dir: %CARGO_TARGET_DIR%

set "CARGO_ARGS=build --features rocm"
if "%PROFILE%"=="release" set "CARGO_ARGS=%CARGO_ARGS% --release"
if not "%JOBS%"=="" set "CARGO_ARGS=%CARGO_ARGS% -j %JOBS%"
echo cargo %CARGO_ARGS%
cargo %CARGO_ARGS%
if errorlevel 1 (
    echo error: cargo build failed. If link.exe stopped with 0xC0000142 on a multi-target build, memory ran short; rerun with --jobs 2. 1>&2
    goto fail
)

if "%STAGE_DIR%"=="" goto done

set "OUT_DIR=%CARGO_TARGET_DIR%"
if "%OUT_DIR%"=="" set "OUT_DIR=%CD%\target"
set "OUT_DIR=%OUT_DIR%\%PROFILE%"

set "PYTHON=python"
where python >nul 2>&1
if errorlevel 1 set "PYTHON=py -3"

set "PKG_ARCH_FLAGS="
for %%A in (%MLX_ROCM_ARCHITECTURES%) do call set "PKG_ARCH_FLAGS=%%PKG_ARCH_FLAGS%% --arch %%A"

echo Staging runtime bundle in %STAGE_DIR%
%PYTHON% scripts\package_windows_rocm_runtime.py --rocm-path "%SDK%" %PKG_ARCH_FLAGS% --stage-dir "%STAGE_DIR%" --add-binary "%OUT_DIR%\mlxcel.exe" --add-binary "%OUT_DIR%\mlxcel-server.exe" --add-binary "%OUT_DIR%\libopenblas.dll"
if errorlevel 1 (
    echo error: packaging the runtime bundle failed. 1>&2
    goto fail
)

:done
popd
endlocal
exit /b 0

:fail
popd
endlocal
exit /b 1

:usage
echo Usage: scripts\build_windows_rocm.bat [options]
echo.
echo Builds mlxcel.exe and mlxcel-server.exe with --features rocm.
echo.
echo   --rocm-path ^<dir^>   ROCm 10.x SDK root. Default: ROCM_PATH, then HIP_PATH,
echo                       then C:\rocm\10.1.0 when it exists.
echo   --arch ^<list^>       HIP targets, for example gfx1151 or "gfx1100;gfx1151"
echo                       (quote a list). Default: MLX_ROCM_ARCHITECTURES, then
echo                       amdgpu-arch detection, which needs the GPU.
echo   --target-dir ^<dir^>  CARGO_TARGET_DIR. A short path such as C:\t avoids
echo                       path-length failures in CMake and hipcc.
echo   --jobs ^<n^>          cargo -j. Use 2 for a multi-target link on 32 GB of RAM.
echo   --debug             Debug profile instead of --release.
echo   --stage ^<dir^>       After the build, stage the runtime bundle and the
echo                       binaries into ^<dir^> (empty or absent) with
echo                       scripts\package_windows_rocm_runtime.py. Needs --arch.
echo   -h, --help          Show this help.
endlocal
exit /b 0

:usage_error
echo Run with --help for usage. 1>&2
endlocal
exit /b 2
