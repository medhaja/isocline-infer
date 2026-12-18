
import os
import sys
import runpy
import subprocess
from pathlib import Path

# --------------------------------------------------
# MSVC configuration
# --------------------------------------------------

MSVC = Path(
    r"C:\Program Files\Microsoft Visual Studio"
    r"\18\Community\VC\Tools\MSVC\14.44.35207"
)

MSVC_BIN = MSVC / "bin" / "HostX64" / "x64"

CL_EXE = MSVC_BIN / "cl.exe"
LINK_EXE = MSVC_BIN / "link.exe"

SDK = Path(r"C:\Program Files (x86)\Windows Kits\10")
SDK_VERSION = "10.0.28000.0"

CUDA = Path(
    r"C:\Program Files\NVIDIA GPU Computing Toolkit"
    r"\CUDA\v12.9"
)

# --------------------------------------------------
# Validate toolchain
# --------------------------------------------------

for executable in (CL_EXE, LINK_EXE):
    if not executable.is_file():
        raise FileNotFoundError(executable)

def prepend_env(name, paths):
    values = [str(path) for path in paths]
    existing = os.environ.get(name, "")

    if existing:
        values.append(existing)

    os.environ[name] = os.pathsep.join(values)

prepend_env("PATH", [
    MSVC_BIN,
    SDK / "bin" / SDK_VERSION / "x64",
    CUDA / "bin",
])

prepend_env("INCLUDE", [
    MSVC / "include",
    SDK / "Include" / SDK_VERSION / "ucrt",
    SDK / "Include" / SDK_VERSION / "um",
    SDK / "Include" / SDK_VERSION / "shared",
])

prepend_env("LIB", [
    MSVC / "lib" / "x64",
    SDK / "Lib" / SDK_VERSION / "ucrt" / "x64",
    SDK / "Lib" / SDK_VERSION / "um" / "x64",
])

prepend_env("LIBPATH", [
    MSVC / "lib" / "x64",
])

os.environ["VCToolsInstallDir"] = str(MSVC)
os.environ["VCToolsVersion"] = MSVC.name
os.environ["WindowsSdkDir"] = str(SDK)
os.environ["WindowsSDKVersion"] = SDK_VERSION
os.environ["DISTUTILS_USE_SDK"] = "1"
os.environ["CUDA_HOME"] = str(CUDA)
os.environ["CC"] = "cl"
os.environ["CXX"] = "cl"
os.environ["TORCH_CUDA_ARCH_LIST"] = "8.6"
os.environ["MAX_JOBS"] = "2"

# --------------------------------------------------
# PyTorch Windows compiler discovery workaround
# --------------------------------------------------

import torch.utils.cpp_extension as cpp_extension


class CompilerDiscoveryProxy:

    def __getattr__(self, name):
        return getattr(subprocess, name)

    def check_output(self, args, *pos, **kwargs):

        if isinstance(args, (list, tuple)):
            command = [
                str(arg).lower() for arg in args
            ]

            if command == ["where", "cl"]:
                print(
                    f"[MSVC] Compiler discovery: {CL_EXE}",
                    flush=True,
                )

                return (
                    str(CL_EXE) + "\r\n"
                ).encode("utf-8")

        return subprocess.check_output(
            args, *pos, **kwargs
        )


cpp_extension.subprocess = CompilerDiscoveryProxy()

print(f"[MSVC] Compiler: {CL_EXE}", flush=True)
print(f"[MSVC] Linker:   {LINK_EXE}", flush=True)

# --------------------------------------------------
# Preload-only diagnostic mode
# --------------------------------------------------

if "--preload-only" in sys.argv:

    from isocline_infer.kernels.preload import (
        preload_cuda_extensions,
    )

    preload_cuda_extensions()

    print(
        "[MSVC] Native extension preload successful",
        flush=True,
    )

    sys.exit(0)

# --------------------------------------------------
# Launch Isocline Infer
# --------------------------------------------------

server = Path(__file__).resolve().with_name(
    "run_server.py"
)

runpy.run_path(
    str(server),
    run_name="__main__",
)
