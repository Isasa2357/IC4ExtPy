"""Configure IC4ExtPy with: uv run --no-project --python 3.12 setup_env.py."""

import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
TORCH_SETUP_SOURCE = (
    "git+https://github.com/Isasa2357/uv-torch-setup.git"
    "@815101a962415c58840228804881b18ba699533c"
)

VERIFY_ENVIRONMENT = """
from importlib.metadata import version

import imagingcontrol4
import torch

if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot access an NVIDIA CUDA device.")
values = torch.arange(4, device="cuda")
if (values * 2).tolist() != [0, 2, 4, 6]:
    raise SystemExit("The PyTorch CUDA calculation returned an unexpected result.")
print(f"PyTorch {torch.__version__} (CUDA {torch.version.cuda})")
print(f"GPU: {torch.cuda.get_device_name()}")
print(f"imagingcontrol4 {version('imagingcontrol4')}")
"""


def configure_cuda_kernel_dependencies(backend, uv, options):
    version = backend.removeprefix("cu")
    if not version.isdigit():
        raise SystemExit(f"Cannot determine the CUDA version from {backend}.")
    major, minor = divmod(int(version), 10)
    if major not in (12, 13):
        raise SystemExit(f"IC4ExtPy requires a CUDA 12 or CUDA 13 PyTorch backend, found {backend}.")

    suffix = "-cu12" if major == 12 else ""
    runtime = f"nvidia-cuda-runtime{suffix}"
    nvrtc = f"nvidia-cuda-nvrtc{suffix}"
    expected = {
        f"cupy-cuda{major}x>=14.2,<15",
        f"{runtime}=={major}.{minor}.*",
        f"{nvrtc}=={major}.{minor}.*",
    }
    manifest = tomllib.loads((PROJECT_DIR / "pyproject.toml").read_text(encoding="utf-8"))
    installed = {
        dependency for dependency in manifest["project"]["dependencies"]
        if dependency.startswith(("cupy-cuda", "nvidia-cuda-runtime", "nvidia-cuda-nvrtc"))
    }
    if installed == expected:
        return

    # Changing just the build of a package overwrites the previous constraint.
    # Remove the old package names when switching between the CUDA major versions.
    def project_name(requirement):
        return requirement.split(">", 1)[0].split("=", 1)[0]

    obsolete = {project_name(item) for item in installed} - {project_name(item) for item in expected}
    if obsolete:
        subprocess.run([uv, "remove", "--no-sync", *sorted(obsolete)], **options)
    subprocess.run([uv, "add", "--no-sync", *sorted(expected)], **options)


def main():
    uv = shutil.which("uv")
    if uv is None:
        raise SystemExit("uv is required on PATH.")

    env = os.environ.copy()
    for name in ("UV_PROJECT", "UV_WORKING_DIR", "VIRTUAL_ENV"):
        env.pop(name, None)
    options = {"cwd": PROJECT_DIR, "env": env, "check": True}
    torch_setup = [uv, "tool", "run", "--from", TORCH_SETUP_SOURCE, "uv-torch-setup"]

    if not (PROJECT_DIR / "uv.lock").is_file():
        subprocess.run([uv, "lock"], **options)

    detection = subprocess.run(
        [*torch_setup, "detect"], stdout=subprocess.PIPE, text=True, **options
    ).stdout
    backend = next(
        (line.removeprefix("backend=") for line in detection.splitlines()
         if line.startswith("backend=")),
        "",
    )
    if not backend.startswith("cu"):
        raise SystemExit(
            f"uv-torch-setup selected {backend or 'no backend'}. "
            "IC4ExtPy requires an NVIDIA CUDA backend."
        )

    print(detection.strip(), flush=True)
    configure_cuda_kernel_dependencies(backend, uv, options)
    subprocess.run([*torch_setup, "install", "--torch-backend", backend], **options)
    subprocess.run([uv, "run", "--locked", "python", "-c", VERIFY_ENVIRONMENT], **options)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(f"Environment setup failed (uv exit code {error.returncode}).")
