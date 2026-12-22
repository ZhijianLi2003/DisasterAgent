"""Build the oflex kernel used by the shared v3noz architecture."""
import os
from pathlib import Path
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
SOURCE = ROOT / "csrc" / "selective_scan"
setup(
    name="selective-scan",
    version="0.0.2",
    description="ChangeMamba selective_scan_cuda_oflex",
    packages=[],
    ext_modules=[
        CUDAExtension(
            name="selective_scan_cuda_oflex",
            sources=[str(SOURCE / "cusoflex" / name) for name in (
                "selective_scan_oflex.cpp",
                "selective_scan_core_fwd.cu",
                "selective_scan_core_bwd.cu",
            )],
            include_dirs=[str(SOURCE)],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": [
                    "-O3", "-std=c++17",
                    "-U__CUDA_NO_HALF_OPERATORS__",
                    "-U__CUDA_NO_HALF_CONVERSIONS__",
                    "-U__CUDA_NO_BFLOAT16_OPERATORS__",
                    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                    "-U__CUDA_NO_BFLOAT162_OPERATORS__",
                    "-U__CUDA_NO_BFLOAT162_CONVERSIONS__",
                    "--expt-relaxed-constexpr", "--expt-extended-lambda",
                    "--use_fast_math", "--threads", "2",
                ],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
    python_requires=">=3.10",
    install_requires=["torch", "packaging", "ninja"],
)
