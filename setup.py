from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    ext_modules=[CUDAExtension(
        "g1fk._C",
        ["csrc/bindings.cpp", "csrc/flight.cu", "csrc/policy.cu", "csrc/observation.cu",
         "csrc/reward.cu"],
        include_dirs=["csrc"],
        extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3", "-gencode=arch=compute_75,code=sm_75"]},
    )],
    cmdclass={"build_ext": BuildExtension},
)
