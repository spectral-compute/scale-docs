---
description: "Build a CUDA or HIP project for AMD or NVIDIA GPUs with SCALE: activate scaleenv, then run your usual build commands."
---

# Compile with SCALE

SCALE can compile CUDA or HIP programs for AMD or NVIDIA GPUs.

## Quickstart

1. Activate `scaleenv` for the GPU you want to build for. For example:

    === "AMD"
    
        ```
        # AMD example
        source /opt/scale/bin/scaleenv gfx1201
        ```
    
    === "NVIDIA"
    
        ```
        # NVIDIA example
        source /opt/scale/bin/scaleenv sm_89
        ```

2. Run the same build commands you run to build using ROCm or the NVIDIA CUDA Toolkit.
3. Run your program.

## Identifying GPU Target

If you don't know what target ID to use for your GPUs:

=== "AMD"

    ```bash
    # Print the target IDs
    amdgpu-arch

    # Print more thorough info about the AMD GPUs present.
    scaleinfo
    ```

    If the `scaleinfo` command is not found, ensure
    that `<SCALE install path>/bin` is in `PATH`.

=== "NVIDIA"

    ```bash
    # Just print the target IDs
    nvptx-arch

    # Print more thorough info about the NVIDIA GPUs present.
    nvidia-smi
    ```

## Possible Compilations

SCALE treats all input languages equally, matching vendor-toolchain semantics and API
behaviour and mapping them appropriately to the target device.

When building for AMD targets, SCALE's [runtime library](../library/overview.md) is used.

When building for NVIDIA targets, NVIDIA's libraries (from the CUDA toolkit) are used,
appropriately wrapped to match API behaviours from the source language.

In all cases, SCALE compiles your code, offering unique compiler optimisations and
diagnostics.

<div class="compilation-paths">
--8<-- "docs/manual/imgs/scale-paths.svg"
</div>


## How it works

`scaleenv` sets environment variables (such as `PATH`) to make buildsystems find
SCALE's compilers and libraries before the vendor ones. Since SCALE's tools provide
the same interface as the vendor-provided tools, and are laid out in the same
way in the filesystem, this "just works".

Instead of providing a "new way" to program the GPU, SCALE aims to precisely replicate
the behaviour of the vendor-provided toolchains, and feed them through our unified
compiler/runtime pipeline.

## Targeting multiple architectures

The example at the start of this page builds your program for a single GPU architecture.
This works with zero build script or code changes because it maps every CUDA/HIP
architecture to the one provided to `scaleenv`.

To do a multi-architecture build, you need to actually tell the compiler what you want.

1. Activate `scaleenv` using the name of a GPU vendor (`amdgpu` or `nv`) instead of
   a GPU architecture. This disables the architecture mapping behaviour, but still
   manipulates the environment so the "CUDA/HIP installation" found by build scripts
   is the one provided by SCALE.
2. Add build flags specifying the architectures you want to build for. SCALE's compilers
   (`nvcc`, `hipcc`, `clang++`) accept all combinations of GPU architecture and language
   mode, so your existing scripts can be extended directly.

## Moving beyond `scaleenv`

Once you're specifying your target architectures directly (see previous section), you
have the option to move away from `scaleenv` entirely. Your build system needs to
be made to do the following things:

- Use SCALE's compilers (eg by setting `CMAKE_CUDA_COMPILER` to point to SCALE's `nvcc`,
  if you're using `cmake`).
- Use SCALE's runtime library (when targeting AMD). This is achieved by telling your
  build system that the "CUDA/ROCm installation" is at `/opt/scale/targets/amdgpu`.

## Next Steps

Now you're up and running, you can explore ways SCALE can improve your software:

- [Use optimiser remarks to find performance problems](../compiler/optimisation-remarks.md)
- [AMD] [Profile with `scaleprof`](../library/profiling.md).
