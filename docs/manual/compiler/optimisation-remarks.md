# Optimisation Remarks

Optimisation remarks are compiler messages that provide insight into optimiser
behaviour. They can tell you why/how certain code constructs optimised in
certain ways, and offer clues for how to improve them.

SCALE adds a number of GPU-specific optimiser remarks that complement those
offered by stock `clang`. All remarks (including those offered by upstream
`clang`) are available in all compiler modes (`nvcc`, `clang++`, `hipcc`).

## Quick start: `-fcuda-remarks`

`-fcuda-remarks` enables a curated set of remarks that are particularly
helpful for tuning CUDA device code:

| Remark                                                       | Targets     | Reports                                                   |
|--------------------------------------------------------------|-------------|-----------------------------------------------------------|
| [`kernel-resource-usage`](#kernel-resource-usage)            | AMD         | Registers, scratch, occupancy, spills and LDS per kernel  |
| [`prolog-epilog`](#prolog-epilog)                            | AMD         | Stack size of each function                               |
| [`stack-frame-layout`](#stack-frame-layout)                  | All         | What occupies each function's stack                       |
| [`empty-kernels`](#empty-kernels)                            | All         | Kernels that were optimised down to nothing               |
| [`amdgpu-uniform-load`](#amdgpu-uniform-load)                | AMD         | Uniform loads that could not use the scalar unit          |
| [`exchange-module-ir-extract`](#exchange-module-ir-extract)  | All         | Kernels the host code gave no launch information about    |

For example:

```
nvcc -O3 -fcuda-remarks -c kernels.cu
```

```
kernels.cu:8:1: remark: Function Name: _Z6stackyPVii [-Rpass-analysis=kernel-resource-usage]
kernels.cu:8:1: remark:     TotalSGPRs: 6 [-Rpass-analysis=kernel-resource-usage]
kernels.cu:8:1: remark:     VGPRs: 7 [-Rpass-analysis=kernel-resource-usage]
kernels.cu:8:1: remark:     ScratchSize [bytes/lane]: 272 [-Rpass-analysis=kernel-resource-usage]
kernels.cu:8:1: remark:     Dynamic Stack: False [-Rpass-analysis=kernel-resource-usage]
kernels.cu:8:1: remark:     Occupancy [waves/SIMD]: 16 [-Rpass-analysis=kernel-resource-usage]
kernels.cu:8:1: remark:     SGPRs Spill: 0 [-Rpass-analysis=kernel-resource-usage]
kernels.cu:8:1: remark:     VGPRs Spill: 0 [-Rpass-analysis=kernel-resource-usage]
kernels.cu:8:1: remark:     LDS Size [bytes/block]: 0 [-Rpass-analysis=kernel-resource-usage]
```

## Remark flags

Each remark belongs to a pass, and is one of three kinds:

- `-Rpass=<regex>`: an optimisation was performed.
- `-Rpass-missed=<regex>`: an optimisation was not performed.
- `-Rpass-analysis=<regex>`: information that explains an optimisation decision.

Like warnings, each remark message ends with the flag that enables it, such as
`[-Rpass-analysis=kernel-resource-usage]`.

Enabling debug information will improve the quality of remarks.

In a CUDA compilation, the remark flags apply to both host and device
compilation.

## Remarks provided by SCALE

### `kernel-resource-usage`

*`-Rpass-analysis=kernel-resource-usage`, AMD only.*

Reports the hardware resources used by each kernel:

| Field                     | Meaning                                                                    |
|---------------------------|----------------------------------------------------------------------------|
| `TotalSGPRs`              | Scalar registers: values that are the same across the whole warp.          |
| `VGPRs`                   | Vector registers: per-thread values.                                       |
| `AGPRs`                   | Accumulation registers, on GPUs with matrix cores (e.g. MI200, MI300).     |
| `ScratchSize`             | Local (stack) memory, in bytes                                             |
| `Dynamic Stack`           | Whether the stack size is unknown at compile time.                         |
| `Occupancy`               | Warps that can be resident on per SIMD.                                    |
| `SGPRs Spill`/`VGPRs Spill` | Registers spilled to memory.                                             |
| `LDS Size`                | Static shared memory (`__shared__`) per block, in bytes.                   |

### `prolog-epilog`

*`-Rpass-analysis=prolog-epilog`, AMD only.*

Reports the stack size of each function, in bytes per thread:

```
kernels.cu:8:1: remark: 272 stack bytes in function '_Z6stackyPVii' [-Rpass-analysis=prolog-epilog]
```

### `stack-frame-layout`

*`-Rpass-analysis=stack-frame-layout`*

Lists the objects in each function's stack frame, with their offsets,
sizes and alignments, and whether it's a spill slot. Stack objects that are *not*
spill slots usually indicate an access pattern that could not be hoisted to registers
(such as a computed access into a local variable), which may be fixable.

```
kernels.cu:8:1: remark:
Function: _Z6stackyPVii
Offset: [SP+256], Type: Variable, Align: 4, Size: 4
Offset: [SP+0], Type: Variable, Align: 16, Size: 256 [-Rpass-analysis=stack-frame-layout]
```

### `empty-kernels`

*`-Rpass-analysis=empty-kernels`*

Reports kernels that the optimiser reduced to nothing. This can happen
due to programmer error (such as forgetting to write an output, so the
compiler is able to delete everything else), or due to an attempted
microbenchmark that the compiler optimises away.

```
kernels.cu:3:1: remark: emitted empty kernel `empty(int*)'. [-Rpass-analysis=empty-kernels]
```

### `amdgpu-uniform-load`

*`-Rpass-analysis=amdgpu-uniform-load`, AMD only.*

On AMD GPUs, a load from an address that is the same for every thread in a
warp can be done once for the whole warp by the scalar unit. This
is cheaper than a per-thread vector load. However, the scalar unit's
cache is not coherent with stores made by the kernel, so this is
only safe if the compiler can prove that nothing in the kernel
writes to the loaded memory.

This remark identifies such loads, and the operation that might
store to the same memory:

```cu
__global__ void u(int *in, int *out) {
    out[0] = 1;
    out[1] = in[0];
}
```

```
kernels.cu:3:14: remark: uniform load of type i32 stays a vector load because it may be clobbered by a store at kernels.cu:2:12 [-Rpass-analysis=amdgpu-uniform-load]
```

Here, the compiler cannot tell whether `in` and `out` overlap. Declaring the
parameters `const int *__restrict__ in, int *__restrict__ out` would
tell it that they don't and fix the problem.

### `exchange-module-ir-extract`

*`-Rpass-missed=exchange-module-ir-extract`, reported by the host
compilation.*

SCALE examines the kernel launches in host code
and passes facts that hold at every launch of a kernel to the device
compilation.

For example, if the compiler can tell that no launch uses more
than N threads per block, the kernel is compiled as if it had
`__launch_bounds__(N)`. If every launch passes pointer arguments that are
distinct allocations (such as those from `cudaMalloc()`), those parameters
are treated as not aliasing each other. etc.

This is only possible when the compiler can see every launch of the kernel.
This remark reports kernels for which that is not the case, and why:

```
kernels.cu:27:1: remark: kernel 'launchedHere(int*)' gets no facts from its launches: other translation units can launch it [-Rpass-missed=exchange-module-ir-extract]
kernels.cu:3:1: remark: kernel '(anonymous namespace)::escaped(int*)' gets no facts from its launches: a use of it could launch it unseen [-Rpass-missed=exchange-module-ir-extract]
```

- *other translation units can launch it*: the kernel has external linkage.
  If it is only launched from the translation unit that defines it, declare
  it `static` or put it in an anonymous namespace.
- *a use of it could launch it unseen*: the kernel's address is used in a way
  that the compiler cannot follow, such as being stored in a function
  pointer.

### `wavefront-matrix-mulacc`

*`-Rpass-analysis=wavefront-matrix-mulacc`,
`-Rpass-missed=wavefront-matrix-mulacc`. Not included in `-fcuda-remarks`.*

SCALE maps warp-level matrix operations (`wmma`, and PTX `mma`) onto the
matrix hardware of the target GPU where it can. The analysis remark reports
each group of matrix operations found:

```
mma.h:183:1: remark: Found 1 x 1x1x1 block of 1 x 16x16x16 wavefront matrix multiply-accumulates [-Rpass-analysis=wavefront-matrix-mulacc]
```

The missed remark explains why matrix hardware was not used: hardware
limitations, or the surrounding code prevented the transformation.

## Useful LLVM remarks

Many of LLVM's own passes provide remarks. These are some of the most
useful for GPU code:

| Flag                                | Reports                                                                |
|-------------------------------------|------------------------------------------------------------------------|
| `-Rpass=inline`                     | Functions that were inlined.                                           |
| `-Rpass-missed=inline`              | Functions that were not inlined, and why.                              |
| `-Rpass=loop-unroll`                | Loops that were unrolled, and by how much.                             |
| `-Rpass=licm`                       | Code hoisted out of loops.                                             |
| `-Rpass-missed=gvn`                 | Loads that could not be eliminated as redundant. Noisy.                |
| `-Rpass=slp-vectorizer`             | Scalar operations combined into vector operations.                     |
| `-Rpass=atomic-expand`              | Atomics implemented with a compare-and-swap loop.                      |
| `-Rpass=si-lower`                   | Atomics implemented with a hardware instruction (AMD).                 |
| `-Rpass-missed=regalloc`            | Spills, reloads and copies inserted by the register allocator.         |
| `-Rpass-analysis=asm-printer`       | Number of machine instructions in each function.                       |
