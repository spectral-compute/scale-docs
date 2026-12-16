# Diagnostics Reference

This page documents the compiler diagnostics provided by SCALE which are not
found in other compilers. Diagnostics not listed here are provided by clang,
and are documented in the [Clang Compiler Diagnostics
Reference](https://releases.llvm.org/{{current_llvm_version}}/tools/clang/docs/DiagnosticsReference.html).

As with all diagnostics, these can be enabled, disabled, or promoted to errors
both globally and in a particular region of code. See [diagnostic flags
reference](./diagnostics.md).

Many of these represent undefined behaviour even on NVIDIA platforms, so
fixing the underlying problem is recommended over silencing the warning.

For performance-related information from the compiler, see [Optimisation
Remarks](./optimisation-remarks.md).

## Summary

| Flag                                    | Default | Applies to                         |
|-----------------------------------------|---------|------------------------------------|
| `-Wptx-binding-as-address`              | On      | Inline PTX                         |
| `-Wptx-local-variable-leak`             | On      | Inline PTX                         |
| `-Wptx-unused-local-variable`           | On      | Inline PTX                         |
| `-Wptx-narrow-asm-operand`              | On      | Inline PTX                         |
| `-Wptx-write-to-input`                  | On      | Inline PTX, NVIDIA targets         |
| `-Wptx-unknown-entity`                  | On      | Inline PTX, NVIDIA targets         |
| `-Wptx-unreachable-code`                | On      | Inline PTX                         |
| `-Wptx-empty-decl`                      | On      | Inline PTX                         |
| `-Wptx-unreferenceable-variable-group`  | On      | Inline PTX                         |
| `-Wptx-wave64`                          | Error   | Inline PTX, native wave64 mode     |
| `-Wcuda-warpsize`                       | On      | Native wave64 mode                 |
| `-Wcuda-ignored-constant-write`         | On      |                                    |
| `-Wcuda-attribute-ignored`              | On      |                                    |
| `-Wcuda-wrong-side`                     | On      | `nvcc` mode                        |
| `-Wnvcc-implicit-hd`                    | On      | `nvcc` mode                        |
| `-Wnvcc-ignored-var-host`               | On      | `nvcc` mode                        |
| `-Wignored-shared-cdtor`                | On      | `nvcc` mode                        |
| `-Wdefault-stream-launch`               | Off     |                                    |
| `-Wlegacy-stream-launch`                | Off     |                                    |

"`nvcc` mode" means the diagnostic only arises when using SCALE's `nvcc`
frontend. Such warnings usually relate to problems NVIDIA `nvcc` silently
accepts.

"Native wave64 mode" means
compiling for a wave64 AMD GPU without warp size 32 emulation (see [Warp
size](../library/warpsize.md)).

## Inline PTX

CUDA code frequently includes [Inline PTX Assembly](https://docs.nvidia.com/cuda/inline-ptx-assembly/index.html).
NVIDIA's `nvcc` does not
parse inline PTX and provides [virtually no validation](https://docs.nvidia.com/cuda/inline-ptx-assembly/index.html#incorrect-ptx).

SCALE is required to parse inline PTX in order to compile it for non-NVIDIA
targets. It is therefore able to proide proper warnings and errors for it.

For a motivational example, consider this very simple (and slightly silly)
CUDA kernel:

```cu
__global__ void ptxAdd(int* x, int* y) {
    int out;
    asm("add.u32 %0, %1, %2" : "=r"(out) : "r"(*x), "r"(*y));
    *x = out;
}
```

Compiling this with NVIDIA nvcc produces:

```
ptxas /tmp/tmpxft_00201c92_00000000-6_add.ptx, line 33; fatal   : Parsing error near 'st': syntax error
```

Whereas SCALE reports:

```
example.cu:3:27: error: missing semicolon in inline PTX
    3 |     asm("add.u32 %0, %1, %2" : "=r"(out) : "r"(x), "r"(y));
      |                           ^
```

Validating inline PTX upfront can save considerable pain.

### `-Wptx-binding-as-address`

Pointers in C++ are - in PTX parlance - in the generic state space.
Passing such a pointer into a an `asm()` block and using it directly in
a PTX instruction requiring a non-generic pointer is therefore undefined
behaviour.

To fix the problem, use the [`cvta`](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvta)
PTX instruction to convert the incoming pointer to the desired address space.
When the conversion is a no-op, both SCALE and NVIDIA `nvcc` are
capable of optimising it away.

For example:

```cu
__global__ void foo() {
   __shared__ int example[32];
   int out;
   asm("ld.shared.b32 %0, [%1];": "=r"(out) : "l"(&example[threadIdx.x]));
}
```

SCALE output:

```
[...]:4:27: warning: passing generic address-space pointer to non-generic PTX memory instruction is undefined behaviour [-Wptx-binding-as-address]
    4 |    asm("ld.shared.b32 %0, [%1];": "=r"(out) : "l"(&example[threadIdx.x]));
      |                           ^
[...]:4:27: note: use a PTX cvta instruction to convert the C++ pointer to the correct PTX address space
    4 |    asm("ld.shared.b32 %0, [%1];": "=r"(out) : "l"(&example[threadIdx.x]));
      |                           ^
1 warning generated when compiling for [...].
```

NVIDIA's `nvcc` silently chops off half of the pointer and introduces
undefined behaviour.

The corrected code:

```cu
__global__ void foo() {
   __shared__ int example[32];
   int out;
   asm("{\n"
       ".reg .u64 s;\n"
       "cvta.to.shared.u64 s, %1;\n"
       "ld.shared.b32 %0, [s];\n"
       "}" : "=r"(out) : "l"(&example[threadIdx.x]));
}
```

### `-Wptx-local-variable-leak`

Identifies PTX variable declarations that may lead to `ptxas` failures when
compiling for NVIDIA.

When a device function contains a PTX variable declaration, repeated
inlining of calls to it may lead to duplicate variable declarations in the
generated PTX.

```c++
__device__ void suffering() {
    asm(".reg .b32 pain;");
}

__global__ void explode() {
    // The function body will inline twice, causing this kernel's final PTX to
    // contain two declarations of the same PTX variable. This produces a
    // confusing ptxas error.
    suffering();
    suffering();
}
```

To resolve this, all device functions that make PTX `.reg` declarations
should enclose them in PTX `{}`. This limits the scope of the inlined
variable declaration to the inlined function body, allowing multiple copies
to coexist.

### `-Wptx-unused-local-variable`

Identifies PTX variables (`.reg` declarations) that are declared in
a function but never used.

### `-Wptx-narrow-asm-operand`

The size of an `asm()` input operand must match its constraint: `"h"` is 2
bytes, `"r"` is 4 bytes, etc. . NVIDIA's `nvcc` rejects an
operand of the wrong size. SCALE instead converts an integer operand that is
too narrow to the constraint's size, as C++ would, and warns:

```cu
__device__ int widen(short s) {
    int out;
    asm("add.u32 %0, %1, 1;" : "=r"(out) : "r"(s));
    return out;
}
```

```
warning: PTX constraint 'r' expects a 4-byte operand: this 2-byte one is sign-extended (nvcc rejects it) [-Wptx-narrow-asm-operand]
```

Cast the operand to the constraint's size to
make the conversion explicit.

### `-Wptx-write-to-input`

A PTX instruction writes to an operand that is bound with an input
constraint (or is a constant), such as:

```cu
asm("mov.u32 %0, 1;" :: "r"(x));
```

The compiler assumes that `asm()` statements do not modify their inputs, so
this may lead to miscompiles. Use an output (`"="`)
or read-write (`"+"`) constraint instead.

### `-Wptx-unknown-entity`

When compiling for NVIDIA, inline PTX is passed on to `ptxas`, which may
understand instructions, directives and types that SCALE doesn't. This
warning reports such entities, since they may be programmer error instead
of a PTX feature we lack support for.

When compiling for AMD, SCALE has to translate the PTX itself, so the same
problems are errors.

### `-Wptx-unreachable-code`

Identifies a PTX instruction that can never be executed, such as
the `add` here:

```cu
asm(
  "{ bra END;"
  "  add.u32 %0, %0, 1;"
  "  END:"
  "}" : "+r"(x)
);
```

### `-Wptx-empty-decl`

Identifies a PTX variable declaration with no variable names, such as
`.reg .b32;`.

### `-Wptx-unreferenceable-variable-group`

A parameterised PTX variable declaration with a prefix ending in a digit,
such as `.reg .b32 r0<4>;`, declares no variables.

This fact is arguably a bug in `ptxas`, but the variables are nevertheless
unusable so this needs correcting.

### `-Wptx-wave64`

Available only in native-warp64 builds.

Detects hardcoded lanemask operands that have all zeros
in the top 32 bits, such as hardcoding `0xFFFFFFFF` for a ballot's mask instead
of the more portable `-1`.

On a warp64 target, `0xFFFFFFFF` is really `0x00000000FFFFFFFF`, disabling
half the warp when the intent was probably to enable all lanes.

If your program contains code that truly intends to execute
a lane collective with half the lanes disabled, you may want to use
a diagnostic pragma to suppress this diagnostic for the affectd code.

### Errors relating to the PTX carry bit

PTX offers [extended-precision integer arithmetic](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#extended-precision-integer-arithmetic-instructions)
instructions, with implicit carry-out and carry-in. The PTX manual
notes:

> The condition code register is not preserved across calls and is mainly
> intended for use in straight-line code sequences for computing
> extended-precision integer addition, subtraction, and multiplication.

It is therefore undefined behaviour to end one device function with a PTX
`asm()` statement that writes the carry bit, and then try to read that
stored carry bit using an `asm()` statement at the start of another device
function. If you need to write that kind of code, you can either:

- Use compiler intrinsics to access add-with-carry operations more directly.
- Use int128 types (where possible) to avoid having to have this kind of asm
  entirely.
- Use `_BitInt()` to define integers of arbitrary width.
- Use macros instead of functions for affected regions of code.
- Refactor so both the reader and writer of the carry bit are in the same
  device function.

When compiling for NVIDIA, such code will _usually_ work if the functions
inline and the asm blocks end up adjacent. This depends on NVIDIA `nvcc`
inlining the code and not reordering it, which is not guaranteed and may
change between releases of the CUDA toolkit.

When compiling for AMD with SCALE, we cannot recreate that behaviour, so it is
simply an error to attempt to return the carry bit.

## Warp size

### `-Wcuda-warpsize`

In native wave64 mode, warp masks are 64-bits. This warning identifies code
that implicitly converts a lane mask to a narrower type, or combines one with
a narrower type in a bitwise operation, since either discards half of the warp:

```cu
// warning: implicit cast from cudaLaneMask_t to narrower type 'unsigned int' [-Wcuda-warpsize]
unsigned mask = __activemask();
```

Use `cudaLaneMask_t` (or `auto`) to hold lane masks. See [Warp
size](../library/warpsize.md).

## CUDA language

### `-Wcuda-ignored-constant-write`

If a variable is declared with both `__constant__` and `constexpr`, it is
both constant-propagated at compile-time and writeable (via `cudaMemcpyToSymbol()`)
at runtime.

Such runtime writes will never be visible to the program, since the variable
was constant-propagated with its initial value at compile-time.

Remove one of the keywords.

### `-Wcuda-wrong-side`

Identifies a `__host__ __device__` function that refers to a `__host__`-only
function, and is compiled for the device (or vice versa).

```cu
void hostOnly();
__host__ __device__ void hd() { hostOnly(); }
__global__ void k() { hd(); }
```

```
warning: reference to __host__ function 'hostOnly' in __host__ __device__ function [-Wcuda-wrong-side]
```

If the call is reached at run time, the behaviour is undefined. Where the
two sides need different code, use `#ifdef __CUDA_ARCH__`.

### `-Wnvcc-implicit-hd`

In `nvcc` mode, a function that is redeclared with different `__host__` or
`__device__` attributes gets the union of the sets:

```cu
__device__ void f();
__host__ void f() {}   // f is now __host__ __device__.
```

This is confusing: use the same host/device-ness everywhere.

### `-Wnvcc-ignored-var-host`

Combining `__host__` with `__device__`, `__shared__`, `__constant__`
or `__managed__` has no effect.

### `-Wignored-shared-cdtor`

Warns when a type used in a `__shared__` declaration has a nonempty
constructor that is ignored for NVCC compatibility.

```cu
struct Example {
   int x = 5; // `foo.x` is *not* initialised to 5.
}

__shared__ Example foo;
```

### `-Wdefault-stream-launch`

**Off by default.**

Identifies `<<<>>>` kernel launches with no explicit stream argument, and
`cudaLaunchConfig_t` initialisers that leave the stream unset. Such a launch
uses the default stream, which may hurt performance by introducing implicit
synchronisation.

### `-Wlegacy-stream-launch`

**Off by default.**

Identifies kernel launches that use the legacy default stream. The legacy default
stream introduces implicit synchronisation, which can hurt performance.
