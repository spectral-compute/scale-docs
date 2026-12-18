# Quickstart

Build and run a CUDA example with SCALE. You need a [supported GPU](../../README.md#which-gpus-are-supported),
`git`, `cmake` and `make`.

## 1. Install SCALE

Follow [Install SCALE](./how-to-install.md), including the post-installation steps. The commands below use
`/opt/scale`, where the packages install; for the tarball, use the directory you extracted.

## 2. Find your GPU target

=== "AMD"

    ```bash
    /opt/scale/bin/scaleinfo
    ```

    The target ID looks like `gfx1100`.

=== "NVIDIA"

    ```bash
    nvidia-smi --query-gpu=compute_cap --format=csv
    ```

    Compute capability 8.9 is the target `sm_89`.

More options: [Identifying GPU Target](./how-to-use.md#identifying-gpu-target).

## 3. Build and run an example

```bash
git clone --depth 1 https://github.com/spectral-compute/scale-docs.git
cd scale-docs/examples
./example.sh /opt/scale gfx1100 basic   # your target instead of gfx1100
```

The script builds the [vector-sum example](../../examples/basic.md) inside a
[`scaleenv`](./how-to-use.md#the-easy-way-scaleenv) and runs it. It should end with `Example finished`. If not,
see [Troubleshooting](../library/troubleshooting.md).

## Next steps

- `ptx` and `blas` in place of `basic` run the [other examples](../../examples/README.md).
- [Compile CUDA with SCALE](./how-to-use.md) covers building your own project.
- Using SCALE at work? [Contact us](https://scale-lang.com/solutions?utm_source=docs&utm_medium=internal#contact).
