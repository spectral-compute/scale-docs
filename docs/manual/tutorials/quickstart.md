# Quickstart

This page takes you from a machine with a GPU to a CUDA program built with SCALE and running on it. Once SCALE is
installed, it takes a few minutes.

You need:

- an AMD or NVIDIA GPU from the [supported list](../../README.md#which-gpus-are-supported),
- `git`, `cmake` and `make`.

## 1. Install SCALE

Follow [Install SCALE](./how-to-install.md) for your distribution, including the post-installation steps, then
come back here.

The commands below assume SCALE is in `/opt/scale`, where the packages install it. If you used the tarball,
use the directory you extracted it to instead.

## 2. Find your GPU target

=== "AMD"

    ```bash
    /opt/scale/bin/scaleinfo
    ```

    Look for the target ID, such as `gfx1100` or `gfx942`.

=== "NVIDIA"

    ```bash
    nvidia-smi --query-gpu=name,compute_cap --format=csv
    ```

    A compute capability of 8.9 is the target `sm_89`, 9.0 is `sm_90`, and so on.

[Identifying GPU Target](./how-to-use.md#identifying-gpu-target) has more ways to find it.

## 3. Get the examples

The example programs are in the repository that holds this manual:

```bash
git clone --depth 1 https://github.com/spectral-compute/scale-docs.git
cd scale-docs/examples
```

## 4. Build and run one

Replace `gfx1100` with your target from step 2:

```bash
./example.sh /opt/scale gfx1100 basic
```

The script activates SCALE's build environment ([`scaleenv`](./how-to-use.md#the-easy-way-scaleenv)) for your
target, then builds the [vector-sum example](../../examples/basic.md) with CMake and runs it. The last line it prints
should be:

```
Example finished
```

The example is ordinary CUDA code: SCALE compiled it without changes, for your GPU. If it printed
`Incorrect sum` or `cuda error` instead, see [Troubleshooting](../library/troubleshooting.md), or ask on
[Discord](../../contact/join-our-discord.md).

## 5. Next steps

- Run the other two examples: `./example.sh /opt/scale gfx1100 ptx` (inline PTX) and
  `./example.sh /opt/scale gfx1100 blas` (cuBLAS). The [examples page](../../examples/README.md) explains each one.
- Build your own project: [Compile CUDA with SCALE](./how-to-use.md) shows how to point your existing build at
  SCALE with `scaleenv`. Most projects build with the commands they already use.
- Using SCALE at work? [Contact us](https://scale-lang.com/solutions?utm_source=docs&utm_medium=internal#contact)
  with the code you want to run and the GPUs you have. We can help you get it running and answer licensing
  questions.
