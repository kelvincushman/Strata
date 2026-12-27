# ML350 Gen9 with two SM80 GPUs

This optional Linux profile builds the standalone DeepSeek V4.1 Flash 1214 engine.
It leaves the default Strata build unchanged. GLM-5.4 needs separate model support.
The profile does not install packages, download weights, start services or change Proxmox.

Run from the checkout root. Use CMake 3.24+, a C++20 compiler and a build tool.
The first test runs without a GPU and checks upstream architecture and placement policies.

```sh
cmake -S engine/profiles/ml350 -B build/ml350-host &&
cmake --build build/ml350-host &&
ctest --test-dir build/ml350-host --output-on-failure
```

## CUDA checks and build

Use the idle AI-GPU guest with two passed-through devices, a compatible NVIDIA driver,
CUDA toolkit with nvcc and a compatible host compiler. Check the guest sees AVX2,
FMA and F16C. Check available guest RAM separately from physical host RAM.
Use the existing SSD for this test. No NVMe or NVLink is required.

```sh
lscpu
free -h
nvidia-smi topo -m
cmake -S engine/profiles/ml350 -B build/ml350 -DML350_CUDA=ON &&
cmake --build build/ml350 &&
ctest --test-dir build/ml350 -V &&
cmake --build build/ml350 --target ml350-engine
```

The check expects exactly two visible SM80 devices with at least 75 GiB reported
on each. If more devices are present, set CUDA_VISIBLE_DEVICES to select the pair.
It prints SM counts and peer capability and verifies an 8 MiB copy in each direction.
CUDA may stage transfers through host memory. Passing does not establish direct peer
access, NVLink bandwidth, stability under load or inference speed.

The last step builds only the SM80 CUDA architecture and runs upstream tests.
Inspect any skipped tests separately. The binary is `build/ml350/dsv41/strata-dsv41`.
Use a supported ISTA-DASLab 1214 core and matching Engram table for future inference
tests. Start with one session, a short context and no drafting or vision. Compare
prefill and decode separately and check CPU memory pressure before increasing context.
