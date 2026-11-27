# Changes in this copy

This repository is Cicada Park's copy of [https://github.com/huggingface/diffusers](https://github.com/huggingface/diffusers) at `v0.38.0` (commit `275869dcae4e`), with the fixes
below, one commit each on the branch `cicadapark/main` (tag `cp-v0.38.0-1`). Each fix also has its own branch,
cut from the base tag `base/v0.38.0`. The upstream licence and notice files are unchanged.

Report bugs to the upstream project, unless they are in one of these fixes.

## Fixes

- 251c659e4 Group offloading: opt-in exact-size pinned buffer per group

## Modified files

| File | Why |
|---|---|
| `src/diffusers/hooks/group_offloading.py` | Opt-in `exact_size_pinning`: one exact-size pinned buffer per offload group (one `cudaHostRegister`) instead of per-tensor `pin_memory()`, which rounds each tensor up to a power of two. |
| `src/diffusers/models/modeling_utils.py` | Passes `exact_size_pinning` through `enable_group_offload()`. |
| `tests/hooks/test_group_offloading_exact_pinning.py` | CPU tests with the registration mocked. |
| `CHANGES-cicadapark.md` | This list. |
| `README.md` | One line at the top that points here. |
