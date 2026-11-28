# Changes in this copy

This branch, `cicadapark/pr-15397`, is Cicada Park's copy of
[https://github.com/huggingface/diffusers](https://github.com/huggingface/diffusers) at `v0.38.0` (commit
`275869dcae4e`, tag `base/v0.38.0`) with the three commits of upstream pull request
[huggingface/diffusers#15397](https://github.com/huggingface/diffusers/pull/15397) at its head `822fa5a5a4c4`,
cherry-picked unchanged (`git cherry-pick -x`, each still carrying its author). The upstream licence and notice
files are unchanged. The wheel built from it is versioned `0.38.0+cicadapark.2` and is never uploaded to PyPI.

Report bugs to the upstream project, unless they are in these changes.

## The pull request's commits

| Commit here | Upstream commit | Author | Title |
|---|---|---|---|
| ff85817f8 | 0638ef310657 | Liu, Sylvan | Optimize streamed low_cpu_mem_usage group offloading with a reused pinned staging buffer |
| 0e4f225d6 | 358540907608 | Liu, Sylvan | Add pin_cpu_memory_in_place option to streamed low_cpu_mem_usage group offloading |
| adcbd4351 | 822fa5a5a4c4 | Liu, Sylvan | Keep page-locked CPU tensors alive while registered |

## Our own changes on top

- The v0.38.0 backport fix: `import pytest` at the top of `tests/hooks/test_group_offloading.py`. The pull request's
  tests use `pytest.raises`; upstream's file imports pytest since it moved to pytest after v0.38.0, v0.38.0's file does
  not, and the cherry-pick applied cleanly without it (NameError on a CUDA card). Test file only; the wheel is
  unchanged.

## Modified files

| File | Why |
|---|---|
| `src/diffusers/hooks/group_offloading.py` | The pull request: one reused pinned staging buffer per stream for streamed `low_cpu_mem_usage` offloading, and `pin_cpu_memory_in_place`, which page-locks the CPU tensors where they live (`cudaHostRegister`, reference-counted ranges). |
| `src/diffusers/models/modeling_utils.py` | The pull request: passes `pin_cpu_memory_in_place` through `enable_group_offload()`. |
| `src/diffusers/pipelines/pipeline_utils.py` | The pull request: passes `pin_cpu_memory_in_place` through the pipeline's group offloading. |
| `tests/hooks/test_group_offloading.py` | The pull request's tests (they need a CUDA or ROCm card), and our `import pytest` (above). |
| `setup.py` | This copy's version, `0.38.0+cicadapark.2`. |
| `CHANGES-cicadapark.md` | This list. |
| `README.md` | One line at the top that points here. |
