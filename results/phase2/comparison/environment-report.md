# Phase 2C Environment and Source Record

## Hardware

- CUDA device: 0 only
- GPU: NVIDIA H100 NVL, compute capability 9.0
- Driver: 570.124.06
- CUDA runtime used by both environments: 12.8

## FLA and Flex environment

- Conda environment: `research` (unchanged)
- Python: 3.11.15
- PyTorch: 2.11.0+cu128, git `70d99e998b4955e0049d13a98d77ae1b14db1f45`
- Triton: 3.6.0
- FLA commit: `bd67af59b90afa34b25f61d2922e612d10dba3bd`
- FLA nested worktree: clean
- FlexAttention: the implementation bundled with the installed PyTorch build

## Flash Sparse Attention environment

- Source: `third_party/Flash-Sparse-Attention`
- Upstream commit: `7ff144fd7ff485dc4220d439f31cc1708b64fef3`
- Separate conda environment: `nsa-phase2c-fsa`
- Python: 3.11.15
- PyTorch: 2.8.0+cu128, git `a1cb3cc05d46d198467bebbb6e8fba50a325d4e7`
- Triton: 3.4.0
- Additional selected-kernel imports: NumPy 2.4.6 and einops 0.8.2

The research environment was not downgraded or modified. FSA failed with the
same upstream source error under Triton 3.6 and its intended Triton 3.4:
`lse_ptrs` was a one-element Python tuple passed to `tl.load`. The isolated
checkout has one compatibility correction removing the trailing comma. The
exact patch is `fsa-compatibility.patch`, SHA-256
`bd4b7984ff973e788206e174134b5483f7c400583517af5ffdba51b1c2ecafdd`.

Complete freezes are in `research-environment-freeze.txt` and
`fsa-environment-freeze.txt`.

## NVIDIA implementation audit

The installed environment contains NVIDIA CUDA/cuDNN runtime wheels but no
`nvidia_cudnn_frontend`, cuDNN Frontend Python module, Transformer Engine, or
other NVIDIA NSA selected-attention training API. PyTorch FlexAttention was the
only already-installed general H100 sparse-attention backward facility and was
therefore included as a generic comparator. No NVIDIA package was silently
installed.
