# Performance Optimizations

## Intel 64/AMD64 Processors
* Improved performance of `f8` convolution and deconvolution on future Intel Core Ultra processors with Intel AVX10.2 instruction set support (codename Nova Lake).
* Improved performance of `u8`/`s8` and `bf16` matmul with `u4`/`s4` weights in blocked layouts on processors with Intel AVX-512 instruction set support.
* Improved performance of `u8`/`s8` matmul with `u4` weights and grouped scales and zero points.
* Improved performance of softmax and layer normalization with `f8` destination.
* Reduced primitive execution overhead with synchronous threadpool CPU runtime.
* Improved performance of `f32` GRU on processors with Intel AVX2 instruction set support.
* Improved performance of `f32` matmul with MXFP4 (`f4_e2m1` weights with `e8m0` scales) weight-only quantization on processors with Intel AVX-512 instruction set support.

## Intel Graphics
* Improved performance on Intel GPU D-Series (formerly Crescent Island).
* Improved performance on future integrated GPUs based on Xe3p-LPG architecture (codename Nova Lake P).
* Improved performance of `f32` [Scaled Dot Product Attention (SDPA)] subgraphs.
* Improved performance of [Scaled Dot Product Attention (SDPA)] subgraphs with head size 72 on GPUs based on Xe2 and Xe3 architectures.
* Improved performance of `u8`/`s8` matmul with `u2` weights on Intel Arc Graphics for Intel Core Ultra processor Series 2 (formerly Lunar Lake) and Series 3 (formerly Panther Lake).
* Improved performance of `f16` convolution with `acdb` (NHWC) layout and small batch sizes. 
* Improved performance of `f16` matmul with `gelu_erf` post-op on Intel Arc Graphics for Intel Core Ultra processor Series 3 (formerly Panther Lake).

[Scaled Dot Product Attention (SDPA)]: https://uxlfoundation.github.io/oneDNN/v3.15/dev_guide_graph_sdpa.html

## AArch64 Processors
* Improved performance of `f32` matmul on platforms with 128-bit SVE support.
* Improved performance of `f32`, `f16`, and `bf16` matmul, especially when used with `sum`, and `relu` post-ops.
* Improved performance of `bf16` matmul, and convolution on platforms with SVE BFMMLA instructions.
* Improved performance of NHWC `f32`, `f16`, and `bf16` convolutions, especially with `fpmath_mode::bf16` or `accumulation_mode::relaxed`.
* Improved performance of `f16` depthwise convolution on platforms with ASIMD support.
* Improved performance of 1x1 convolutions.
* Improved performance of `f16`, and `bf16` layer normalisation.
* Improved performance of the `f16`, and `bf16` binary primitive.
* Improved performance of batch normalisation with a `relu` post-op.
* Improved performance of binary post-ops with a scalar broadcasted second operand.
* Improved performance of binary post-ops when the second operand format tag is set to `any`.
* Improved performance of the `swish` post-op on platforms with SVE or ASIMD support.
* Improved performance of the matmul, convolution, and shuffle primitives on threadpool runtimes.

## RISC-V Processors
* Improved performance of batch normalization forward training with computed statistics for `f32`, `f16`, and `bf16`.
* Improved performance of `f32` layer normalization backward and `f16` layer normalization forward.
* Improved performance of `f32` softmax and logsoftmax with non-contiguous reduction axes, and `f16`/`bf16` softmax on processors with vector lengths of 256 bits or greater.
* Improved performance of pooling with channels-first layouts and `f16` max pooling with channels-last layouts.
* Improved performance of `f32` resampling with channels-first layouts.
* Improved performance of 1x1 convolution and inner product with `f16` destination.
* Improved performance of `f16` and `bf16` matmul with `f32` bias.
* Improved performance of contiguous reorder on processors with vector lengths of 1024 bits or greater.

# Functionality

## Functional API
* Introduced [`u3`] data type support for weights in matmul, covering weight-only quantization with `f32`, `bf16`, and `f16` source and quantized matmul with `u8`/`s8` source. Optimized implementation is available on Intel GPUs.
* Extended matmul with `u2` weights support for `f32`, `bf16`, and `u8`/`s8` source. Optimized implementation is available on Intel GPUs.
* Introduced [`static_sbzp`] quantization mode for matmul weights. Unlike the default `static_sazp` mode, zero points are `f16` or `bf16` and are subtracted after scaling. Optimized implementation is available on Intel GPUs.
* **[experimental]** Extended grouped matmul with `u3` weight-only quantization, including grouped scales and a common weights zero point. Optimized implementation is available on Intel GPUs. This is an experimental feature that requires opt-in with [`ONEDNN_EXPERIMENTAL_GROUPED_MEMORY=ON`] build option.

[`u3`]: https://uxlfoundation.github.io/oneDNN/v3.15/dev_guide_data_types.html
[`static_sbzp`]: https://uxlfoundation.github.io/oneDNN/v3.15/dev_guide_attributes_quantization.html
[`ONEDNN_EXPERIMENTAL_GROUPED_MEMORY=ON`]: https://uxlfoundation.github.io/oneDNN/v3.15/dev_guide_experimental.html#onednn-experimental-grouped-memory

## Graph API

* Extended [DynamicQuantize] and [DynamicDequantize] operations with support for `f8_e4m3` and `f8_e5m2` data types.
* Extended [quantized Scaled Dot Product Attention (SDPA)] subgraphs with dynamic quantization.
* Introduced [deterministic mode] support for graphs. SDPA backward subgraphs on Intel GPUs use a non-fused implementation in this mode.
* Introduced the ability to query the implementation name of a compiled partition.
* Introduced an example demonstrating per-head `f8_e4m3` quantized Scaled Dot Product Attention (SDPA).

[DynamicQuantize]: https://uxlfoundation.github.io/oneDNN/v3.15/dev_guide_op_dynamicquantize.html
[DynamicDequantize]: https://uxlfoundation.github.io/oneDNN/v3.15/dev_guide_op_dynamicdequantize.html
[quantized Scaled Dot Product Attention (SDPA)]: https://uxlfoundation.github.io/oneDNN/v3.15/dev_guide_graph_sdpa_quantized.html
[deterministic mode]: https://uxlfoundation.github.io/oneDNN/v3.15/dev_guide_attributes_deterministic.html

## RISC-V Processors
* Promoted support for RISC-V 64-bit (RV64) processors to production quality.

# Usability

## Common
* Introduced [pre-built binary packages] for Linux and Windows on the GitHub release page. Packages include CPU-only builds with OpenMP runtime, builds with OpenMP CPU runtime and SYCL GPU runtime, and a Linux RV64 CPU-only build.
* Introduced support for [asynchronous verbose profiling] with asynchronous threadpool runtime.

[asynchronous verbose profiling]: https://uxlfoundation.github.io/oneDNN/v3.15/dev_guide_threadpool.html
[pre-built binary packages]: https://github.com/uxlfoundation/oneDNN/blob/rls-v3.15/README.md#pre-built-packages

## Intel Graphics
* Introduced support for Microsoft Visual C++ (MSVC) compiler as a host compiler in SYCL builds on Windows.

## AArch64 Processors
* Fixed an out-of-bounds memory read in `bf16` shuffle on platforms with ASIMD support.
* Fixed a build error when using the `ONEDNN_AARCH64_USE_ACL=ON` build option with `ONEDNN_CPU_RUNTIME=THREADPOOL`.
* Fixed a bug when using the Graph API to call softmax with the `inf_as_zero` mode attribute.
* Fixed an issue where dumps for linux-perf were not being created.

# Validation
* Updated benchdnn nightly test set for matmul using parameter space sampling approach.
* Introduced a benchdnn weekly test set built from verbose logs converted from real workloads.
* Extended benchdnn graph driver with implementation statistics summary (`--summary`) and deterministic mode validation (`--attr-deterministic`, `--mode=B`).
* Introduced performance hints in benchdnn that flag system settings known to cause unstable performance results.

# Deprecated Functionality
* The [BLAS-like API], including `dnnl::sgemm`, `dnnl::gemm_u8s8s32`, and `dnnl::gemm_s8s8s32` functions, is deprecated and will be removed in future releases. If you are using this API, consider switching to [matmul primitive].
* `f4_e3m0` data type is deprecated and will be removed in future releases.

[BLAS-like API]: https://uxlfoundation.github.io/oneDNN/v3.15/group_dnnl_api_blas.html
[matmul primitive]: https://uxlfoundation.github.io/oneDNN/v3.15/dev_guide_matmul.html

# Thanks to our Contributors
This release contains contributions from the [project core team] as well as Ayush-SinghBaiswar @AyushSinghBaiswar, Borys Perski @borysperski, Błażej Ożóg @bozog1, Codrut Irimie @CodrutIrimieARM, Deepak Soma Reddy @deepaks2, Gassan Salama @gassan-arm, @hugo-easlea, Hyacinth-of-Security @lxcxjxhx, Kamil Wieloch @kwieloch-intel, Keerthana KT @Keerthana-64, kongxin @kongxinjun, Leon Kennedy @leoken01, Max Freedom @MaxFreedomPollard, Mengfei Li @mengfei25, Miguel Martin @mmartinv, Mikhail Dvoretckii @mdvoretc-intel, Naveen Kumar @naveenthangudu, Nikita Shulga @malfet, Omkar Vivek Sabnis @osabnis, Pranav Singh @Pranavsingh431, Radhika @radhika1314, Sami Koneru-Ansari @SamiKoneru, @velonica0, @VijayabaskarR-06, Wang hongyan @ww8191201-coder, and 吴均浦 @Junpu-Wu.

[project core team]: https://github.com/uxlfoundation/oneDNN/blob/rls-v3.15/MAINTAINERS.md
