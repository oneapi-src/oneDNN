# MatMul Driver

## Usage
``` sh
    ./benchdnn --matmul [benchdnn-knobs] [matmul-knobs] [matmul-desc] ...
```

where *matmul-knobs* are:

 - `--dt={f32:f32:f32 [default], ...}` -- source, weights and destination data
            types. Interface supports broadcasting, when a single input is
            provided, e.g., `--dt=f32`, and the value will be applied for all
            tensors. Refer to [data types](knobs_dt.md) for details.
 - `--stag={any [default], ...}` -- memory format of the source memory.
            Refer to [tags](knobs_tag.md) for details.
 - `--wtag={any [default], ...}` -- memory format of the weights memory.
            Refer to [tags](knobs_tag.md) for details.
 - `--dtag={any [default], ...}` -- memory format of the destination memory.
            Refer to [tags](knobs_tag.md) for details.
 - `--strides=SRC_STRIDES:WEI_STRIDES:DST_STRIDES` -- physical memory layout
            specification for `src`, `weights`, and `dst` tensors through
            strides values. Refer to [option documentation](knob_strides.md)
            for details.
 - `--bia-dt={undef [default], f32, s32, s8, u8}` -- bias data type.
            To run MatMul without bias, use `undef` data type (default).
            Refer to [data types](knobs_dt.md) for details.
 - `--bia_mask=INT` -- a bit-mask that indicates which bias dimensions are
            broadcasted. 0-bit means broadcast, 1-bit means full dimension.
            Note: for grouped matmul (`--grouped`) with variable `M` the bias
            shape is always `[G, 1, N]`, i.e. one value per output column per
            expert, which is `bia_mask=5` over the destination `{G, M, N}`.
            The default mask gives the same bias. Other masks are rejected
            unless they differ from `5` only in dimensions of size 1.
            Variable `K` takes no bias.
 - `--runtime_dims_masks=[INT][:INT]` -- a bit-mask with values for `src` and
            `weights` that indicates whether a dimension is
            `DNNL_RUNTIME_DIM_VAL` (indicated as 1-bit in the corresponding
            dimension position). The default is `0` for all dimensions, meaning
            all tensor dimensions are fully defined at primitive creation. For
            tensors with option values other than `0`, a correspondent memory
            format tag must be specified.
 - `--encoding=STRING` - sparse encodings and sparsity. No encodings are set by
            default. Refer to [encodings](knobs_encoding.md) for details.
 - `--grouped=DIM_IDX:NUM_GROUPS:size0+size1+...+sizeN[:max_size]` -- specifies
            grouped encoding for a given dimension to execute grouped GEMM.
            `DIM_IDX` is the variable dimension (`0` is `M`, `1` is `K`),
            `NUM_GROUPS` is the number of tensors in a group or number of experts,
            `size0+size1+...+sizeN` are `+`-separated sizes or resolved variable
            dimensions, and optional `max_size` is the max variable dim hint for
            optimal dispatch.
            The problem takes 3D shapes `GxMxK:GxKxN`, as oneDNN verbose prints
            them: `G` comes first and matches `NUM_GROUPS`, and the variable
            dimension is the total over groups. When `M` is variable, the
            source is `[G,total_M,K]`, weights are dense `[G,K,N]`, and the
            destination is `[G,total_M,N]`. When `K` is variable, the source is
            `[G,M,total_K]`, weights are `[G,total_K,N]`, and the destination
            is dense `[G,M,N]`.
            By default, grouped tensors have the variable dimension outermost:
            row-major source and destination when `M` is variable, column-major
            source and row-major weights when `K` is variable. For grouped
            tensors, `--stag`, `--wtag`, and `--dtag` set to `abc` (`ab`,
            `abx`) make the last dim contiguous and `acb` (`ba`, `aby`) the
            middle one, `any` gives the default layout. `--strides` applies
            only to the dense tensor: the weights when `M` is variable and the
            destination when `K` is variable.
            Multiple configs can be comma-separated to iterate over them; they
            must have the same `NUM_GROUPS`.
            Masks of `--attr-scales` and `--attr-zero-points` are over the 3D
            operands, src `{G, M, K}` and weights `{G, K, N}`, for variable
            `M` and `K` alike: e.g., `src:3` gives row-wise and `src:7`
            K-grouped src scales.
            Example: `--grouped=0:4:32+0+32+96 4x160x512:4x512x256`
            means `M` dimension is variable, `4` experts are used, `32, 0, ...`
            are sizes of each group with total `32+0+32+96 = 160`.
            Example: `--grouped=1:4:16+48+0+64 4x24x128:4x128x40` means `K`
            dimension is variable with total `16+48+0+64 = 128`.
            Example: `--grouped=0:4:8+8+8+8:8` specifies max group size of `8`.
            Example: `--grouped=0:4:8+8+8+8,0:4:2+6+8+16`
            iterates over two configs.
 - `--grouped=DIM_IDX:NUM_GROUPS:PROFILE[.PARAM][:HINT]` -- alternative form
            that generates per-group sizes from a `PROFILE`. The total variable
            dimension is taken from the problem shape (e.g. `total_M`).
            Generation is deterministic. Supported profiles:
            - `balanced[.seed]`, tokens are distributed across all `NUM_GROUPS`
              like a balanced router. `seed` (default `0`) selects the draw.
            * `hot[.pct]`, one hot expert absorbs `pct`% of the tokens (default
              `50`; `pct=100` is absorb-all), the rest are spread evenly across.
              `pct` must be in `[1, 100]`.
            * `decode`, one token per active expert (`total_M` groups of size
              `1`, the rest of the groups are empty).
              Requires `total_M <= NUM_GROUPS`.
            Optional `PARAM` is attached to `PROFILE` with a `.`.
            Optional `HINT` is the max_variable_dim dispatch hint, if not
            provided, it defaults to the largest generated group.
            Note: when `K` is variable and scales are grouped along `K`, every
            group size must be a multiple of the coarsest scales `K` group
            `gK`. Profiles hand out sizes in units of `gK`, so `decode`
            requires `total_K / gK <= NUM_GROUPS`. Problems with other sizes
            are skipped as invalid.
            Example: `--grouped=0:64:balanced 64x512x512:64x512x256`
            Example: `--grouped=0:64:balanced:512 64x512x512:64x512x256`
            Example: `--grouped=0:32:hot.80 32x256x512:32x512x256`
            Example: `--grouped=0:16:decode 16x8x512:16x512x256`
            Masks of binary post-ops are over the 3D destination `{G, M, N}`:
            e.g., `mul:f32:1` multiplies by one value per group. A tensor
            varying along `M` takes `grouped` in the tag position to follow
            the destination groups: `mul:f32:3:grouped` for one value per
            row, `mul:f32:7:grouped` for one value per element. Masks without
            `M` don't take `grouped`.
 - `--gpu-kernel=STR` -- GPU kernel override, passed via a primitive
            attribute. `N` runs the Nth candidate after sort (rank); `A-B` and
            `all` run ranks `A` through `B` or every rank, clamped to the
            problem's candidate count (a problem with an empty range is
            skipped); problems with no jit:gemm candidate count run without
            an override. Any other string is a strategy override; quote it (e.g.
            `--gpu-kernel="gemm ..."`) on the command line and in batch files;
            in batch files, a `\` line break inside the quotes joins the
            lines without a space, so put a space before `\` between words.
            Empty by default (no override). Requires `ONEDNN_DEV_MODE=ON`;
            ignored on non-GPU engines. `ONEDNN_VERBOSE=xe=info` prints the
            deployed kernel.
 - `--match=REGEX` -- skip problems not matching the regular expression in
            `REGEX`. By default no pattern is applied (run everything).
            Note: Windows may interpret only string arguments surrounded by
            double quotation marks.
 - Any attributes options. Refer to [attributes](knobs_attr.md) for details.

and *matmul-desc* is a problem descriptor. The canonical form is:
```
    d0xd1xd2x..xMxK:d0xd1xd2x..xKxN[:d0xd1xd2x..xMxN][nS]
```
Here `x` is the delimiter for dimensions within a tensor and `:` is the
delimiter for tensors in the order `src`, `weights`, and `dst`. The `dst` is
optional, and each of its individual dimensions are computed as
`max(src_dimension, weights_dimension)` by the driver if not provided by user.
`d0`, `d1`, `d2` and so on are dimension values of the corresponding tensor,
where `m`, `n`, and `k` are inner dimensions for matrix multiplication.

## Examples

Run the default validation set of MatMul using `inputs/matmul/shapes_transformer`
file:
``` sh
    ./benchdnn --matmul --batch=inputs/matmul/shapes_transformer
```

Run single precision matrix multiplication with all sizes provided at run-time
using plain `ab` format for all inputs:
``` sh
    ./benchdnn --matmul --stag=ab --wtag=ab --dtag=ab \
                        --runtime_dims_masks=3:3 10x30:30x20
```

Run reduced precision (int8) matrix multiplication with asymmetric quantization
for the source and destination memory (both use `uint8_t` data type) and
symmetric quantization for weights memory (with `int8_t` data type and allowing
the library to choose the proper memory format), with zero points provided at
runtime, but sizes specified at creation time:
``` sh
    ./benchdnn --matmul \
               --dt=u8:s8:u8 \
               --wtag=any \
               --attr-zero-points=src:common:1+dst:common:-2 \
               10x30:30x20
```

Run single precision batched matrix multiplication with bias, of which only the
full dimension is along the `n`-axis:
``` sh
    ./benchdnn --matmul --bia-dt=f32 --bia_mask=4 2x10x30:2x30x20
```

Run single precision batched matrix multiplication with strides so that `dst` tensor
has non-dense memory layout:
``` sh
    ./benchdnn --matmul --strides=8x4x1:24x6x1:21x7x1 3x2x4:3x4x6
```

or
``` sh
    # --dtag cannot be specified here
    ./benchdnn --matmul --stag=bax --wtag=abx --strides=::8x4x1 2x2x3:2x3x2
```

More examples with different driver options can be found at
inputs/matmul/test_\*.
