# Graph Driver Test Inputs

This directory contains the inputs used by the benchdnn graph driver
(`--graph`). Each test case is a JSON file that describes a oneDNN Graph
(operations, logical tensors and their connections), serialized in the
format produced by the oneDNN Graph API.

## Directory Organization

| Directory | Description |
|-----------|-------------|
| `op/` | Single-operation graphs. Each op is tested in isolation, grouped by data type (e.g. `f32/`, `bf16/`, `f16/`). |
| `pattern/` | Multi-op graphs that exercise fusion patterns (e.g. conv/matmul + post-ops, quantized patterns), grouped by data type (e.g. `f32/`, `bf16/`, `f16/`, `int8/`, `f8/`). |
| `complex_fusion/` | Larger fusion subgraphs such as Scaled Dot Product Attention (`mha/`), Gated MLP (`mlp/`) and other complex fusions. |

## Batch Files

Test cases are grouped into batch files (`test_*` / `harness_*`) that list
the JSON files together with driver options. They are consumed via
`--batch`. Test scopes are layered: each wider scope includes the
narrower one (via `--batch=`) and adds its own cases.

```
test_graph_weekly
  └── test_graph_nightly
        └── test_graph_ci
              └── test_graph_smoke
```

- `test_graph_smoke` - minimal sanity set. A few representative ops and fusion
  patterns per data type, designed to run in minutes. It is used for quick
  checks before submission and is the base of all other scopes.
- `test_graph_ci` - pre-commit/CI validation. Includes `test_graph_smoke` and
  adds wider op and pattern coverage.
- `test_graph_nightly` - nightly validation. Includes `test_graph_ci` and adds
  larger shapes, more attribute and layout combinations.
- `test_graph_weekly` - most complete coverage.
- `harness_*` - case lists for specific feature areas. Scope files include them
  where needed. `harness_*_ci` and the corresponding `harness_*_nightly` should
  not have duplicated tests.

Refer to the batch files in this directory for the exact current
contents.

For usage of the graph driver, see `doc/driver_graph.md`.

## Adding New Cases

1. Place the JSON file under the proper directory (`op/`, `pattern/`
   or `complex_fusion/`) and data type subdirectory.
2. Keep file names descriptive of the op/pattern and data type.
3. Add the case to the relevant batch file(s) so it is picked up by
   testing.
