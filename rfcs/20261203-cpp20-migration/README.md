# Migrating oneDNN to C++20

## Introduction

oneDNN is built as C++11 on Linux and macOS, with the compiler default (C++14)
on Windows. Its C++ API headers are documented as C++11-compatible. In
practice, the project already builds a large share of its code as C++17 or
later:

- every SYCL configuration (Intel, NVIDIA and AMD GPU backends) as C++17;
- ZenDNN-enabled CPU builds as C++17;
- the standalone gemmstone build as C++20;
- every major framework that embeds oneDNN builds it as C++20 (see
  [Ecosystem](#ecosystem)).

The C++11 baseline now costs more than it saves:

- Developers keep hand-written replacements for standard facilities (see
  [Benefits](#benefits)): `utils::make_unique`, `utils::optional_t`,
  `graph::utils::any_t`, `nstl::index_sequence`, `math::gcd`/`lcm`,
  the `COMPAT_THIS_CAPTURE` lambda-capture macro, and a
  `cpp_compat` shim for `invoke_result` and `uncaught_exceptions`.
- Some code exists twice, once per language mode, behind `__cplusplus`
  checks: 46 checks in 26 files. Its correctness depends on which mode a
  translation unit happens to be compiled in.
- Builds that mix C++11 and C++17 translation units inside one library already
  exist (ZenDNN). This exposes the library to One Definition Rule (ODR)
  violations, described in [Compatibility caveats](#compatibility-caveats).
- The frameworks that embed oneDNN (PyTorch, OpenVINO, TensorFlow, XLA) all
  build as C++20, and every dependency oneDNN can reasonably pick up requires at
  least C++17: Abseil, Protobuf, GoogleTest, LLVM and SYCL 2020.

This RFC proposes to raise the oneDNN build requirement to C++20: starting
from the next minor release, the library, tests and examples are built as
C++20. The public API is not affected: the C API remains C99, and the C++ API
headers stay C++11-compatible (see [C++ API headers](#c-api-headers)).

C++20, rather than C++17, is proposed because the toolchain change is about the
same for both (see [Alternatives](#alternatives)). Moving to C++17 would
already drop the RHEL 8 system compiler (GCC 8.5), and every OS still supported
has a GCC 10 or newer toolchain. C++20 also removes the `COMPAT_THIS_CAPTURE`
shim that C++17 keeps, matches the mode in which the frameworks
build oneDNN, and avoids a second migration RFC later.

## Current State

### Where the C++ standard is set

The table below lists where each standard is selected today (`main`, v3.16
development).

| Location | Standard | Notes |
|:--|:--|:--|
| `CMakeLists.txt` | C++11 | Set only on UNIX/MINGW, only if `CMAKE_CXX_STANDARD` is undefined and SYCL is off. Extensions are off. |
| MSVC (no explicit flag) | C++14 | MSVC defaults to `/std:c++14`. `cmake/platform.cmake` adds `/Zc:__cplusplus`. |
| SYCL builds | C++17 | DPC++ default. `cmake/host_compiler.cmake` passes `-std=c++17` or `/std:c++17` to the host compiler. |
| `src/cpu/CMakeLists.txt`, `src/cpu/x64/CMakeLists.txt` | C++17 | `cxx_std_17` privately for ZenDNN, so C++11 and C++17 objects end up in one library. |
| `cmake/ACL.cmake` | C++14 | Forced for Arm Compute Library builds. |
| `cmake/Threadpool.cmake` | C++17 | Test-only threadpool helper based on Eigen/XLA. |
| `src/gpu/intel/gemmstone/cmake/standalone.cmake` | C++20 | Standalone gemmstone. Its sources carry C++14/17/20 conditional code. |
| `examples/CMakeLists.txt.in` | C++11 | Forces `-std=c++11` for non-SYCL builds. This is the only check that the public headers compile as C++11. |

### Documented requirements

- `README.md`: "C++ compiler with C++11 standard support".
- `doc/common_concepts/api.md`: the C++ API requires C++11 and the C API
  requires C99.
- `doc/getting_started/build_options.md`:
  - lists GNU C++ 8.0, Clang 11.0 and MSVC 19.29 (VS 2019 16.10) as the minimum
    DPC++ host compilers. These build the C++17 host code of SYCL
    configurations today. GCC 8 and Clang 11 are below the C++20 floor proposed
    in [Compiler requirements](#compiler-requirements);
  - requires GCC 11.2+ or Clang 14+ for the ZenDNN build. This is at or above
    the compiler floor proposed in this RFC.
- `.clang-format`: `Standard: Cpp11`.
- The Intel [oneDNN system requirements] page lists Ubuntu 22.04 and 24.04,
  SLES 15 SP4–SP7, RHEL 8, 9 and 10, Fedora 41 and 42, Debian 11 and 12,
  Amazon Linux 2023 and 2025, Rocky 9, WSL 2 and Windows. The page has no
  compiler minimums and is older than the oneAPI 2026 policy described in
  [Supported platforms](#supported-platforms).

[oneDNN system requirements]: https://www.intel.com/content/www/us/en/developer/articles/system-requirements/oneapi-deep-neural-network-library-system-requirements.html

## Ecosystem

### Frameworks and dependencies

The table summarizes what the main consumers and dependencies of oneDNN use as
of December 2026. Sources are linked below the table. Items marked
*unverified* were not confirmed from primary sources.

| Project | Own build | Consumer requirement | Minimum toolchain | How oneDNN is built |
|:--|:--|:--|:--|:--|
| OpenVINO | C++20 by default since Nov 2026. `CMAKE_CXX_STANDARD` can be overridden down to C++17. | Samples default to C++20; headers degrade down to C++11 (*no explicit doc*) | Enforced in CMake for C++20: GCC 10, Clang 14, AppleClang 13, MSVC 19.28, IntelLLVM 2024.2, plus a `<bit>`/`<concepts>`/`<span>` compile check. CMake 3.26. | CPU: fork via `add_subdirectory`, so it inherits **C++20**. GPU: upstream via `ExternalProject_Add`, standard not forwarded, so oneDNN's default (C++11) applies. |
| PyTorch | C++20, required (since Mar 2026; C++17 since 2.1) | LibTorch exports `cxx_std_20` via `TorchConfig.cmake` | Enforced in CMake: GCC 11.3, Clang 16 (Clang 14 fails on C++20 ranges with libstdc++), CMake 3.27. Visual Studio 2022 for Intel GPU builds. | CPU: ideep with oneDNN v3.14.1 via `add_subdirectory`, so **C++20**. XPU: `ExternalProject_Add` v3.14.2 with SYCL, forced `-std=c++20`. |
| TensorFlow | C++20 on Linux, macOS and Windows; C++17 for Android, iOS, ROCm and SYCL | C API is plain C; XLA headers need C++20 | Clang 18 (2.20/2.21), Bazel 7.4+ | Bazel `third_party/mkl_dnn`: v3.7.3 target pinned to `-std=c++17`; v3.14.1 "async" target inherits **C++20**. |
| XLA | C++20 on Linux, macOS and Windows, including SYCL; used actively (concepts, `.contains()`) | Same as TensorFlow | Clang (official configs use LLVM 18), Bazel 8.8. GCC builds are possible but not supported. | Same `third_party/mkl_dnn` rules as TensorFlow. |
| Abseil | C++17 minimum since Feb 2025 | Enforced in `policy_checks.h` | — | — |
| Protobuf | C++17 minimum since v32.0 (Aug 2025) | Enforced in CMake | — | — |
| GoogleTest | C++17 minimum since v1.17.0 (Apr 2025) | Stated in docs only | — | — |
| LLVM | C++17 | Enforced in CMake | — | — |
| SYCL 2020 / DPC++ | C++17 is the base language and the DPC++ default | — | — | — |

Key observations:

- **No major consumer builds oneDNN as C++11.** The CPU paths of OpenVINO and
  PyTorch and the newer TensorFlow/XLA rule compile oneDNN as C++20. This works
  today only because the `CMakeLists.txt` guard leaves a parent-defined
  standard alone. In effect, C++20 builds of oneDNN are tested mostly by
  downstream projects. oneDNN tests them only in reduced scope, outside its CI.
- **The frameworks already require a C++20 toolchain.** The most permissive
  enforced floor among them is OpenVINO's: GCC 10, Clang 14, MSVC 19.28,
  AppleClang 13. The floor proposed here (GCC 10, Clang 14, MSVC 19.29)
  matches it except for one MSVC update (see
  [Compiler requirements](#compiler-requirements)).
- The only consumer path that still builds oneDNN in its default mode is the
  OpenVINO GPU plugin (`ExternalProject_Add`, non-SYCL runtime). OpenVINO's own
  build already requires a C++20 toolchain.
- The TensorFlow configurations that are still C++17 (Android, iOS, ROCm,
  SYCL) and the v3.7.3 rule compile oneDNN through Bazel rules owned by
  TensorFlow/XLA. Those rules need to pass `-std=c++20` for the oneDNN target
  once they take a release with this change. The compilers they use (Clang 18,
  DPC++) support it.
- OpenVINO's user-facing system requirements still mention "GCC 7.5 and above"
  and "Visual Studio 2019 or later". Its CMake enforces the C++20 floor above,
  so those statements are out of date.
- Google's [Foundational C++ Support Policy] moved the whole Abseil, Protobuf
  and GoogleTest stack to C++17 in 2025. The bundled GoogleTest in
  `third_party/` can't be updated past v1.16 without dropping C++11/14 for
  tests.

### Supported platforms

The minimum toolchain is limited by the operating systems oneDNN must support
and the compilers available on them.

- The [oneAPI 2026 release notes] state that oneDNN "will no longer be part of
  the Intel® oneAPI Toolkit starting 2027.0". oneDNN therefore needs its own
  platform policy and is no longer bound by the oneAPI 2027 list.
- The oneAPI 2026 policy (CPU):
  - removed RHEL 8.10, RHEL 9.4, Debian 11 and Fedora 42;
  - deprecated SLES 15 SP5, Ubuntu 22.04, Debian 12 and Fedora 43;
  - supports RHEL 9.6/9.7/10.x, SLES 15 SP5–SP7 and 16.0, Ubuntu 22.04, 24.04
    and 25.04, Fedora 43 and 44, Rocky 10, Debian 11 and 12, Amazon Linux
    2023–2026, Windows 10 and 11, and Windows Server 2019–2025. The supported
    list still shows RHEL 8.10 and Debian 11, which contradicts the removal
    notice;
  - dropped Visual Studio 2019. Visual Studio 2022 (MSVC 19.30+) and 2026 are
    supported;
  - states no compiler minimum. It only requires the distribution's gcc/g++
    with a glibc that matches it.
- OpenVINO supports Ubuntu 22.04, 24.04 and 26.04, RHEL 8 and 9, Windows 10 and
  11, and macOS 12.6+.

Default system compilers of these platforms, checked against distribution
package repositories in December 2026 (RHEL through Rocky Linux, SLES through
openSUSE Leap 15.6, which shares the SLE 15 SP6 base):

| OS | System GCC | System Clang | GCC 10+ available |
|:--|:--|:--|:--|
| RHEL 8 / Rocky 8 | 8.5 | — | `gcc-toolset-10` to `gcc-toolset-16` |
| RHEL 9 / Rocky 9 | 11.5 | — | yes (system) |
| RHEL 10 / Rocky 10 | 14.4 | — | yes (system) |
| SLES 15 SPx | 7 | — | `gcc10` to `gcc13` packages |
| Ubuntu 22.04 | 11 (11.2 at release) | 14 | yes (system) |
| Ubuntu 24.04 | 13.2 | 18 | yes (system) |
| Debian 12 | 12.2 | 14 | yes (system) |
| Amazon Linux 2023 | 11 (*unverified*) | — | yes (system) |
| Windows | — | — | Visual Studio 2022 and 2026 |

The only supported platforms whose *system* compiler is older than GCC 10 are
RHEL 8 and SLES 15. Neither can use its system compiler with a C++17 migration
either, because C++17 would already raise the GCC minimum to 9.1. Both provide
newer GCC versions as vendor-supported add-ons.

Sources:

- OpenVINO:
  - [os_flags.cmake](https://github.com/openvinotoolkit/openvino/blob/995edc05176b09a730c8d1ea3cc0eaa2169200e9/cmake/developer_package/compile_flags/os_flags.cmake#L16-L21)
  - [cxx_standard.cmake](https://github.com/openvinotoolkit/openvino/blob/995edc05176b09a730c8d1ea3cc0eaa2169200e9/cmake/developer_package/compile_flags/cxx_standard.cmake#L19-L57)
  - [system-requirements.rst](https://github.com/openvinotoolkit/openvino/blob/995edc05176b09a730c8d1ea3cc0eaa2169200e9/docs/articles_en/about-openvino/release-notes-openvino/system-requirements.rst)
  - [intel_cpu thirdparty](https://github.com/openvinotoolkit/openvino/blob/8a56a2336508720f17e0c80d2c996f3de41a13d4/src/plugins/intel_cpu/thirdparty/CMakeLists.txt#L152)
  - [openvinotoolkit/openvino#39146](https://github.com/openvinotoolkit/openvino/pull/39146)
- PyTorch:
  - [CMakeLists.txt](https://github.com/pytorch/pytorch/blob/2435648a40bb95f272d7e44017135d07cebf01ce/CMakeLists.txt#L155-L196)
  - [README.md](https://github.com/pytorch/pytorch/blob/2435648a40bb95f272d7e44017135d07cebf01ce/README.md#L166-L167)
  - [FindMKLDNN.cmake](https://github.com/pytorch/pytorch/blob/0e0167be4dbadb3d8c87d3f8545f9966289c5cdf/cmake/Modules/FindMKLDNN.cmake#L69-L197)
  - [TorchConfig.cmake.in](https://github.com/pytorch/pytorch/blob/0e0167be4dbadb3d8c87d3f8545f9966289c5cdf/cmake/TorchConfig.cmake.in#L155-L167)
  - [C++17 switch](https://github.com/pytorch/pytorch/commit/bcb4444cecc6bad23cc4dfd40eb79f0b66310293)
  - [C++20 switch](https://github.com/pytorch/pytorch/commit/3f2311af9670ea06258298f8732a98e98e50bebf)
- TensorFlow and XLA:
  - [TF .bazelrc](https://github.com/tensorflow/tensorflow/blob/32dc091ec295a1e1c8522a25b93b6e951a7c47df/.bazelrc#L381-L514)
  - [XLA tensorflow.bazelrc](https://github.com/openxla/xla/blob/c15be0e15c7234e0a542f091be7551ed14f27ec1/tensorflow.bazelrc#L327-L424)
  - [XLA configure.py](https://github.com/openxla/xla/blob/c15be0e15c7234e0a542f091be7551ed14f27ec1/build_tools/configure/configure.py#L19-L20)
  - [mkl_dnn workspace.bzl](https://github.com/openxla/xla/blob/main/third_party/mkl_dnn/workspace.bzl#L21-L56)
  - [mkldnn_v1.BUILD](https://github.com/openxla/xla/blob/main/third_party/mkl_dnn/mkldnn_v1.BUILD#L145-L147)
  - [tensorflow/tensorflow#130906](https://github.com/tensorflow/tensorflow/pull/130906)
  - [TF build-from-source table](https://github.com/tensorflow/docs/blob/master/site/en/install/source.md#L442-L467)
- Libraries:
  - [Abseil policy_checks.h](https://github.com/abseil/abseil-cpp/blob/485cb766bb42c250bb0f66dbffff7b39f1c477d3/absl/base/policy_checks.h#L74-L82)
  - [Protobuf CMakeLists.txt](https://github.com/protocolbuffers/protobuf/blob/e5bed28d750c106809c00ab179f56ed5826474b0/CMakeLists.txt#L17-L18)
  - [GoogleTest README](https://github.com/google/googletest/blob/be8e93c4af1a74234d7d3e3bc2ff0bfa99443bd5/googletest/README.md#L125-L132)
  - [LLVM CMakeLists.txt](https://github.com/llvm/llvm-project/blob/c64e484d0f8a6d196d95686dcdf4b87c542fb987/llvm/CMakeLists.txt#L85-L102)
- Platforms:
  - [oneAPI 2026 release notes]
  - [oneDNN system requirements]
- SYCL and compiler defaults:
  - [SYCL 2020 specification](https://registry.khronos.org/SYCL/specs/sycl-2020/html/sycl-2020.html)
  - [DPC++ standards conformance](https://www.intel.com/content/www/us/en/docs/dpcpp-cpp-compiler/developer-guide-reference/2025-1/standards-conformance.html)
  - [GCC 11 changes](https://gcc.gnu.org/gcc-11/changes.html)
  - [GCC 16 changes](https://gcc.gnu.org/gcc-16/changes.html)
  - [Clang 16 release notes](https://releases.llvm.org/16.0.0/tools/clang/docs/ReleaseNotes.html)
  - [MSVC /std](https://learn.microsoft.com/en-us/cpp/build/reference/std-specify-language-standard-version)
  - [C++ compiler support (cppreference)](https://en.cppreference.com/w/cpp/compiler_support/20)

[Foundational C++ Support Policy]: https://opensource.google/documentation/policies/cplusplus-support
[oneAPI 2026 release notes]: https://www.intel.com/content/www/us/en/developer/articles/release-notes/oneapi-toolkit/2026.html

Compiler defaults:

- GCC uses `gnu++17` from GCC 11 and `gnu++20` from GCC 16.
- Clang uses `gnu++17` from Clang 16.
- MSVC still defaults to `/std:c++14`. `/std:c++20` is available from Visual
  Studio 2019 16.11.

## Proposal

### Build as C++20 (next minor release)

- The library, tests, benchdnn and examples are compiled as C++20 on all
  platforms and with all runtimes, including SYCL device and host code.
- The library has no API or ABI changes. Only the build requirement changes
  (see [Compiler requirements](#compiler-requirements)). Under the oneDNN
  [versioning policy] this is allowed in a minor release.
- Mixed-standard builds go away:
  - the ZenDNN `cxx_std_17` override becomes redundant;
  - the Arm Compute Library C++14 override is dropped;
  - the in-library `__cplusplus` fallbacks can be deleted.

### C++ API headers

The build requirement does not extend to the public headers in
`include/oneapi/dnnl/`:

- The headers stay C++11-compatible. CI keeps checking this (see
  [Testing](#testing)).
- Existing API is not rewritten with standard library analogues (for example,
  `const std::string &` to `std::string_view`, or pointer and size to
  `std::span`).
- Starting from the next major release (v4.0), the headers may use C++14 and
  later features. A header stops compiling with an older standard only when
  it starts using such a feature; there is no `#error` check on
  `__cplusplus` and no `INTERFACE` `cxx_std_20` on `DNNL::dnnl`. The lowest
  standard the headers compile with is tracked by the header-compatibility
  test and documented.
- The C API stays C99.

[versioning policy]: https://uxlfoundation.github.io/oneDNN/dev_guide_versioning.html

## Compatibility caveats

Each aspect below lists the potential issue and the current state of the
repository.

### C API and ABI

- **Potential:** none. C has no notion of the C++ standard, and `extern "C"`
  symbols are not mangled.
- **Repository:** the library ABI is the C API. The C++ API headers are
  header-only wrappers over it, and no `.hpp` in `include/` contains
  `DNNL_API`. **No impact.**

### C++ API headers (source compatibility)

- **Potential:** a header that uses a C++17 or C++20 construct breaks older
  consumers.
- **Repository:** the headers compile as C++11 today, and
  `examples/CMakeLists.txt.in` checks it. A dedicated header-compatibility
  test keeps that check after examples move to C++20. **No impact.**
- **Interop headers:** `dnnl_sycl.hpp` already implies C++17 through SYCL
  2020. `dnnl_ocl.hpp`, `dnnl_threadpool.hpp` and the graph headers follow
  `dnnl.hpp`.

### `threadpool_iface` (C++ binary interface)

`dnnl_threadpool_iface.hpp` is the only C++-level binary contract. The user
implements a virtual interface that the library calls, and it involves
`std::function<void(int, int)>`, `std::shared_ptr` and a vtable.

- **Potential: standard library layout.** libstdc++, libc++ and the MSVC STL
  keep the layouts of `std::function` and `std::shared_ptr` independent of the
  `-std` mode. The libstdc++ dual ABI (`_GLIBCXX_USE_CXX11_ABI`) and the libc++
  ABI version are controlled separately from `-std`. MSVC guarantees binary
  compatibility across `/std` modes within VS 2015–2026.
- **Potential: inline variables.** `static constexpr uint64_t ASYNCHRONOUS` is
  an implicitly inline variable since C++17. In C++11 it needs an out-of-line
  definition when ODR-used.
- **Repository:** the vtable layout does not depend on the standard. All
  current uses of `ASYNCHRONOUS` (`src/common/dnnl_thread.hpp`,
  `src/cpu/threadpool/stream_impl.hpp`,
  `src/cpu/aarch64/acl_threadpool_scheduler.cpp`, benchdnn) are bitwise
  value uses, not ODR-uses. **No impact.** A C++11 threadpool implementation
  keeps working with a C++20 library.

### Exported internal C++ symbols

- **Potential:** C++17 adds `noexcept` to the function type, so a function
  pointer parameter declared `noexcept` mangles differently. C++20 adds
  `char8_t`, which mangles differently from `char`.
- **Repository:** 29 internal headers export C++ symbols through `DNNL_API`
  for tests only, for example the `bfloat16_t`, `float8_t` and `float4_t`
  operators. None of them take function-pointer or `char8_t` parameters, and
  tests are always rebuilt together with the library. These are not a
  supported interface, and their removal from the export list is already in
  progress. **No impact.**

### Standard library ABI per toolchain

- **libstdc++:** C++20 library support is labelled experimental in the GCC
  versions at the proposed floor, so the layout of C++20-only library types
  may change between GCC releases ([libstdc++ ABI notes]). This matters only
  for C++20 library types that cross a library boundary, which oneDNN does not
  do. The C++ API stays header-only over the C API, so any standard library
  types in it are compiled entirely on the consumer side.
- **libc++ and MSVC STL:** no `-std`-dependent ABI changes for the types
  oneDNN exposes.
- **Repository:** prebuilt binaries are attached to GitHub releases by
  `.github/workflows/release-binaries.yml`:
  - Linux x64 is built in the `manylinux_2_28` container (RHEL 8 baseline)
    with its `gcc-toolset-14`, either directly or as the GCC installation of
    the oneAPI DPC++/C++ Compiler (`--gcc-toolchain`);
  - Linux RV64 is cross-compiled with GCC 14 on Ubuntu 24.04;
  - Windows x64 is built with Visual Studio 2022 and the oneAPI compiler.

  All of them are already above the proposed floor. A toolset links the newer
  runtime parts statically and keeps the system `libstdc++` symbol
  requirements. The oneAPI `onednn` PyPI wheels are built differently: the
  2026.1.1 `libdnnl.so` is built against GCC 8.5 (RHEL 8 system compiler)
  and requires at most `GLIBC_2.17` and `GLIBCXX_3.4.21`. GCC 8.5
  `libstdc++` has no C++20 library headers, so that build would need
  `gcc-toolset-10` or later. The migration should check the `GLIBC`,
  `GLIBCXX` and `CXXABI` symbol versions of the shipped binaries
  (`objdump -T`).

[libstdc++ ABI notes]: https://gcc.gnu.org/onlinedocs/libstdc++/manual/abi.html

### Aligned `new`

- **Potential:** since C++17, `new T` for a type with
  `alignof(T) > __STDCPP_DEFAULT_NEW_ALIGNMENT__` calls the aligned
  `operator new(size_t, align_val_t)`. If such an object is allocated in a
  C++17+ translation unit and freed in a C++11 one, the allocation and
  deallocation functions don't match.
- **Repository:**
  - 83 `alignas` uses in 13 files.
  - Most heap types derive from `c_compatible`, which defines its own
    `operator new`/`delete`. Those are not affected.
  - The mismatch is possible today only in ZenDNN mixed builds, and the
    migration removes them.
  - After migration, plain `new` on an over-aligned type is correct by
    default, which removes a class of latent under-alignment bugs.

### ODR in mixed-standard builds

- **Potential:** an inline function or class whose definition depends on
  `__cplusplus` takes different forms in C++11 and C++17/20 translation units.
  That is an ODR violation, which the linker silently resolves to one of the
  forms.
- **Repository:**
  - `src/common/optional.hpp` makes `utils::optional_t` either
    `std::optional` or a custom class depending on `__cplusplus`. Its layout
    and semantics differ between the two. It is used only in graph today,
    about 60 uses in `src/graph/backend/dnnl`, so the ZenDNN mixed build does
    not hit it yet. `cpp_compat.hpp` has the same pattern.
  - 26 classes, all in `src/gpu/intel`, declare
    `operator==(...) = default` only under `__cplusplus >= 202002L`, so their
    interface differs between modes.
  - The migration removes these fallbacks and the hazard with them.

### Language behaviour changes

C++17 changes:

- **Evaluation order (P0145):** C++17 sequences the operands of `<<`, `>>`,
  `=`, `[]` and member calls. Code that relied on unspecified order could
  change behaviour. Existing tests cover this; the risk is considered low.
- **Guaranteed copy elision:** behaviour-preserving. It also allows returning
  non-movable types.
- **`std::byte`:** `using namespace std;` together with the Windows SDK
  `byte` typedef can become ambiguous. Only two examples use
  `using namespace std;` (`cross_engine_reorder.cpp`, `gpu_opencl_interop.cpp`)
  and neither includes `<windows.h>`. Low risk.

C++20 changes:

- **Implicit `this` capture:** capturing `this` through `[=]` is deprecated.
  `src/common/compiler_workarounds.hpp` already provides
  `COMPAT_THIS_CAPTURE`, used 262 times in 105 files, which expands to
  `, this` only in C++20. After migration it becomes a plain `[=, this]`.
- **Rewritten comparison operators:** `a == b` also considers `b == a`, and
  `!=` is synthesized from `==`. Asymmetric or non-`const` member
  `operator==` overloads can become ambiguous. Compilers warn
  (`-Wambiguous-reversed-operator`).
- **Deprecated conversions:** arithmetic and comparison between different
  enumeration types, or between an enumeration and a floating-point type, are
  deprecated and warned about by default in C++20. Compound assignment to
  `volatile` is deprecated; there are 52 `volatile` mentions to review. Both
  matter for `-Werror` builds.
- **Aggregates:** a class with any user-declared constructor, including
  `= default` or `= delete`, is no longer an aggregate (P1008).
- **`char8_t`:** `u8"..."` literals change type. There are none in the tree
  (the `"u8"` matches are data type names).
- **Removed exception specifications and library features:**
  - `throw()` is removed. It appears 12 times in
    `src/gpu/amd/sycl_hip_utils.hpp` and `src/gpu/nvidia/sycl_cuda_utils.hpp`,
    which are already compiled as C++17, and is replaced with `noexcept`.
  - `std::uncaught_exception` and `std::result_of` are removed. They appear
    only in `cpp_compat.hpp` and the gemmstone utilities, both of which already
    have C++20 paths.
  - Out-of-line definitions of `static constexpr` members are deprecated
    (since C++17). There are three: `rvv_softmax.cpp`, `brgemm_ir_tmul.cpp`
    and gemmstone `generator.cpp`.
  - There is no use of `std::auto_ptr`, `random_shuffle`, `bind1st`/`bind2nd`,
    `unary_function`, `is_pod` or `register`.

The changes are mechanical. PyTorch, OpenVINO and XLA already compile oneDNN as
C++20, and gemmstone and part of `src/gpu/intel` already have C++20 code paths,
so the remaining work is expected to be small. The first step is a
`-Werror` C++20 build on GCC, Clang and MSVC to list it.

### Third-party code

- All bundled dependencies already compile as C++20 in framework builds, or
  have `__cplusplus` paths for it: gtest, ittnotify, kleidiai, level_zero,
  mdapi, ngen, opencl, spdlog, xbyak, xbyak_aarch64, xbyak_riscv.
- kleidiai sets `KLEIDIAI_OPS_CXX_STANDARD 11` for its own sources, and that
  can stay.
- Arm Compute Library requires C++14 and is expected to build as C++20
  (*unverified*).

### Framework and from-source consumers

- OpenVINO CPU, PyTorch CPU and XPU, and TensorFlow/XLA on Linux, macOS and
  Windows already build oneDNN as C++20, so there is no change for them.
- The OpenVINO GPU plugin builds oneDNN through `ExternalProject_Add` and the
  oneDNN default standard. It moves from C++11 to C++20, and OpenVINO's own
  build already requires a C++20 toolchain.
- OpenVINO accepts GCC 10 (RHEL 8 users of `gcc-toolset-10`), which is why
  the proposed GCC minimum is 10.
- The TensorFlow/XLA Bazel rules for C++17 configurations (Android, iOS, ROCm,
  SYCL, and the v3.7.3 target) need `-std=c++20` on the oneDNN target.
- Parent projects that set `CMAKE_CXX_STANDARD` to 11, 14 or 17 and include
  oneDNN through `add_subdirectory` must keep working. This is why oneDNN
  sets the standard per target (see [Build system](#build-system)) instead of
  rejecting the parent setting.

## Compiler requirements

The table shows the first version with each C++20 feature that oneDNN is
likely to use (from [cppreference](https://en.cppreference.com/w/cpp/compiler_support/20)).

| Toolchain | Current minimum | Proposed minimum | Concepts | `<span>`, `<bit>` | `<ranges>` | `<format>` |
|:--|:--|:--|:--|:--|:--|:--|
| GCC / libstdc++ | 8.0 | **10** | 10 | 10 | 10 | 13 |
| Clang / libc++ | 11.0 | **14** | 10 | 7 / 9 | 16 | 17 |
| MSVC | 19.29 (VS 16.10) | **19.29 (VS 16.11)** | 19.23 | 19.26 | 19.29 | 19.29 |
| Intel oneAPI DPC++/C++ | (per oneAPI release) | 2024.2 (as OpenVINO) | yes | yes | yes | yes |
| Apple Clang | (not documented) | **Xcode 13** | yes | yes | — | — |

Proposed minimums:

- **GCC 10** (up from 8.0), the first release with concepts, `<span>`,
  `<bit>` and defaulted comparisons, and OpenVINO's C++20 floor. GCC 11 is
  the system compiler on RHEL 9, Ubuntu 22.04 and Amazon Linux 2023.
  RHEL 8 users need `gcc-toolset-10` or later; SLES 15 users need the
  Development Tools module compiler.
- **Clang 14** (up from 11.0), OpenVINO's C++20 floor. It is the system
  Clang on Ubuntu 22.04 and the ZenDNN minimum.
- **MSVC 19.29 / VS 2019 16.11** (up from 16.10, same major compiler
  version). 16.11 is the first release with `/std:c++20`; 16.10 only has
  `/std:c++latest`. oneAPI 2026 already supports only Visual Studio 2022 and
  2026.
- **Apple Clang from Xcode 13** (newly documented, matching OpenVINO; CI
  already uses macOS 15).
- **CMake 3.13** (unchanged). `CMAKE_CXX_STANDARD 20` and `cxx_std_20` have
  been available since CMake 3.12, so the C++ standard change does not require
  a CMake bump. On MSVC, CMake before 3.20.4 maps C++20 to `/std:c++latest`;
  3.20.4 and later use `/std:c++20` for MSVC 19.29.30129 (VS 16.11) or newer.
  `/std:c++latest` also enables C++23 preview features, so with older CMake
  `cmake/platform.cmake` passes `/std:c++20` explicitly.

Features to avoid at these minimums, enforced in code review and, where
possible, by `.clang-tidy`:

- `std::bit_cast` (GCC 11, libc++ 14). If needed, `utils::bit_cast` can
  forward to it when `__cpp_lib_bit_cast` is defined and keep the `memcpy`
  fallback otherwise;
- `using enum` (GCC 11);
- `<format>` (GCC 13, libc++ 17);
- `<ranges>` views beyond simple algorithms: Clang before 16 fails on some
  views with libstdc++, which is why PyTorch requires Clang 16;
- `std::source_location` (needs Clang 15 with libstdc++, libc++ 16);
- modules and coroutines;
- `std::jthread`/`std::stop_token` and calendar/time-zone `<chrono>`;
- floating-point `std::to_chars`/`from_chars`;
- parallel algorithms (`std::execution`), which need TBB with libstdc++;
- `std::pmr` (incomplete in libc++ before 16).

`<filesystem>` is allowed in tests and tools, but not in the library itself,
to keep the library free of filesystem dependencies.

## Benefits

The tables list the main candidates. Counts cover `src/`, `tests/` and
`examples/` on `main`. Migration is incremental and opportunistic. The initial
change only removes the shims that can no longer be kept; everything else
follows in normal development.

C++14/17 facilities:

| Facility | Replaces | Occurrences |
|:--|:--|:--|
| `std::make_unique` (C++14) | `utils::make_unique` (`src/common/utils.hpp`) | 320 in 160 files |
| `std::optional` | `utils::optional_t` and its custom fallback | ~60 (graph) |
| `std::any` | `graph::utils::any_t` (`src/graph/utils/any.hpp`) | 79 in 30 files |
| `std::gcd`, `std::lcm` | `math::gcd`/`lcm` plus a copy in `graph/utils/utils.hpp` | 74 in 40 files |
| `std::index_sequence` (C++14) | `nstl::index_sequence`/`make_index_sequence` | — |
| `std::invoke_result`, `std::uncaught_exceptions` | `cpp_compat.hpp` | 5 |
| Fold expressions | Recursive variadic `utils::one_of`/`everyone_is` | 3246 + 777 call sites (no call-site change) |
| `if constexpr` | `enable_if` overload pairs and tag dispatch | 267 `enable_if` in 45 files |
| `_v` / `_t` traits | `std::is_same<...>::value` etc. | 126 in 40 files |
| Structured bindings | `std::tie`, `.first`/`.second` | 66 `tie`; ~1300 `.first`/`.second` |
| Nested namespaces | `namespace dnnl { namespace impl { ... } } }` | ~2100 files |
| `[[maybe_unused]]` | `UNUSED`/`MAYBE_UNUSED` macros (`z_magic.hpp`) | 374 in 215 files |
| `[[nodiscard]]` | Manual `status_t` checks | `status_t` returns |
| `[[fallthrough]]` | `// fallthrough` comments | — |
| `inline` variables | Out-of-line `constexpr` definitions and function-local statics in headers | 3 deprecated definitions |
| `std::size`, `std::clamp` | `sizeof(a) / sizeof(a[0])`, `nstl::min(nstl::max(...))` | 32 array-size idioms |
| `std::string_view` | `const std::string &` parameters on parsing paths (benchdnn, graph) | — |
| Class template argument deduction | `std::pair<int, int>(a, b)`, helper `make_*` functions | — |
| Aligned `new` | Manual over-aligned allocation | 83 `alignas` |

C++20 facilities:

| Facility | Replaces | Occurrences |
|:--|:--|:--|
| `[=, this]` | `COMPAT_THIS_CAPTURE` (`src/common/compiler_workarounds.hpp`) | 262 in 105 files |
| Concepts and `requires` | `enable_if` constraints that `if constexpr` cannot replace | part of 267 `enable_if` |
| Defaulted comparisons | Hand-written member-wise `operator==` on descriptors, keys and configs; C++20-guarded `= default` | 26 guarded |
| `std::span` | Pointer-and-size parameter pairs | — |
| `<bit>` (`popcount`, `countl_zero`, `has_single_bit`) | Custom bit-manipulation helpers and compiler builtins | — |
| Designated initializers | Positional aggregate initialization of configuration structs | — |
| `contains`, `starts_with`, `ends_with` | `find(...) != end()`, `rfind(prefix, 0) == 0` | — |
| `consteval`, `constinit`, `using enum` | Macros and verbose enumerator qualification | — |

Representative before/after examples:

```cpp
// Before: two SFINAE overloads.
template <typename T, typename std::enable_if<std::is_integral<T>::value,
                              int>::type = 0>
T f(T x) { return x; }
template <typename T, typename std::enable_if<!std::is_integral<T>::value,
                              int>::type = 0>
T f(T x) { return -x; }

// After.
template <typename T>
T f(T x) {
    if constexpr (std::is_integral_v<T>) return x;
    else return -x;
}
```

```cpp
// Before: a constraint expressed through SFINAE.
template <typename T,
        typename = typename std::enable_if<std::is_arithmetic<T>::value>::type>
T clip(T x, T lo, T hi);

// After.
template <typename T>
    requires std::is_arithmetic_v<T>
T clip(T x, T lo, T hi);
```

```cpp
// Before: recursive one_of.
template <typename T, typename U>
constexpr bool one_of(T val, U item) { return val == item; }
template <typename T, typename U, typename... Args>
constexpr bool one_of(T val, U item, Args... rest) {
    return val == item || one_of(val, rest...);
}

// After: fewer template instantiations.
template <typename T, typename... Args>
constexpr bool one_of(T val, Args... items) {
    return ((val == items) || ...);
}
```

```cpp
// Before.
struct tile_t {
    dim_t block;
    dim_t stride;
    bool operator==(const tile_t &other) const {
        return block == other.block && stride == other.stride;
    }
};

// After.
struct tile_t {
    dim_t block;
    dim_t stride;
    bool operator==(const tile_t &) const = default;
};
```

```cpp
// Before.
namespace dnnl {
namespace impl {
namespace cpu {
namespace x64 {
...
} // namespace x64
} // namespace cpu
} // namespace impl
} // namespace dnnl

// After.
namespace dnnl::impl::cpu::x64 {
...
} // namespace dnnl::impl::cpu::x64
```

```cpp
// Before.
auto it = map.find(key);
if (it != map.end()) use(it->first, it->second);

// After.
if (auto it = map.find(key); it != map.end()) {
    const auto &[k, v] = *it;
    use(k, v);
}
```

Other benefits:

- **Fewer configurations.** A single language mode removes the C++11/C++14/
  C++17 build matrix differences between platforms and runtimes. MSVC, GCC and
  SYCL builds see the same code, and it is the code the frameworks build.
- **One migration.** Moving to C++17 now would need a second build-requirement
  change and RFC to get to the frameworks' mode.
- **Contributor experience.** New contributors, including those coming from
  frameworks already on C++20, no longer have to learn oneDNN replacements
  for standard facilities.
- **Dependencies.** The bundled GoogleTest can move to v1.17 or later, and
  Abseil and Protobuf become possible dependencies for tooling if ever needed.
- **Compile time.** Fold expressions, `if constexpr` and concepts reduce
  template instantiation depth and SFINAE overload resolution in heavily used
  utilities.

## Build system

- `CMakeLists.txt`:
  - default `CMAKE_CXX_STANDARD` to 20 on all platforms, including MSVC,
    instead of 11 on UNIX only;
  - add `cxx_std_20` as a `PRIVATE` compile feature of the internal object
    libraries, so that a parent `CMAKE_CXX_STANDARD` of 11, 14 or 17 is raised
    for oneDNN targets only;
  - reject a configured `CMAKE_CXX_STANDARD` below 20 with a clear message
    when oneDNN is the top-level project;
  - check the compiler against the minimums above, as OpenVINO does.
- `cmake/host_compiler.cmake` and the SYCL configuration: pass `-std=c++20` or
  `/std:c++20` to both the DPC++ compiler and the host compiler.
- `cmake/platform.cmake`: pass `/std:c++20` on MSVC when CMake is older than
  3.20.4, which would otherwise use `/std:c++latest`.
- `cmake/ACL.cmake`: drop the C++14 override.
- `src/cpu/CMakeLists.txt`, `src/cpu/x64/CMakeLists.txt`: drop the ZenDNN
  `cxx_std_17` overrides.
- `src/gpu/intel/gemmstone/cmake/standalone.cmake`: unchanged, since it is
  already C++20.
- `examples/CMakeLists.txt.in`: build examples as C++20. Add one dedicated
  header-compatibility target (see [Testing](#testing)).
- `.clang-format`: `Standard: c++20`. No formatting changes are expected.
- `.clang-tidy`: enable the modernize checks matching the facilities above
  (`modernize-concat-nested-namespaces`, `modernize-type-traits`,
  `modernize-make-unique`, `modernize-use-nodiscard`,
  `modernize-use-constraints`, `modernize-use-starts-ends-with`) for new code.
- No `INTERFACE` `cxx_std_20` on `DNNL::dnnl`, so consumers keep their own
  standard.

## Documentation

- `README.md`: "C++ compiler with C++20 standard support", plus the compiler
  minimums.
- `doc/getting_started/build_options.md`: list the minimum compilers for all
  builds, not only DPC++ host compilers. The separate ZenDNN compiler
  requirement becomes redundant.
- `doc/getting_started/system_requirements.md`: list the supported operating
  systems and compilers, since oneDNN no longer follows the oneAPI toolkit
  list from 2027.0. Besides the platforms in
  [Supported platforms](#supported-platforms), the list should cover the
  distributions that package oneDNN in their default repositories
  (per [Repology], December 2026):
  - Debian 13 and later, and Debian derivatives: Ubuntu 24.04 and later,
    Raspberry Pi OS, Devuan, Kali, Parrot, PureOS, Deepin, Apertis;
  - Fedora 41 and later, and EPEL 9 for RHEL 9 (oneDNN 2.7.5);
  - openSUSE Tumbleweed and Leap 15.5/15.6 (oneDNN 3.0.1);
  - Arch Linux and derivatives (Manjaro, Artix), Gentoo, OpenMandriva, ALT
    Linux, openEuler (oneDNN 2.6), NixOS and GNU Guix;
  - FreeBSD;
  - Homebrew on macOS and MSYS2 on Windows;
  - source package managers: vcpkg, Spack, xrepo.

  Packagers build new oneDNN releases with the distribution compiler. All
  distributions that track recent oneDNN releases ship GCC 10 or later.
  Stable releases that froze an older oneDNN (for example openSUSE Leap 15,
  openEuler, Ubuntu 22.04, Debian 12) don't take new upstream versions and
  are not affected.
- `doc/common_concepts/api.md`: the C++ API requires C++11. From v4.0, it
  states the lowest standard the headers are verified to compile with, as
  reported by the header-compatibility test.
- Release notes: announce the build-requirement change, and that the C++ API
  headers may use C++14 and later features starting from v4.0.

[Repology]: https://repology.org/project/onednn/versions

## Testing

- All CI configurations build as C++20. This needs no new configurations,
  since the compiler flag changes and the matrix stays the same. Jobs with
  `-Werror` catch the C++20 deprecation warnings listed above.
- A header-compatibility test compiles every public `.hpp` as C++11 and C++17
  (GCC and Clang) and as C++14 (MSVC default). It replaces the implicit check
  that `examples/` provides today and pinpoints the change that breaks a
  specific standard. Before v4.0, any failure is a compatibility break and
  must be fixed. From v4.0, a failure is accepted deliberately and the
  documented lowest standard is raised.
- A CI job at the minimum compilers (GCC 10, Clang 14, MSVC 19.29) protects
  the floor.
- A check that the `GLIBC`, `GLIBCXX` and `CXXABI` symbol versions of the
  prebuilt binaries do not change.

## Alternatives

1. **Status quo (C++11).** Keeps the shims and the hidden mixed-standard ODR
   hazards, and blocks GoogleTest updates. Consumers gain nothing from it,
   since none of them build oneDNN as C++11 except one `ExternalProject`
   default.
2. **C++14.** It is the MSVC default and needs no MSVC flag. However, it
   brings only `std::make_unique`, generic lambdas and relaxed `constexpr`,
   leaves the `optional`/`any`/`invoke_result` shims in place, and doesn't
   match SYCL. That is half the cost for a fraction of the benefit.
3. **C++17.** It needs GCC 9.1 for a
   non-experimental C++17 library, so it also drops the RHEL 8 system compiler
   (GCC 8.5) and the SLES 15 system compiler (GCC 7.5). It would keep Clang
   11–13 and GCC 9 working. However, it keeps the `COMPAT_THIS_CAPTURE` shim,
   still differs from the mode in which the frameworks build oneDNN, and
   requires a second migration later. It is the fallback if a required
   platform cannot provide GCC 10 or Clang 14.
4. **Build change in v4.0.** This delays all internal benefits until the
   next major release, with no compatibility gain, since the build
   requirement can change in a minor release.

## Execution plan

1. Release notes for the current minor release: announce the build-requirement
   change and the v4.0 C++ API headers policy.
2. Build system and docs PR:
   - CMake changes and compiler checks;
   - fixes for C++20 warnings found by `-Werror` builds;
   - `.clang-format`;
   - header-compatibility test;
   - minimum-compiler CI job.
3. Removal of the shims and `__cplusplus` fallbacks listed in
   [Benefits](#benefits) and [Language behaviour changes](#language-behaviour-changes),
   in mechanical PRs.
4. Opportunistic modernization in normal development, guided by
   `.clang-tidy`. There will be no repository-wide rewrites beyond step 3,
   except possibly one nested-namespace commit if maintainers agree.

## Open questions

1. Which operating systems does oneDNN support once it leaves the oneAPI
   toolkit in 2027.0? Is a vendor-provided compiler (`gcc-toolset` on RHEL 8,
   the Development Tools module on SLES 15) acceptable where the system
   compiler is older than GCC 10?
2. Is raising the minimums to GCC 10 and Clang 14 acceptable in a minor
   release? Are there users who still build oneDNN with Clang 11–13 or
   GCC 9, for example in aarch64, RISC-V or other cross toolchains?
3. Will any oneAPI 2026.x update take a oneDNN release with this change? If
   so, its `onednn` PyPI wheel build has to move from GCC 8.5 to
   `gcc-toolset-10` or later.
4. Should a repository-wide nested-namespace conversion (about 2100 files) be
   done in one commit, or left to happen opportunistically? A single commit
   breaks `git blame` locality and conflicts with open PRs. It can be listed
   in `.git-blame-ignore-revs`.
