# Bazel 使用说明

本项目使用 **Bazel** 作为唯一构建系统。下面从“为什么用 Bazel”、“核心概念”和“在本仓库中的用法”三个角度做一个简要说明。

---

## 1. 为什么选择 Bazel

和传统的 Make/CMake 相比，Bazel 主要有几点优势，尤其适合本仓库这种大型 C++/多语言工程：

- **可重复构建（Reproducible Builds）**
  - 构建规则采用声明式的 BUILD / MODULE.bazel 文件；
  - 依赖版本固定在 `MODULE.bazel` 中（Abseil、BoringSSL、Highway 等），使得不同机器上只要 Bazel 版本匹配，就能得到一致的构建结果。

- **增量构建与强缓存**
  - Bazel 按“目标（target）”粒度缓存构建结果，自动跟踪输入文件变化；
  - 只重新编译有改动的目标，大大加快开发迭代速度；
  - 测试也按目标缓存，未改动的测试可以被跳过。

- **跨语言与跨平台支持**
  - 本仓库主要是 C++，但也包含 Go/Java proto 等；
  - Bazel 自带规则或通过规则仓库（rules_cc、rules_go、rules_proto 等）统一管理多语言编译链；
  - 同一套 BUILD 规则可以在 Linux/macOS/Windows 上使用。

- **远程执行和分布式缓存（可选）**
  - 对于大型工程或 CI 系统，可以配置远程构建和远程缓存，进一步提升构建速度；
  - Google 内部使用的 Blaze 与 Bazel 类似，本仓库本身也延续了这套构建理念。

对于做密码协议/系统实现的研究型代码来说，稳定且可重复的构建环境非常重要，这也是本项目选择 Bazel 的主要原因之一。

---

## 2. Bazel 的核心概念

结合本仓库中常见文件做一个快速扫盲。

### 2.1 WORKSPACE / MODULE.bazel

- 传统 Bazel 使用 `WORKSPACE` 声明外部依赖，本项目使用的是 **Bzlmod**（模块化依赖管理）；
- `MODULE.bazel` 中通过 `module()` 和 `bazel_dep()` 声明：
  - 当前模块名：`distributed_point_functions`；
  - 外部依赖：Abseil（`abseil-cpp`）、`boringssl`、`googletest`、`highway` 等；
  - 额外 http_archive 依赖：`com_github_google_iree`、`com_github_google_farmhash`、`com_github_google_shell-encryption` 等；
- 你可以把 `MODULE.bazel` 类比为 CMake 中的顶层 `CMakeLists.txt` + 外部依赖清单。

### 2.2 BUILD 文件与 target

- 每个目录下的 `BUILD` / `BUILD.bazel` 文件描述该目录中的**构建目标（target）**；
- 目标类型主要有：
  - `cc_library`：C++ 静态/共享库；
  - `cc_binary`：可执行文件；
  - `cc_test`：测试二进制（Bazel 会以测试的方式运行）；
  - `proto_library` / `cc_proto_library` / `go_proto_library` 等：Protobuf 相关规则；
- 例子（`dpf/BUILD` 中）：
  - `//dpf:distributed_point_function` 是一个 `cc_library`；
  - `//dpf:distributed_point_function_test` 是对应的单元测试 `cc_test`；
  - `//experiments:synthetic_data_benchmarks` 是一个 `cc_binary`，用于跑微基准实验。

### 2.3 标签（Label）

- Bazel 用 **label** 唯一标识一个目标，形式为：
  - `//package/path:target_name`
- 在本项目中：
  - `//dpf:distributed_point_function` 表示 `dpf/BUILD` 里的 `distributed_point_function` 目标；
  - `//pir/testing:pir_selection_bits_test` 表示 `pir/testing/BUILD` 中的测试目标。

理解这些概念后，你就可以自由选择只构建/测试某几个子模块，而不是一次性构建全部代码。

---

## 3. 在本仓库中使用 Bazel

以下命令都在项目根目录执行（含有 `MODULE.bazel` 的目录）。

### 3.1 安装 Bazel

- 到官方文档：<https://docs.bazel.build/versions/master/install.html>
- 按操作系统选择对应的安装方式（安装 Bazelisk 通常更推荐，可自动选择合适的 Bazel 版本）。

### 3.2 运行全部测试

```bash
bazel test //...
```

- `//...` 表示“当前模块中的所有 target”；
- 适合初次 clone 仓库或大改之后的全面回归测试。

### 3.3 只构建或测试某个子模块

例如：

1. 只跑 DPF 核心测试：

```bash
bazel test //dpf:distributed_point_function_test
```

2. 只构建实验用基准程序，不运行：

```bash
bazel build //experiments:synthetic_data_benchmarks
```

3. 构建并运行基准程序（带优化）：

```bash
bazel run -c opt //experiments:synthetic_data_benchmarks -- --help
```

- `-c opt`：使用优化编译（适合性能测试）；
- `--` 之后的参数会原样传给二进制程序本身。

### 3.4 指定 C++ 标准与编译选项

仓库中的示例命令：

```bash
bazel run --cxxopt=-std=c++17 -c opt --dynamic_mode=off \
  //experiments:synthetic_data_benchmarks -- [options]
```

说明：
- `--cxxopt=-std=c++17`：强制使用 C++17 标准；
- `-c opt`：优化编译；
- `--dynamic_mode=off`：禁用动态链接（全部静态链接），方便在某些环境下部署或做更稳定的基准测试。

在日常开发中，通常写作：

- Debug 构建：`bazel test //dpf:distributed_point_function_test`（默认是 fastbuild）；
- Release/性能测试：`bazel test -c opt //dpf:distributed_point_function_test`。

---

## 4. 与 CMake/Make 的对比总结

简单对比可帮助你在脑海中建立映射：

- **配置文件位置**
  - CMake：多个 `CMakeLists.txt`；
  - Bazel：每个包目录一个 `BUILD`，最顶层 `MODULE.bazel` 管外部依赖；

- **目标声明方式**
  - CMake：`add_library(...)`, `add_executable(...)` 等；
  - Bazel：`cc_library`, `cc_binary`, `cc_test` 等 rule；

- **依赖管理**
  - CMake：一般依赖系统包管理器或手动下载第三方库；
  - Bazel：在 `MODULE.bazel` / `WORKSPACE` 中集中声明，自动下载/缓存；

- **构建命令**
  - CMake：`cmake .. && make` 或 `ninja`；
  - Bazel：`bazel build //pkg:target` / `bazel test //pkg:target` / `bazel run //pkg:bin`；

理解这些之后，你只要把“写 BUILD 规则”当成“写 CMakeLists”的替代品即可；日常开发则主要使用 `bazel build/test/run` 三个命令。

---

## 5. 对你后续开发的建议

- 首先熟悉几个核心 BUILD 目标：
  - `//dpf:distributed_point_function`
  - `//dpf/internal:evaluate_prg_hwy`
  - `//pir/...` 中与你课题最相关的模块；
- 任何时候在改动某个模块，优先跑对应的 `cc_test` 目标；
- 如果你要增加新的源文件：
  1. 在对应目录下创建 `.cc/.h`；
  2. 编辑该目录的 `BUILD` 文件，给相关 `cc_library`/`cc_binary` 加上新的源文件；
  3. 用 `bazel build` 或 `bazel test` 验证是否通过。

这样可以避免“本地能编译、CI 过不了”等问题，也便于导师或合作者在其他机器上复现你的结果。
