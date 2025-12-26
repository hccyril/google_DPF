/*
 * Copyright 2021 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef DISTRIBUTED_POINT_FUNCTIONS_DPF_DISTRIBUTED_POINT_FUNCTION_H_
#define DISTRIBUTED_POINT_FUNCTIONS_DPF_DISTRIBUTED_POINT_FUNCTION_H_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/absl_check.h"
#include "absl/meta/type_traits.h"
#include "absl/numeric/int128.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "dpf/aes_128_fixed_key_hash.h"
#include "dpf/distributed_point_function.pb.h"
#include "dpf/internal/evaluate_prg_hwy.h"
#include "dpf/internal/maybe_deref_span.h"
#include "dpf/internal/proto_validator.h"
#include "dpf/internal/value_type_helpers.h"
#include "google/protobuf/repeated_ptr_field.h"
#include "hwy/aligned_allocator.h"

namespace distributed_point_functions {

// Type trait for all supported types. Used to provide meaningful error messages
// in std::enable_if template guards.
// [翻译] 支持的所有值类型的类型萃取，用在 std::enable_if 的模板约束中，以便在类型不支持时给出更有意义的错误信息。
// [参数说明] T: 候选类型；若 T 可作为 DPF 的输出类型，则 is_supported_type<T>::value 为 true。
template <typename T>
using is_supported_type = dpf_internal::is_supported_type<T>;
// [翻译] is_supported_type_v 是 is_supported_type<T>::value 的简写，便于在 enable_if 中书写。
// [返回说明] 为编译期常量布尔值，指示 T 是否受支持。
template <typename T>
constexpr bool is_supported_type_v = is_supported_type<T>::value;

// Converts a given Value to the template parameter T.
//
// Returns INVALID_ARGUMENT if the conversion fails.
// [翻译] 将通用的 Value proto 转换为模板参数类型 T。
// [参数说明] value: 承载任意值的 protobuf，类型需与 T 对应。
// [返回说明] 成功时返回 T 类型的值；若编码不匹配或越界，则返回 INVALID_ARGUMENT。
template <typename T, typename = absl::enable_if_t<is_supported_type_v<T>>>
absl::StatusOr<T> FromValue(const Value& value) {
  return dpf_internal::ValueTypeHelper<T>::FromValue(value);
}

// ToValue Converts the argument to a Value.
// [翻译] ToValue：将 C++ 中的值转换为通用的 Value proto 表达。
// [参数说明] input: 任意受支持的 C++ 类型值 T。
// [返回说明] 返回编码后的 Value proto，不携带错误状态（假定类型 T 已受支持）。
template <typename T, typename = absl::enable_if_t<is_supported_type_v<T>>>
Value ToValue(const T& input) {
  return dpf_internal::ValueTypeHelper<T>::ToValue(input);
}

// ToValueType<T> Returns a `ValueType` message describing T.
// [翻译] ToValueType<T>：返回描述类型 T 的 ValueType proto（类型元信息）。
// [返回说明] 返回一个 protobuf，包含位宽、是否是向量/元组等信息，用于参数校验和 value correction 逻辑。
template <typename T, typename = absl::enable_if_t<is_supported_type_v<T>>>
ValueType ToValueType() {
  return dpf_internal::ValueTypeHelper<T>::ToValueType();
}

// Implements key generation and evaluation of distributed point functions.
// A distributed point function (DPF) is parameterized by an index `alpha` and a
// value `beta`. The key generation procedure produces two keys `k_a`, `k_b`.
// Evaluating each key on any point `x` in the DPF domain results in an additive
// secret share of `beta`, if `x == alpha`, and a share of 0 otherwise. This
// class also supports *incremental* DPFs that can additionally be evaluated on
// prefixes of points, resulting in different values `beta_i`for each prefix of
// `alpha`.
// [翻译] 本类实现了分布式点函数（DPF）的密钥生成与求值：给定索引 alpha 和值 beta，
// [翻译] 生成两把密钥 k_a, k_b；对任意点 x 求值时，两份结果相加在 x == alpha 处得到 beta，其他点为 0。
// [翻译] 该类还支持“增量式 DPF”，可在索引前缀上求值，对于每个层级前缀返回不同的 beta_i 分享。
class DistributedPointFunction {
 public:
  // Creates a new instance of a distributed point function that can be
  // evaluated only at the output layer.
  //
  // Returns INVALID_ARGUMENT if the parameters are invalid.
  // [翻译] 创建仅在“最终层”可评估的 DPF 实例（非增量式）。
  // [参数说明] parameters: 描述 DPF 域大小、输出值类型和安全参数的单层配置。
  // [返回说明] 成功时返回一个已初始化好的 DPF 智能指针；若参数非法（域大小为 0、值类型不支持等）返回 INVALID_ARGUMENT。
  static absl::StatusOr<std::unique_ptr<DistributedPointFunction>> Create(
      const DpfParameters& parameters);

  // Creates a new instance of an *incremental* DPF that can be evaluated at
  // multiple layers. Each parameter set in `parameters` should specify the
  // domain size and element size at one of the layers to be evaluated, in
  // increasing domain size order. Element sizes must be non-decreasing.
  //
  // Returns INVALID_ARGUMENT if the parameters are invalid.
  // [翻译] 创建“增量式 DPF”实例，可在多个层级上求值。
  // [参数说明] parameters: 每一层的 DpfParameters 数组，必须按 log_domain_size 严格递增排列，element_bitsize 单调不减。
  // [返回说明] 成功时返回一个支持多层级评估的 DPF 智能指针；若层级顺序或类型不合法，返回 INVALID_ARGUMENT。
  static absl::StatusOr<std::unique_ptr<DistributedPointFunction>>
  CreateIncremental(absl::Span<const DpfParameters> parameters);

  // DistributedPointFunction is neither copyable nor movable.
  // [翻译] DistributedPointFunction 不可拷贝也不可移动，避免误用和资源管理问题。
  DistributedPointFunction(const DistributedPointFunction&) = delete;
  DistributedPointFunction& operator=(const DistributedPointFunction&) = delete;

  // Converts the argument to a `Value` proto. Also registers the corresponding
  // value type with the DPF by calling `RegisterValueType<T>()`.
  // [翻译] 将输入值转换为 `Value` proto，并通过调用 `RegisterValueType<T>()` 将对应的值类型注册到当前 DPF 实例。
  // [参数说明] in: 任意受支持的 C++ 类型 T 的值。
  // [返回说明] 成功时返回编码好的 Value；若 RegisterValueType 失败则返回 INTERNAL 或其他错误状态。
  template <typename T>
  absl::StatusOr<Value> ToValue(const T& in) {
    absl::Status status = RegisterValueType<T>();
    if (!status.ok()) {
      return status;
    }
    return distributed_point_functions::ToValue(in);
  }

  // Registers the template parameter type with this DPF. Note that it is rarely
  // necessary to call this function by hand: It is called by `Create` and
  // `CreateIncremental` for all unsigned integer types, including
  // absl::uint128, and on every call to ToValue<T>. Only call this function
  // when passing `Value`s created by other means than ToValue<T>.
  //
  // Returns OK on success and otherwise an INTERNAL status describing the
  // failure.
  // [翻译] 将模板参数类型在当前 DPF 实例中注册，以便后续根据 ValueType 找到对应的校正函数。
  // [参数说明] T: 希望作为 DPF 输出值类型的 C++ 类型（如 uint64_t、自定义 tuple 等）。
  // [返回说明] 成功返回 OK；若内部注册表更新失败（理论上很少发生）则返回 INTERNAL。
  template <typename T>
  absl::Status RegisterValueType() {
    return RegisterValueTypeImpl<T>(value_correction_functions_);
  }

  // Generates a pair of keys for a DPF that evaluates to `beta` when evaluated
  // `alpha`. The type of `beta` must match the ValueType passed in `parameters`
  // at construction.
  //
  // This function provides three overloads: One with `absl::uint128` for
  // `beta`, which implies the output type is a simple integer; One with a
  // `Value` proto for `beta`, which can be used for all supported value types;
  // And a templated version that computes the Value by calling ToValue<T> on
  // the argument.
  //
  // Example Usages (assuming a std::unique_ptr<DistributedPointFunction> dpf):
  //
  //   // Simple integer:
  //   dpf->GenerateKeys(23, 42);
  //
  //   // Explicit `Value` proto:
  //   Value value;
  //   value[1]->mutable_tuple->add_elements()
  //     ->mutable_integer->set_value_uint64(12);
  //   value[1]->mutable_tuple->add_elements()
  //     ->mutable_integer->set_value_uint64(34);
  //   // Must be called once before calling GenerateKeys for any type that is
  //   // not a simple integer. The type should match the one in the
  //   // DpfParameters passed at construction.
  //   dpf->RegisterValueType<Tuple<uint32_t, uint64_t>>();
  //   dpf->GenerateKeys(23, value);
  //
  //   // Templated version (no call to RegisterValueType needed):
  //   dpf->GenerateKeys(23, Tuple<uint32_t, uint64_t>{12, 34});
  //
  // Returns INVALID_ARGUMENT if used on an incremental DPF with more
  // than one set of parameters, if `alpha` is outside of the domain specified
  // at construction, or if `beta` does not match the value type passed at
  // construction.
  // Returns FAILED_PRECONDITION if `RegisterValueType<T>` has not been called
  // for the type in the `DpfParameters` passed at construction.
  // [翻译] 为给定的 `alpha` 和 `beta` 生成一对 DPF 密钥；`beta` 类型需与构造时 DpfParameters 中指定的 ValueType 一致。
  // [参数说明] alpha: 点函数非零位置索引；beta: 非零位置的目标值（单层 DPF）。
  // [返回说明] 成功时返回 (k_a, k_b) 两把密钥；若 alpha 越界或 beta 类型不匹配，返回 INVALID_ARGUMENT；
  // [返回说明] 若未注册对应值类型，返回 FAILED_PRECONDITION。

  // Overload for simple integers.
  // [语言] 简单整数版本重载：认为输出类型是无符号整数，内部转发到增量接口。
  // [参数说明] alpha: 索引；beta: 无符号 128 位整数，表示输出值。
  // [返回说明] 同上，成功时返回两把 DpfKey；否则返回带错误码的 StatusOr。
  absl::StatusOr<std::pair<DpfKey, DpfKey>> GenerateKeys(absl::uint128 alpha,
                                                         absl::uint128 beta) {
    return GenerateKeysIncremental(alpha, absl::MakeConstSpan(&beta, 1));
  }

  // Overload for explicit Value proto.
  // [翻译] 显式 Value proto 版本的重载。
  // [参数说明] alpha: 索引；beta: 已构造好的 Value proto，需与参数中的 ValueType 一致。
  // [返回说明] 与上同。
  absl::StatusOr<std::pair<DpfKey, DpfKey>> GenerateKeys(absl::uint128 alpha,
                                                         Value beta) {
    return GenerateKeysIncremental(alpha, absl::MakeConstSpan(&beta, 1));
  }

  // Template for automatic conversion to Value proto. Disabled if the argument
  // is convertible to `absl::uint128` or `Value` to make overloading
  // unambiguous.
  // [翻译] 模板版本：自动将 T 转换为 Value proto；当参数可以隐式转为 absl::uint128 或 Value 时禁用此模板，以避免重载二义性。
  // [参数说明] alpha: 索引；beta: 任意支持类型 T；
  // [返回说明] 若 ToValue<T> 成功，继续调用增量接口生成密钥；否则返回 ToValue 的错误状态。
  template <typename T, typename = absl::enable_if_t<
                            !std::is_convertible<T, absl::uint128>::value &&
                            !std::is_convertible<T, Value>::value &&
                            is_supported_type_v<T>>>
  absl::StatusOr<std::pair<DpfKey, DpfKey>> GenerateKeys(absl::uint128 alpha,
                                                         const T& beta) {
    absl::StatusOr<Value> value = ToValue<T>(beta);
    if (!value.ok()) {
      return value.status();
    }
    return GenerateKeysIncremental(alpha, absl::MakeConstSpan(&(*value), 1));
  }

  // Generates a pair of keys for an incremental DPF. For each parameter i
  // passed at construction, the DPF evaluates to `beta[i]` at the lowest
  // `parameters_[i].log_domain_size()` bits of `alpha`.
  // 为增量 DPF 生成一对密钥：对每个层级 i，`alpha` 的低 `log_domain_size` 位对应值为 `beta[i]`。
  //
  // Similar to `GenerateKeys`, supports three overloads: One for simple
  // integers, passed as an `absl::Span<const absl::uint128>`; One for a span of
  // `Value` protos; And a variadic function template that automatically
  // converts the passed arguments to a vector of `Value`s.
  //
  // Example Usages (assuming a std::unique_ptr<DistributedPointFunction> dpf):
  //
  //   // Simple integers:
  //   std::vector<absl::uint128> beta{123, 456};
  //   dpf->GenerateKeysIncremental(23, beta);
  //
  //   // Explicit Value protos:
  //   std::vector<Value> beta(2);
  //   value[0]->mutable_integer()->set_value_uint128(42);
  //   value[1]->mutable_tuple->add_elements()
  //   ->mutable_integer->set_value_uint64(12);
  //   value[1]->mutable_tuple->add_elements()
  //   ->mutable_integer->set_value_uint64(34);
  //   // Must be called once before calling GenerateKeys for any type that is
  //   // not a simple integer. The type should match the one in the
  //   // DpfParameters passed at construction.
  //   dpf->RegisterValueType<Tuple<uint32_t, uint64_t>>();
  //   dpf->GenerateKeysIncremental(23, beta);
  //
  //   // Templated version (equivalent to the one above):
  //   dpf->GenerateKeysIncremental(23, 42, Tuple<uint32_t, uint64_t>{12, 34}));
  //
  // Returns INVALID_ARGUMENT if `beta.size() != parameters_.size()`, if `alpha`
  // is outside of the domain specified at construction, or if `beta` does not
  // match the element type passed at construction.
  // Returns FAILED_PRECONDITION if `RegisterValueType<T>` has not been called
  // for all types in the `DpfParameters` passed at construction.
  // [翻译] 为增量 DPF 生成一对密钥：对每个层级 i，`alpha` 的低 `log_domain_size` 位对应值为 `beta[i]`。
  // [参数说明] alpha: 全域索引；beta: 每层对应的 Value（或整数）数组，长度必须等于层级数。
  // [返回说明] 成功时返回 (k_a, k_b)；若层级数量或类型不匹配，则返回 INVALID_ARGUMENT 或 FAILED_PRECONDITION。

  // Legacy interface for absl::uint128, which doesn't require explicitly
  // converting to absl::Span<const absl::uint128>.
  // [翻译] 针对 absl::uint128 的旧接口封装，避免调用者手动构造 Span。
  // [参数说明] alpha: 索引；beta: 每层的无符号 128 位值数组。
  // [返回说明] 同 GenerateKeysIncremental 的一般语义。
  absl::StatusOr<std::pair<DpfKey, DpfKey>> GenerateKeysIncremental(
      absl::uint128 alpha, const std::vector<absl::uint128>& beta) {
    return GenerateKeysIncremental(alpha, absl::MakeConstSpan(beta));
  }

  // Templated version when all value types are equal.
  // [翻译] 当所有层级的值类型相同的模板版本：将 Span<T> 逐个转为 Value 再调用通用增量接口。
  // [参数说明] alpha: 索引；beta: 所有层的值数组（同一类型 T）。
  // [返回说明] 同上，返回两把密钥或错误状态。
  template <typename T>
  absl::StatusOr<std::pair<DpfKey, DpfKey>> GenerateKeysIncremental(
      absl::uint128 alpha, absl::Span<const T> beta) {
    std::vector<Value> values(beta.size());
    for (int i = 0; i < static_cast<int>(beta.size()); ++i) {
      // [注释] 逐层调用 ToValue 将 C++ 类型转为 Value proto，失败则提前返回错误。
      absl::StatusOr<Value> value = ToValue(beta[i]);
      if (!value.ok()) {
        return value.status();
      }
      values[i] = std::move(*value);
    }
    return GenerateKeysIncremental(alpha, values);
  }

  // Overload for Value protos.
  // [翻译] 直接接收 Value proto 数组的重载，实现真正的增量密钥生成逻辑（在 .cc 中）。
  // [参数说明] alpha: 索引；beta: 每层的 Value proto 列表。
  // [返回说明] 返回一对 DpfKey；若 alpha/beta 非法，则返回对应错误状态。
  absl::StatusOr<std::pair<DpfKey, DpfKey>> GenerateKeysIncremental(
      absl::uint128 alpha, absl::Span<const Value> beta);

  // Variadic template version. Disabled if the first argument is convertible to
  // a span of `absl::uint128`s or `Value`s to make overloading unambiguous.
  // [翻译] 可变参数模板版本：直接写成 `GenerateKeysIncremental(alpha, beta0, beta1, ...)`，内部收集为 Value 向量。
  // [参数说明] alpha: 索引；beta_0, beta_n: 多个不同类型但都受支持的值（可混合 tuple / IntModN 等）。
  // [返回说明] 返回一对 DpfKey 或错误状态。
  template <
      typename T0, typename... Tn,
      typename = absl::enable_if_t<
          !std::is_convertible<T0, absl::Span<const Value>>::value &&
          !std::is_convertible<T0, absl::Span<const absl::uint128>>::value &&
          absl::conjunction<is_supported_type<T0>,
                            is_supported_type<Tn>...>::value>>
  absl::StatusOr<std::pair<DpfKey, DpfKey>> GenerateKeysIncremental(
      absl::uint128 alpha, T0&& beta_0, Tn&&... beta_n);

  // Returns an `EvaluationContext` for incrementally evaluating the given
  // DpfKey.
  //
  // Returns INVALID_ARGUMENT if `key` doesn't match the parameters given at
  // construction.
  // [翻译] 为给定 DpfKey 创建一个增量求值上下文 EvaluationContext，用于跨多层级的连续评估并缓存中间结果。
  // [参数说明] key: 某一方持有的 DPF 密钥（必须和当前 DPF 参数匹配）。
  // [返回说明] 成功返回一个可用于多层级增量求值的 EvaluationContext；若 key 结构不合法，则返回 INVALID_ARGUMENT。
  absl::StatusOr<EvaluationContext> CreateEvaluationContext(DpfKey key) const;

  // Evaluates the given `hierarchy_level` of the DPF under all `prefixes`
  // passed to this function. If `prefixes` is empty, evaluation starts from the
  // seed of `ctx.key`. Otherwise, each element of `prefixes` must fit in the
  // domain size of `ctx.previous_hierarchy_level`. Further, `prefixes` may only
  // contain extensions of the prefixes passed in the previous call. For
  // example, in the following sequence of calls, for each element p2 of
  // `prefixes2`, there must be an element p1 of `prefixes1` such that p1 is a
  // prefix of p2:
  //
  //   DPF_ASSIGN_OR_RETURN(std::unique_ptr<EvaluationContext> ctx,
  //                        dpf->CreateEvaluationContext(key));
  //   using T0 = ...;
  //   DPF_ASSIGN_OR_RETURN(std::vector<T0> evaluations0,
  //                        dpf->EvaluateUntil(0, {}, *ctx));
  //
  //   std::vector<absl::uint128> prefixes1 = ...;
  //   using T1 = ...;
  //   DPF_ASSIGN_OR_RETURN(std::vector<T1> evaluations1,
  //                        dpf->EvaluateUntil(1, prefixes1, *ctx));
  //   ...
  //   std::vector<absl::uint128> prefixes2 = ...;
  //   using T2 = ...;
  //   DPF_ASSIGN_OR_RETURN(std::vector<T2> evaluations2,
  //                        dpf->EvaluateUntil(3, prefixes2, *ctx));
  //
  // The prefixes are read from the lowest-order bits of the corresponding
  // absl::uint128. The number of bits used for each prefix depends on the
  // output domain size of the previously evaluated hierarchy level. For
  // example, if `ctx` was last evaluated on a hierarchy level with output
  // domain size 2**20, then the 20 lowest-order bits of each element in
  // `prefixes` are used.
  //
  // Returns `INVALID_ARGUMENT` if
  //   - any element of `prefixes` is larger than the next hierarchy level's
  //     log_domain_size,
  //   - `prefixes` contains elements that are not extensions of previous
  //     prefixes, or
  //   - the bit-size of T doesn't match the next hierarchy level's
  //     element_bitsize.
  // [翻译] 在给定的层级 `hierarchy_level` 上，对所有 `prefixes` 对应的前缀子树进行评估。
  // [参数说明]
  //   hierarchy_level: 目标层级索引（0 表示第一层，以 parameters_ 顺序计数）。
  //   prefixes: 本层要评估的前缀集合（每个前缀编码在 absl::uint128 低位）。
  //   ctx: 评估上下文，内部缓存之前层级的部分评估结果。
  // [返回说明] 成功返回每个前缀对应的输出值数组（顺序与 prefixes 一一对应）；若前缀越界或类型不匹配，则返回 INVALID_ARGUMENT。
  template <typename T>
  absl::StatusOr<std::vector<T>> EvaluateUntil(
      int hierarchy_level, absl::Span<const absl::uint128> prefixes,
      EvaluationContext& ctx) const;

  // [翻译] EvaluateNext: 若 prefixes 为空，从根评估到第 0 层，否则从 ctx.previous_hierarchy_level()+1 继续下一层评估。
  // [参数说明] prefixes: 当前层要扩展的前缀集合；ctx: 评估上下文。
  // [返回说明] 同 EvaluateUntil<T>，只是在层级选择上做了简化逻辑。
  template <typename T>
  absl::StatusOr<std::vector<T>> EvaluateNext(
      absl::Span<const absl::uint128> prefixes, EvaluationContext& ctx) const {
    if (prefixes.empty()) {
      return EvaluateUntil<T>(0, prefixes, ctx);
    } else {
      return EvaluateUntil<T>(ctx.previous_hierarchy_level() + 1, prefixes,
                              ctx);
    }
  }

  // Evaluates a single key at one or multiple points, up to the given
  // `hierarchy_level`. Each element of `evaluation_points` must be within the
  // domain of this DPF at `hierarchy_level`.
  //
  // Example:
  //
  //   DpfKey key = ...;
  //   std::vector<absl::uint128> evaluation_points = {1, 23, 42};
  //   // Evaluate `key` on {1, 23, 42}.
  //   DPF_ASSIGN_OR_RETURN(std::vector<T> result,
  //                        dpf->EvaluateAt(key, 0, evaluation_points);
  //
  // Returns INVALID_ARGUMENT if `key` is malformed, or if `hierarchy_level` or
  // any element of `evaluation_points` is out of range.
  // [翻译] 在给定 `hierarchy_level` 处，对单个 DpfKey 在若干点 `evaluation_points` 上直接求值。
  // [参数说明]
  //   key: 单个 DpfKey；
  //   hierarchy_level: 评估到的层级索引；
  //   evaluation_points: 需要评估的点集合，每个点必须在该层域大小内。
  // [返回说明] 成功返回按 evaluation_points 顺序排列的 T 类型输出数组；若 key 或点非法，返回 INVALID_ARGUMENT。
  template <typename T>
  absl::StatusOr<std::vector<T>> EvaluateAt(
      const DpfKey& key, int hierarchy_level,
      absl::Span<const absl::uint128> evaluation_points) const {
    return EvaluateAtImpl<T>(key, hierarchy_level, evaluation_points, nullptr);
  }

  // Evaluates a single key at one or multiple points, up to the given
  // `hierarchy_level`. Each element of `evaluation_points` must be within the
  // domain of this DPF at `hierarchy_level`.
  //
  // If `ctx.partial_evaluations_size() != 0`, uses the given partial
  // evaluations as starting point of the DPF evaluation. Otherwise, the result
  // is equivalent to calling `EvaluateAt(ctx.key(), hierarchy_level,
  // evaluation_points)`.
  //
  // When successful, `ctx` is updated to include partial evaluations at
  // `hierarchy_level`. The contents of `ctx` are undefined in case of an error.
  //
  // Returns INVALID_ARGUMENT if `ctx` is malformed, if `hierarchy_level` or
  // any element of `evaluation_points` is out of range, or
  // `ctx.partial_evaluations()` does not contain the prefixes of all
  // `evaluation_points` at `ctx.partial_evaluations_level()`.
  // [翻译] 结合 EvaluationContext 的版本：如果 ctx 内已有部分评估结果，则从该部分继续往下扩展；否则等价于从根开始的 EvaluateAt。
  // [参数说明]
  //   hierarchy_level: 目标层级；
  //   evaluation_points: 点集合；
  //   ctx: 评估上下文，内部会被更新为包含本层部分评估结果。
  // [返回说明] 返回各点对应的 T 值数组；若 ctx 非法或缺失必要前缀，则返回 INVALID_ARGUMENT。
  template <typename T>
  absl::StatusOr<std::vector<T>> EvaluateAt(
      int hierarchy_level, absl::Span<const absl::uint128> evaluation_points,
      EvaluationContext& ctx) const {
    return EvaluateAtImpl<T>(ctx.key(), hierarchy_level, evaluation_points,
                             &ctx);
  }

  // Evaluates a span of DPF keys. The i-th key is evaluated at
  // evaluation_points[i]. After each hierarchy level, calls `op` on the output
  // at that hierarchy level. `op` must be callable with the following
  // signature:
  //
  //  op(int hierarchy_level, absl::Span<T> values)
  //
  // It should return a value that is implicitly convertible to `bool`.
  //
  // This method is intended for use cases similar to
  //
  // absl::StatusOr<std::vector<T>> EvaluateAt(
  //   int hierarchy_level, absl::Span<const absl::uint128> evaluation_points,
  //   EvaluationContext& ctx)
  //
  // but without the overhead of EvaluationContext. Instead, all operations on
  // intermediate values, and obtaining the final result, should be done via
  // `op`.
  //
  // Return absl::OkStatus() after successfully evaluating `op` on the last
  // hierarchy level, or as soon as `op` returns `false`. Returns
  // INVALID_ARGUMENT in case any `key` is malformed, or if any of the
  // `evaluation_points` are out of range.
  // [翻译] 对一组 DPF key 做批量求值：第 i 个 key 在 evaluation_points[i] 上求值，并在每一层结束后调用回调 `op` 处理本层结果。
  // [翻译] 与基于 EvaluationContext 的方式功能类似，但不保存上下文，适合在回调中完成聚合/剪枝等逻辑，减少内存开销。
  // [参数说明]
  //   (第 1 个参数) keys: DpfKey 序列（通过 MaybeDerefSpan 接受 span 或容器引用）。
  //   evaluation_points: 与 keys 一一对应的评估点数组；
  //   op: 回调函数，签名为 `bool op(int hierarchy_level, absl::Span<T> values)`；
  //   evaluation_points_rightshift: 对 paths 右移的 bit 数，用于高层调用在共享路径前缀的场景下复用该函数。
  // [返回说明] 若一路评估到最后一层且 op 都返回 true，则返回 OK；若中途 op 返回 false，提前停止也返回 OK；若 key/点非法则返回 INVALID_ARGUMENT。
  template <typename T, typename Fn>
  absl::Status EvaluateAndApply(
      dpf_internal::MaybeDerefSpan<const DpfKey>,
      absl::Span<const absl::uint128> evaluation_points, Fn op,
      int evaluation_points_rightshift = 0) const;

  // Returns the DpfParameters of this DPF.
  // [翻译] 返回该 DPF 实例的参数数组（包含各层级的域大小、值类型等）。
  // [返回说明] 返回一个 Span 视图，不拥有数据；生命周期受 DistributedPointFunction 控制。
  inline absl::Span<const DpfParameters> parameters() const {
    return parameters_;
  }

 private:
  // BitVector is a vector of bools. Allows for faster access times than
  // std::vector<bool>, as well as inlining if the size is small.
  // [翻译] BitVector 是基于 InlinedVector<bool> 的布尔向量，比 std::vector<bool> 访问更快，
  // [翻译] 并且在元素数量较小时可以栈内联，减少堆分配开销。
  using BitVector =
      absl::InlinedVector<bool,
                          std::max<size_t>(1, sizeof(bool*) / sizeof(bool))>;

  // Seeds and control bits resulting from a DPF expansion. This type is
  // returned by `ExpandSeeds` and `ExpandAndUpdateContext`.
  // [翻译] 表示某次 DPF 扩展后的种子与控制比特集合，由 ExpandSeeds / ExpandAndUpdateContext 返回。
  struct DpfExpansion {
    // Ensures that seeds are aligned correctly for SIMD operations.
    // [翻译] seeds 使用对齐分配，以便 Highway / SIMD 指令高效访问。
    hwy::AlignedFreeUniquePtr<absl::uint128[]> seeds;
    // [翻译] 与 seeds 一一对应的控制比特数组，记录每个节点的 t 值。
    BitVector control_bits;
  };

  // A function for computing value corrections. Used as return type in
  // `GetValueCorrectionFunction`.
  // [翻译] 值校正函数类型：给定左右路径 PRG 输出和当前 Value，计算对应层级的值校正向量。
  using ValueCorrectionFunction = absl::StatusOr<std::vector<Value>> (*)(
      absl::string_view, absl::string_view, int block_index, const Value&,
      bool);

  // Private constructor, called by `CreateIncremental`.
  // [翻译] 私有构造函数，仅由工厂方法 Create / CreateIncremental 调用，避免直接实例化时状态不一致。
  // [参数说明]
  //   proto_validator: 负责参数/密钥/上下文合法性校验的对象；
  //   blocks_needed: 每层 value correction 需要的 AES 块数；
  //   prg_left/right/value: 左/右子树和值校正使用的三个 AES-PRG；
  //   value_correction_functions: ValueType 序列化值到校正函数的映射表。
  DistributedPointFunction(
      std::unique_ptr<dpf_internal::ProtoValidator> proto_validator,
      std::vector<int> blocks_needed, Aes128FixedKeyHash prg_left,
      Aes128FixedKeyHash prg_right, Aes128FixedKeyHash prg_value,
      absl::flat_hash_map<std::string, ValueCorrectionFunction>
          value_correction_functions);

  // Computes the value correction for the given `hierarchy_level`, `seeds`,
  // index `alpha` and value `beta`. If `invert` is true, the individual values
  // in the returned block are multiplied element-wise by -1. Expands `seeds`
  // using `prg_ctx_value_`, then calls the function returned by
  // `GetValueCorrectionFunction(parameters_[hierarchy_level])` to obtain the
  // value correction words.
  //
  // Returns multiple values in the case of packing, and a single Value
  // otherwise.
  //
  // Returns INTERNAL in case the PRG expansion fails, and UNIMPLEMENTED if
  // `element_bitsize` is not supported.
  // [翻译] 计算给定层级的值校正：先用 prg_value_ 对输入 seeds 做扩展，再调用注册的 ValueCorrectionFunction，
  // [翻译] 基于 alpha/beta 生成对应的校正词（packed 情况下是多个 Value）。若 PRG 扩展失败返回 INTERNAL，若不支持该位宽返回 UNIMPLEMENTED。
  absl::StatusOr<std::vector<Value>> ComputeValueCorrection(
      int hierarchy_level, absl::Span<const absl::uint128> seeds,
      absl::uint128 alpha, const Value& beta, bool invert) const;

  // Expands the PRG seeds at the next `tree_level` for an incremental DPF with
  // index `alpha` and values `beta`, updates `seeds` and `control_bits`, and
  // writes the next correction word to `keys`. Called from
  // `GenerateKeysIncremental`.
  // [翻译] 在给定树层 `tree_level` 上，基于当前 seeds/control_bits 对增量 DPF 的树进行一层扩展，
  // [翻译] 并更新 seeds/control_bits，同时将生成的下一个 correction word 写入 keys；由 GenerateKeysIncremental 调用。
  absl::Status GenerateNext(int tree_level, absl::uint128 alpha,
                            absl::Span<const Value> beta,
                            absl::Span<absl::uint128> seeds,
                            absl::Span<bool> control_bits,
                            absl::Span<DpfKey> keys) const;

  // Computes the tree index (representing a path in the FSS tree) from the
  // given `domain_index` and `hierarchy_level`. Does NOT check whether the
  // given domain index fits in the domain at `hierarchy_level`.
  // [翻译] 根据给定的域索引和层级，计算其在内部 FSS 树上的“树索引”（路径编码）；不做越界检查，仅做位运算映射。
  // [参数说明] domain_index: 域内整数索引；hierarchy_level: 目标层级。
  // [返回说明] 返回对应在内部二叉树上的“节点编号”（去掉块内下标后的高位路径编码）。
  absl::uint128 DomainToTreeIndex(absl::uint128 domain_index,
                                  int hierarchy_level) const;

  // Computes the block index (pointing to an element in a batched 128-bit
  // block) from the given `domain_index` and `hierarchy_level`. Does NOT check
  // whether the given domain index fits in the domain at `hierarchy_level`.
  // [翻译] 在 packed 情况下，根据域索引和层级计算其在 128-bit 块中的元素下标，同样不做越界检查。
  // [参数说明] domain_index: 域内索引；hierarchy_level: 层级。
  // [返回说明] 返回该索引在 128-bit 块内的偏移（0..ElementsPerBlock-1）。
  int DomainToBlockIndex(absl::uint128 domain_index, int hierarchy_level) const;

  // Performs DPF evaluation of the given `seeds` using prg_ctx_left_ or
  // prg_ctx_right_, and the given `control_bits` and `correction_words`. At
  // each level `l < correction_words.size()`, the evaluation for the i-th seed
  // in `partial_evaluations` continues along the left or right path depending
  // on the l-th most significant bit among the lowest `correction_words.size()`
  // bits of `paths[i]`.
  //
  // The output is written to `seeds_out` and `control_bits_out`. These may
  // overlap with `seeds` and `control_bits`. We use output spans instead of a
  // return value to allow the caller to pre-allocate aligned output arrays,
  // which is necessary for the vectorized implementation. The output is
  // undefined if `correction_words.size() == 0`.
  //
  // Returns INVALID_ARGUMENT if the input sizes don't match.
  // Returns INTERNAL in case of OpenSSL errors.
  // [翻译] 给定种子/控制比特/路径 bits 和一段 correction words，执行多层 DPF 树扩展：
  // [翻译] 每一层根据 paths 的相应位选择走左/右子树，并结合 correction word 更新种子与控制比特，写入 seeds_out/control_bits_out（可原地覆盖）。
  // [参数说明]
  //   seeds: 当前层的种子数组；
  //   control_bits: 当前层控制比特数组；
  //   paths: 每个种子对应的路径编码（低 bits 表示未来 num_levels 选择）；
  //   correction_words: 对应层区间内的 CorrectionWord 指针数组；
  //   seeds_out/control_bits_out: 输出数组，可以与输入重叠实现原地更新。
  // [返回说明] 成功返回 OK；若输入数组长度不一致返回 INVALID_ARGUMENT；若 AES 出错返回 INTERNAL。
  absl::Status EvaluateSeeds(
      absl::Span<const absl::uint128> seeds,
      absl::Span<const bool> control_bits,
      absl::Span<const absl::uint128> paths,
      absl::Span<const CorrectionWord* const> correction_words,
      absl::Span<absl::uint128> seeds_out,
      absl::Span<bool> control_bits_out) const;

  // Performs DPF expansion of the given `partial_evaluations` using
  // prg_ctx_left_ and prg_ctx_right_, and the given `correction_words`. In
  // more detail, each of the partial evaluations is subjected to a full
  // subtree expansion of `correction_words.size()` levels, and the
  // concatenated result is provided in the response. The result contains
  // `(partial_evaluations.size() * (2^correction_words.size())` evaluations
  // in a single `DpfExpansion`.
  //
  // Returns INTERNAL in case of OpenSSL errors.
  // [翻译] 对一组部分评估结果 `partial_evaluations` 做“完整子树扩展”：以其为根扩展 correction_words.size() 层，
  // [翻译] 得到所有叶子节点的种子和控制比特，返回合并后的 DpfExpansion。底层 AES 出错返回 INTERNAL。
  absl::StatusOr<DpfExpansion> ExpandSeeds(
      const DpfExpansion& partial_evaluations,
      absl::Span<const CorrectionWord* const> correction_words) const;

  // Computes partial evaluations of the paths to `prefixes` up to
  // `hierarchy_level`, to be used as the starting point of the expansion of
  // `ctx`. If `update_ctx
  // == true`, saves the partial evaluations of `ctx.previous_hierarchy_level`
  // to `ctx` and sets `ctx.partial_evaluations_level` to
  // `ctx.previous_hierarchy_level`. Called by `ExpandAndUpdateContext`.
  //
  // Returns INVALID_ARGUMENT if any element of `prefixes` is not found in
  // `ctx.partial_evaluations()`, or `ctx.partial_evaluations()` contains
  // duplicate prefixes with inconsistent seeds or control bits.
  // [翻译] 根据上下文 ctx 和前缀集合 prefixes，计算通往这些前缀路径上的部分评估结果，供后续扩展使用。
  // [参数说明]
  //   prefixes: 希望扩展到的前缀集合；
  //   hierarchy_level: 目标层级；
  //   update_ctx: 是否把结果写回 ctx 以供后续使用；
  //   ctx: 评估上下文，内含之前的部分评估缓存。
  // [返回说明] 返回对应 prefixes 的部分评估（种子+控制比特）；若 ctx 中缺失前缀或不一致，返回 INVALID_ARGUMENT。
  absl::StatusOr<DpfExpansion> ComputePartialEvaluations(
      absl::Span<const absl::uint128> prefixes, int hierarchy_level,
      bool update_ctx, EvaluationContext& ctx) const;

  // Extracts the seeds for the given `prefixes` from `ctx` and expands them as
  // far as needed for the next hierarchy level. Returns the result as a
  // `DpfExpansion`. Called by `EvaluateUntil`, where the expanded seeds are
  // corrected to obtain output values.
  // After expansion, `ctx.hierarchy_level()` is increased. If this isn't the
  // last expansion, the expanded seeds are also saved in `ctx` for the next
  // expansion.
  //
  // Returns INVALID_ARGUMENT if any element of `prefixes` is not found in
  // `ctx.partial_evaluations()`, or `ctx.partial_evaluations()` contains
  // duplicate prefixes with inconsistent seeds or control bits. Returns
  // INTERNAL in case of OpenSSL errors.
  // [翻译] 从 ctx 中抽取指定前缀对应的种子集合，并向下扩展到目标层级，返回扩展后的 DpfExpansion。
  // [参数说明]
  //   hierarchy_level: 新的层级索引；
  //   prefixes: 要扩展的前缀集合；
  //   ctx: 评估上下文（输入和输出都会被更新）。
  // [返回说明] 返回在该层完整展开的 DpfExpansion；若 OpenSSL 失败或 ctx 有不一致，返回错误状态。
  absl::StatusOr<DpfExpansion> ExpandAndUpdateContext(
      int hierarchy_level, absl::Span<const absl::uint128> prefixes,
      EvaluationContext& ctx) const;

  // Compute output PRG value of expanded seeds using prg_ctx_value_.
  // Returns blocks_needed_[hierarchy_level] * expansion.seeds.size() blocks,
  // where every blocks_needed_[hierarchy_level] correspond to the hash of an
  // input seed.
  //
  // Returns INTERNAL in case of OpenSSL errors.
  // [翻译] 使用 prg_value_ 对一批扩展后的 seeds 做哈希，返回 blocks_needed_[level] * num_seeds 个 128-bit 块，
  // [翻译] 每个输入种子对应连续 blocks_needed_ 个块，用于后续根据值类型拆分为 T 数组。
  absl::StatusOr<hwy::AlignedFreeUniquePtr<absl::uint128[]>> HashExpandedSeeds(
      int hierarchy_level, absl::Span<const absl::uint128> expansion) const;

  // Deterministically serializes the given value_type.
  //
  // Returns OK on success and INTERNAL in case serialization fails.
  // [翻译] 对 ValueType 做确定性序列化，用于作为哈希表 key 注册/查找 value correction 函数。
  // [参数说明] value_type: 需要序列化的 ValueType proto。
  // [返回说明] 成功时返回确定性的字节串；若序列化失败返回 INTERNAL。
  static absl::StatusOr<std::string> SerializeValueTypeDeterministically(
      const ValueType& value_type);

  // Returns the value correction function for the given parameters.
  // For all value types except unsigned integers, these functions have to be
  // first registered using RegisterValueType<T>.
  //
  // Returns UNIMPLEMENTED if no matching function was registered.
  // [翻译] 根据给定 DpfParameters 中的 ValueType 返回对应的值校正函数；
  // [翻译] 除简单无符号整数外，其它类型需要先通过 RegisterValueType<T> 注册；否则返回 UNIMPLEMENTED。
  absl::StatusOr<ValueCorrectionFunction> GetValueCorrectionFunction(
      const DpfParameters& parameters) const;

  // Static implementation of RegisterValueType<T>, so we can call it from
  // `Create`.
  // [翻译] RegisterValueType<T> 的静态实现版本，工厂函数内部用它向映射表注册类型。
  // [参数说明]
  //   value_correction_functions: 待更新的映射表，键为 ValueType 序列化结果；
  // [返回说明] 成功返回 OK；若序列化或注册失败，返回错误状态。
  template <typename T>
  static absl::Status RegisterValueTypeImpl(
      absl::flat_hash_map<std::string, ValueCorrectionFunction>&
          value_correction_functions);

  // For the given `key` and `hierarchy_level`, returns the value correction
  // words as an array of integers, where the size of the array matches the
  // number of batched elements per block.
  // [翻译] 从 DpfKey 中提取指定层级的值校正词，并按 packed 元素个数组成定长数组，便于后续按块索引访问。
  // [参数说明]
  //   key: 某方的 DpfKey；
  //   hierarchy_level: 目标层级；
  // [返回说明] 返回一个定长数组，包含按 ElementsPerBlock<T>() 个元素打包的值校正；若 key 中缺少该层信息，返回错误。
  template <typename T>
  absl::StatusOr<std::array<T, dpf_internal::ElementsPerBlock<T>()>>
  GetValueCorrectionAsArray(const DpfKey& key, int hierarchy_level) const;

  // Joint implementation of the two variants of `EvaluateAt<T>`. If `ctx !=
  // NULL`, `key` must point to `ctx->key()`, and `*ctx` will be updated with
  // the partial evaluations at this `hierarchy_level`.
  //
  // [参数说明]
  //   key: DpfKey；
  //   hierarchy_level: 评估层级；
  //   evaluation_points: 点集合；
  //   ctx: 可选的上下文指针（若非 nullptr，则会被更新）。
  // [返回说明] 返回每个点的 T 类型输出数组，或错误状态。
  template <typename T>
  absl::StatusOr<std::vector<T>> EvaluateAtImpl(
      const DpfKey& key, int hierarchy_level,
      absl::Span<const absl::uint128> evaluation_points,
      EvaluationContext* ctx) const;

  // Used to validate DpfParameters, DpfKey and EvaluationContext protos.
  // [翻译] ProtoValidator 用来校验 DpfParameters、DpfKey 和 EvaluationContext 的结构和数值是否合法。
  // [变量说明] proto_validator_: 持有参数视图并执行各种一致性检查的辅助对象，生命周期贯穿整个 DPF 实例。
  const std::unique_ptr<dpf_internal::ProtoValidator> proto_validator_;

  // DP parameters passed to the factory function. Contains the domain size and
  // element size for hierarchy level of the incremental DPF. Owned by
  // proto_validator_.
  // [翻译] 构造时传入的 DpfParameters 视图：描述增量 DPF 每一层的域大小和元素位数，由 proto_validator_ 所拥有。
  const absl::Span<const DpfParameters> parameters_;

  // Number of levels in the evaluation tree. This is always less than or equal
  // to the largest log_domain_size in parameters_.
  // [翻译] 内部 FSS 评估树的总层数，不大于参数中最大的 log_domain_size。
  const int tree_levels_needed_;

  // Maps levels of the FSS evaluation tree to hierarchy levels (i.e., elements
  // of parameters_).
  // [翻译] 从“树层级”到“参数层级”（hierarchy level）的映射表：某些树层对应某一层增量 DPF 的输出层。
  const absl::flat_hash_map<int, int>& tree_to_hierarchy_;

  // The inverse of tree_to_hierarchy_.
  // [翻译] 上述映射的逆映射：给定层级 i，找到对应的树层索引。
  const std::vector<int>& hierarchy_to_tree_;

  // Cached numbers of AES blocks needed for value correction at each hierarchy
  // level.
  // [翻译] 缓存每一层值校正所需的 AES 块数量（BlocksNeeded），取决于 value 类型和打包因子。
  const std::vector<int> blocks_needed_;

  // Pseudorandom generator used for seed expansion (left and right), and value
  // correction. The PRG G(x) for hierarchy level i is defined as the
  // concatenation of
  //
  //   H_left(x), H_right(x), H_value(x + 0), ..., H_value(x + k-1)
  //
  // where k is equal to blocks_needed_[i], and H_*(x) is the evaluation of
  // prg_*_ on input x.
  // [翻译] 用于种子扩展（左右子树）以及值校正的 PRG，定义为：
  // [翻译]   G_i(x) = H_left(x) || H_right(x) || H_value(x+0) || ... || H_value(x+k-1)
  // [变量说明]
  //   prg_left_: 用于计算左子树种子和控制比特的 AES 固定密钥哈希；
  //   prg_right_: 对应右子树；
  //   prg_value_: 用于 value correction 的 PRG。
  const Aes128FixedKeyHash prg_left_;
  const Aes128FixedKeyHash prg_right_;
  const Aes128FixedKeyHash prg_value_;

  // Maps serialized `ValueType` messages to the correct value correction
  // functions. Map values are instantiations of
  // `dpf_internal::ComputeValueCorrectionFor`. Relies on protobuf's
  // deterministic serialization feature. This has the caveat that messages with
  // unknown fields are not supported. However, as long as `ValueType` consists
  // of a single `oneof` field, this is fine, since we either know the value
  // type and have deterministic serialization because the `ValueType` can only
  // contain one field, or we don't know the type and wouldn't be able to
  // correct values for it anyway.
  // [翻译] 将确定性序列化后的 ValueType 映射到对应的值校正函数，底层依赖 protobuf 的 deterministic serialization。
  // [变量说明] value_correction_functions_: key 为 ValueType 的确定性序列化字符串，value 为计算该类型 value correction 的函数指针。
  absl::flat_hash_map<std::string, ValueCorrectionFunction>
      value_correction_functions_;
};

//========================//
// Implementation Details //
//========================//


#endif  // DISTRIBUTED_POINT_FUNCTIONS_DPF_DISTRIBUTED_POINT_FUNCTION_H_
