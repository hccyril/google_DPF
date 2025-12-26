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
// [翻译] 版权与许可声明：本头文件在 Apache 2.0 许可证下发布，仅按“现状”提供，不附带任何保证。

#ifndef DISTRIBUTED_POINT_FUNCTIONS_DPF_INTERNAL_EXPAND_SEEDS_HWY_H_
#define DISTRIBUTED_POINT_FUNCTIONS_DPF_INTERNAL_EXPAND_SEEDS_HWY_H_

#include <stdint.h>

#include "absl/numeric/int128.h"
#include "absl/status/status.h"
#include "dpf/aes_128_fixed_key_hash.h"

namespace distributed_point_functions {
namespace dpf_internal {

using distributed_point_functions::Aes128FixedKeyHash;

// Extracts the lowest bit of `x` and sets it to 0 in `x`.
// [翻译] 提取 128 位整数 x 的最低有效位，并将该位清零：返回被提取的 bit，x 本身会被就地修改（最低位变为 0）。
// [参数说明] x: 传入的 128 位整数引用，将被原地修改（最低位清零）。
// [返回说明] 返回调用前 x 的最低有效位（0 或 1）。
inline bool ExtractAndClearLowestBit(absl::uint128& x) {
  bool bit = ((x & absl::uint128{1}) != 0);
  x &= ~absl::uint128{1};
  return bit;
}

// Performs DPF evaluation of the seeds given in `seeds_in` using `prg_left` or
// `prg_right, and the given `control_bits_in`, and correction words given by
// `correction_seeds`, `correction_controls_left`, and
// `correction_controls_right`. At each level `l < num_level`, the evaluation
// for the i-th seed continues along the left or right path depending on the
// l-th most significant bit among the lowest `num_levels` bits of `paths[i]`,
// after right-shifting each `paths[i]` by `paths_rightshift`.
//
// This function takes raw pointers instead of absl::Span for performance
// reasons. No bounds checks are performed, so it is the caller's responsibility
// to ensure that
// - `seeds_in`, `control_bits_in`, `seeds_out`, and `control_bits_out` have at
//   least `num_seeds` elements, and
// - `correction_seeds`, `correction_controls_left`, and
//   `correction_controls_right` have at least `num_levels` elements.
//
// If the inputs are aligned (e.g. using HWY_ALIGN, or hwy::AllocateAligned),
// and if SIMD operations are supported, then the evaluation will be done using
// SIMD operations. Otherwise, falls back to `EvaluateSeedsNoHwy`, which is at
// least 2x slower.
//
// `num_correction_words` can either be equal to `num_levels`, or equal to
// `num_seeds * num_levels`. In the first case, the same correction word is used
// for every seed at a given level. In the second case, correction word at index
// `i * num_seeds + j` is used to correct seed `i` at level `j`.
// If `num_correction_words == num_seeds * num_levels`, then `num_seeds` should
// be smaller than or divisible by the size of a SIMD vector for optimal
// performance.
//
// Returns OK on success, INVALID_ARGUMENT in case num_correction_words is not
// equal to `num_levels` or `num_seeds * num_levels`, and INTERNAL in case of
// OpenSSL errors.
// [翻译] 使用给定的 seeds/control bits/路径 bits 以及校正词，执行多层 DPF 树评估：
// [翻译] - 在每一层，根据 paths[i] 中对应的路径位选择左/右子树（PRG 输出），
// [翻译] - 再根据 correction_seeds 与 correction_controls_* 应用种子和控制比特的校正。
// [翻译] 为性能考虑，此处使用原始指针而不是 absl::Span，不做越界检查，调用者必须保证数组长度满足注释中的要求。
// [翻译] 若输入对齐且平台支持 SIMD，则自动走 Highway 向量化路径，否则回退到 EvaluateSeedsNoHwy（大约慢 2 倍或更多）。
// [翻译] num_correction_words 可以是每层 1 个（所有种子共用），也可以是每种子每层 1 个（完全按键位区分）；若采用后者，为最佳性能应保证 num_seeds 不大于或能整除 SIMD 向量块大小。
// [翻译] 成功返回 OK；若 num_correction_words 既不等于 num_levels 也不等于 num_levels * num_seeds，则返回 INVALID_ARGUMENT；底层 AES 出错返回 INTERNAL。
// [参数说明]
//   num_seeds: 要处理的种子个数；
//   num_levels: 要沿路径展开的树层数；
//   num_correction_words: 提供的校正词总数（必须为 num_levels 或 num_levels*num_seeds）；
//   seeds_in: 输入 seeds 数组，长度至少为 num_seeds；
//   control_bits_in: 输入控制比特数组，长度至少为 num_seeds；
//   paths: 每个种子的路径编码，长度至少为 num_seeds；
//   paths_rightshift: 在读取路径位前要右移的 bit 数（丢弃更高位前缀）；
//   correction_seeds: 种子校正词数组，长度至少为 num_correction_words；
//   correction_controls_left/right: 左右分支控制比特校正词数组；
//   prg_left/right: 左右子树使用的 AES-PRG；
//   seeds_out: 输出 seeds 数组，长度至少 num_seeds，可与 seeds_in 重叠；
//   control_bits_out: 输出控制比特数组，长度至少 num_seeds，可与 control_bits_in 重叠。
// [返回说明]
//   成功时返回 absl::OkStatus()；
//   若 num_correction_words 既不是 num_levels 也不是 num_levels*num_seeds，则返回 INVALID_ARGUMENT；
//   若底层 AES 调用失败（例如密钥设定失败），返回 INTERNAL。
absl::Status EvaluateSeeds(
    int64_t num_seeds, int num_levels, int num_correction_words,
    const absl::uint128* seeds_in, const bool* control_bits_in,
    const absl::uint128* paths, int paths_rightshift,
    const absl::uint128* correction_seeds, const bool* correction_controls_left,
    const bool* correction_controls_right, const Aes128FixedKeyHash& prg_left,
    const Aes128FixedKeyHash& prg_right, absl::uint128* seeds_out,
    bool* control_bits_out);

// As `EvaluateSeeds`, but does not require any SIMD support.
// [翻译] 与 EvaluateSeeds 语义相同，但完全使用标量实现，不依赖任何 SIMD/Highway 支持，作为回退路径和参考实现。
// [参数说明]
//   参数含义与 EvaluateSeeds 相同，唯一不同在实现不依赖 Highway。
// [返回说明]
//   同 EvaluateSeeds：成功返回 OK；参数不合法或 AES 失败时返回对应错误状态。
absl::Status EvaluateSeedsNoHwy(
    int64_t num_seeds, int num_levels, int num_correction_words,
    const absl::uint128* seeds_in, const bool* control_bits_in,
    const absl::uint128* paths, int paths_rightshift,
    const absl::uint128* correction_seeds, const bool* correction_controls_left,
    const bool* correction_controls_right, const Aes128FixedKeyHash& prg_left,
    const Aes128FixedKeyHash& prg_right, absl::uint128* seeds_out,
    bool* control_bits_out);

}  // namespace dpf_internal
}  // namespace distributed_point_functions

#endif  // DISTRIBUTED_POINT_FUNCTIONS_DPF_INTERNAL_EXPAND_SEEDS_HWY_H_
