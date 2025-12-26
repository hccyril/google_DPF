// Copyright 2021 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "dpf/internal/evaluate_prg_hwy.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

#include "absl/base/config.h"
#include "absl/base/optimization.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/absl_check.h"
#include "absl/numeric/int128.h"
#include "absl/status/status.h"
#include "absl/types/span.h"
#include "dpf/aes_128_fixed_key_hash.h"
#include "dpf/status_macros.h"
#include "hwy/aligned_allocator.h"
#include "openssl/aes.h"

// clang-format off
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "dpf/internal/evaluate_prg_hwy.cc"
#include "hwy/foreach_target.h"
// clang-format on

#include "dpf/internal/aes_128_fixed_key_hash_hwy.h"
#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace distributed_point_functions {
namespace dpf_internal {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

#if HWY_TARGET == HWY_SCALAR

// [函数说明] EvaluateSeedsHwy (标量版本包装)：
//   在仅编译 scalar 目标时，直接委托给 EvaluateSeedsNoHwy。
// [参数说明]
//   num_seeds, num_levels: 见头文件；
//   其他参数同 EvaluateSeedsNoHwy，只是省略了 num_correction_words（始终为 num_levels）。
absl::Status EvaluateSeedsHwy(
    int64_t num_seeds, int num_levels, const absl::uint128* seeds_in,
    const bool* control_bits_in, const absl::uint128* paths,
    const absl::uint128* correction_seeds, const bool* correction_controls_left,
    const bool* correction_controls_right, const Aes128FixedKeyHash& prg_left,
    const Aes128FixedKeyHash& prg_right, absl::uint128* seeds_out,
    bool* control_bits_out) {
  return EvaluateSeedsNoHwy(num_seeds, num_levels, seeds_in, control_bits_in,
                            paths, correction_seeds, correction_controls_left,
                            correction_controls_right, prg_left, prg_right,
                            seeds_out, control_bits_out);
}

#else

// Converts a bool array to a block-level mask suitable for vectors described by
// `d`. The mask value for each integer in the i-th block is set to input[i].
// If `max_blocks > 0`, returns after reading `max_blocks` bools from `input`.
// [翻译] 将布尔数组转换为适配向量 `d` 的掩码：将每个 128-bit 块对应的布尔值扩展到块内所有元素。
// [翻译] 若 max_blocks > 0，则最多只读取 max_blocks 个块的布尔值，适用于尾部不足一向量的情况。
template <typename D>
auto MaskFromBools(D d, const bool* input, int max_blocks = 0) {
  using T = hn::TFromD<D>;
  constexpr size_t ints_per_block = sizeof(absl::uint128) / sizeof(T);
  constexpr int buffer_size = std::max(HWY_MAX_BYTES / 8, 64);
  uint8_t mask_bits[buffer_size] = {0};
  for (int i = 0; i < hn::Lanes(d); ++i) {
    int block_idx = i / ints_per_block;
    if (max_blocks > 0 && block_idx >= max_blocks) {
      break;
    }
    if (input[block_idx]) {
      mask_bits[i / 8] |= uint8_t{1} << (i % 8);
    }
  }
  return hn::LoadMaskBits(d, mask_bits);
}

// Converts a mask for types `d` to a bool array. Assumes that the mask value
// for all integers in the i-th block is equal, and writes that value to
// output[i]. If `max_blocks > 0`, returns after writing `max_blocks` bools to
// `output`.
// [翻译] 将向量掩码还原为布尔数组：假定每个 128-bit 块上的元素掩码相同，只取块内第一个元素的掩码作为该块布尔值。
// [翻译] 若 max_blocks > 0，则只写入前 max_blocks 个块，配合尾部处理使用。
template <typename D, typename M>
void BoolsFromMask(D d, M mask, bool* output, int max_blocks = 0) {
  using T = hn::TFromD<D>;
  constexpr size_t ints_per_block = sizeof(absl::uint128) / sizeof(T);
  int num_outputs = hn::Lanes(d) / ints_per_block;
  if (max_blocks > 0) {
    num_outputs = max_blocks;
  }
  constexpr int buffer_size = std::max(HWY_MAX_BYTES / 8, 64);
  uint8_t mask_bits[buffer_size] = {0};
  hn::StoreMaskBits(d, mask, mask_bits);
  for (int i = 0; i < num_outputs; ++i) {
    int mask_idx = i * ints_per_block;
    output[i] = (mask_bits[mask_idx / 8] & (uint8_t{1} << (mask_idx % 8))) != 0;
  }
}

// [函数说明] IfThenElseMask: 在掩码级别做条件选择，相当于 condition ? true_value : false_value。
// [参数说明] condition: 条件掩码；true_value/false_value: 两个候选掩码。
// [返回说明] 返回按位从 true_value 或 false_value 拷贝的结果掩码。
template <typename M>
M IfThenElseMask(M condition, M true_value, M false_value) {
  return hn::Or(hn::And(condition, true_value),
                hn::And(hn::Not(condition), false_value));
}

// Returns a mask that is `true` on all blocks where `input[i] & (1 << index)`
// is nonzero. The mask is a 64-bit-level mask, suitable for AES hashing.
// [翻译] 判断某个路径位是否被置位：对每个 128-bit 块，测试其第 index 位是否为 1，返回 64-bit 粒度的掩码向量。
template <typename V, typename D>
auto IsBitSet(D d, const V input, int index) {
  // First create a 128-bit block with the `index`-th bit set.
  HWY_ALIGN absl::uint128 mask = 0;
  if (index < 128) {
    mask = absl::uint128{1} << index;
  }

  // Now load it into a vector of 64-bit integers. Note that every second
  // element of that vector will be 0.
  const hn::Repartition<uint64_t, D> d64;
  static_assert(ABSL_IS_LITTLE_ENDIAN);
  const auto mask_64 =
      hn::LoadDup128(d64, reinterpret_cast<const uint64_t*>(&mask));

  // Compute input AND mask_64 on 64-bit integers.
  auto input_64 = hn::BitCast(d64, input);
  input_64 = hn::And(input_64, mask_64);

  // Take the OR of every two adjacent 64-bit integers. This ensures that each
  // half of an 128-bit block is nonzero iff at least one half was nonzero.
  input_64 = hn::Or(input_64, hn::Shuffle01(input_64));

  // Compute a 64-bit mask that checks which integers are nonzero.
  return hn::Ne(input_64, hn::Zero(d64));
}

// Dummy struct to get HWY_ALIGN as a number, for testing if an array of
// absl::uint128 is aligned.
// [翻译] 利用 HWY_ALIGN 对齐的虚拟结构体，用于判断 absl::uint128 数组是否按 Highway 要求对齐。
struct HWY_ALIGN Aligned128 {
  absl::uint128 _;
};

// [函数说明] EvaluateSeedsHwy (SIMD 版本)：
//   使用 Highway 向量化对多组 seeds 做 DPF 树的多层展开和校正。
// [参数说明]
//   num_seeds: 输入 seeds 个数；
//   num_levels: 要展开的层数；
//   num_correction_words: 校正词总数，见头文件；
//   seeds_in/control_bits_in/paths: 输入数组；
//   paths_rightshift: 右移位数；
//   correction_seeds/correction_controls_*: 校正词数组；
//   prg_left/prg_right: PRG；
//   seeds_out/control_bits_out: 输出数组，可与输入重叠。
// [返回说明]
//   成功时返回 OK；AES 密钥初始化失败时返回 INTERNAL；输入为空时直接返回 OK。
absl::Status EvaluateSeedsHwy(
    int64_t num_seeds, int num_levels, int num_correction_words,
    const absl::uint128* seeds_in, const bool* control_bits_in,
    const absl::uint128* paths, int paths_rightshift,
    const absl::uint128* correction_seeds, const bool* correction_controls_left,
    const bool* correction_controls_right, const Aes128FixedKeyHash& prg_left,
    const Aes128FixedKeyHash& prg_right, absl::uint128* seeds_out,
    bool* control_bits_out) {
  // Exit early if inputs are empty.
  // [翻译] 若没有种子或层数为 0，直接返回（无事可做）。
  if (num_seeds == 0 || num_levels == 0) {
    return absl::OkStatus();
  }

  // Check if inputs and outputs are aligned.
  constexpr size_t kHwyAlignment = alignof(Aligned128);
  const bool is_aligned =
      (reinterpret_cast<uintptr_t>(seeds_in) % kHwyAlignment == 0) &&
      (reinterpret_cast<uintptr_t>(paths) % kHwyAlignment == 0) &&
      (reinterpret_cast<uintptr_t>(correction_seeds) % kHwyAlignment == 0) &&
      (reinterpret_cast<uintptr_t>(seeds_out) % kHwyAlignment == 0);
  // Vector type used throughout this function: Largest byte vector available.
  const hn::ScalableTag<uint8_t> d8;
  // Only run the highway version if
  // - the inputs are aligned,
  // - the number of bytes in a vector is at least 16, and
  // - the number of bytes in a vector is a multiple of 16.
  // [翻译] 仅在以下条件满足时启用 Highway 路径：所有关键数组按 128-bit 对齐，且向量字节数 >=16 且为 16 的倍数。
  // [翻译] 否则退回标量 EvaluateSeedsNoHwy，避免未对齐访问导致性能退化或未定义行为。
  if (ABSL_PREDICT_FALSE(!is_aligned || hn::Lanes(d8) < 16 ||
                         hn::Lanes(d8) % 16 != 0)) {
    return EvaluateSeedsNoHwy(
        num_seeds, num_levels, num_correction_words, seeds_in, control_bits_in,
        paths, paths_rightshift, correction_seeds, correction_controls_left,
        correction_controls_right, prg_left, prg_right, seeds_out,
        control_bits_out);
  }

  // Do AES key schedule.
  // [翻译] 使用 OpenSSL 为左右 PRG 密钥做一次 AES 密钥扩展，供后续多次加密调用使用。
  HWY_ALIGN AES_KEY expanded_key_0;
  HWY_ALIGN AES_KEY expanded_key_1;
  int openssl_status = AES_set_encrypt_key(
      reinterpret_cast<const uint8_t*>(&prg_left.key()), 128, &expanded_key_0);
  if (openssl_status != 0) {
    return absl::InternalError("Failed to set up AES key");
  }
  openssl_status = AES_set_encrypt_key(
      reinterpret_cast<const uint8_t*>(&prg_right.key()), 128, &expanded_key_1);
  if (openssl_status != 0) {
    return absl::InternalError("Failed to set up AES key");
  }

  // Helper variables.
  const hn::Repartition<uint64_t, decltype(d8)> d64;
  HWY_ALIGN absl::uint128 clear_lowest_bit_128 = ~absl::uint128{1};
  const auto clear_lowest_bit = hn::LoadDup128(
      d8, reinterpret_cast<const uint8_t*>(&clear_lowest_bit_128));
  const auto mask_all_zero = hn::FirstN(d64, 0);
  const auto mask_all_one = hn::Not(mask_all_zero);
  const int64_t num_bytes = num_seeds * sizeof(absl::uint128);
  const int bytes_per_vec = hn::Lanes(d8);
  const int blocks_per_vec = bytes_per_vec / sizeof(absl::uint128);
  const int64_t correction_words_per_level = num_correction_words / num_levels;

  // Pointer aliases for reading and writing data.
  const uint8_t* seeds_in_ptr = reinterpret_cast<const uint8_t*>(seeds_in);
  const uint8_t* paths_ptr = reinterpret_cast<const uint8_t*>(paths);
  uint8_t* seeds_out_ptr = reinterpret_cast<uint8_t*>(seeds_out);
  // Four vectors at a time.
  // [翻译] 主循环一次处理 4 个向量（即 4 * blocks_per_vec 个 128-bit 块），提高吞吐率。
  int64_t i = 0;
  for (; i + 4 * bytes_per_vec <= num_bytes; i += 4 * bytes_per_vec) {
    const int64_t start_block = i / sizeof(absl::uint128);
    // Load initial seeds and paths into vectors.
    // [翻译] 载入 4 组初始种子和路径值到 SIMD 寄存器，并构造控制比特掩码。
    auto vec_0 = hn::Load(d8, seeds_in_ptr + i);
    auto vec_1 = hn::Load(d8, seeds_in_ptr + i + 1 * bytes_per_vec);
    auto vec_2 = hn::Load(d8, seeds_in_ptr + i + 2 * bytes_per_vec);
    auto vec_3 = hn::Load(d8, seeds_in_ptr + i + 3 * bytes_per_vec);
    const auto path_0 = hn::Load(d8, paths_ptr + i);
    const auto path_1 = hn::Load(d8, paths_ptr + i + 1 * bytes_per_vec);
    const auto path_2 = hn::Load(d8, paths_ptr + i + 2 * bytes_per_vec);
    const auto path_3 = hn::Load(d8, paths_ptr + i + 3 * bytes_per_vec);
    auto control_mask_0 = MaskFromBools(d64, control_bits_in + start_block);
    auto control_mask_1 =
        MaskFromBools(d64, control_bits_in + start_block + 1 * blocks_per_vec);
    auto control_mask_2 =
        MaskFromBools(d64, control_bits_in + start_block + 2 * blocks_per_vec);
    auto control_mask_3 =
        MaskFromBools(d64, control_bits_in + start_block + 3 * blocks_per_vec);
    for (int j = 0; j < num_levels; ++j) {
      // Convert path bits to masks and evaluate PRG.
      // [翻译] 对每一层 j：
      // [翻译] - 从 paths 中取出当前层对应的路径位，转换为左右分支掩码；
      // [翻译] - 使用 HashFourWithKeyMask 根据掩码选择左/右 AES 密钥进行加密，得到下一层的 seeds（仍存入 vec_* 中）。
      const int bit_index = num_levels - j - 1 + paths_rightshift;
      const auto path_mask_0 = IsBitSet(d8, path_0, bit_index);
      const auto path_mask_1 = IsBitSet(d8, path_1, bit_index);
      const auto path_mask_2 = IsBitSet(d8, path_2, bit_index);
      const auto path_mask_3 = IsBitSet(d8, path_3, bit_index);
      HashFourWithKeyMask(
          d8, vec_0, vec_1, vec_2, vec_3, path_mask_0, path_mask_1, path_mask_2,
          path_mask_3, reinterpret_cast<const uint8_t*>(expanded_key_0.rd_key),
          reinterpret_cast<const uint8_t*>(expanded_key_1.rd_key), vec_0, vec_1,
          vec_2, vec_3);

      // Apply correction.
      // [翻译] 应用种子校正词：如果某块控制比特为 1，则将 correction_seed XOR 到该块种子上。
      if (correction_words_per_level == 1) {
        const auto correction_seed = hn::LoadDup128(
            d64, reinterpret_cast<const uint64_t*>(correction_seeds + j));
        vec_0 = hn::Xor(vec_0,
                        hn::BitCast(d8, hn::IfThenElseZero(control_mask_0,
                                                           correction_seed)));
        vec_1 = hn::Xor(vec_1,
                        hn::BitCast(d8, hn::IfThenElseZero(control_mask_1,
                                                           correction_seed)));
        vec_2 = hn::Xor(vec_2,
                        hn::BitCast(d8, hn::IfThenElseZero(control_mask_2,
                                                           correction_seed)));
        vec_3 = hn::Xor(vec_3,
                        hn::BitCast(d8, hn::IfThenElseZero(control_mask_3,
                                                           correction_seed)));
      } else {  // correction_words_per_level == num_seeds.
        const uint8_t* correction_seeds_ptr = reinterpret_cast<const uint8_t*>(
            correction_seeds + j * correction_words_per_level);
        hn::Vec<decltype(d64)> correction_seed_0, correction_seed_1,
            correction_seed_2, correction_seed_3;
        if (ABSL_PREDICT_TRUE(
                correction_words_per_level % blocks_per_vec == 0 || j == 0)) {
          correction_seed_0 =
              hn::BitCast(d64, hn::Load(d8, correction_seeds_ptr + i));
          correction_seed_1 = hn::BitCast(
              d64, hn::Load(d8, correction_seeds_ptr + i + 1 * bytes_per_vec));
          correction_seed_2 = hn::BitCast(
              d64, hn::Load(d8, correction_seeds_ptr + i + 2 * bytes_per_vec));
          correction_seed_3 = hn::BitCast(
              d64, hn::Load(d8, correction_seeds_ptr + i + 3 * bytes_per_vec));
        } else {
          correction_seed_0 =
              hn::BitCast(d64, hn::LoadU(d8, correction_seeds_ptr + i));
          correction_seed_1 = hn::BitCast(
              d64, hn::LoadU(d8, correction_seeds_ptr + i + 1 * bytes_per_vec));
          correction_seed_2 = hn::BitCast(
              d64, hn::LoadU(d8, correction_seeds_ptr + i + 2 * bytes_per_vec));
          correction_seed_3 = hn::BitCast(
              d64, hn::LoadU(d8, correction_seeds_ptr + i + 3 * bytes_per_vec));
        }
        vec_0 = hn::Xor(vec_0,
                        hn::BitCast(d8, hn::IfThenElseZero(control_mask_0,
                                                           correction_seed_0)));
        vec_1 = hn::Xor(vec_1,
                        hn::BitCast(d8, hn::IfThenElseZero(control_mask_1,
                                                           correction_seed_1)));
        vec_2 = hn::Xor(vec_2,
                        hn::BitCast(d8, hn::IfThenElseZero(control_mask_2,
                                                           correction_seed_2)));
        vec_3 = hn::Xor(vec_3,
                        hn::BitCast(d8, hn::IfThenElseZero(control_mask_3,
                                                           correction_seed_3)));
      }

      // Extract control bit for next level.
      // [翻译] 从每个 128-bit 种子的最低位提取下一层控制比特，并清零该位返回新的种子值。
      const auto next_control_mask_0 = IsBitSet(d8, vec_0, 0);
      const auto next_control_mask_1 = IsBitSet(d8, vec_1, 0);
      const auto next_control_mask_2 = IsBitSet(d8, vec_2, 0);
      const auto next_control_mask_3 = IsBitSet(d8, vec_3, 0);
      vec_0 = hn::And(vec_0, clear_lowest_bit);
      vec_1 = hn::And(vec_1, clear_lowest_bit);
      vec_2 = hn::And(vec_2, clear_lowest_bit);
      vec_3 = hn::And(vec_3, clear_lowest_bit);

      // Perform control bit correction.
      // [翻译] 控制比特校正：根据路径位选择左/右控制比特校正词，与当前控制比特掩码按位与再异或到下一层控制掩码上。
      auto correction_control_mask_0 = mask_all_zero,
           correction_control_mask_1 = mask_all_zero,
           correction_control_mask_2 = mask_all_zero,
           correction_control_mask_3 = mask_all_zero;
      if (correction_words_per_level == 1) {
        const auto correction_control_mask_left =
            correction_controls_left[j] ? mask_all_one : mask_all_zero;
        const auto correction_control_mask_right =
            correction_controls_right[j] ? mask_all_one : mask_all_zero;
        correction_control_mask_0 =
            IfThenElseMask(path_mask_0, correction_control_mask_right,
                           correction_control_mask_left);
        correction_control_mask_1 =
            IfThenElseMask(path_mask_1, correction_control_mask_right,
                           correction_control_mask_left);
        correction_control_mask_2 =
            IfThenElseMask(path_mask_2, correction_control_mask_right,
                           correction_control_mask_left);
        correction_control_mask_3 =
            IfThenElseMask(path_mask_3, correction_control_mask_right,
                           correction_control_mask_left);
      } else {  // correction_words_per_level == num_seeds.
        const bool* correction_controls_left_j =
            correction_controls_left + j * correction_words_per_level +
            start_block;
        const bool* correction_controls_right_j =
            correction_controls_right + j * correction_words_per_level +
            start_block;
        correction_control_mask_0 = IfThenElseMask(
            path_mask_0, MaskFromBools(d64, correction_controls_right_j),
            MaskFromBools(d64, correction_controls_left_j));
        correction_control_mask_1 = IfThenElseMask(
            path_mask_1,
            MaskFromBools(d64,
                          correction_controls_right_j + 1 * blocks_per_vec),
            MaskFromBools(d64,
                          correction_controls_left_j + 1 * blocks_per_vec));
        correction_control_mask_2 = IfThenElseMask(
            path_mask_2,
            MaskFromBools(d64,
                          correction_controls_right_j + 2 * blocks_per_vec),
            MaskFromBools(d64,
                          correction_controls_left_j + 2 * blocks_per_vec));
        correction_control_mask_3 = IfThenElseMask(
            path_mask_3,
            MaskFromBools(d64,
                          correction_controls_right_j + 3 * blocks_per_vec),
            MaskFromBools(d64,
                          correction_controls_left_j + 3 * blocks_per_vec));
      }

      control_mask_0 =
          hn::Xor(next_control_mask_0,
                  (hn::And(control_mask_0, correction_control_mask_0)));
      control_mask_1 =
          hn::Xor(next_control_mask_1,
                  (hn::And(control_mask_1, correction_control_mask_1)));
      control_mask_2 =
          hn::Xor(next_control_mask_2,
                  (hn::And(control_mask_2, correction_control_mask_2)));
      control_mask_3 =
          hn::Xor(next_control_mask_3,
                  (hn::And(control_mask_3, correction_control_mask_3)));
    }
    // Write the evaluated outputs to memory.
    // [翻译] 把计算好的新种子写回 seeds_out，对应块的控制比特掩码也转换为布尔数组写入 control_bits_out。
    hn::Store(vec_0, d8, seeds_out_ptr + i);
    hn::Store(vec_1, d8, seeds_out_ptr + i + 1 * bytes_per_vec);
    hn::Store(vec_2, d8, seeds_out_ptr + i + 2 * bytes_per_vec);
    hn::Store(vec_3, d8, seeds_out_ptr + i + 3 * bytes_per_vec);
    BoolsFromMask(d64, control_mask_0, control_bits_out + start_block);
    BoolsFromMask(d64, control_mask_1,
                  control_bits_out + start_block + 1 * blocks_per_vec);
    BoolsFromMask(d64, control_mask_2,
                  control_bits_out + start_block + 2 * blocks_per_vec);
    BoolsFromMask(d64, control_mask_3,
                  control_bits_out + start_block + 3 * blocks_per_vec);
  }
  ABSL_DCHECK_GT(i + 4 * bytes_per_vec, num_bytes);

  // Single full vectors.
  // [翻译] 处理剩余不少于一个向量但少于 4 个向量的完整块，一次只处理一个向量。
  for (; i + bytes_per_vec <= num_bytes; i += bytes_per_vec) {
    const int64_t start_block = i / sizeof(absl::uint128);
    auto vec = hn::Load(d8, seeds_in_ptr + i);
    const auto path = hn::Load(d8, paths_ptr + i);
    auto control_mask = MaskFromBools(d64, control_bits_in + start_block);
    for (int j = 0; j < num_levels; ++j) {
      const int bit_index = num_levels - j - 1 + paths_rightshift;
      const auto path_mask = IsBitSet(d8, path, bit_index);
      HashOneWithKeyMask(
          d8, vec, path_mask,
          reinterpret_cast<const uint8_t*>(expanded_key_0.rd_key),
          reinterpret_cast<const uint8_t*>(expanded_key_1.rd_key), vec);

      // Apply correction.
      hn::Vec<decltype(d64)> correction_seed;
      if (correction_words_per_level == 1) {
        correction_seed = hn::LoadDup128(
            d64, reinterpret_cast<const uint64_t*>(correction_seeds + j));
      } else {
        const uint64_t* correction_seeds_ptr =
            reinterpret_cast<const uint64_t*>(correction_seeds +
                                              j * correction_words_per_level +
                                              start_block);
        if (ABSL_PREDICT_TRUE(
                correction_words_per_level % blocks_per_vec == 0 || j == 0)) {
          correction_seed = hn::Load(d64, correction_seeds_ptr);
        } else {
          correction_seed = hn::LoadU(d64, correction_seeds_ptr);
        }
      }
      vec = hn::Xor(vec, hn::BitCast(d8, hn::IfThenElseZero(control_mask,
                                                            correction_seed)));

      // Extract control bit for next level.
      const auto next_control_mask = IsBitSet(d8, vec, 0);
      vec = hn::And(vec, clear_lowest_bit);

      // Perform control bit correction.
      auto correction_control_mask = mask_all_zero;
      if (correction_words_per_level == 1) {
        const auto correction_control_mask_left =
            correction_controls_left[j] ? mask_all_one : mask_all_zero;
        const auto correction_control_mask_right =
            correction_controls_right[j] ? mask_all_one : mask_all_zero;
        correction_control_mask =
            IfThenElseMask(path_mask, correction_control_mask_right,
                           correction_control_mask_left);
      } else {
        const bool* correction_controls_left_j =
            correction_controls_left + j * correction_words_per_level +
            start_block;
        const bool* correction_controls_right_j =
            correction_controls_right + j * correction_words_per_level +
            start_block;
        correction_control_mask = IfThenElseMask(
            path_mask, MaskFromBools(d64, correction_controls_right_j),
            MaskFromBools(d64, correction_controls_left_j));
      }
      control_mask = hn::Xor(next_control_mask,
                             (hn::And(control_mask, correction_control_mask)));
    }
    hn::Store(vec, d8, seeds_out_ptr + i);
    BoolsFromMask(d64, control_mask, control_bits_out + start_block);
  }
  ABSL_DCHECK_GT(i + bytes_per_vec, num_bytes);

  // Elements less than a full vector.
  // [翻译] 处理最后不足一个向量的尾块：拷贝到临时对齐缓冲区，使用 MaskedLoad/Store 与 FirstN 掩码安全访问。
  int remaining_blocks = num_seeds - i / sizeof(absl::uint128);
  if (remaining_blocks > 0) {
    const int64_t start_block = i / sizeof(absl::uint128);
    const int remaining_bytes = num_bytes - i;
    // Copy to a buffer first, to ensure we have at least bytes_per_vec bytes
    // to read. Calling MaskedLoad directly instead might lead to out-of-bounds
    // accesses.
    // [翻译] 先把剩余种子和路径复制到对齐缓冲区，避免 MaskedLoad 直接跨界访问原数组。
    auto buffer = hwy::AllocateAligned<absl::uint128>(2 * blocks_per_vec);
    if (buffer == nullptr) {
      return absl::ResourceExhaustedError("Memory allocation error");
    }
    auto buffer_ptr = reinterpret_cast<uint8_t*>(buffer.get());
    std::copy_n(seeds_in + start_block, remaining_blocks, buffer.get());
    std::copy_n(paths + start_block, remaining_blocks,
                buffer.get() + blocks_per_vec);
    const auto load_mask = hn::FirstN(d8, remaining_bytes);
    auto vec = hn::MaskedLoad(load_mask, d8, buffer_ptr);
    const auto path = hn::MaskedLoad(load_mask, d8, buffer_ptr + bytes_per_vec);
    auto control_mask =
        MaskFromBools(d64, control_bits_in + start_block, remaining_blocks);
    for (int j = 0; j < num_levels; ++j) {
      const int bit_index = num_levels - j - 1 + paths_rightshift;
      const auto path_mask = IsBitSet(d8, path, bit_index);
      HashOneWithKeyMask(
          d8, vec, path_mask,
          reinterpret_cast<const uint8_t*>(expanded_key_0.rd_key),
          reinterpret_cast<const uint8_t*>(expanded_key_1.rd_key), vec);

      // Perform seed correction.
      hn::Vec<decltype(d64)> correction_seed;
      if (correction_words_per_level == 1) {
        correction_seed = hn::LoadDup128(
            d64, reinterpret_cast<const uint64_t*>(correction_seeds + j));
      } else {
        std::copy_n(
            correction_seeds + j * correction_words_per_level + start_block,
            remaining_blocks, buffer.get());
        correction_seed =
            hn::BitCast(d64, hn::MaskedLoad(load_mask, d8, buffer_ptr));
      }
      vec = hn::Xor(vec, hn::BitCast(d8, hn::IfThenElseZero(control_mask,
                                                            correction_seed)));
      const auto next_control_mask = IsBitSet(d8, vec, 0);
      vec = hn::And(vec, clear_lowest_bit);

      // Perform control bit correction.
      auto correction_control_mask = mask_all_zero;
      if (correction_words_per_level == 1) {
        const auto correction_control_mask_left =
            correction_controls_left[j] ? mask_all_one : mask_all_zero;
        const auto correction_control_mask_right =
            correction_controls_right[j] ? mask_all_one : mask_all_zero;
        correction_control_mask =
            IfThenElseMask(path_mask, correction_control_mask_right,
                           correction_control_mask_left);
      } else {
        const bool* correction_controls_left_j =
            correction_controls_left + j * correction_words_per_level +
            start_block;
        const bool* correction_controls_right_j =
            correction_controls_right + j * correction_words_per_level +
            start_block;
        correction_control_mask = IfThenElseMask(
            path_mask,
            MaskFromBools(d64, correction_controls_right_j, remaining_blocks),
            MaskFromBools(d64, correction_controls_left_j, remaining_blocks));
      }
      control_mask = hn::Xor(next_control_mask,
                             (hn::And(control_mask, correction_control_mask)));
    }
    // Store back into buffer, then copy to seeds_out.
    // [翻译] 将 SIMD 结果存回缓冲区，再拷贝到真正的输出数组 seeds_out，对应的控制比特也写回。
    hn::Store(vec, d8, buffer_ptr);
    std::copy_n(buffer.get(), remaining_blocks, seeds_out + start_block);
    BoolsFromMask(d64, control_mask, control_bits_out + start_block,
                  remaining_blocks);
  }

  return absl::OkStatus();
}

#endif  // HWY_TARGET == HWY_SCALAR

}  // namespace HWY_NAMESPACE
}  // namespace dpf_internal
}  // namespace distributed_point_functions
HWY_AFTER_NAMESPACE();

#if HWY_ONCE || HWY_IDE
namespace distributed_point_functions {
namespace dpf_internal {

absl::Status EvaluateSeedsNoHwy(
    int64_t num_seeds, int num_levels, int num_correction_words,
    const absl::uint128* seeds_in, const bool* control_bits_in,
    const absl::uint128* paths, int paths_rightshift,
    const absl::uint128* correction_seeds, const bool* correction_controls_left,
    const bool* correction_controls_right, const Aes128FixedKeyHash& prg_left,
    const Aes128FixedKeyHash& prg_right, absl::uint128* seeds_out,
    bool* control_bits_out) {
  using BitVector =
      absl::InlinedVector<bool,
                          std::max<size_t>(1, sizeof(bool*) / sizeof(bool))>;
  constexpr int64_t max_batch_size = Aes128FixedKeyHash::kBatchSize;

  // Allocate buffers.
  // [翻译] 标量实现也会按批次分块处理，预先分配左右 PRG 输出缓冲和临时控制比特数组，以提高 cache 友好性。
  std::vector<absl::uint128> buffer_left, buffer_right;
  buffer_left.resize(max_batch_size);
  buffer_right.resize(max_batch_size);
  BitVector path_bits(max_batch_size), control_bits(max_batch_size);

  // Perform DPF evaluation in blocks.
  // [翻译] 分批对种子进行 DPF 评估：每批最多 kBatchSize 个元素，逐层遍历并应用路径和校正。
  for (int64_t start_block = 0; start_block < num_seeds;
       start_block += max_batch_size) {
    int64_t current_batch_size =
        std::min<int64_t>(num_seeds - start_block, max_batch_size);

    for (int level = 0; level < num_levels; ++level) {
      // Evaluate PRG. We evaluate both left and right expansions, but only use
      // one of them (depending on path_bits). This seems to be faster than
      // first sorting the seeds by path_bits and then expanding.
      // [翻译] 每一层都对当前 seeds 执行左、右两个 PRG 扩展，再根据路径位选择其中一边；
      // [翻译] 实测直接双边扩展再选择比先按路径分组再扩展更快。
      absl::Span<const absl::uint128> seeds =
          absl::MakeConstSpan((level == 0 ? seeds_in : seeds_out) + start_block,
                              current_batch_size);
      DPF_RETURN_IF_ERROR(prg_left.Evaluate(
          seeds, absl::MakeSpan(buffer_left).subspan(0, current_batch_size)));
      DPF_RETURN_IF_ERROR(prg_right.Evaluate(
          seeds, absl::MakeSpan(buffer_right).subspan(0, current_batch_size)));

      // Merge back into result.
      const int bit_index = num_levels - level - 1 + paths_rightshift;
      for (int i = 0; i < current_batch_size; ++i) {
        path_bits[i] = 0;
        if (bit_index < 128) {
          path_bits[i] =
              ((paths[start_block + i]) & (absl::uint128{1} << bit_index)) != 0;
        }
        if (path_bits[i] == 0) {
          seeds_out[start_block + i] = buffer_left[i];
        } else {
          seeds_out[start_block + i] = buffer_right[i];
        }
      }

      // Compute correction. Making a copy here a copy here improves pipelining
      // by not updating result.control_bits in place. Do benchmarks before
      // removing this.
      // [翻译] 对控制比特做拷贝再更新，避免就地更新影响流水线性能；注释提示如要改动需先做基准测试验证影响。
      std::copy_n(
          &(level == 0 ? control_bits_in : control_bits_out)[start_block],
          current_batch_size, &control_bits[0]);
      int correction_index = level;
      for (int i = 0; i < current_batch_size; ++i) {
        if (num_correction_words > num_levels) {
          // We have num_levels * num_seeds correction words.
          // [翻译] 若存在针对每个种子独立的校正词，则索引为 level * num_seeds + 全局种子下标。
          correction_index = level * num_seeds + start_block + i;
        }
        if (control_bits[i]) {
          seeds_out[start_block + i] ^= correction_seeds[correction_index];
        }
        bool current_control_bit =
            ExtractAndClearLowestBit(seeds_out[start_block + i]);
        if (control_bits[i]) {
          if (path_bits[i] == 0) {
            current_control_bit ^= correction_controls_left[correction_index];
          } else {
            current_control_bit ^= correction_controls_right[correction_index];
          }
        }
        control_bits_out[start_block + i] = current_control_bit;
      }
    }
  }

  return absl::OkStatus();
}

HWY_EXPORT(EvaluateSeedsHwy);

absl::Status EvaluateSeeds(
    int64_t num_seeds, int num_levels, int num_correction_words,
    const absl::uint128* seeds_in, const bool* control_bits_in,
    const absl::uint128* paths, int paths_rightshift,
    const absl::uint128* correction_seeds, const bool* correction_controls_left,
    const bool* correction_controls_right, const Aes128FixedKeyHash& prg_left,
    const Aes128FixedKeyHash& prg_right, absl::uint128* seeds_out,
    bool* control_bits_out) {
  // Check that we either have one or `num_seeds` correction words per level.
  // [翻译] 约束：每层要么只有一个校正词（共享），要么有 num_seeds 个校正词（逐种子），否则认为配置不合法。
  if (num_correction_words != num_levels &&
      num_correction_words != num_levels * num_seeds) {
    return absl::InvalidArgumentError(
        "`num_correction_words` must be equal to `num_levels` or `num_levels * "
        "num_seeds`");
  }
  return HWY_DYNAMIC_DISPATCH(EvaluateSeedsHwy)(
      num_seeds, num_levels, num_correction_words, seeds_in, control_bits_in,
      paths, paths_rightshift, correction_seeds, correction_controls_left,
      correction_controls_right, prg_left, prg_right, seeds_out,
      control_bits_out);
}

}  // namespace dpf_internal
}  // namespace distributed_point_functions
#endif
