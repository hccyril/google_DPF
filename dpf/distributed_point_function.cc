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

#include "dpf/distributed_point_function.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/absl_check.h"
#include "absl/log/absl_log.h"
#include "absl/memory/memory.h"
#include "absl/numeric/int128.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "dpf/internal/evaluate_prg_hwy.h"
#include "dpf/internal/get_hwy_mode.h"
#include "dpf/internal/proto_validator.h"
#include "dpf/internal/value_type_helpers.h"
#include "dpf/status_macros.h"
#include "google/protobuf/io/zero_copy_stream_impl_lite.h"
#include "hwy/aligned_allocator.h"
#include "openssl/rand.h"

namespace distributed_point_functions {

namespace {

// PRG keys used to expand seeds using AES. The first two are used to compute
// correction words of seeds, while the last is used to compute correction
// words of the incremental DPF values. Values were computed by taking the
// first half of the SHA256 sum of the constant name, e.g., `echo
// "DistributedPointFunction::kPrgKeyLeft" | sha256sum`
// [翻译] 下面这三个常量是用于 AES 伪随机扩展的固定密钥：前两个用于种子/控制比特的校正词，
// [翻译] 第三个用于增量 DPF 输出值的校正词。它们通过对常量名做 SHA256 并取前 128 位得到，保证公开但固定。
// [变量说明]
//   kPrgKeyLeft: 左子树 PRG 的 128 位固定密钥；
//   kPrgKeyRight: 右子树 PRG 的固定密钥；
//   kPrgKeyValue: 用于值校正的 PRG 固定密钥。
constexpr absl::uint128 kPrgKeyLeft =
    absl::MakeUint128(0x5be037ccf6a03de5ULL, 0x935f08d0a5b6a2fdULL);
constexpr absl::uint128 kPrgKeyRight =
    absl::MakeUint128(0xef94b6aedebb026cULL, 0xe2ea1fe0f66f4d0bULL);
constexpr absl::uint128 kPrgKeyValue =
    absl::MakeUint128(0x05a5d1588c5423e3ULL, 0x46a31101b21d1c98ULL);

}  // namespace

DistributedPointFunction::DistributedPointFunction(
    std::unique_ptr<dpf_internal::ProtoValidator> proto_validator,
    std::vector<int> blocks_needed, Aes128FixedKeyHash prg_left,
    Aes128FixedKeyHash prg_right, Aes128FixedKeyHash prg_value,
    absl::flat_hash_map<std::string, ValueCorrectionFunction>
        value_correction_functions)
    : proto_validator_(std::move(proto_validator)),
      // [变量说明] parameters_: 从 proto_validator_ 获得的参数视图，按层级顺序排列。
      parameters_(proto_validator_->parameters()),
      // [变量说明] tree_levels_needed_: DPF 树的总层数（可能大于层级数）。
      tree_levels_needed_(proto_validator_->tree_levels_needed()),
      // [变量说明] tree_to_hierarchy_: 树层索引 -> 层级索引 的映射。
      tree_to_hierarchy_(proto_validator_->tree_to_hierarchy()),
      // [变量说明] hierarchy_to_tree_: 层级索引 -> 树层索引 的逆映射。
      hierarchy_to_tree_(proto_validator_->hierarchy_to_tree()),
      // [变量说明] blocks_needed_: 每个层级 value correction 需要的 AES 块数量。
      blocks_needed_(std::move(blocks_needed)),
      prg_left_(std::move(prg_left)),
      prg_right_(std::move(prg_right)),
      prg_value_(std::move(prg_value)),
      // [变量说明] value_correction_functions_: 根据 ValueType 找到对应 value correction 算法的查找表。
      value_correction_functions_(value_correction_functions) {}

// [参数说明]
//   hierarchy_level: 指示使用 parameters_[hierarchy_level] 配置；
//   seeds: 两方在该层的 seeds[0], seeds[1]；
//   alpha: 该层视角下的索引/前缀；
//   beta: 对应层的目标值；
//   invert: 是否对结果乘以 -1（对一方做“负分享”）。
absl::StatusOr<std::vector<Value>>
DistributedPointFunction::ComputeValueCorrection(
    int hierarchy_level, absl::Span<const absl::uint128> seeds,
    absl::uint128 alpha, const Value& beta, bool invert) const {
  // Compute value output component of the PRG on current seeds. To that end, we
  // Compute x_0+0, ..., x_0+k-1, and x_1+0, ..., x_1+k-1, where x_i is the seed
  // for helper i, and k is the number of blocks needed at the current hierarchy
  // level. We use a single contiguous vector for both helpers, which allows us
  // to use a single call to prg_value_.Evaluate.
  // [翻译] 计算当前层级下用于“值校正”的 PRG 输出：对每个 party 的种子 x_i 生成 x_i+0,...,x_i+k-1，
  // [翻译] 其中 k 是本层需要的 AES 块个数。这里把两个 party 的输入放在一个连续数组里，一次调用 PRG 评估以提高效率。
  int blocks_needed = blocks_needed_[hierarchy_level];
  // [变量说明] expanded_seeds: 长度 2*k 的数组，前 k 个为 party A 的 x0+j，后 k 个为 party B 的 x1+j。
  std::vector<absl::uint128> expanded_seeds(2 * blocks_needed);
  absl::Span<absl::uint128> expanded_seed_a(&expanded_seeds[0], blocks_needed);
  absl::Span<absl::uint128> expanded_seed_b(&expanded_seeds[blocks_needed],
                                            blocks_needed);
  ABSL_DCHECK(seeds.size() == 2);
  // [关键语句] std::iota 从 seeds[i] 开始顺序递增填充 x_i+0, x_i+1, ...，后续统一进 PRG。
  std::iota(expanded_seed_a.begin(), expanded_seed_a.end(), seeds[0]);
  std::iota(expanded_seed_b.begin(), expanded_seed_b.end(), seeds[1]);

  // Evaluate PRG in place (this is safe as `Evaluate` creates a copy of the
  // input).
  // [翻译] 原地对 expanded_seeds 做 PRG 评估（实现内部会拷贝输入，因此这里覆盖输出是安全的）。
  DPF_RETURN_IF_ERROR(
      prg_value_.Evaluate(expanded_seeds, absl::MakeSpan(expanded_seeds)));

  // Compute index in block for alpha at the current hierarchy level.
  // [翻译] 在当前层级下，根据 alpha 计算其在一个 AES 块中的元素下标（packed 情况下使用）。
  int index_in_block = DomainToBlockIndex(alpha, hierarchy_level);

  // Choose implementation depending on element_bitsize.
  // [翻译] 根据 ValueType 的元素位宽选择对应的值校正实现函数。
  DPF_ASSIGN_OR_RETURN(
      ValueCorrectionFunction func,
      GetValueCorrectionFunction(parameters_[hierarchy_level]));
  return func(
      absl::string_view(reinterpret_cast<const char*>(expanded_seed_a.data()),
                        blocks_needed * sizeof(absl::uint128)),
      absl::string_view(reinterpret_cast<const char*>(expanded_seed_b.data()),
                        blocks_needed * sizeof(absl::uint128)),
      index_in_block, beta, invert);
}

// Expands the PRG seeds at the next `tree_level`, updates `seeds` and
// `control_bits`, and writes the next correction word to `keys`.
// [翻译] 在给定树层 `tree_level` 上做一轮 DPF 树扩展：更新双方的种子与控制比特，并生成对应的 correction word 写入 keys。
// [参数说明]
//   tree_level: 当前处理的树层（>=1）；
//   alpha: 全局索引；
//   beta: 所有层的 beta 值；
//   seeds: 双方当前 seeds[party]；
//   control_bits: 双方当前控制比特 t[party]；
//   keys: 双方 DpfKey，内部将向 correction_words 追加一个新词。
absl::Status DistributedPointFunction::GenerateNext(
    int tree_level, absl::uint128 alpha, absl::Span<const Value> beta,
    absl::Span<absl::uint128> seeds, absl::Span<bool> control_bits,
    absl::Span<DpfKey> keys) const {
  // As in `GenerateKeysIncremental`, we annotate code with the corresponding
  // lines from https://arxiv.org/pdf/2012.14884.pdf#figure.caption.12.
  //
  // Lines 13 & 14: Compute value correction word if there is a value on the
  // current level. This is done here already, since we use the "PRG evaluation
  // optimization" described in Appendix C.2 of the paper. Since we are using
  // fixed-key AES as PRG, which can have arbitrary stretch, this optimization
  // works even for large output groups.
  // [翻译] 对应论文伪代码的 13-14 行：若当前树层对应某个增量层级，则此处先计算值校正词。
  // [翻译] 使用附录 C.2 中的“PRG 评估优化”：借助固定密钥 AES 的任意扩展能力，一次扩展同时用于种子与值校正，避免重复 PRG 调用。
  CorrectionWord* correction_word = keys[0].add_correction_words();
  if (tree_to_hierarchy_.contains(tree_level - 1)) {
    int hierarchy_level = tree_to_hierarchy_.at(tree_level - 1);
    absl::uint128 alpha_prefix = 0;
    int shift_amount = parameters_.back().log_domain_size() -
                       parameters_[hierarchy_level].log_domain_size();
    if (shift_amount < 128) {
      // [关键语句] alpha_prefix 取得的是 alpha 在当前层级前缀对应的高位部分。
      alpha_prefix = alpha >> shift_amount;
    }
    DPF_ASSIGN_OR_RETURN(
        std::vector<Value> value_correction,
        ComputeValueCorrection(hierarchy_level, seeds, alpha_prefix,
                               beta[hierarchy_level], control_bits[1]));
    for (const Value& value : value_correction) {
      *(correction_word->add_value_correction()) = value;
    }
  }

  // Line 5: Expand seeds from previous level.
  // [翻译] 对双方当前种子分别用 left/right PRG 做一次扩展，得到左右孩子的种子并从最低位提取控制比特。
  std::array<std::array<absl::uint128, 2>, 2> expanded_seeds;
  // [变量说明] expanded_seeds[branch][party]：branch=0 表示 left，1 表示 right；party=0/1。
  DPF_RETURN_IF_ERROR(
      prg_left_.Evaluate(seeds, absl::MakeSpan(expanded_seeds[0])));
  DPF_RETURN_IF_ERROR(
      prg_right_.Evaluate(seeds, absl::MakeSpan(expanded_seeds[1])));
  std::array<std::array<bool, 2>, 2> expanded_control_bits;
  // [关键语句] 每个新 seed 的最低位作为下一层控制比特，同时清零该位，保持剩余位伪随机。
  expanded_control_bits[0][0] =
      dpf_internal::ExtractAndClearLowestBit(expanded_seeds[0][0]);
  expanded_control_bits[0][1] =
      dpf_internal::ExtractAndClearLowestBit(expanded_seeds[0][1]);
  expanded_control_bits[1][0] =
      dpf_internal::ExtractAndClearLowestBit(expanded_seeds[1][0]);
  expanded_control_bits[1][1] =
      dpf_internal::ExtractAndClearLowestBit(expanded_seeds[1][1]);

  // Lines 6-8: Assign keep/lose branch depending on current bit of `alpha`.
  // [翻译] 根据 alpha 在当前树层的那一位，决定“保留分支”和“丢弃分支”（keep/lose），后续校正词会把两方从 lose 分支纠正到同一路径。
  bool current_bit = 0;
  if (parameters_.back().log_domain_size() - tree_level < 128) {
    current_bit =
        (alpha & (absl::uint128{1}
                  << (parameters_.back().log_domain_size() - tree_level))) != 0;
  }
  bool keep = current_bit, lose = !current_bit;

  // Line 9: Compute seed correction word.
  // [翻译] 按论文构造，种子校正词是 lose 分支下两方种子的异或，后面根据控制比特有条件地异或到 keep 分支上。
  absl::uint128 seed_correction =
      expanded_seeds[lose][0] ^ expanded_seeds[lose][1];

  // Line 10: Compute control bit correction words.
  // [翻译] 控制比特校正词同样依据左右子树的控制比特与当前 bit 计算，细节与论文公式一致（此处已按论文勘误修正）。
  std::array<bool, 2> control_bit_correction;
  control_bit_correction[0] = expanded_control_bits[0][0] ^
                              expanded_control_bits[0][1] ^ current_bit ^ 1;
  control_bit_correction[1] =
      expanded_control_bits[1][0] ^ expanded_control_bits[1][1] ^ current_bit;

  // We swap lines 11 and 12, since we first need to use the previous level's
  // control bits before updating them.
  // [翻译] 注意：这里故意交换了论文中 11/12 行的顺序，因为在更新控制比特之前需要先用旧控制比特参与种子校正。

  // Line 12: Update seeds. Note that there is a typo in the paper: The
  // multiplication / AND needs to be done with the control bit of iteration
  // l-1, not l. Note that unlike the original algorithm, we are using the
  // corrected seed directly for the next iteration. This is secure as we're
  // using AES with a different key (kPrgKeyValue) to compute the value
  // correction word below.
  // [翻译] 这里实现使用的是修正后的算法：与论文不同，乘法/与运算应当使用上一轮的控制比特（l-1）。
  // [翻译] 且我们直接将已校正种子作为下一轮输入，安全性依赖于值校正使用了不同 PRG 密钥 kPrgKeyValue。
  seeds[0] = expanded_seeds[keep][0];
  seeds[1] = expanded_seeds[keep][1];
  if (control_bits[0]) {
    seeds[0] ^= seed_correction;
  }
  if (control_bits[1]) {
    seeds[1] ^= seed_correction;
  }

  // Line 11: Update control bits.  Again, same typo as in Line 12.
  // [翻译] 同样修正论文中的笔误：控制比特更新使用上一轮的控制比特与校正词按位与后再异或。
  control_bits[0] = expanded_control_bits[keep][0] ^
                    (control_bits[0] && control_bit_correction[keep]);
  control_bits[1] = expanded_control_bits[keep][1] ^
                    (control_bits[1] && control_bit_correction[keep]);

  // Line 15: Assemble correction word and add it to keys[0].
  // [翻译] 把本层的种子校正词和左右控制比特校正词打包成 CorrectionWord，追加到第 0 方密钥里。
  correction_word->mutable_seed()->set_high(
      absl::Uint128High64(seed_correction));
  correction_word->mutable_seed()->set_low(absl::Uint128Low64(seed_correction));
  correction_word->set_control_left(control_bit_correction[0]);
  correction_word->set_control_right(control_bit_correction[1]);

  // Copy correction word to second key.
  // [翻译] 第二方密钥的 correction_words 与第一方相同，直接拷贝即可。
  *(keys[1].add_correction_words()) = *correction_word;

  return absl::OkStatus();
}

absl::uint128 DistributedPointFunction::DomainToTreeIndex(
    absl::uint128 domain_index, int hierarchy_level) const {
  // [变量说明] block_index_bits: 在该层，后 block_index_bits 位是块内偏移，前面是树路径。
  int block_index_bits = parameters_[hierarchy_level].log_domain_size() -
                         hierarchy_to_tree_[hierarchy_level];
  ABSL_DCHECK_LT(block_index_bits, 128);
  return domain_index >> block_index_bits;
}

int DistributedPointFunction::DomainToBlockIndex(absl::uint128 domain_index,
                                                 int hierarchy_level) const {
  int block_index_bits = parameters_[hierarchy_level].log_domain_size() -
                         hierarchy_to_tree_[hierarchy_level];
  ABSL_DCHECK_LT(block_index_bits, 128);
  // [关键语句] 通过掩码取出低 block_index_bits 位，即块内索引。
  return static_cast<int>(domain_index &
                          ((absl::uint128{1} << block_index_bits) - 1));
}

absl::Status DistributedPointFunction::EvaluateSeeds(
    absl::Span<const absl::uint128> seeds, absl::Span<const bool> control_bits,
    absl::Span<const absl::uint128> paths,
    absl::Span<const CorrectionWord* const> correction_words,
    absl::Span<absl::uint128> seeds_out,
    absl::Span<bool> control_bits_out) const {
  if (seeds.size() != control_bits.size() || seeds.size() != paths.size() ||
      seeds.size() != seeds_out.size() ||
      seeds.size() != control_bits_out.size()) {
    return absl::InvalidArgumentError(
        "`seeds`, `control_bits`, `paths`, `seeds_out`, and `control_bits_out` "
        "must all have equal sizes");
  }
  auto num_seeds = static_cast<int64_t>(seeds.size());
  auto num_levels = static_cast<int>(correction_words.size());
  if (num_seeds == 0 || num_levels == 0) {
    return absl::OkStatus();  // Nothing to do.
  }

  // Parse correction words for each level.
  // [翻译] 先把每一层的 CorrectionWord 解析为独立数组：种子校正（128 位）和左右控制比特校正，便于后续传给向量化 EvaluateSeeds。
  auto correction_seeds = hwy::AllocateAligned<absl::uint128>(num_levels);
  if (correction_seeds == nullptr) {
    return absl::ResourceExhaustedError("Memory allocation error");
  }
  BitVector correction_controls_left(num_levels),
      correction_controls_right(num_levels);
  for (int level = 0; level < num_levels; ++level) {
    const CorrectionWord& correction = *(correction_words[level]);
    correction_seeds[level] =
        absl::MakeUint128(correction.seed().high(), correction.seed().low());
    correction_controls_left[level] = correction.control_left();
    correction_controls_right[level] = correction.control_right();
  }

  ABSL_DCHECK(seeds.size() == num_seeds);
  ABSL_DCHECK(control_bits.size() == num_seeds);
  ABSL_DCHECK(correction_controls_left.size() == num_levels);
  ABSL_DCHECK(correction_controls_right.size() == num_levels);
  ABSL_DCHECK(seeds_out.size() == num_seeds);
  ABSL_DCHECK(control_bits_out.size() == num_seeds);
  DPF_RETURN_IF_ERROR(dpf_internal::EvaluateSeeds(
      num_seeds, num_levels, num_levels, seeds.data(), control_bits.data(),
      paths.data(), 0, correction_seeds.get(), correction_controls_left.data(),
      correction_controls_right.data(), prg_left_, prg_right_, seeds_out.data(),
      control_bits_out.data()));
  return absl::OkStatus();
}

absl::StatusOr<DistributedPointFunction::DpfExpansion>
DistributedPointFunction::ExpandSeeds(
    const DpfExpansion& partial_evaluations,
    absl::Span<const CorrectionWord* const> correction_words) const {
  int num_expansions = static_cast<int>(correction_words.size());

  // Check that the output size fits in a size_t. This should already be checked
  // by the caller, so using ABSL_DCHECK here is enough.
  // [翻译] 理论上调用方已检查输出规模不溢出，这里用 DCHECK 做一次调试期断言：当前层节点数 * 2^num_expansions 需在 size_t 范围内。
  ABSL_DCHECK_LT(num_expansions, 63);
  auto current_level_size =
      static_cast<int64_t>(partial_evaluations.control_bits.size());
  absl::uint128 output_size_128 = absl::uint128{current_level_size}
                                  << num_expansions;
  ABSL_DCHECK_LE(output_size_128, std::numeric_limits<size_t>::max() / 2);
  size_t output_size = static_cast<size_t>(output_size_128);

  // Allocate buffers with the correct size to avoid reallocations.
  // [翻译] 预分配好输出和中间缓冲，避免在循环内多次分配，提升性能。
  int64_t max_batch_size = Aes128FixedKeyHash::kBatchSize;
  std::vector<absl::uint128> prg_buffer_left(max_batch_size),
      prg_buffer_right(max_batch_size);

  // Copy seeds and control bits. We will swap these after every expansion.
  // [翻译] 初始化 expansion 为当前层的部分评估结果，之后每扩展一层就与 next_level_expansion 交换，实现“滚动数组”式的层级扩展。
  DpfExpansion expansion;
  expansion.seeds = hwy::AllocateAligned<absl::uint128>(output_size);
  if (expansion.seeds == nullptr) {
    return absl::ResourceExhaustedError("Memory allocation error");
  }
  std::copy_n(partial_evaluations.seeds.get(), current_level_size,
              expansion.seeds.get());
  expansion.control_bits = partial_evaluations.control_bits;
  expansion.control_bits.reserve(output_size);
  DpfExpansion next_level_expansion;
  next_level_expansion.seeds = hwy::AllocateAligned<absl::uint128>(output_size);
  if (next_level_expansion.seeds == nullptr) {
    return absl::ResourceExhaustedError("Memory allocation error");
  }
  next_level_expansion.control_bits.reserve(output_size);

  // We use an iterative expansion here to pipeline AES as much as possible.
  // [翻译] 逐层迭代扩展，结合批量 PRG 评估，实现流水线化 AES 调用，从而获得较高吞吐量。
  for (int i = 0; i < num_expansions; ++i) {
    next_level_expansion.control_bits.resize(0);
    absl::uint128 correction_seed = absl::MakeUint128(
        correction_words[i]->seed().high(), correction_words[i]->seed().low());
    bool correction_control_left = correction_words[i]->control_left();
    bool correction_control_right = correction_words[i]->control_right();
    // Expand PRG.
    for (int64_t start_block = 0; start_block < current_level_size;
         start_block += max_batch_size) {
      int64_t batch_size =
          std::min<int64_t>(current_level_size - start_block, max_batch_size);
      DPF_RETURN_IF_ERROR(prg_left_.Evaluate(
          absl::MakeConstSpan(expansion.seeds.get() + start_block, batch_size),
          absl::MakeSpan(prg_buffer_left).subspan(0, batch_size)));
      DPF_RETURN_IF_ERROR(prg_right_.Evaluate(
          absl::MakeConstSpan(expansion.seeds.get() + start_block, batch_size),
          absl::MakeSpan(prg_buffer_right).subspan(0, batch_size)));

      // Merge results into next level of seeds and perform correction.
      // [翻译] 把左右扩展结果合并到下一层：对于每个父节点生成两个子节点，并按控制比特与校正词更新种子和控制比特。
      for (int64_t j = 0; j < batch_size; ++j) {
        const int64_t index_expanded = 2 * (start_block + j);
        if (expansion.control_bits[start_block + j]) {
          prg_buffer_left[j] ^= correction_seed;
          prg_buffer_right[j] ^= correction_seed;
        }
        next_level_expansion.seeds[index_expanded] = prg_buffer_left[j];
        next_level_expansion.seeds[index_expanded + 1] = prg_buffer_right[j];
        next_level_expansion.control_bits.push_back(
            dpf_internal::ExtractAndClearLowestBit(
                next_level_expansion.seeds[index_expanded]));
        next_level_expansion.control_bits.push_back(
            dpf_internal::ExtractAndClearLowestBit(
                next_level_expansion.seeds[index_expanded + 1]));
        if (expansion.control_bits[start_block + j]) {
          next_level_expansion.control_bits[index_expanded] ^=
              correction_control_left;
          next_level_expansion.control_bits[index_expanded + 1] ^=
              correction_control_right;
        }
      }
    }
    std::swap(expansion, next_level_expansion);
    current_level_size *= 2;
  }
  return expansion;
}

absl::StatusOr<DistributedPointFunction::DpfExpansion>
DistributedPointFunction::ComputePartialEvaluations(
    absl::Span<const absl::uint128> prefixes, int hierarchy_level,
    bool update_ctx, EvaluationContext& ctx) const {
  int64_t num_prefixes = static_cast<int64_t>(prefixes.size());

  DpfExpansion partial_evaluations;
  int start_level = hierarchy_to_tree_[ctx.partial_evaluations_level()];
  int stop_level = hierarchy_to_tree_[hierarchy_level];
  if (ctx.partial_evaluations_size() > 0 && start_level <= stop_level) {
    // We have partial evaluations from a tree level before the current one.
    // Parse `ctx.partial_evaluations` into a btree_map for quick lookups up by
    // prefix. We use a btree_map because `ctx.partial_evaluations()` will
    // usually be sorted.
    // [翻译] 如果 ctx 已经缓存了某个更浅树层的部分评估结果，就把这些结果放进 btree_map，以 prefix 为 key 快速查找。
    absl::btree_map<absl::uint128, std::pair<absl::uint128, bool>>
        previous_partial_evaluations;
    for (const PartialEvaluation& element : ctx.partial_evaluations()) {
      absl::uint128 prefix =
          absl::MakeUint128(element.prefix().high(), element.prefix().low());
      // Try inserting `(seed, control_bit)` at `prefix` into
      // partial_evaluations. Return an error if `prefix` is already present
      // with a different seed or control bit.
      // [翻译] 将每个缓存前缀映射到 (seed, control_bit)，若出现相同前缀却对应不同值，则认为 ctx 状态损坏并报错。
      auto value = std::make_pair(
          absl::MakeUint128(element.seed().high(), element.seed().low()),
          element.control_bit());
      auto it = previous_partial_evaluations.try_emplace(
          previous_partial_evaluations.end(), prefix, value);
      if (it->second != value) {
        return absl::InvalidArgumentError(
            "Duplicate prefix in `ctx.partial_evaluations()` with mismatching "
            "seed or control bit");
      }
    }
    // Now select all partial evaluations from the map that correspond to
    // `prefixes`.
    // [翻译] 只选出当前调用传入的 prefixes 对应的部分评估，将它们作为新的起点继续扩展。
    partial_evaluations.seeds =
        hwy::AllocateAligned<absl::uint128>(num_prefixes);
    if (partial_evaluations.seeds == nullptr) {
      return absl::ResourceExhaustedError("Memory allocation error");
    }
    partial_evaluations.control_bits.reserve(num_prefixes);
    for (int64_t i = 0; i < num_prefixes; ++i) {
      absl::uint128 previous_prefix = 0;
      if (stop_level - start_level < 128) {
        previous_prefix = prefixes[i] >> (stop_level - start_level);
      }
      auto it = previous_partial_evaluations.find(previous_prefix);
      if (it == previous_partial_evaluations.end()) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Prefix not present in ctx.partial_evaluations at hierarchy level ",
            hierarchy_level));
      }
      const std::pair<absl::uint128, bool>& partial_evaluation = it->second;
      partial_evaluations.seeds[partial_evaluations.control_bits.size()] =
          partial_evaluation.first;
      partial_evaluations.control_bits.push_back(partial_evaluation.second);
    }
  } else {
    // No partial evaluations in `ctx` -> Start from the beginning.
    // [翻译] 如果 ctx 中还没有缓存部分评估，则从根种子开始：所有前缀共用同一个初始种子和控制比特（由 party 字段决定）。
    partial_evaluations.seeds =
        hwy::AllocateAligned<absl::uint128>(num_prefixes);
    if (partial_evaluations.seeds == nullptr) {
      return absl::ResourceExhaustedError("Memory allocation error");
    }
    auto seeds = absl::MakeSpan(partial_evaluations.seeds.get(), num_prefixes);
    std::fill(
        seeds.begin(), seeds.end(),
        absl::MakeUint128(ctx.key().seed().high(), ctx.key().seed().low()));
    partial_evaluations.control_bits.resize(
        num_prefixes, static_cast<bool>(ctx.key().party()));
    start_level = 0;
  }

  // Evaluate the DPF up to current_tree_level.
  // [翻译] 基于上述起始部分评估，沿着 prefixes 对应的路径扩展到目标树层 stop_level。
  auto seeds = absl::MakeSpan(partial_evaluations.seeds.get(),
                              partial_evaluations.control_bits.size());
  DPF_RETURN_IF_ERROR(
      EvaluateSeeds(seeds, partial_evaluations.control_bits, prefixes,
                    absl::MakeConstSpan(ctx.key().correction_words())
                        .subspan(start_level, stop_level - start_level),
                    seeds, absl::MakeSpan(partial_evaluations.control_bits)));

  // Update `partial_evaluations` in `ctx` if there are more evaluations to
  // come.
  // [翻译] 如需后续继续扩展，则将当前层的部分评估写回 ctx，以备下次 EvaluateUntil / EvaluateAt 重用。
  ctx.clear_partial_evaluations();
  ctx.mutable_partial_evaluations()->Reserve(num_prefixes);
  if (update_ctx) {
    for (int64_t i = 0; i < num_prefixes; ++i) {
      PartialEvaluation* current_element = ctx.add_partial_evaluations();
      current_element->mutable_prefix()->set_high(
          absl::Uint128High64(prefixes[i]));
      current_element->mutable_prefix()->set_low(
          absl::Uint128Low64(prefixes[i]));
      current_element->mutable_seed()->set_high(
          absl::Uint128High64(partial_evaluations.seeds[i]));
      current_element->mutable_seed()->set_low(
          absl::Uint128Low64(partial_evaluations.seeds[i]));
      current_element->set_control_bit(partial_evaluations.control_bits[i]);
    }
  }
  ctx.set_partial_evaluations_level(hierarchy_level);
  return partial_evaluations;
}

absl::StatusOr<DistributedPointFunction::DpfExpansion>
DistributedPointFunction::ExpandAndUpdateContext(
    int hierarchy_level, absl::Span<const absl::uint128> prefixes,
    EvaluationContext& ctx) const {
  // Expand seeds by expanding either the DPF key seed, or
  // `ctx.partial_evaluations` for the given `prefixes`.
  // [翻译] 针对给定前缀：要么从根种子开始扩展，要么在 ctx.partial_evaluations 的基础上继续扩展到下一个层级，并更新 ctx。
  DpfExpansion selected_partial_evaluations;
  int start_level = 0;
  if (prefixes.empty()) {
    // First expansion -> Expand seed of the DPF key.
    // [翻译] 第一次扩展：没有前缀，直接从 key 的根种子出发。
    selected_partial_evaluations.seeds = hwy::AllocateAligned<absl::uint128>(1);
    if (selected_partial_evaluations.seeds == nullptr) {
      return absl::ResourceExhaustedError("Memory allocation error");
    }
    selected_partial_evaluations.seeds[0] =
        absl::MakeUint128(ctx.key().seed().high(), ctx.key().seed().low());
    selected_partial_evaluations.control_bits = {
        static_cast<bool>(ctx.key().party())};
  } else {
    // Second or later expansion -> Extract all seeds for `prefixes` from
    // `ctx.partial_evaluations`. Update `ctx` if this is not the last
    // evaluation.
    // [翻译] 后续扩展：从 ctx.partial_evaluations 里取出对应前缀的节点，作为新的起点；若还不是最后一层，则再次写回 ctx。
    bool update_ctx =
        (hierarchy_level < static_cast<int>(parameters_.size()) - 1);
    ABSL_DCHECK(ctx.previous_hierarchy_level() >= 0);
    DPF_ASSIGN_OR_RETURN(
        selected_partial_evaluations,
        ComputePartialEvaluations(prefixes, ctx.previous_hierarchy_level(),
                                  update_ctx, ctx));
    start_level = hierarchy_to_tree_[ctx.previous_hierarchy_level()];
  }

  // Expand up to the next hierarchy level.
  // [翻译] 将选出的部分评估扩展到目标层级对应的树层 stop_level，并返回完整的子树扩展结果。
  int stop_level = hierarchy_to_tree_[hierarchy_level];
  DPF_ASSIGN_OR_RETURN(
      DpfExpansion expansion,
      ExpandSeeds(selected_partial_evaluations,
                  absl::MakeConstSpan(ctx.key().correction_words())
                      .subspan(start_level, stop_level - start_level)));

  // Update hierarchy level in ctx.
  // [翻译] 更新 ctx 中“最近评估的层级”标记。
  ctx.set_previous_hierarchy_level(hierarchy_level);
  return expansion;
}

absl::StatusOr<hwy::AlignedFreeUniquePtr<absl::uint128[]>>
DistributedPointFunction::HashExpandedSeeds(
    int hierarchy_level, absl::Span<const absl::uint128> expansion) const {
  const auto expansion_size = static_cast<int64_t>(expansion.size());
  const int blocks_needed = blocks_needed_[hierarchy_level];
  auto hashed_expansion =
      hwy::AllocateAligned<absl::uint128>(expansion_size * blocks_needed);
  if (hashed_expansion == nullptr) {
    return absl::ResourceExhaustedError("Memory allocation error");
  }
  for (int64_t i = 0; i < expansion_size; ++i) {
    for (int j = 0; j < blocks_needed; ++j) {
      // [关键语句] 构造 (seed + j) 作为值 PRG 的输入，确保同一 seed 下的多个 block 相互独立。
      hashed_expansion[i * blocks_needed + j] = expansion[i] + j;
    }
  }

  // Evaluate PRG in place (this is safe as `Evaluate` creates a copy of the
  // input).
  // [翻译] 使用 prg_value_ 对上述 (seed + offset) 序列做 AES-PRG 评估，得到真正的“值 PRG 输出块”。
  absl::Span<absl::uint128> hashed_expansion_span(
      hashed_expansion.get(), expansion_size * blocks_needed);
  DPF_RETURN_IF_ERROR(
      prg_value_.Evaluate(hashed_expansion_span, hashed_expansion_span));

  return hashed_expansion;
}

absl::StatusOr<std::string>
DistributedPointFunction::SerializeValueTypeDeterministically(
    const ValueType& value_type) {
  // We need to do serialization to a string by hand, in order to use
  // deterministic serialization.
  // [翻译] 这里手动通过 CodedOutputStream 实现确定性序列化，避免默认序列化可能因字段顺序导致非确定性。
  std::string serialized_value_type;
  {  // Start new block so that stream destructors are run before returning.
    ::google::protobuf::io::StringOutputStream string_stream(
        &serialized_value_type);
    ::google::protobuf::io::CodedOutputStream coded_stream(&string_stream);
    coded_stream.SetSerializationDeterministic(true);
    if (!value_type.SerializeToCodedStream(&coded_stream)) {
      return absl::InternalError("Serializing value_type to string failed");
    }
  }
  return serialized_value_type;
}

absl::StatusOr<DistributedPointFunction::ValueCorrectionFunction>
DistributedPointFunction::GetValueCorrectionFunction(
    const DpfParameters& parameters) const {
  std::string serialized_value_type;
  DPF_ASSIGN_OR_RETURN(
      serialized_value_type,
      SerializeValueTypeDeterministically(parameters.value_type()));
  auto it = value_correction_functions_.find(serialized_value_type);
  if (it == value_correction_functions_.end()) {
    return absl::FailedPreconditionError(absl::StrCat(
        "No value correction function known for the following parameters:\n",
        parameters.DebugString(),
        "Did you call RegisterValueType<T>() with your value type?"));
  }
  return it->second;
}

absl::StatusOr<std::unique_ptr<DistributedPointFunction>>
DistributedPointFunction::Create(const DpfParameters& parameters) {
  // [参数说明] parameters: 单层 DPF 参数；
  // [返回说明] 返回仅支持该层的 DPF 实例或错误状态。
  return CreateIncremental(absl::MakeConstSpan(&parameters, 1));
}

absl::StatusOr<std::unique_ptr<DistributedPointFunction>>
DistributedPointFunction::CreateIncremental(
    absl::Span<const DpfParameters> parameters) {
  // Log Highway mode for debugging.
  // [翻译] 仅在首次创建时打印 Highway 的运行模式（如 AVX2/SSE/标量），方便调试与性能分析。
  ABSL_LOG_FIRST_N(INFO, 1)
      << "Highway is in " << dpf_internal::GetHwyModeAsString() << " mode";

  // Validate `parameters` and store validator for later.
  // [翻译] 调用 ProtoValidator 统一校验 DpfParameters 的合法性（域大小/层次数/值类型等），并持有该校验器供后续使用。
  DPF_ASSIGN_OR_RETURN(
      std::unique_ptr<dpf_internal::ProtoValidator> proto_validator,
      dpf_internal::ProtoValidator::Create(parameters));

  // Compute the number of value correction blocks needed for each hierarchy
  // level.
  // [翻译] 根据每层 ValueType 和安全参数，计算该层 value correction 需要的 AES 块数：ceil(BitsNeeded / 128)。
  std::vector<int> blocks_needed(parameters.size());
  for (int i = 0; i < static_cast<int>(parameters.size()); ++i) {
    DPF_ASSIGN_OR_RETURN(
        int bits_needed,
        dpf_internal::BitsNeeded(parameters[i].value_type(),
                                 parameters[i].security_parameter()));
    blocks_needed[i] = (bits_needed + 127) / 128;
  }

  // Set up hash functions for PRG.
  // [翻译] 使用固定 128 位密钥构造三个 AES-PRG 实例：左右子树和“值 PRG”，分别对应 kPrgKeyLeft/Right/Value。
  DPF_ASSIGN_OR_RETURN(Aes128FixedKeyHash prg_left,
                       Aes128FixedKeyHash::Create(kPrgKeyLeft));
  DPF_ASSIGN_OR_RETURN(Aes128FixedKeyHash prg_right,
                       Aes128FixedKeyHash::Create(kPrgKeyRight));
  DPF_ASSIGN_OR_RETURN(Aes128FixedKeyHash prg_value,
                       Aes128FixedKeyHash::Create(kPrgKeyValue));

  // For backwards compatibility, register all single unsigned integers as value
  // types.
  // [翻译] 为向后兼容，预先注册所有常用无符号整数类型的值校正函数，这样只要 ValueType 是单整数就无需显式 RegisterValueType。
  absl::flat_hash_map<std::string, ValueCorrectionFunction>
      value_correction_functions;
  DPF_RETURN_IF_ERROR(
      RegisterValueTypeImpl<uint8_t>(value_correction_functions));
  DPF_RETURN_IF_ERROR(
      RegisterValueTypeImpl<uint16_t>(value_correction_functions));
  DPF_RETURN_IF_ERROR(
      RegisterValueTypeImpl<uint32_t>(value_correction_functions));
  DPF_RETURN_IF_ERROR(
      RegisterValueTypeImpl<uint64_t>(value_correction_functions));
  DPF_RETURN_IF_ERROR(
      RegisterValueTypeImpl<absl::uint128>(value_correction_functions));

  // Copy parameters and return new DPF.
  // [翻译] 组装 DistributedPointFunction 对象：持有校验器、参数视图、树映射、PRG 实例和类型到校正函数的映射。
  return absl::WrapUnique(new DistributedPointFunction(
      std::move(proto_validator), std::move(blocks_needed), std::move(prg_left),
      std::move(prg_right), std::move(prg_value),
      std::move(value_correction_functions)));
}

absl::StatusOr<std::pair<DpfKey, DpfKey>>
DistributedPointFunction::GenerateKeysIncremental(
    absl::uint128 alpha, absl::Span<const Value> beta) {
  // Check validity of beta.
  // [翻译] 先检查 beta 的层级数量与构造时参数一致，并对每一层的 Value 做类型/范围校验。
  if (beta.size() != parameters_.size()) {
    return absl::InvalidArgumentError(
        "`beta` has to have the same size as `parameters` passed at "
        "construction");
  }
  for (int i = 0; i < static_cast<int>(parameters_.size()); ++i) {
    absl::Status status = proto_validator_->ValidateValue(beta[i], i);
    if (!status.ok()) {
      return status;
    }
  }

  // Check validity of alpha.
  // [翻译] 确保 alpha 小于最终层输出域大小，否则报错；注意 log_domain_size==128 时允许使用全 128 位。
  int last_level_log_domain_size = parameters_.back().log_domain_size();
  if (last_level_log_domain_size < 128 &&
      alpha >= (absl::uint128{1} << last_level_log_domain_size)) {
    return absl::InvalidArgumentError(
        "`alpha` must be smaller than the output domain size");
  }

  std::array<DpfKey, 2> keys;
  keys[0].set_party(0);
  keys[1].set_party(1);

  // We will annotate the following code with the corresponding lines from the
  // pseudocode in the Incremental DPF paper
  // (https://arxiv.org/pdf/2012.14884.pdf, Figure 11).
  //
  // There are two possible dimensions for each variable at each level: Parties
  // (0 or 1) and branches (left or right). For two-dimensional arrays, we use
  // the outer dimension for the branch, and the inner dimension for the party.
  // [翻译] 下面代码紧跟论文增量 DPF（图 11）的伪代码实现：维度一是 party（0/1），维度二是分支（left/right）。

  // Line 2: Sample random seeds for each party.
  // [翻译] 2 行：为两个 party 各自随机采样一个初始种子，并写入 DpfKey.seed 字段。
  std::array<absl::uint128, 2> seeds;
  RAND_bytes(reinterpret_cast<uint8_t*>(&seeds[0]), sizeof(absl::uint128));
  RAND_bytes(reinterpret_cast<uint8_t*>(&seeds[1]), sizeof(absl::uint128));
  keys[0].mutable_seed()->set_high(absl::Uint128High64(seeds[0]));
  keys[0].mutable_seed()->set_low(absl::Uint128Low64(seeds[0]));
  keys[1].mutable_seed()->set_high(absl::Uint128High64(seeds[1]));
  keys[1].mutable_seed()->set_low(absl::Uint128Low64(seeds[1]));

  // Line 3: Initialize control bits.
  // [翻译] 3 行：初始化两方的控制比特为 (0,1)，保证二者求值结果之和符合点函数分享的语义。
  std::array<bool, 2> control_bits{0, 1};

  // Line 4: Compute correction words for each level after the first one.
  // [翻译] 4 行：为除根以外的每一个树层生成种子/控制比特校正词，结果按顺序写入 keys[*].correction_words。
  keys[0].mutable_correction_words()->Reserve(tree_levels_needed_ - 1);
  keys[1].mutable_correction_words()->Reserve(tree_levels_needed_ - 1);
  for (int i = 1; i < tree_levels_needed_; i++) {
    DPF_RETURN_IF_ERROR(GenerateNext(i, alpha, beta, absl::MakeSpan(seeds),
                                     absl::MakeSpan(control_bits),
                                     absl::MakeSpan(keys)));
  }

  // Compute output correction word for last layer.
  // [翻译] 最后一层的值校正不再挂在 CorrectionWord 上，而是单独存入 last_level_value_correction 字段。
  DPF_ASSIGN_OR_RETURN(
      std::vector<Value> last_level_value_correction,
      ComputeValueCorrection(parameters_.size() - 1, seeds, alpha, beta.back(),
                             control_bits[1]));
  for (const Value& value : last_level_value_correction) {
    *(keys[0].add_last_level_value_correction()) = value;
    *(keys[1].add_last_level_value_correction()) = value;
  }

  return std::make_pair(std::move(keys[0]), std::move(keys[1]));
}

absl::StatusOr<EvaluationContext>
DistributedPointFunction::CreateEvaluationContext(DpfKey key) const {
  // Check that `key` is valid.
  // [翻译] 首先用 ProtoValidator 检查传入的 key 是否与当前 DPF 参数兼容（树层数、校正词数量、值类型等）。
  DPF_RETURN_IF_ERROR(proto_validator_->ValidateDpfKey(key));

  // Create new EvaluationContext with `parameters_` and `key`.
  // [翻译] 构造 EvaluationContext：拷贝所有参数，持有该 key，并将 previous_hierarchy_level 置为 -1（尚未评估）。
  EvaluationContext result;
  for (int i = 0; i < static_cast<int>(parameters_.size()); ++i) {
    *(result.add_parameters()) = parameters_[i];
  }
  *(result.mutable_key()) = std::move(key);
  // previous_hierarchy_level = -1 means that this context has not been
  // evaluated at all.
  // [翻译] previous_hierarchy_level = -1 表示尚未做任何层级的求值，是增量评估的初始状态。
  result.set_previous_hierarchy_level(-1);
  return result;
}

}  // namespace distributed_point_functions
