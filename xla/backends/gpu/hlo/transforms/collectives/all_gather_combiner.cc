/* Copyright 2024 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "xla/backends/gpu/hlo/transforms/collectives/all_gather_combiner.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/hlo/transforms/collectives/collective_combiner_annotator.h"
#include "xla/backends/gpu/hlo/transforms/collectives/gpu_collective_combiner_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/transforms/collectives/all_gather_combiner.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/statusor.h"

namespace xla::gpu {
namespace {

std::optional<AllGatherCombiner::GroupKey> DefaultCombinerKey(
    const HloInstruction* instruction, bool combine_by_dim,
    bool combine_different_dtypes) {
  std::optional<AllGatherCombiner::GroupKey> key =
      AllGatherCombiner::CombineKey(instruction, combine_by_dim,
                                    combine_different_dtypes);
  if (!key.has_value()) {
    return std::nullopt;
  }
  // Don't combine pipelined and non-pipelined collectives.
  if (IsPipelinedCollective(*instruction)) {
    absl::StrAppend(&AllGatherCombiner::GetGroupKeyExtraArgs(*key),
                    " pipelined=true");
  }
  AppendFrontendAttributesToCombinerKey(
      instruction, AllGatherCombiner::GetGroupKeyExtraArgs(*key));
  return key;
}

// A combiner key to combine pipelined and synchronous collectives.
std::optional<AllGatherCombiner::GroupKey> CustomCombinerKey(
    const HloInstruction* instruction, bool combine_by_dim,
    bool combine_different_dtypes) {
  std::optional<AllGatherCombiner::GroupKey> key =
      AllGatherCombiner::CombineKey(instruction, combine_by_dim,
                                    combine_different_dtypes);
  if (!key.has_value()) {
    return std::nullopt;
  }
  if (IsPipelinedCollective(*instruction)) {
    absl::StrAppend(&AllGatherCombiner::GetGroupKeyExtraArgs(*key),
                    " pipelined=true");
    AppendFrontendAttributesToCombinerKey(
        instruction, AllGatherCombiner::GetGroupKeyExtraArgs(*key));
    return key;
  }
  if (IsCombinableSyncCollective(*instruction)) {
    absl::StrAppend(&AllGatherCombiner::GetGroupKeyExtraArgs(*key),
                    " sync=true");
    AppendFrontendAttributesToCombinerKey(
        instruction, AllGatherCombiner::GetGroupKeyExtraArgs(*key));
    return key;
  }
  return std::nullopt;
}

// Excludes grouping and control-flow instructions whose operands do not have to
// be live at the exact same kernel execution point.
bool IsEligibleCoConsumer(const HloInstruction* instr) {
  switch (instr->opcode()) {
    case HloOpcode::kTuple:
    case HloOpcode::kCall:
    case HloOpcode::kWhile:
    case HloOpcode::kConditional:
    case HloOpcode::kAsyncStart:
    case HloOpcode::kOptimizationBarrier:
      return false;
    default:
      return true;
  }
}

// Returns the unique non-bitcast consumer of `instruction` when all transitive
// uses (looking through bitcasts) feed the exact same eligible consumer op.
const HloInstruction* GetUniqueEffectiveConsumer(
    const HloInstruction* instruction) {
  const HloInstruction* root = instruction->parent()->root_instruction();
  const HloInstruction* consumer = nullptr;
  std::vector<const HloInstruction*> worklist = {instruction};
  absl::flat_hash_set<const HloInstruction*> visited = {instruction};
  while (!worklist.empty()) {
    const HloInstruction* curr = worklist.back();
    worklist.pop_back();
    if (curr == root || curr->user_count() == 0) {
      return nullptr;
    }
    for (const HloInstruction* user : curr->users()) {
      if (user->opcode() == HloOpcode::kBitcast) {
        if (visited.insert(user).second) {
          worklist.push_back(user);
        }
        continue;
      }
      if (!IsEligibleCoConsumer(user)) {
        return nullptr;
      }
      if (consumer == nullptr) {
        consumer = user;
      } else if (consumer != user) {
        return nullptr;
      }
    }
  }
  return consumer;
}

// Returns true for compute- or communication-heavy producers (GEMMs, convs,
// custom calls, collectives, control flow) whose presence between two sibling
// all-gathers' inputs means one collective could start materially earlier and
// overlap with the heavy work producing the other.
bool IsHeavyProducer(const HloInstruction* instr) {
  switch (instr->opcode()) {
    case HloOpcode::kDot:
    case HloOpcode::kConvolution:
    case HloOpcode::kWhile:
    case HloOpcode::kConditional:
    case HloOpcode::kCall:
      return true;
    case HloOpcode::kCustomCall:
      return !instr->IsCustomCall("AllocateBuffer");
    case HloOpcode::kFusion: {
      if (instr->fusion_kind() != HloInstruction::FusionKind::kCustom) {
        return false;
      }
      return absl::c_any_of(instr->fused_instructions(),
                            [](const HloInstruction* fused) {
                              return fused->opcode() == HloOpcode::kDot ||
                                     fused->opcode() == HloOpcode::kConvolution;
                            });
    }
    default:
      return hlo_query::IsCollectiveCommunicationOp(instr->opcode()) ||
             hlo_query::IsAsyncCollectiveStartOp(instr,
                                                 /*include_send_recv=*/true) ||
             hlo_query::IsAsyncCollectiveDoneOp(instr,
                                                /*include_send_recv=*/true);
  }
}

struct HeavyFrontier {
  static constexpr int64_t kMaxIds = 8;

  int64_t depth = 0;
  std::vector<int64_t> ids;
  bool overflow = false;

  void MergeFrom(int64_t pred_depth, absl::Span<const int64_t> pred_ids,
                 bool pred_overflow) {
    if (pred_depth < depth) {
      return;
    }
    if (pred_depth > depth) {
      depth = pred_depth;
      ids.assign(pred_ids.begin(), pred_ids.end());
      overflow = pred_overflow;
      return;
    }
    overflow |= pred_overflow;
    if (overflow) {
      ids.clear();
      return;
    }
    ids.insert(ids.end(), pred_ids.begin(), pred_ids.end());
    absl::c_sort(ids);
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    if (static_cast<int64_t>(ids.size()) > kMaxIds) {
      overflow = true;
      ids.clear();
    }
  }
};

// Identifies co-consumed, co-produced sibling all-gathers whose combined size
// exceeds `default_threshold_bytes` (for example, K and V all-gathers from a
// shared QKV projection feeding the same FlashAttention op). Because all
// outputs must already be simultaneously live at the shared consumer and their
// inputs share the same heavy-producer frontier, combining them adds no output
// peak-memory overhead and prevents overlap_limit=1 serialization.
absl::flat_hash_map<const HloInstruction*, std::string> ComputeCoConsumedTags(
    const HloModule& module,
    const absl::flat_hash_set<absl::string_view>& execution_threads,
    int64_t default_threshold_bytes, bool combine_by_dim,
    bool combine_different_dtypes, bool combine_while_loops) {
  absl::flat_hash_map<const HloInstruction*, std::string> tags;
  if (default_threshold_bytes <= 0) {
    return tags;
  }

  for (const HloComputation* computation :
       module.MakeNonfusionComputations(execution_threads)) {
    if (!combine_while_loops &&
        computation->GetUniqueCaller(HloOpcode::kWhile)) {
      continue;
    }

    absl::flat_hash_map<const HloInstruction*,
                        std::vector<const HloInstruction*>>
        by_consumer;
    for (const HloInstruction* inst : computation->instructions()) {
      if (inst->opcode() != HloOpcode::kAllGather ||
          inst->operand_count() != 1 || !inst->shape().IsArray()) {
        continue;
      }
      if (const HloInstruction* consumer = GetUniqueEffectiveConsumer(inst)) {
        by_consumer[consumer].push_back(inst);
      }
    }

    bool has_large_group = false;
    for (const auto& [consumer, group] : by_consumer) {
      if (group.size() < 2) {
        continue;
      }
      int64_t total_bytes = 0;
      for (const HloInstruction* inst : group) {
        total_bytes += ShapeUtil::ByteSizeOf(inst->shape());
        if (total_bytes > default_threshold_bytes) {
          has_large_group = true;
          break;
        }
      }
      if (has_large_group) {
        break;
      }
    }
    if (!has_large_group) {
      continue;
    }

    const std::vector<HloInstruction*> post_order =
        computation->MakeInstructionPostOrder();
    absl::flat_hash_map<const HloInstruction*, HeavyFrontier> frontiers;
    frontiers.reserve(post_order.size());
    for (const HloInstruction* inst : post_order) {
      HeavyFrontier frontier;
      auto consider_pred = [&](const HloInstruction* pred) {
        auto it = frontiers.find(pred);
        if (it == frontiers.end()) {
          return;
        }
        if (IsHeavyProducer(pred)) {
          const int64_t pred_id = pred->unique_id();
          frontier.MergeFrom(it->second.depth + 1,
                             absl::MakeConstSpan(&pred_id, 1),
                             /*pred_overflow=*/false);
        } else {
          frontier.MergeFrom(it->second.depth, it->second.ids,
                             it->second.overflow);
        }
      };
      for (const HloInstruction* operand : inst->operands()) {
        consider_pred(operand);
      }
      for (const HloInstruction* pred : inst->control_predecessors()) {
        consider_pred(pred);
      }
      frontiers.emplace(inst, std::move(frontier));
    }

    using BucketKey =
        std::tuple<AllGatherCombiner::GroupKey, int64_t, std::vector<int64_t>>;
    for (const auto& [consumer, group] : by_consumer) {
      if (group.size() < 2) {
        continue;
      }
      absl::flat_hash_map<BucketKey, std::vector<const HloInstruction*>>
          buckets;
      for (const HloInstruction* inst : group) {
        std::optional<AllGatherCombiner::GroupKey> base_key =
            DefaultCombinerKey(inst, combine_by_dim, combine_different_dtypes);
        if (!base_key.has_value()) {
          continue;
        }
        const HeavyFrontier& frontier = frontiers.at(inst);
        if (frontier.overflow) {
          continue;
        }
        buckets[{std::move(*base_key), frontier.depth, frontier.ids}].push_back(
            inst);
      }
      for (const auto& [bucket_key, bucket] : buckets) {
        if (bucket.size() < 2) {
          continue;
        }
        int64_t bucket_bytes = 0;
        for (const HloInstruction* inst : bucket) {
          bucket_bytes += ShapeUtil::ByteSizeOf(inst->shape());
        }
        if (bucket_bytes <= default_threshold_bytes) {
          continue;
        }
        const std::string tag = absl::StrCat(
            " co_consumer=", consumer->unique_id(),
            " heavy_depth=", std::get<1>(bucket_key),
            " heavy_frontier=", absl::StrJoin(std::get<2>(bucket_key), ","));
        for (const HloInstruction* inst : bucket) {
          tags.emplace(inst, tag);
        }
      }
    }
  }
  return tags;
}

}  // namespace

absl::StatusOr<bool> GpuAllGatherCombiner::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  auto post_combine = [](absl::Span<HloInstruction* const> to_combine,
                         HloInstruction* combined) {
    return MergeCollectiveBackendConfig(to_combine, combined);
  };

  // Combiner threshold is specified. Running parent pass code.
  if (combine_threshold_in_bytes_ != default_combine_threshold_in_bytes_) {
    return RunWithKeyCombiner(module, execution_threads, DefaultCombinerKey,
                              post_combine);
  }

  // Combiner threshold is not specified. We use heuristics.
  // We sequentially combine pipelined/synchronous collectives, co-consumed
  // sibling collectives, and finally the rest.

  bool changed = false;

  if (auto suggested_threshold = SuggestedCombinerThreshold(*module)) {
    combine_threshold_in_bytes_ = *suggested_threshold;
    ABSL_ASSIGN_OR_RETURN(bool combined,
                          RunWithKeyCombiner(module, execution_threads,
                                             CustomCombinerKey, post_combine));
    changed |= combined;
  }

  const absl::flat_hash_map<const HloInstruction*, std::string>
      co_consumed_tags = ComputeCoConsumedTags(
          *module, execution_threads, default_combine_threshold_in_bytes_,
          combine_by_dim_, combine_different_dtypes_, combine_while_loops_);
  if (!co_consumed_tags.empty()) {
    auto co_consumed_key =
        [&co_consumed_tags](const HloInstruction* instruction,
                            bool combine_by_dim, bool combine_different_dtypes)
        -> std::optional<AllGatherCombiner::GroupKey> {
      auto tag_it = co_consumed_tags.find(instruction);
      if (tag_it == co_consumed_tags.end()) {
        return std::nullopt;
      }
      std::optional<AllGatherCombiner::GroupKey> key = DefaultCombinerKey(
          instruction, combine_by_dim, combine_different_dtypes);
      if (!key.has_value()) {
        return std::nullopt;
      }
      absl::StrAppend(&AllGatherCombiner::GetGroupKeyExtraArgs(*key),
                      tag_it->second);
      return key;
    };
    combine_threshold_in_bytes_ = std::numeric_limits<int64_t>::max();
    ABSL_ASSIGN_OR_RETURN(bool combined,
                          RunWithKeyCombiner(module, execution_threads,
                                             co_consumed_key, post_combine));
    changed |= combined;
  }

  // Use the default combiner thresholds after we combined pipelined,
  // synchronous, and co-consumed collectives.
  combine_threshold_in_bytes_ = default_combine_threshold_in_bytes_;
  ABSL_ASSIGN_OR_RETURN(bool combined,
                        RunWithKeyCombiner(module, execution_threads,
                                           DefaultCombinerKey, post_combine));
  changed |= combined;
  return changed;
}

}  // namespace xla::gpu
