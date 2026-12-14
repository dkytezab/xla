/* Copyright 2026 The OpenXLA Authors.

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

#ifndef XLA_CODEGEN_TILING_TILING_UTIL_H_
#define XLA_CODEGEN_TILING_TILING_UTIL_H_

#include <cstdint>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/shape.h"

namespace xla {

// Triton's limit on elements in one tensor.
inline constexpr int64_t kMaxTensorNumElements = 1048576;

// Triton requires that all block dimensions are a power of 2.
// TODO(b/353484968): Delete this function once we have constraints to only
// propagate tile sizes that are a power of 2.
llvm::SmallVector<int64_t> GetPaddedTileSizes(
    llvm::ArrayRef<int64_t> tile_sizes);

absl::Status BadTileError(const HloInstruction& op,
                          absl::Span<const int64_t> tile);

// Rounds each tile size up to a power of two and checks Triton's tensor element
// limit (kMaxTensorNumElements). Rejects sizes <= 0 or padded element products
// above the limit with BadTileError.
// Example: {3, 16, 5} -> {4, 16, 8}; {2048, 1024} -> BadTileError.
absl::StatusOr<llvm::SmallVector<int64_t>> GetCheckedPaddedTileSizes(
    const HloInstruction& op, absl::Span<const int64_t> tile_sizes);

// Returns true if `roots` represents a multi-output fusion (i.e. has more than
// one root) and all roots have the same shape according to `eq`.
bool IsSameShapeMultiOutputFusion(absl::Span<const HloInstructionAdaptor> roots,
                                  Shape::Equal eq);

bool IsSameShapeMultiOutputFusion(const HloFusionInstruction& fusion,
                                  Shape::Equal eq);

}  // namespace xla

#endif  // XLA_CODEGEN_TILING_TILING_UTIL_H_
