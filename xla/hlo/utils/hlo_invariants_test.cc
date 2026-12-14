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

#include "xla/hlo/utils/hlo_invariants.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"

namespace xla {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::HasSubstr;

using HloInvariantsTest = HloHardwareIndependentTestBase;

struct PredicateCase {
  std::string name;
  std::string hlo_body;
  bool expected;
};

std::string CaseName(const ::testing::TestParamInfo<PredicateCase>& info) {
  return info.param.name;
}

std::vector<PredicateCase> SimplifiedGatherCases() {
  return {
      {"Simplified",
       R"hlo(
         operand = f32[33,34,35] parameter(0)
         indices = s32[42,3] parameter(1)
         ROOT g = f32[42,1,2,3] gather(operand, indices), offset_dims={1,2,3},
             collapsed_slice_dims={}, start_index_map={2,0,1},
             index_vector_dim=1, slice_sizes={1,2,3}
       )hlo",
       true},
      {"Batched",
       R"hlo(
         operand = f32[4,33,34] parameter(0)
         indices = s32[4,1] parameter(1)
         ROOT g = f32[4,1,2] gather(operand, indices), offset_dims={1,2},
             collapsed_slice_dims={}, operand_batching_dims={0},
             start_indices_batching_dims={0}, start_index_map={1},
             index_vector_dim=1, slice_sizes={1,1,2}
       )hlo",
       true},
      {"ScalarOperand",
       R"hlo(
         operand = f32[] parameter(0)
         indices = s32[7,0] parameter(1)
         ROOT g = f32[7] gather(operand, indices), offset_dims={},
             collapsed_slice_dims={}, start_index_map={}, index_vector_dim=1,
             slice_sizes={}
       )hlo",
       false},
      {"Rank1StartIndices",
       R"hlo(
         operand = f32[33,34] parameter(0)
         indices = s32[42] parameter(1)
         ROOT g = f32[42,7,8] gather(operand, indices), offset_dims={1,2},
             collapsed_slice_dims={}, start_index_map={0}, index_vector_dim=1,
             slice_sizes={7,8}
       )hlo",
       false},
      {"Non2DStartIndices",
       R"hlo(
         operand = f32[33,34] parameter(0)
         indices = s32[42,1,5] parameter(1)
         ROOT g = f32[42,7,8,5] gather(operand, indices), offset_dims={1,2},
             collapsed_slice_dims={}, start_index_map={0}, index_vector_dim=1,
             slice_sizes={7,8}
       )hlo",
       false},
      {"Non1IndexVectorDim",
       R"hlo(
         operand = f32[33,34] parameter(0)
         indices = s32[1,42] parameter(1)
         ROOT g = f32[42,7,8] gather(operand, indices), offset_dims={1,2},
             collapsed_slice_dims={}, start_index_map={0}, index_vector_dim=0,
             slice_sizes={7,8}
       )hlo",
       false},
      {"ImplicitIndexVectorDim",
       R"hlo(
         operand = f32[33,34] parameter(0)
         indices = s32[42,5] parameter(1)
         ROOT g = f32[42,7,8,5] gather(operand, indices), offset_dims={1,2},
             collapsed_slice_dims={}, start_index_map={0}, index_vector_dim=2,
             slice_sizes={7,8}
       )hlo",
       false},
      {"NonEmptyCollapsedSliceDims",
       R"hlo(
         operand = f32[33,34] parameter(0)
         indices = s32[42,1] parameter(1)
         ROOT g = f32[42,8] gather(operand, indices), offset_dims={1},
             collapsed_slice_dims={0}, start_index_map={0}, index_vector_dim=1,
             slice_sizes={1,8}
       )hlo",
       false},
      {"OffsetDimsDoesNotStartAtOne",
       R"hlo(
         operand = f32[33,34] parameter(0)
         indices = s32[42,1] parameter(1)
         ROOT g = f32[7,42,8] gather(operand, indices), offset_dims={0,2},
             collapsed_slice_dims={}, start_index_map={0}, index_vector_dim=1,
             slice_sizes={7,8}
       )hlo",
       false},
  };
}

std::vector<PredicateCase> SimplifiedScatterCases() {
  return {
      {"Simplified",
       R"hlo(
         operand = f32[3,3] parameter(0)
         indices = s32[2,2] parameter(1)
         update = f32[2,1,3] parameter(2)
         ROOT s = f32[3,3] scatter(operand, indices, update), to_apply=add,
             update_window_dims={1,2}, inserted_window_dims={},
             scatter_dims_to_operand_dims={0,1}, index_vector_dim=1
       )hlo",
       true},
      {"Batched",
       R"hlo(
         operand = f32[4,3] parameter(0)
         indices = s32[4,1] parameter(1)
         update = f32[4,2] parameter(2)
         ROOT s = f32[4,3] scatter(operand, indices, update), to_apply=add,
             update_window_dims={1}, inserted_window_dims={},
             input_batching_dims={0}, scatter_indices_batching_dims={0},
             scatter_dims_to_operand_dims={1}, index_vector_dim=1
       )hlo",
       true},
      {"MultiUpdateScalarOperand",
       R"hlo(
         operand = f32[] parameter(0)
         indices = s32[3,0] parameter(1)
         updates = f32[3] parameter(2)
         ROOT s = f32[] scatter(operand, indices, updates), to_apply=add,
             update_window_dims={}, inserted_window_dims={},
             scatter_dims_to_operand_dims={}, index_vector_dim=1
       )hlo",
       true},
      {"ScalarUpdateScalarOperand",
       R"hlo(
         operand = f32[] parameter(0)
         indices = s32[0] parameter(1)
         updates = f32[] parameter(2)
         ROOT s = f32[] scatter(operand, indices, updates), to_apply=add,
             update_window_dims={}, inserted_window_dims={},
             scatter_dims_to_operand_dims={}, index_vector_dim=0
       )hlo",
       false},
      {"NonTrailingIndexVectorDim",
       R"hlo(
         operand = f32[3,3] parameter(0)
         indices = s32[2,1] parameter(1)
         update = f32[1,3,3] parameter(2)
         ROOT s = f32[3,3] scatter(operand, indices, update), to_apply=add,
             update_window_dims={1,2}, inserted_window_dims={},
             scatter_dims_to_operand_dims={0,1}, index_vector_dim=0
       )hlo",
       false},
      {"ImplicitIndexVectorDim",
       R"hlo(
         operand = f32[3,3] parameter(0)
         indices = s32[2] parameter(1)
         update = f32[2,1,3] parameter(2)
         ROOT s = f32[3,3] scatter(operand, indices, update), to_apply=add,
             update_window_dims={1,2}, inserted_window_dims={},
             scatter_dims_to_operand_dims={0}, index_vector_dim=1
       )hlo",
       false},
      {"MultipleScatterDims",
       R"hlo(
         operand = f32[3,3] parameter(0)
         indices = s32[2,1,2] parameter(1)
         update = f32[2,1,1,3] parameter(2)
         ROOT s = f32[3,3] scatter(operand, indices, update), to_apply=add,
             update_window_dims={2,3}, inserted_window_dims={},
             scatter_dims_to_operand_dims={0,1}, index_vector_dim=2
       )hlo",
       false},
      {"ZeroInUpdateWindowDims",
       R"hlo(
         operand = f32[3] parameter(0)
         indices = s32[1,1] parameter(1)
         update = f32[2,1] parameter(2)
         ROOT s = f32[3] scatter(operand, indices, update), to_apply=add,
             update_window_dims={0}, inserted_window_dims={},
             scatter_dims_to_operand_dims={0}, index_vector_dim=1
       )hlo",
       false},
      {"NonEmptyInsertedWindowDims",
       R"hlo(
         operand = f32[3,3] parameter(0)
         indices = s32[2,1] parameter(1)
         update = f32[2,3] parameter(2)
         ROOT s = f32[3,3] scatter(operand, indices, update), to_apply=add,
             update_window_dims={1}, inserted_window_dims={0},
             scatter_dims_to_operand_dims={0}, index_vector_dim=1
       )hlo",
       false},
  };
}

class SimplifiedGatherTest
    : public HloInvariantsTest,
      public ::testing::WithParamInterface<PredicateCase> {};

TEST_P(SimplifiedGatherTest, MatchesExpected) {
  const std::string hlo =
      absl::StrCat("HloModule m\nENTRY e {\n", GetParam().hlo_body, "\n}");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));
  const auto* gather = Cast<HloGatherInstruction>(
      module->entry_computation()->root_instruction());
  EXPECT_EQ(IsSimplifiedGather(gather), GetParam().expected);
  const absl::Status status = VerifyHloInvariants(
      *module, {.instruction_invariants = {SimplifiedGatherInvariant()}});
  if (GetParam().expected) {
    EXPECT_THAT(status, IsOk());
  } else {
    EXPECT_THAT(status, StatusIs(absl::StatusCode::kInternal,
                                 HasSubstr("simplified-gather")));
  }
}

INSTANTIATE_TEST_SUITE_P(SimplifiedGatherCases, SimplifiedGatherTest,
                         ::testing::ValuesIn(SimplifiedGatherCases()),
                         CaseName);

class SimplifiedScatterTest
    : public HloInvariantsTest,
      public ::testing::WithParamInterface<PredicateCase> {};

TEST_P(SimplifiedScatterTest, MatchesExpected) {
  const std::string hlo = absl::StrCat(
      "HloModule m\n"
      "add { p0 = f32[] parameter(0)\n p1 = f32[] parameter(1)\n"
      "  ROOT sum = f32[] add(p0, p1) }\n"
      "ENTRY e {\n",
      GetParam().hlo_body, "\n}");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));
  const auto* scatter = Cast<HloScatterInstruction>(
      module->entry_computation()->root_instruction());
  EXPECT_EQ(IsSimplifiedScatter(scatter), GetParam().expected);
  const absl::Status status = VerifyHloInvariants(
      *module, {.instruction_invariants = {SimplifiedScatterInvariant()}});
  if (GetParam().expected) {
    EXPECT_THAT(status, IsOk());
  } else {
    EXPECT_THAT(status, StatusIs(absl::StatusCode::kInternal,
                                 HasSubstr("simplified-scatter")));
  }
}

INSTANTIATE_TEST_SUITE_P(SimplifiedScatterCases, SimplifiedScatterTest,
                         ::testing::ValuesIn(SimplifiedScatterCases()),
                         CaseName);

TEST_F(HloInvariantsTest, MalformedDimsAreNotSimplified) {
  // The verifier rejects these dimension numbers, so parse unverified.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> gather_module,
                       ParseAndReturnUnverifiedModule(R"hlo(
    HloModule m
    ENTRY e {
      operand = f32[33,34] parameter(0)
      indices = s32[42,1] parameter(1)
      ROOT g = f32[7,42,8] gather(operand, indices),
          offset_dims={1,3}, collapsed_slice_dims={}, start_index_map={0},
          index_vector_dim=1, slice_sizes={7,8}
    })hlo"));
  EXPECT_FALSE(IsSimplifiedGather(Cast<HloGatherInstruction>(
      gather_module->entry_computation()->root_instruction())));
  EXPECT_THAT(
      VerifyHloInvariants(*gather_module, {.instruction_invariants = {
                                               SimplifiedGatherInvariant()}}),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("simplified-gather")));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> scatter_module,
                       ParseAndReturnUnverifiedModule(R"hlo(
    HloModule m
    add {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT sum = f32[] add(p0, p1)
    }
    ENTRY e {
      operand = f32[3,2] parameter(0)
      indices = s32[1,1] parameter(1)
      update = f32[1,2,2] parameter(2)
      ROOT s = f32[3,2] scatter(operand, indices, update), to_apply=add,
          update_window_dims={2,1}, inserted_window_dims={},
          scatter_dims_to_operand_dims={0}, index_vector_dim=1
    })hlo"));
  EXPECT_FALSE(IsSimplifiedScatter(Cast<HloScatterInstruction>(
      scatter_module->entry_computation()->root_instruction())));
  EXPECT_THAT(
      VerifyHloInvariants(*scatter_module, {.instruction_invariants = {
                                                SimplifiedScatterInvariant()}}),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("simplified-scatter")));
}

TEST_F(HloInvariantsTest, NullPredicateIsInvalidArgument) {
  std::unique_ptr<HloModule> module = CreateNewVerifiedModule();
  HloInvariants invariants{
      .instruction_invariants = {
          {"broken-invariant", HloOpcode::kSort, nullptr}},
  };
  EXPECT_THAT(VerifyHloInvariants(*module, invariants),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       AllOf(HasSubstr("broken-invariant"),
                             HasSubstr("null predicate"))));
}

TEST_F(HloInvariantsTest, ForbiddenOpcodePassesAndFailsWithDiagnostics) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    ENTRY e {
      p0 = f32[4] parameter(0)
      ROOT res = f32[4] logistic(p0)
    })hlo"));

  EXPECT_THAT(VerifyHloInvariants(*module, {}), IsOk());
  EXPECT_THAT(
      VerifyHloInvariants(*module, {.forbidden_opcodes = {HloOpcode::kTopK}}),
      IsOk());
  EXPECT_THAT(VerifyHloInvariants(
                  *module, {.forbidden_opcodes = {HloOpcode::kLogistic}}),
              StatusIs(absl::StatusCode::kInternal,
                       AllOf(HasSubstr("Forbidden opcode 'logistic'"),
                             HasSubstr("computation 'e'"),
                             HasSubstr("logistic(f32[4]"))));
}

TEST_F(HloInvariantsTest, UniversalAndOpcodeScopedInvariants) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    ENTRY e {
      p0 = f32[4] parameter(0)
      ROOT sum = f32[4] add(p0, p0)
    })hlo"));

  HloInvariants universal_and_opcode_filtered{
      .instruction_invariants = {
          {"non-empty-name", std::nullopt,
           [](const HloInstruction* instr) { return !instr->name().empty(); }},
          {"matched-add", HloOpcode::kAdd,
           [](const HloInstruction*) { return true; }},
          {"unmatched-multiply", HloOpcode::kMultiply,
           [](const HloInstruction*) { return false; }},
      },
  };
  EXPECT_THAT(VerifyHloInvariants(*module, universal_and_opcode_filtered),
              IsOk());

  HloInvariants universal_fail{
      .instruction_invariants = {
          {"no-sum-name", std::nullopt,
           [](const HloInstruction* instr) { return instr->name() != "sum"; }},
      },
  };
  EXPECT_THAT(VerifyHloInvariants(*module, universal_fail),
              StatusIs(absl::StatusCode::kInternal,
                       AllOf(HasSubstr("no-sum-name"),
                             HasSubstr("computation 'e'"), HasSubstr("sum"))));

  HloInvariants same_opcode_both_checked{
      .instruction_invariants = {
          {"first-passes", HloOpcode::kAdd,
           [](const HloInstruction*) { return true; }},
          {"second-fails", HloOpcode::kAdd,
           [](const HloInstruction*) { return false; }},
      },
  };
  EXPECT_THAT(VerifyHloInvariants(*module, same_opcode_both_checked),
              StatusIs(absl::StatusCode::kInternal,
                       AllOf(HasSubstr("second-fails"), HasSubstr("sum"))));
}

std::string MakeSortHlo(bool is_stable) {
  return absl::StrCat(R"hlo(
    HloModule m
    compare {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT lt = pred[] compare(lhs, rhs), direction=LT
    }
    ENTRY e {
      p0 = f32[4] parameter(0)
      ROOT sorted = f32[4] sort(p0), dimensions={0}, is_stable=)hlo",
                      is_stable ? "true" : "false", R"hlo(, to_apply=compare
    })hlo");
}

TEST_F(HloInvariantsTest, BuiltInInstructionInvariants) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> valid_sort,
      ParseAndReturnVerifiedModule(MakeSortHlo(/*is_stable=*/false)));
  EXPECT_THAT(
      VerifyHloInvariants(
          *valid_sort, {.instruction_invariants = {NoStableSortInvariant()}}),
      IsOk());

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> stable_sort,
      ParseAndReturnVerifiedModule(MakeSortHlo(/*is_stable=*/true)));
  EXPECT_THAT(
      VerifyHloInvariants(
          *stable_sort, {.instruction_invariants = {NoStableSortInvariant()}}),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("no-stable-sort"), HasSubstr("sorted"),
                     HasSubstr("sort(f32[4]"))));
}

TEST_F(HloInvariantsTest, DetectsViolationsInEmbeddedComputations) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    fused_comp {
      p0 = f32[8] parameter(0)
      ROOT res = f32[8] logistic(p0)
    }
    callee {
      p0 = f32[8] parameter(0)
      ROOT res = (f32[2], s32[2]) topk(p0), k=2, largest=true
    }
    ENTRY e {
      p0 = f32[8] parameter(0)
      f = f32[8] fusion(p0), kind=kLoop, calls=fused_comp
      c = (f32[2], s32[2]) call(p0), to_apply=callee
      ROOT t = (f32[8], (f32[2], s32[2])) tuple(f, c)
    })hlo"));
  EXPECT_THAT(VerifyHloInvariants(
                  *module, {.forbidden_opcodes = {HloOpcode::kLogistic}}),
              StatusIs(absl::StatusCode::kInternal,
                       AllOf(HasSubstr("logistic"), HasSubstr("fused_comp"))));
  EXPECT_THAT(
      VerifyHloInvariants(*module, {.forbidden_opcodes = {HloOpcode::kTopK}}),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("topk"), HasSubstr("callee"))));
}

TEST_F(HloInvariantsTest, ExecutionThreadFilteringAndIntersection) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    host_comp {
      p0 = f32[4] parameter(0)
      ROOT host_log = f32[4] logistic(p0)
    }, execution_thread="host"
    parallel_comp {
      p0 = f32[4] parameter(0)
      ROOT parallel_log = f32[4] logistic(p0)
    }, execution_thread="parallel"
    ENTRY main_comp {
      p0 = f32[4] parameter(0)
      ROOT main_log = f32[4] logistic(p0)
    })hlo"));

  // Configured thread filter applies even when caller `execution_threads` is
  // empty, and skips non-matching computations.
  EXPECT_THAT(
      VerifyHloInvariants(
          *module,
          {.forbidden_opcodes = {HloOpcode::kLogistic},
           .execution_threads = {HloInstruction::kParallelExecutionThread}}),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("parallel_comp")));
  EXPECT_THAT(
      VerifyHloInvariants(*module, {.forbidden_opcodes = {HloOpcode::kLogistic},
                                    .execution_threads = {"other_thread"}}),
      IsOk());

  HloInvariants main_and_parallel{
      .forbidden_opcodes = {HloOpcode::kLogistic},
      .execution_threads = {HloInstruction::kMainExecutionThread,
                            HloInstruction::kParallelExecutionThread},
  };
  EXPECT_THAT(
      VerifyHloInvariants(*module, main_and_parallel,
                          {HloInstruction::kParallelExecutionThread}),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("parallel_comp")));

  // Disjoint configured and caller thread sets are a no-op.
  EXPECT_THAT(VerifyHloInvariants(*module, main_and_parallel,
                                  {HloInstruction::kHostThread}),
              IsOk());

  EXPECT_THAT(
      VerifyHloInvariants(*module,
                          {.forbidden_opcodes = {HloOpcode::kLogistic}},
                          {HloInstruction::kParallelExecutionThread}),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("parallel_comp")));
}

}  // namespace
}  // namespace xla
