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

#include "xla/service/dus_slice_forwarding.h"

#include <cstdint>
#include <optional>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/statusor.h"

namespace xla {
namespace {

// Recursively evaluate a scalar integer expression composed of constants and
// simple arithmetic. After unrolling, DUS indices are typically constant
// expressions like `subtract(constant(1), parameter(2))` where the parameter
// maps to a constant outside the fusion.
// If `fusion` is non-null, kParameter instructions are resolved through the
// fusion's operands.
std::optional<int64_t> EvaluateAsConstantInt(
    const HloInstruction* instr, const HloInstruction* fusion = nullptr) {
  switch (instr->opcode()) {
    case HloOpcode::kConstant: {
      if (!ShapeUtil::IsScalar(instr->shape())) return std::nullopt;
      return instr->literal().GetFirstInteger();
    }
    case HloOpcode::kParameter: {
      // Resolve fusion parameters to their outer operands.
      if (fusion != nullptr && fusion->opcode() == HloOpcode::kFusion) {
        return EvaluateAsConstantInt(
            fusion->operand(instr->parameter_number()), /*fusion=*/nullptr);
      }
      return std::nullopt;
    }
    case HloOpcode::kSubtract: {
      auto lhs = EvaluateAsConstantInt(instr->operand(0), fusion);
      auto rhs = EvaluateAsConstantInt(instr->operand(1), fusion);
      if (lhs && rhs) return *lhs - *rhs;
      return std::nullopt;
    }
    case HloOpcode::kAdd: {
      auto lhs = EvaluateAsConstantInt(instr->operand(0), fusion);
      auto rhs = EvaluateAsConstantInt(instr->operand(1), fusion);
      if (lhs && rhs) return *lhs + *rhs;
      return std::nullopt;
    }
    default:
      return std::nullopt;
  }
}

// Info extracted from a DUS operation (raw or fusion-wrapped).
struct DUSInfo {
  // Constant start indices of the dynamic-update-slice.
  std::vector<int64_t> start_indices;
  // The accumulator operand (the buffer being updated).
  HloInstruction* accumulator;
  // The update value operand (mapped to the outer instruction's operand).
  HloInstruction* update_value;
  // Shape of the update region inside the DUS.
  Shape update_shape;
};

// Trace an instruction inside a fusion back through bitcasts to a parameter.
// Returns the parameter number, or nullopt if it doesn't trace to a parameter.
std::optional<int64_t> TraceToParameter(const HloInstruction* instr) {
  while (instr->opcode() == HloOpcode::kBitcast ||
         instr->opcode() == HloOpcode::kReshape) {
    instr = instr->operand(0);
  }
  if (instr->opcode() == HloOpcode::kParameter) {
    return instr->parameter_number();
  }
  return std::nullopt;
}

// Analyze an instruction as a DUS. Handles both:
// - Raw kDynamicUpdateSlice instructions
// - Fusions wrapping a single DUS with bitcasts and constant index arithmetic
std::optional<DUSInfo> AnalyzeAsDUS(HloInstruction* instr) {
  const HloInstruction* dus = instr;
  bool is_fusion = instr->opcode() == HloOpcode::kFusion;

  if (is_fusion) {
    dus = instr->fused_instructions_computation()->root_instruction();
  }

  if (dus->opcode() != HloOpcode::kDynamicUpdateSlice) return std::nullopt;

  // Extract constant start indices. Pass the fusion instruction so that
  // kParameter operands inside the fusion can be resolved to outer constants.
  std::vector<int64_t> starts;
  starts.reserve(dus->operand_count() - 2);
  for (int64_t i = 2; i < dus->operand_count(); ++i) {
    auto val = EvaluateAsConstantInt(dus->operand(i),
                                     is_fusion ? instr : nullptr);
    if (!val) return std::nullopt;
    starts.push_back(*val);
  }

  DUSInfo info;
  info.start_indices = std::move(starts);
  info.update_shape = dus->operand(1)->shape();

  if (is_fusion) {
    // Map the DUS's input and update operands back to fusion parameters,
    // then to the fusion instruction's operands.
    auto acc_param = TraceToParameter(dus->operand(0));
    auto upd_param = TraceToParameter(dus->operand(1));
    if (!acc_param || !upd_param) return std::nullopt;

    info.accumulator = instr->mutable_operand(*acc_param);
    info.update_value = instr->mutable_operand(*upd_param);
  } else {
    info.accumulator = instr->mutable_operand(0);
    info.update_value = instr->mutable_operand(1);
  }

  return info;
}

// Info extracted from a slice operation (raw or fusion-wrapped).
struct SliceInfo {
  std::vector<int64_t> starts;
  std::vector<int64_t> limits;
  std::vector<int64_t> strides;
  // The operand being sliced (outer instruction's operand).
  HloInstruction* operand;
};

// Walk from an instruction backward through single-operand ops (transpose,
// bitcast, reshape, copy) to find a slice. Returns the slice or nullptr.
const HloInstruction* FindSliceThroughUnaryOps(const HloInstruction* instr) {
  while (instr != nullptr) {
    if (instr->opcode() == HloOpcode::kSlice) return instr;
    if (instr->opcode() == HloOpcode::kTranspose ||
        instr->opcode() == HloOpcode::kBitcast ||
        instr->opcode() == HloOpcode::kReshape ||
        instr->opcode() == HloOpcode::kCopy) {
      instr = instr->operand(0);
      continue;
    }
    break;
  }
  return nullptr;
}

// Analyze an instruction as a static slice. Handles raw kSlice instructions
// and fusions whose root is a kSlice.
std::optional<SliceInfo> AnalyzeAsSlice(HloInstruction* instr) {
  const HloInstruction* slice = instr;
  bool is_fusion = instr->opcode() == HloOpcode::kFusion;

  if (is_fusion) {
    slice = instr->fused_instructions_computation()->root_instruction();
  }

  if (slice->opcode() != HloOpcode::kSlice) return std::nullopt;

  SliceInfo info;
  info.starts.assign(slice->slice_starts().begin(),
                     slice->slice_starts().end());
  info.limits.assign(slice->slice_limits().begin(),
                     slice->slice_limits().end());
  info.strides.assign(slice->slice_strides().begin(),
                      slice->slice_strides().end());

  if (is_fusion) {
    auto param = TraceToParameter(slice->operand(0));
    if (!param) return std::nullopt;
    info.operand = instr->mutable_operand(*param);
  } else {
    info.operand = instr->mutable_operand(0);
  }

  return info;
}

// Check if a DUS write region exactly covers a slice read region.
// The DUS writes update_shape starting at start_indices; the slice reads
// [starts, limits) with the given strides.
bool DUSCoversSlice(const DUSInfo& dus, const SliceInfo& slice) {
  int64_t ndims = dus.start_indices.size();
  if (ndims != slice.starts.size()) return false;

  for (int64_t d = 0; d < ndims; ++d) {
    if (slice.strides[d] != 1) return false;
    int64_t dus_start = dus.start_indices[d];
    int64_t dus_end = dus_start + dus.update_shape.dimensions(d);
    if (dus_start != slice.starts[d] || dus_end != slice.limits[d]) {
      return false;
    }
  }
  return true;
}

}  // namespace

absl::StatusOr<bool> DusSliceForwarding::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;

  for (HloComputation* comp :
       module->MakeNonfusionComputations(execution_threads)) {
    // Phase 1: Defuse fusions that contain a slice reading from a DUS chain
    // but have other ops above the slice (e.g., transpose(slice(param))).
    // After defusion, the slice becomes a standalone instruction that Phase 2
    // can handle.
    for (HloInstruction* instr : comp->MakeInstructionPostOrder()) {
      if (instr->opcode() != HloOpcode::kFusion) continue;
      const HloInstruction* root =
          instr->fused_instructions_computation()->root_instruction();
      const HloInstruction* slice = FindSliceThroughUnaryOps(root);
      // Skip if no slice found, or if the root IS the slice (handled by
      // Phase 2 directly).
      if (slice == nullptr || slice == root) continue;
      auto param = TraceToParameter(slice->operand(0));
      if (!param) continue;
      HloInstruction* operand = instr->mutable_operand(*param);
      if (AnalyzeAsDUS(operand)) {
        VLOG(2) << "DusSliceForwarding: defusing " << instr->name();
        TF_RETURN_IF_ERROR(instr->Defuse());
        changed = true;
      }
    }

    // Phase 2: Forward slices through DUS chains. Handles raw kSlice
    // instructions and fusions whose root is a kSlice.
    for (HloInstruction* instr : comp->MakeInstructionPostOrder()) {
      auto slice_info = AnalyzeAsSlice(instr);
      if (!slice_info) continue;

      // Walk the DUS chain starting from the slice's operand.
      // Stop at the first DUS whose write region matches the slice.
      HloInstruction* current = slice_info->operand;
      while (auto dus_info = AnalyzeAsDUS(current)) {
        if (DUSCoversSlice(*dus_info, *slice_info)) {
          HloInstruction* replacement = dus_info->update_value;

          // The update value's shape may differ from the slice output shape
          // (e.g., the DUS fusion internally bitcasts the update). Insert a
          // bitcast if needed.
          if (!ShapeUtil::EqualIgnoringElementType(replacement->shape(),
                                                   instr->shape())) {
            replacement = comp->AddInstruction(
                HloInstruction::CreateBitcast(instr->shape(), replacement));
          }

          VLOG(2) << "DusSliceForwarding: replacing " << instr->name()
                  << " with " << replacement->name();
          TF_RETURN_IF_ERROR(instr->ReplaceAllUsesWith(replacement));
          changed = true;
          break;
        }
        // This DUS doesn't cover the slice; walk to its accumulator input.
        current = dus_info->accumulator;
      }
    }
  }

  return changed;
}

}  // namespace xla
