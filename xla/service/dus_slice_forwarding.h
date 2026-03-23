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

#ifndef XLA_SERVICE_DUS_SLICE_FORWARDING_H_
#define XLA_SERVICE_DUS_SLICE_FORWARDING_H_

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"

namespace xla {

// After while loop unrolling, scan-like accumulator patterns often survive as
// chains of dynamic-update-slice (DUS) operations followed by static slices
// that read back individual slots:
//
//   acc0 = broadcast(zero)                     // init accumulator
//   acc1 = DUS(acc0, val0, {1, 0, 0, ...})    // write val0 to slot 1
//   acc2 = DUS(acc1, val1, {0, 0, 0, ...})    // write val1 to slot 0
//   result0 = slice(acc2, {0:1, 0:D1, ...})   // read slot 0 -> val1
//   result1 = slice(acc2, {1:2, 0:D1, ...})   // read slot 1 -> val0
//
// This pass forwards the DUS update values directly to matching slice
// consumers, eliminating the unnecessary accumulator buffer round-trip.
// The DUS and slice operations may be wrapped in fusions (common after the
// fusion pass).
class DusSliceForwarding : public HloModulePass {
 public:
  absl::string_view name() const override { return "dus-slice-forwarding"; }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads)
      override;
};

}  // namespace xla

#endif  // XLA_SERVICE_DUS_SLICE_FORWARDING_H_
