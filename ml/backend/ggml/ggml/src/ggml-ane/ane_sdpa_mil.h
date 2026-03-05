#pragma once

#include <string>

// Build a MIL program using scaled_dot_product_attention with optional runtime mask.
//
// Reverse evidence: ANE-main/training/test_ane_sdpa5.m shows:
// - scaled_dot_product_attention(query,key,value)
// - attn_mask can be supplied as a runtime input and distinguishes causal/non-causal.
//
// Shapes follow the reverse sample:
//   q,k,v : tensor<fp16, [1, H, Q, D]>
//   mask  : tensor<fp16, [1, 1, Q, K]>
//   out   : tensor<fp16, [1, H, Q, D]>

namespace ane_mil {

struct SdpaSpec {
    int heads;       // H
    int q_len;       // Q
    int kv_len;      // K
    int head_dim;    // D
    bool with_mask;  // whether mask is a runtime input
};

// Return the full MIL text program(1.3) with main<ios18>.
std::string build_sdpa_program(const SdpaSpec &s);

// Return the MIL fragment for the SDPA op line, for integrating into a larger program.
// The fragment assumes you already declared q/k/v/(mask) with those exact names.
std::string build_sdpa_op_line(const SdpaSpec &s);

} // namespace ane_mil
