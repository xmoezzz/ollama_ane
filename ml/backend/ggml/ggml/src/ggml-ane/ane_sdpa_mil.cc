#include "ane_sdpa_mil.h"

#include <sstream>

namespace ane_mil {

static std::string mil_build_info() {
    // Keep identical style to ANE-main reverse sample.
    return "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
           "{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
           "{\"coremltools-version\", \"9.0\"}})]";
}

std::string build_sdpa_op_line(const SdpaSpec &s) {
    std::ostringstream os;
    os << "        tensor<fp16, [1, " << s.heads << ", " << s.q_len << ", " << s.head_dim << "]> att = scaled_dot_product_attention(";
    os << "query = q, key = k, value = v";
    if (s.with_mask) {
        os << ", attn_mask = mask";
    }
    os << ")[name = string(\"sdpa\")];\n";
    return os.str();
}

std::string build_sdpa_program(const SdpaSpec &s) {
    std::ostringstream os;
    os << "program(1.3)\n" << mil_build_info() << "\n{\n";
    os << "    func main<ios18>(tensor<fp16, [1, " << s.heads << ", " << s.q_len << ", " << s.head_dim << "]> q, ";
    os << "tensor<fp16, [1, " << s.heads << ", " << s.kv_len << ", " << s.head_dim << "]> k, ";
    os << "tensor<fp16, [1, " << s.heads << ", " << s.kv_len << ", " << s.head_dim << "]> v";
    if (s.with_mask) {
        os << ", tensor<fp16, [1, 1, " << s.q_len << ", " << s.kv_len << "]> mask";
    }
    os << ") {\n";
    os << build_sdpa_op_line(s);
    os << "    } -> (att);\n";
    os << "}\n";
    return os.str();
}

} // namespace ane_mil
