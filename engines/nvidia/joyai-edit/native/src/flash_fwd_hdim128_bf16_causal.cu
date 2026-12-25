#include "flash_fwd_launch_template.h"

template<>
void run_mha_fwd_<cutlass::bfloat16_t, 128, true>(Flash_fwd_params &params, cudaStream_t stream) {
    if (params.num_splits > 1) {
        run_mha_fwd_splitkv_dispatch<cutlass::bfloat16_t, 128, true>(params, stream);
    } else {
        run_mha_fwd_hdim128<cutlass::bfloat16_t, true>(params, stream);
    }
}
