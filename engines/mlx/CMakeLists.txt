# Generates executable CLI & live-worker wrappers under ${CMAKE_BINARY_DIR}/bin
# so macOS MLX exposes the exact same binary interface as Linux NVIDIA.

set(LOCAVATAR_BIN_DIR "${CMAKE_BINARY_DIR}/bin")
file(MAKE_DIRECTORY "${LOCAVATAR_BIN_DIR}")

function(locavatar_mlx_wrapper NAME MODULE_NAME)
    set(OUT_PATH "${LOCAVATAR_BIN_DIR}/${NAME}")
    set(EXTRA_PP "${LOCAVATAR_MLX_PYTHONPATH}")
    file(WRITE "${OUT_PATH}"
"#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT=\"${CMAKE_SOURCE_DIR}\"
EXTRA_PP=\"${EXTRA_PP}\"
if [ -n \"\${LOCAVATAR_MLX_PYTHONPATH:-}\" ]; then
  EXTRA_PP=\"\${LOCAVATAR_MLX_PYTHONPATH}:\${EXTRA_PP}\"
fi
export PYTHONPATH=\"\${REPO_ROOT}\${EXTRA_PP:+:\${EXTRA_PP}}\${PYTHONPATH:+:\${PYTHONPATH}}\"
exec \"${LOCAVATAR_MLX_PYTHON}\" -m \"${MODULE_NAME}\" \"\$@\"
")
    file(CHMOD "${OUT_PATH}" PERMISSIONS
        OWNER_READ OWNER_WRITE OWNER_EXECUTE
        GROUP_READ GROUP_EXECUTE
        WORLD_READ WORLD_EXECUTE)
endfunction()

locavatar_mlx_wrapper(vidu_generate "engines.mlx.vidu_s3.vidu_generate_mlx")
locavatar_mlx_wrapper(h3_generate "engines.mlx.h3.h3_generate_mlx")
locavatar_mlx_wrapper(h3_live_worker "engines.mlx.h3.h3_live_worker_mlx")
locavatar_mlx_wrapper(vidu_convert_mlx "engines.mlx.vidu_s3.convert_weights")
locavatar_mlx_wrapper(h3_convert_mlx "engines.mlx.h3.convert_realita_mlx")
locavatar_mlx_wrapper(wearact_native "engines.mlx.wearact.wearact_generate_mlx")
locavatar_mlx_wrapper(wearact_convert_mlx "engines.mlx.wearact.convert_wearact_mlx")
locavatar_mlx_wrapper(loxi_native "engines.mlx.loxi_edit.loxi_generate_mlx")
locavatar_mlx_wrapper(loxi_convert_mlx "engines.mlx.loxi_edit.convert_loxi_mlx")
locavatar_mlx_wrapper(nanovsr_upscale "engines.mlx.common.nanovsr_cli")

add_custom_target(locavatar_mlx ALL
    COMMAND ${CMAKE_COMMAND} -E echo "LocAvatar macOS MLX wrappers ready in ${LOCAVATAR_BIN_DIR}"
)
