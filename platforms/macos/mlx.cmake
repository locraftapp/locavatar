# macOS Apple Silicon MLX profile
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    message(FATAL_ERROR "The MLX backend requires macOS on Apple Silicon.")
endif()

find_program(LOCAVATAR_MLX_PYTHON
    NAMES python3.12 python3
    HINTS
        "$ENV{LOCAVATAR_MLX_PYTHON}"
        "${CMAKE_SOURCE_DIR}/../workspace/pi-h3-dwd-runtime/bin"
        "$ENV{HOME}/.local/bin"
)
if(NOT LOCAVATAR_MLX_PYTHON)
    message(FATAL_ERROR "Could not locate Python 3 runtime for MLX backend. Pass -DLOCAVATAR_MLX_PYTHON=/path/to/python3.")
endif()

set(LOCAVATAR_MLX_PYTHONPATH "" CACHE STRING "Extra PYTHONPATH entries for MLX runtime (colon-separated)")
message(STATUS "LocAvatar MLX backend: Python=${LOCAVATAR_MLX_PYTHON}")
