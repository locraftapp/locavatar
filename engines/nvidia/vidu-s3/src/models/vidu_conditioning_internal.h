#pragma once

#include <c10/core/InferenceMode.h>
#include <exception>
#include <string>

namespace vidu::conditioning {
extern thread_local std::string last_error;

template <typename Callback>
int invoke(Callback&& callback) {
    try {
        c10::InferenceMode inference;
        callback();
        return 0;
    } catch (const std::exception& error) {
        last_error = error.what();
        return 1;
    }
}
}
