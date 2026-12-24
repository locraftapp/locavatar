#pragma once
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3 {
// LakonLab/piFlow get_piflow_schedule: raw-time linspace then per-modality shift.
inline std::vector<float> piflow_schedule(int steps, float shift, float max_raw_t,
                                         float final_step_size_scale = .6f, float min_raw_t = 0.f) {
    if (steps < 1 || steps > 100 || !std::isfinite(shift) || shift <= 0 ||
        !std::isfinite(max_raw_t) || !std::isfinite(min_raw_t) ||
        min_raw_t < 0 || max_raw_t > 1 || max_raw_t <= min_raw_t ||
        !std::isfinite(final_step_size_scale) || final_step_size_scale <= 0)
        throw std::invalid_argument("Invalid PiFlow schedule parameters");
    const float last = (max_raw_t - min_raw_t) * final_step_size_scale /
        (steps - 1 + final_step_size_scale) + min_raw_t;
    std::vector<float> result;
    for (int i = 0; i < steps; ++i) {
        const float t = steps == 1 ? max_raw_t : max_raw_t + (last - max_raw_t) * i / (steps - 1);
        result.push_back(shift * t / (1 + (shift - 1) * t));
    }
    result.push_back(0.f);
    return result;
}
inline std::vector<float> noise_schedule(int steps,float shift,const std::string& schedule="euler") {
    if(steps<1||steps>100||!std::isfinite(shift)||shift<=0)throw std::invalid_argument("Invalid schedule parameters");
    if(schedule!="euler"&&schedule!="picked50")throw std::invalid_argument("Unknown schedule");
    if(schedule=="picked50"&&steps!=3)throw std::invalid_argument("picked50 requires exactly 3 updates");
    const int points=schedule=="picked50"?50:steps+1;
    const float step=-1.f/(points-1);
    std::vector<float> result;
    for(int i=0;i<points;++i){
        if(schedule=="picked50"&&i!=0&&i!=16&&i!=33&&i!=49)continue;
        const float base=i<points/2?1+step*i:-step*(points-1-i);
        result.push_back(shift*base/(1+(shift-1)*base));
    }
    return result;
}
}
