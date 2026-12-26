#pragma once
#include <cstdint>

namespace pt {
enum class Program : uint8_t {
    Other,
    Cluster,
    Classify,
    ClusterAssignment,
    ClusterClear,
    ShadowResolve,
    ShadowDownsample,
    AO,
    SSR,
    GodRays,
    CloudLight,
    CloudDepth,
    CloudResolve,
    FogLight,
    FogSetup,
    FogResolve,
    Velocity,
    Depth,
    DiffuseBlur,
    Sky,
    Exposure,
    Atmosphere,
    AuxiliaryLighting,
    GodRaysCombine,
    ExposureMeter
};
// Count every original lighting program that actually reaches the driver.
// This is deliberately broader than the passes that are safe to suppress.
// Classify by shader identity regardless of its direct/indirect submission.
constexpr bool isStockLighting(Program p) {
    switch (p) {
    case Program::Cluster:
    case Program::Classify:
    case Program::ClusterAssignment:
    case Program::ClusterClear:
    case Program::ShadowResolve:
    case Program::ShadowDownsample:
    case Program::AO:
    case Program::SSR:
    case Program::GodRays:
    case Program::GodRaysCombine:
    case Program::CloudLight:
    case Program::FogLight:
    case Program::Sky:
    case Program::Atmosphere:
    case Program::AuxiliaryLighting:
        return true;
    default:
        return false;
    }
}
constexpr Program identify(uint64_t hash) {
    switch (hash) {
#define PROGRAM(value, name)                                                                                 \
    case value:                                                                                              \
        return Program::name;
#include "profile.inc"
#undef PROGRAM
    default:
        return Program::Other;
    }
}
} // namespace pt
