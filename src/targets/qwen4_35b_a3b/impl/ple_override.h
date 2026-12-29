#pragma once

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>

namespace ninfer::targets::qwen4_35b_a3b {

// Independent, immutable Qwen4 PLE override artifact. The container identity
// and object directory are validated before a byte is read; every shard is a
// U8 [1250028,72] contiguous-le-v1 object holding four consecutive 18-byte
// ggml IQ4_NL blocks per 128-value row.
inline constexpr std::string_view kPleOverrideWeightsId="ple-iq4nl";
inline constexpr std::uint64_t kPleOverrideRows=1250028;
inline constexpr std::uint64_t kPleOverrideRowBytes=72;
inline constexpr std::uint64_t kPleOverrideShardBytes=kPleOverrideRows*kPleOverrideRowBytes;

std::string ple_override_shard_name(int shard);

struct PleOverridePlan {
    std::unique_ptr<artifact::Reader> reader;
    artifact::MaterializationPlan materialization;
    std::array<artifact::ObjectHandle,128> handles{};
    std::uint64_t payload_bytes=0;
};

// Opens `path`, requires identity qwen4-35b-a3b/ple-iq4nl and exactly the 128
// expected U8 [1250028,72] shard objects, and plans all of them as mapped-host
// tensors. Any mismatch throws artifact::ArtifactError; there is no fallback.
[[nodiscard]] PleOverridePlan plan_ple_override(const std::filesystem::path& path,int ranks);

// Owns the materialized override image and one device-accessible shard pointer
// table per active rank. Constructed only after a successful
// plan_ple_override() and artifact::materialize().
class PleOverrideTable {
public:
    PleOverrideTable()=default;
    PleOverrideTable(const std::array<artifact::ObjectHandle,128>& handles,
                     artifact::MaterializedArtifact&& image,int ranks);

    PleOverrideTable(PleOverrideTable&&) noexcept=default;
    PleOverrideTable& operator=(PleOverrideTable&&) noexcept=default;
    PleOverrideTable(const PleOverrideTable&)=delete;
    PleOverrideTable& operator=(const PleOverrideTable&)=delete;

    [[nodiscard]] const std::array<void*,128>& pointers(int rank) const;
    [[nodiscard]] std::uint64_t mapped_host_bytes() const;
    [[nodiscard]] const artifact::MaterializedArtifact& image() const noexcept { return *image_; }

private:
    std::optional<artifact::MaterializedArtifact> image_;
    std::array<std::array<void*,128>,artifact::kMaximumDevices> pointers_{};
    int ranks_=0;
};

} // namespace ninfer::targets::qwen4_35b_a3b
