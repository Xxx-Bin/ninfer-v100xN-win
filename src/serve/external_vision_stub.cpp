// Stub of the libcurl-backed external Vision client for platform bring-up builds.
//
// Selected by CMake's NINFER_STUB_MEDIA=ON, matching the convention of
// product/media_acquire/acquire_stub_win.cpp and media/decode/decode_stub_win.cpp: the symbols and
// the link graph stay intact without libcurl, and every use fails loudly instead of silently
// returning an empty description.
//
// external_vision_endpoint() runs in the GenerationService constructor, so it must not throw for a
// server that never configured external Vision. An empty --vision-api-base-url keeps returning an
// empty endpoint, which is exactly the "external Vision disabled" signal the callers already test.
#include "serve/external_vision.h"

#include "serve/request.h"

#include <stdexcept>
#include <utility>

namespace ninfer::serve {

std::string external_vision_endpoint(const ServeOptions& options) {
    if (options.vision_api_base_url.empty()) { return {}; }
    throw std::invalid_argument(
        "--vision-api-base-url is unavailable in this build: it was configured with "
        "NINFER_STUB_MEDIA=ON, which omits the libcurl dependency");
}

std::string describe_image(const ServeOptions& options, const std::string& endpoint,
                           const OwnedMedia& image, std::chrono::steady_clock::time_point deadline,
                           const std::function<bool()>& is_cancelled) {
    (void)options;
    (void)endpoint;
    (void)image;
    (void)deadline;
    (void)is_cancelled;
    throw ApiException(ApiError{502, "server_error",
        "External Vision is unavailable in this build: it was configured with "
        "NINFER_STUB_MEDIA=ON, which omits the libcurl dependency",
        {}, "vision_backend_failed"});
}

} // namespace ninfer::serve
