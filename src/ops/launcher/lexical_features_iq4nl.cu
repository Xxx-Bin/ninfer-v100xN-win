#include "ninfer/ops/lexical_features.h"

#include "core/device.h"
#include "ops/common/a16.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninfer::ops {
// ggml IQ4_NL non-linear 4-bit lookup table.
static __device__ __constant__ int kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
namespace {
bool shape(const Tensor& x, DType dtype, int a, int b=1, int c=1) {
    return x.data && x.dtype==dtype && x.is_contiguous() && x.ne[0]==a &&
        x.ne[1]==b && x.ne[2]==c && x.ne[3]==1;
}
// One 18-byte block: little-endian FP16 scale first, then 16 packed nibble
// bytes. within in [0,32): low nibbles hold the first 16 values and high
// nibbles the last 16, matching ggml dequantize_row_iq4_nl.
__device__ float decode_iq4nl(const unsigned char* block, int within) {
    const unsigned short scale_bits =
        static_cast<unsigned short>(block[0] | (block[1] << 8));
    const float scale = __half2float(__ushort_as_half(scale_bits));
    const unsigned char packed = block[2 + (within & 15)];
    const unsigned nibble = within < 16 ? (packed & 15u) : (packed >> 4);
    return static_cast<float>(kvalues_iq4nl[nibble]) * scale;
}
template<class A16>
__global__ void gather_iq4nl(const std::int64_t* pointers, int shard_rows,
                             const std::int64_t* rows, A16* output) {
    const int d=blockIdx.x*256+threadIdx.x, token=blockIdx.y;
    const auto row=rows[token*16+d/128];
    const auto* table=reinterpret_cast<const unsigned char*>(pointers[row/shard_rows]);
    const int within_feature=d%128;
    const std::int64_t row_bytes=static_cast<std::int64_t>(row%shard_rows)*72;
    const auto* block=table+row_bytes+static_cast<std::int64_t>(within_feature/32)*18;
    output[static_cast<std::int64_t>(token)*2048+d]=detail::a16_round<A16>(
        decode_iq4nl(block,within_feature%32));
}
} // namespace

void lexical_embedding_iq4nl(const Tensor& pointers,int shard_rows,const Tensor& rows,
                             Tensor& output,cudaStream_t stream) {
    const int tokens=rows.ne[1];
    if(tokens<=0 || shard_rows<=0 || !shape(pointers,DType::I64,128) ||
        !shape(rows,DType::I64,16,tokens) ||
        (!detail::is_a16(output.dtype) || !shape(output,output.dtype,2048,tokens)))
        throw std::invalid_argument("lexical IQ4_NL embedding requires 128 shards of 72-byte rows and 16 heads");
    const auto launch=[&]<class A16>(){
    gather_iq4nl<A16><<<dim3(8,tokens),256,0,stream>>>(static_cast<const std::int64_t*>(pointers.data),
        shard_rows,static_cast<const std::int64_t*>(rows.data),static_cast<A16*>(output.data));
    };
    if(output.dtype==DType::FP16)launch.template operator()<__half>();else launch.template operator()<__nv_bfloat16>();
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops
