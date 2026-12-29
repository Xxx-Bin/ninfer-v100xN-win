#include "ninfer/ops/lexical_features.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;
namespace {
double fp8(unsigned code) {
    const int e=(code>>3)&15, f=code&7;
    const double v=e==0?std::ldexp(double(f),-9):std::ldexp(1.+f/8.,e-7);
    return code&128?-v:v;
}
double sigmoid(double x) { return 1./(1.+std::exp(-x)); }

// Independent ggml IQ4_NL oracle: its own FP16 bit decode, its own value table
// and its own unpacking of the 18-byte block (little-endian FP16 scale first,
// then 16 nibble bytes; low nibbles map to values 0..15, high to 16..31).
double fp16_value(unsigned bits) {
    const double sign=(bits&0x8000u)?-1.:1.;
    const int exponent=int((bits>>10)&31u), fraction=int(bits&1023u);
    const double magnitude=exponent==0?std::ldexp(double(fraction),-24)
        :std::ldexp(1.+double(fraction)/1024.,exponent-15);
    return sign*magnitude;
}
double iq4_value(const unsigned char* row,int feature) {
    static constexpr int values[16]={-127,-104,-83,-65,-49,-35,-22,-10,
                                     1,13,25,38,53,69,89,113};
    const int f=feature%128, within=f%32;
    const unsigned char* block=row+(f/32)*18;
    const unsigned bits=static_cast<unsigned>(block[0])|
        (static_cast<unsigned>(block[1])<<8);
    const unsigned char packed=block[2+(within&15)];
    const int nibble=within<16?(packed&15):(packed>>4);
    return double(values[nibble])*fp16_value(bits);
}

int lookup_case(int tokens) {
    // Exercise the actual mapped-host transport, including both signs, zeros,
    // subnormals and the largest finite FP8 code. Rows cross 32-bit byte offsets
    // in the production table; address arithmetic in the kernel is I64.
    constexpr int shard_rows=33, rows=128*shard_rows;
    void* host=nullptr; void* mapped=nullptr;
    cuda_check(cudaHostAlloc(&host,rows*128,cudaHostAllocMapped|cudaHostAllocPortable),"PLE host table");
    cuda_check(cudaHostGetDevicePointer(&mapped,host,0),"PLE mapped table");
    auto* bytes=static_cast<unsigned char*>(host);
    for(int r=0;r<rows;++r)for(int d=0;d<128;++d){
        unsigned code=(r*31+d*17)%256;
        if((code&127)==127)--code;
        bytes[r*128+d]=static_cast<unsigned char>(code);
    }
    std::vector<std::int64_t> ids(tokens*16);
    for(std::size_t i=0;i<ids.size();++i)ids[i]=(i*2311+4098)%rows;
    auto dids=to_device(ids);std::vector<float> scale{.0311279296875F};auto ds=to_device(scale);
    GuardedDeviceBuffer output(2048*tokens*2);
    std::vector<std::int64_t> pointers(128);
    for(int shard=0;shard<128;++shard)pointers[shard]=reinterpret_cast<std::int64_t>(mapped)+shard*shard_rows*128;
    auto dptr=to_device(pointers);
    Tensor table(dptr.p,DType::I64,{128}),ts(ds.p,DType::FP32,{1}),
        tr(dids.p,DType::I64,{16,tokens}),to(output.data(),DType::BF16,{2048,tokens});
    cuda_synchronize();cudaStream_t stream;cudaGraph_t graph;cudaGraphExec_t exec;
    cuda_check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"PLE stream");
    cuda_check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"PLE gather capture");
    ops::lexical_embedding(table,shard_rows,ts,tr,to,stream);
    cuda_check(cudaStreamEndCapture(stream,&graph),"PLE gather end");
    cuda_check(cudaGraphInstantiate(&exec,graph,0),"PLE gather instantiate");
    int failures=0;
    for(int replay=0;replay<2;++replay){
        if(replay){for(auto& id:ids)id=(id+17)%rows;dids.copy_from_host(ids.data(),ids.size()*8);}
        cuda_synchronize();cuda_check(cudaGraphLaunch(exec,stream),"PLE gather replay");cuda_synchronize(stream);
        std::vector<double> expected(2048*tokens);
        std::vector<std::uint16_t> exact(expected.size());
        for(int t=0;t<tokens;++t)for(int d=0;d<2048;++d){
            const auto index=t*2048+d;
            expected[index]=fp8(bytes[ids[t*16+d/128]*128+d%128])*scale[0];
            exact[index]=f32_to_bf16(static_cast<float>(expected[index]));
        }
        failures+=verify_pointwise("PLE original FP8 mapped lookup",from_device_bf16(to.data,expected.size()),expected,{1e-7,.004});
        std::vector<std::uint16_t> actual(exact.size());output.copy_to_host(actual.data(),actual.size()*2);
        failures+=verify_exact("PLE FP8 decode/multiplier words",actual,exact);
        failures+=output.verify_guards("PLE gather output");
    }
    cuda_check(cudaGraphExecDestroy(exec),"PLE gather exec destroy");cuda_check(cudaGraphDestroy(graph),"PLE gather graph destroy");cuda_check(cudaStreamDestroy(stream),"PLE gather stream destroy");cuda_check(cudaFreeHost(host),"PLE table destroy");
    return failures;
}

int iq4_case(int tokens) {
    // Same mapped-host transport and I64 row addressing as lookup_case, but
    // each row is four 18-byte ggml IQ4_NL blocks (72 bytes) whose little-endian
    // FP16 block scales already carry the absolute scale. The packed code bytes
    // visit all 256 byte values, and the curated scales exercise positive and
    // negative normals, signed zero, subnormal boundaries and large finite
    // values that still stay finite after FP16 output rounding.
    constexpr int shard_rows=33, rows=128*shard_rows;
    constexpr std::uint16_t scales[16]={
        0x3c00,0x3e00,0xbc00,0xc000, // +1, +1.5, -1, -2
        0x0000,0x8000,0x0001,0x03ff, // signed zero, smallest/largest subnormal
        0x0400,0x8001,0x8400,0x6000, // smallest normal, negatives, +512
        0xe000,0x3555,0x2e66,0x1234, // -512, arbitrary normal bit patterns
    };
    void* host=nullptr; void* mapped=nullptr;
    cuda_check(cudaHostAlloc(&host,rows*72,cudaHostAllocMapped|cudaHostAllocPortable),"PLE IQ4 host table");
    cuda_check(cudaHostGetDevicePointer(&mapped,host,0),"PLE IQ4 mapped table");
    auto* bytes=static_cast<unsigned char*>(host);
    for(int r=0;r<rows;++r)for(int block=0;block<4;++block){
        const auto scale=scales[(r*4+block)%16];
        auto* destination=bytes+(r*4+block)*18;
        destination[0]=static_cast<unsigned char>(scale&255);
        destination[1]=static_cast<unsigned char>(scale>>8);
        for(int j=0;j<16;++j)
            destination[2+j]=static_cast<unsigned char>(((r*4+block)*16+j)*17+13);
    }
    std::vector<std::int64_t> ids(tokens*16);
    for(std::size_t i=0;i<ids.size();++i)ids[i]=(i*2311+4098)%rows;
    auto dids=to_device(ids);
    GuardedDeviceBuffer output(2048*tokens*2),fp16_output(2048*tokens*2);
    std::vector<std::int64_t> pointers(128);
    for(int shard=0;shard<128;++shard)
        pointers[shard]=reinterpret_cast<std::int64_t>(mapped)+static_cast<std::int64_t>(shard)*shard_rows*72;
    auto dptr=to_device(pointers);
    Tensor table(dptr.p,DType::I64,{128}),tr(dids.p,DType::I64,{16,tokens}),
        to(output.data(),DType::BF16,{2048,tokens}),
        to16(fp16_output.data(),DType::FP16,{2048,tokens});
    cuda_synchronize();cudaStream_t stream;cudaGraph_t graph;cudaGraphExec_t exec;
    cuda_check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"PLE IQ4 stream");
    cuda_check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"PLE IQ4 gather capture");
    ops::lexical_embedding_iq4nl(table,shard_rows,tr,to,stream);
    if(tokens==1)ops::lexical_embedding_iq4nl(table,shard_rows,tr,to16,stream);
    cuda_check(cudaStreamEndCapture(stream,&graph),"PLE IQ4 gather end");
    cuda_check(cudaGraphInstantiate(&exec,graph,0),"PLE IQ4 gather instantiate");
    int failures=0;
    for(int replay=0;replay<2;++replay){
        if(replay){for(auto& id:ids)id=(id+17)%rows;dids.copy_from_host(ids.data(),ids.size()*8);}
        cuda_synchronize();cuda_check(cudaGraphLaunch(exec,stream),"PLE IQ4 gather replay");cuda_synchronize(stream);
        std::vector<double> expected(2048*tokens);
        std::vector<std::uint16_t> exact(expected.size());
        for(int t=0;t<tokens;++t)for(int d=0;d<2048;++d){
            const auto index=std::size_t(t)*2048+d;
            const auto* row=bytes+ids[t*16+d/128]*72;
            expected[index]=iq4_value(row,d%128);
            exact[index]=f32_to_bf16(static_cast<float>(expected[index]));
        }
        failures+=verify_pointwise("PLE IQ4_NL mapped lookup",from_device_bf16(to.data,expected.size()),expected,{1e-7,.004});
        std::vector<std::uint16_t> actual(exact.size());output.copy_to_host(actual.data(),actual.size()*2);
        failures+=verify_exact("PLE IQ4_NL decode words",actual,exact);
        failures+=output.verify_guards("PLE IQ4_NL output");
        if(tokens==1){
            std::vector<std::uint16_t> exact16(expected.size()),actual16(expected.size());
            for(std::size_t i=0;i<expected.size();++i)
                exact16[i]=std::bit_cast<std::uint16_t>(static_cast<_Float16>(static_cast<float>(expected[i])));
            fp16_output.copy_to_host(actual16.data(),actual16.size()*2);
            failures+=verify_exact("PLE IQ4_NL FP16 decode words",actual16,exact16);
            failures+=fp16_output.verify_guards("PLE IQ4_NL FP16 output");
        }
    }
    cuda_check(cudaGraphExecDestroy(exec),"PLE IQ4 exec destroy");cuda_check(cudaGraphDestroy(graph),"PLE IQ4 graph destroy");cuda_check(cudaStreamDestroy(stream),"PLE IQ4 stream destroy");cuda_check(cudaFreeHost(host),"PLE IQ4 table destroy");
    return failures;
}

int gate_case(int tokens) {
    std::vector<float> key(8192*tokens),query(key.size()),value(2048*tokens);
    fill_uniform(key,219,-2,2);fill_uniform(query,220,-2,2);fill_uniform(value,221,-1,1);
    // Include exactly zero and small dot products, on both sides of the signed
    // sqrt threshold. The oracle evaluates the entire formula independently.
    for(int d=0;d<2048;++d){key[d]=0;query[d]=0;key[2048+d]=0;query[2048+d]=0;}
    key[2048]=.001F;query[2048]=-.001F;
    round_to_bf16(key);round_to_bf16(query);round_to_bf16(value);
    auto dk=to_device_bf16(key),dq=to_device_bf16(query),dv=to_device_bf16(value);
    GuardedDeviceBuffer output(key.size()*2);
    Tensor tk(dk.p,DType::BF16,{2048,4,tokens}),tq(dq.p,DType::BF16,{2048,4,tokens}),
        tv(dv.p,DType::BF16,{2048,tokens}),to(output.data(),DType::BF16,{2048,4,tokens});
    cuda_synchronize();ops::lexical_gate(tk,tq,tv,to,nullptr);cuda_synchronize();
    std::vector<double> expected(key.size());
    for(int t=0;t<tokens;++t)for(int s=0;s<4;++s){
        double a=0;const int base=t*8192+s*2048;
        for(int d=0;d<2048;++d)a+=double(key[base+d])*query[base+d];
        a/=std::sqrt(2048.);const double z=a==0?0:std::copysign(std::sqrt(std::max(std::abs(a),1e-6)),a);
        const double factor=sigmoid(z);
        for(int d=0;d<2048;++d)expected[base+d]=factor*value[t*2048+d];
    }
    int failures=verify_pointwise("PLE gate independent FP64",from_device_bf16(to.data,expected.size()),expected,{1e-6,.004});
    std::vector<std::uint16_t> token_major(key.size()),stream_major(key.size());
    output.copy_to_host(token_major.data(),token_major.size()*2);
    std::vector<float> transposed(key.size());
    for(int t=0;t<tokens;++t)for(int s=0;s<4;++s)
        std::copy_n(key.begin()+(t*4+s)*2048,2048,transposed.begin()+(s*tokens+t)*2048);
    auto packed=to_device_bf16(transposed);
    const auto stream_major_key=Tensor(packed.p,DType::BF16,{2048,tokens,4}).permute({0,2,1,3});
    cuda_synchronize();
    ops::lexical_gate(stream_major_key,tq,tv,to,nullptr);
    cuda_synchronize();
    output.copy_to_host(stream_major.data(),stream_major.size()*2);
    failures+=verify_exact("PLE gate stream-major key relocation",stream_major,token_major);
    return failures+output.verify_guards("PLE gate output");
}

int conv_case(int tokens) {
    std::vector<float> input(8192*tokens),history(8192*9),weight(8192*4),gated(input.size());
    fill_uniform(input,301,-1,1);fill_uniform(history,302,-1,1);fill_uniform(weight,303,-.25,.25);fill_uniform(gated,304,-1,1);
    for(auto* x:{&input,&history,&weight,&gated})round_to_bf16(*x);
    auto dx=to_device_bf16(input),dw=to_device_bf16(weight),dg=to_device_bf16(gated);
    std::vector<std::uint16_t> original_history(history.size());
    std::transform(history.begin(),history.end(),original_history.begin(),f32_to_bf16);
    std::vector<int> accepted{0};auto da=to_device(accepted);
    GuardedDeviceBuffer output(input.size()*2),committed(history.size()*2);
    Tensor tx(dx.p,DType::BF16,{8192,tokens}),th(committed.data(),DType::BF16,{8192,9}),tw(dw.p,DType::BF16,{4,8192}),
        tg(dg.p,DType::BF16,{8192,tokens}),ta(da.p,DType::I32,{1}),to(output.data(),DType::BF16,{8192,tokens});
    cuda_synchronize();cudaStream_t stream;cudaGraph_t graph;cudaGraphExec_t exec;
    cuda_check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"PLE conv stream");
    cuda_check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"PLE conv capture");
    ops::lexical_dilated_conv(tx,th,tw,tg,to,stream);ops::lexical_conv_history(tx,ta,th,stream);
    cuda_check(cudaStreamEndCapture(stream,&graph),"PLE conv end");cuda_check(cudaGraphInstantiate(&exec,graph,0),"PLE conv instantiate");
    int failures=0;
    for(int count=0;count<=tokens;++count){
        // Every MTP4/5 frontier is checked; for prefill keep only representative
        // 0/1/8/9/10/last boundaries. Invert input after capture as well.
        if(tokens>10 && count>1 && count<8 && count!=tokens)continue;
        if(tokens>10 && count>10 && count<tokens)continue;
        accepted[0]=count;da.copy_from_host(accepted.data(),4);
        for(auto& x:input)x=-x;
        std::vector<std::uint16_t> words(input.size());for(std::size_t i=0;i<words.size();++i)words[i]=f32_to_bf16(input[i]);
        dx.copy_from_host(words.data(),words.size()*2);
        committed.copy_from_host(original_history.data(),committed.bytes());cuda_synchronize();
        cuda_check(cudaGraphLaunch(exec,stream),"PLE conv replay");cuda_synchronize(stream);
        std::vector<double> expected(input.size());
        for(int c=0;c<8192;++c){
            std::vector<double> chronological;for(int h=0;h<9;++h)chronological.push_back(history[h*8192+c]);
            for(int t=0;t<tokens;++t){
                chronological.push_back(input[t*8192+c]);double v=0;
                for(int j=0;j<4;++j)v+=chronological[t+3*j]*weight[c*4+j];
                // BF16 convolution output is a specified observable boundary.
                const double rounded=bf16_to_f32(f32_to_bf16(static_cast<float>(v*sigmoid(v))));
                expected[t*8192+c]=gated[t*8192+c]+rounded;
            }
        }
        failures+=verify_pointwise("PLE dilation3 conv independent FP64",from_device_bf16(to.data,expected.size()),expected,{.002,.004});
        std::vector<std::uint16_t> exact(history.size()),actual(history.size());
        for(int h=0;h<9;++h)for(int c=0;c<8192;++c){const int position=count-9+h;exact[h*8192+c]=f32_to_bf16(position<0?history[(position+9)*8192+c]:input[position*8192+c]);}
        committed.copy_to_host(actual.data(),actual.size()*2);
        failures+=verify_exact("PLE accepted frontier history",actual,exact);
        failures+=output.verify_guards("PLE convolution output");failures+=committed.verify_guards("PLE committed history");
    }
    cuda_check(cudaGraphExecDestroy(exec),"PLE conv exec destroy");cuda_check(cudaGraphDestroy(graph),"PLE conv graph destroy");cuda_check(cudaStreamDestroy(stream),"PLE conv stream destroy");
    return failures;
}
} // namespace
int main() {
    if(cuda_unavailable())return 77;
    int failures=0;
    for(int tokens:{1,5,6,10,31,1024}){
        failures+=lookup_case(tokens);failures+=iq4_case(tokens);failures+=gate_case(tokens);failures+=conv_case(tokens);
    }
    std::cout<<(failures?"FAIL":"PASS")<<" PLE mapped lookup/FP64 gate/dilated conv/committed history/Graph\n";
    return failures?1:0;
}
