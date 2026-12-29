#include "targets/qwen4_35b_a3b/impl/ple_override.h"

#include "artifact/typed_binding.h"

#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace ninfer::targets::qwen4_35b_a3b {
namespace {
constexpr std::string_view kPlePrefix=
    "native/model/language_model/layers/1/ple/ple_embedding/ngram_embedding/shard_";

[[noreturn]] void invalid(const std::string& detail){
    throw artifact::ArtifactError("PLE override table: "+detail);
}

void validate_object(const artifact::ObjectDescriptor& descriptor){
    const auto* tensor=std::get_if<artifact::TensorDescriptor>(&descriptor);
    if(tensor==nullptr)invalid("object "+std::string(artifact::object_name(descriptor))+" is not a tensor");
    const std::vector<std::uint64_t> expected_shape{kPleOverrideRows,kPleOverrideRowBytes};
    if(tensor->format!=artifact::NumericFormat::U8 || tensor->layout!=artifact::StorageLayout::ContiguousLeV1 ||
       tensor->shape!=expected_shape || tensor->bytes!=kPleOverrideShardBytes)
        invalid("object "+tensor->name+" must be U8 [1250028,72] contiguous-le-v1");
}
} // namespace

std::string ple_override_shard_name(int shard){
    if(shard<0 || shard>=128)throw std::invalid_argument("PLE override shard index out of range");
    return std::string(kPlePrefix)+std::to_string(shard)+"/weight";
}

PleOverridePlan plan_ple_override(const std::filesystem::path& path,int ranks){
    if(ranks<1 || ranks>static_cast<int>(artifact::kMaximumDevices))
        throw std::invalid_argument("PLE override requires one to four ranks");
    if(path.empty())throw std::invalid_argument("PLE override path must not be empty");
    PleOverridePlan plan;
    plan.reader=std::make_unique<artifact::Reader>(path);
    const auto& identity=plan.reader->identity();
    if(identity.model_id!="qwen4-35b-a3b" || identity.weights_id!=kPleOverrideWeightsId)
        invalid("expected identity qwen4-35b-a3b/"+std::string(kPleOverrideWeightsId)+
                ", got "+identity.model_id+"/"+identity.weights_id);
    if(plan.reader->objects().size()!=128)
        invalid("expected exactly 128 shard objects, got "+
                std::to_string(plan.reader->objects().size()));
    for(int shard=0;shard<128;++shard){
        const auto name=ple_override_shard_name(shard);
        const auto* object=plan.reader->find(name);
        if(object==nullptr)invalid("missing object "+name);
        validate_object(*object);
        plan.payload_bytes+=artifact::object_bytes(*object);
    }
    if(plan.payload_bytes!=128*kPleOverrideShardBytes)
        invalid("shard payload total differs from 128 x 90002016 bytes");

    artifact::Binder binder(*plan.reader,ranks);
    for(int shard=0;shard<128;++shard)
        plan.handles[shard]=artifact::bind_tensor(binder,ple_override_shard_name(shard),
            artifact::NumericFormat::U8,
            {kPleOverrideRows,kPleOverrideRowBytes},
            artifact::TensorPlacement::MappedHost);
    plan.materialization=binder.finish();
    return plan;
}

PleOverrideTable::PleOverrideTable(const std::array<artifact::ObjectHandle,128>& handles,
                                   artifact::MaterializedArtifact&& image,int ranks)
    :image_(std::move(image)),ranks_(ranks){
    if(ranks<1 || ranks>static_cast<int>(artifact::kMaximumDevices))
        throw std::invalid_argument("PLE override table requires one to four ranks");
    if(image_->device_count()!=ranks)
        throw std::logic_error("PLE override materialization device count differs");
    for(int rank=0;rank<ranks;++rank)for(int shard=0;shard<128;++shard){
        void* pointer=image_->device_data(handles[shard],rank);
        if(pointer==nullptr)
            throw std::logic_error("PLE override shard "+std::to_string(shard)+
                                   " was not materialized for rank "+std::to_string(rank));
        pointers_[rank][shard]=pointer;
    }
}

const std::array<void*,128>& PleOverrideTable::pointers(int rank) const{
    if(!image_ || rank<0 || rank>=ranks_)throw std::out_of_range("PLE override rank out of range");
    return pointers_[rank];
}

std::uint64_t PleOverrideTable::mapped_host_bytes() const{
    return image_ ? image_->stats().retained_host_bytes : 0;
}

} // namespace ninfer::targets::qwen4_35b_a3b
