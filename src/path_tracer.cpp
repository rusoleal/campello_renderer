#include <campello_renderer/path_tracer.hpp>
#include <campello_renderer/rt_effects.hpp>

#include <campello_gpu/acceleration_structure.hpp>
#include <campello_gpu/bind_group.hpp>
#include <campello_gpu/bind_group_layout.hpp>
#include <campello_gpu/buffer.hpp>
#include <campello_gpu/command_buffer.hpp>
#include <campello_gpu/command_encoder.hpp>
#include <campello_gpu/compute_pass_encoder.hpp>
#include <campello_gpu/compute_pipeline.hpp>
#include <campello_gpu/constants/feature.hpp>
#include <campello_gpu/descriptors/bind_group_descriptor.hpp>
#include <campello_gpu/descriptors/bind_group_layout_descriptor.hpp>
#include <campello_gpu/descriptors/bottom_level_acceleration_structure_descriptor.hpp>
#include <campello_gpu/descriptors/compute_pipeline_descriptor.hpp>
#include <campello_gpu/descriptors/pipeline_layout_descriptor.hpp>
#include <campello_gpu/descriptors/ray_tracing_pipeline_descriptor.hpp>
#include <campello_gpu/descriptors/top_level_acceleration_structure_descriptor.hpp>
#include <campello_gpu/device.hpp>
#include <campello_gpu/fence.hpp>
#include <campello_gpu/ray_tracing_pass_encoder.hpp>
#include <campello_gpu/ray_tracing_pipeline.hpp>
#include <campello_gpu/sampler.hpp>
#include <campello_gpu/descriptors/sampler_descriptor.hpp>
#include <campello_gpu/texture.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <thread>

#if defined(__APPLE__)
#include "shaders/metal_path_tracer.h"
#endif
#if defined(__EMSCRIPTEN__)
#include "shaders/webgpu_path_tracer.h"
#include <string>
#endif

#if defined(CAMPELLO_RENDERER_DENOISER)
#include <OpenImageDenoise/oidn.hpp>
#endif

namespace systems::leal::campello_renderer {

namespace GPU = systems::leal::campello_gpu;
namespace VM = systems::leal::vector_math;

namespace {

// Layouts shared with shaders/metal/path_tracer.metal.
struct NormalParams {
    uint32_t triangleCount;
    uint32_t outOffset;
    uint32_t indexFormat;
    uint32_t vertexStride;
    uint32_t uvFormat;  // 0 none, 1 float2, 2 unorm16x2, 3 unorm8x2
    uint32_t uvStride;
    uint32_t normalFormat;  // 0 none (face normals), 1 float3
    uint32_t normalStride;
};

constexpr uint32_t MAX_TEXTURES = 64;  // as in path_tracer.metal
constexpr uint32_t FIRST_TEXTURE = 2;  // texture bindings 2..65

struct TraceUniforms {
    float invViewProj[16];
    float cameraPos[4];
    float sunDirection[4][4];
    float sunRadiance[4][4];
    float params[4];
    uint32_t size[4];
    float clearColor[4];
    float cameraForward[4];
    float cameraRight[4];
    float cameraUp[4];
    float tuning[4];         // x indirect clamp (0 off), y sampler (0 random, 1 Sobol)
    uint32_t envSampling[4]; // x environment table resolution per face (0: none)
    uint32_t lights[4];      // x emissive triangles sampled as lights, y the band's first row, z alpha-masked materials
    float camera[4];         // x lens aperture radius, y focus distance, z tone mapping
    float probeOrigin[4];
    float probeSpacing[4];
    uint32_t probeCount[4];  // xyz probes per axis, w rays per probe
    float probeRotation[16];
    uint32_t webOffsets[8];  // WebGPU (path_tracer.wgsl): where things are in its buffers
};

// WebGPU (shaders/webgpu/path_tracer*.wgsl).
constexpr uint32_t MAX_WEB_TEXTURES = 15;    // 16 sampled textures per stage, less the sky
constexpr uint32_t FIRST_WEB_TEXTURE = 10;   // texture bindings 10..24
constexpr uint64_t WEB_TRI_BYTES = 7 * 16;   // per triangle: TRI_STRIDE vec4s
constexpr uint64_t WEB_OUT_FIRST_BYTE = 256;  // the image in webOut_ (OUT_FIRST_WORD)
constexpr uint64_t webRowBytes(uint32_t width) {
    return (uint64_t(width) * 4 + 255) / 256 * 256;
}

struct EmissiveParams {
    uint32_t triangleCount;
    uint32_t outOffset;
    uint32_t indexFormat;
    uint32_t vertexStride;
    float model[3][4];
    float radiance[4];
};

struct EmissiveTri {
    float v0[4];
    float e1[4];
    float e2[4];
    float radiance[4];  // w: area
};

constexpr uint32_t MAX_EMISSIVE_TRIANGLES = 1u << 20;  // sampled as lights (beyond: found by bounces only)

struct PortalInfo {
    float corner[4];
    float axisX[4];  // unit, w length
    float axisY[4];
};
static_assert(PathTracer::MAX_PORTALS == 32, "MAX_PORTALS must match path_tracer.metal");

struct EnvParams {
    uint32_t resolution;
    uint32_t pad[3];
};

struct EnvTexel {
    float cdf;
    float pdf;
};

constexpr uint32_t ENV_RESOLUTION = 64;  // environment table texels per cube face edge

/// rgb (3 floats per pixel) scaled up from w x h to W x H: nearest, or
/// bilinear (pixel centres).
void upscale(const std::vector<float>& src, uint32_t w, uint32_t h, std::vector<float>& dst, uint32_t W, uint32_t H,
             bool bilinear) {
    dst.resize((size_t)W * H * 3);
    const float sx = float(w) / float(W), sy = float(h) / float(H);
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            float* out = &dst[((size_t)y * W + x) * 3];
            if (!bilinear) {
                const uint32_t ix = std::min(uint32_t(float(x) * sx), w - 1), iy = std::min(uint32_t(float(y) * sy), h - 1);
                for (int c = 0; c < 3; ++c) out[c] = src[((size_t)iy * w + ix) * 3 + c];
                continue;
            }
            const float fx = std::clamp((float(x) + 0.5f) * sx - 0.5f, 0.0f, float(w - 1));
            const float fy = std::clamp((float(y) + 0.5f) * sy - 0.5f, 0.0f, float(h - 1));
            const uint32_t x0 = uint32_t(fx), y0 = uint32_t(fy);
            const uint32_t x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
            const float tx = fx - float(x0), ty = fy - float(y0);
            for (int c = 0; c < 3; ++c) {
                const float a = src[((size_t)y0 * w + x0) * 3 + c], b = src[((size_t)y0 * w + x1) * 3 + c];
                const float d = src[((size_t)y1 * w + x0) * 3 + c], e = src[((size_t)y1 * w + x1) * 3 + c];
                out[c] = (a + (b - a) * tx) * (1.0f - ty) + (d + (e - d) * tx) * ty;
            }
        }
    }
}

int64_t nowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

double millisecondsSince(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

struct InstanceInfo {
    float normalMatrix[3][4];
    uint32_t normalOffset;
    uint32_t material;
    uint32_t lightOffset;  // first entry in the emissive light list + 1 (0: none)
    uint32_t pad1;
    float model[3][4];  // the model's 3x3 rows (tangents)
};

struct MaterialInfo {
    float baseColor[4];
    float emissive[4];
    float roughness;
    float metallic;
    float transmission;
    float ior;
    float unlit;
    float worldMapping;
    float worldMappingUp;
    int32_t texture;  // -1 none
    float uvRow0[4];
    float uvRow1[4];
    float average[4];
    int32_t normalTexture;  // -1 none
    int32_t mrTexture;      // -1 none
    float normalScale;
    float doubleSided;
    float normalUvRow0[4];
    float normalUvRow1[4];
    float alphaCutoff;  // glTF MASK: hits count where alpha >= it (0: opaque)
    float macroVariation;  // the world mapping's (setMaterialMacroVariation()), 0: off
    float pad[2];
};
static_assert(sizeof(MaterialInfo) == 176, "MaterialInfo must match path_tracer.metal");

/// How a mesh's NORMAL is stored, for the faceNormals kernel (0: none or not float3).
uint32_t normalFormat(const GpuMesh& mesh, uint32_t& stride) {
    if (!mesh.vertexBuffers[Renderer::VERTEX_SLOT_NORMAL]) return 0;
    VertexAttributeFormat format{VertexSemantic::normal, GPU::ComponentType::ctFloat, GPU::AccessorType::acVec3, false};
    if (mesh.layout) {
        const VertexAttributeFormat* found = mesh.layout->find(VertexSemantic::normal);
        if (!found) return 0;
        format = *found;
    }
    if (format.componentType != GPU::ComponentType::ctFloat || format.accessorType != GPU::AccessorType::acVec3) return 0;
    stride = format.stride();
    return 1;
}

/// How a mesh's TEXCOORD_0 is stored, for the faceNormals kernel (0: none or unreadable).
uint32_t uvFormat(const GpuMesh& mesh, uint32_t& stride) {
    if (!mesh.vertexBuffers[Renderer::VERTEX_SLOT_TEXCOORD0]) return 0;
    VertexAttributeFormat format{VertexSemantic::texcoord0, GPU::ComponentType::ctFloat, GPU::AccessorType::acVec2, false};
    if (mesh.layout) {
        const VertexAttributeFormat* found = mesh.layout->find(VertexSemantic::texcoord0);
        if (!found) return 0;
        format = *found;
    }
    if (format.accessorType != GPU::AccessorType::acVec2) return 0;
    stride = format.stride();
    if (format.componentType == GPU::ComponentType::ctFloat) return 1;
    if (format.normalized && format.componentType == GPU::ComponentType::ctUnsignedShort) return 2;
    if (format.normalized && format.componentType == GPU::ComponentType::ctUnsignedByte) return 3;
    return 0;
}

void mix(uint64_t& key, const void* data, size_t size) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < size; ++i) {
        key ^= bytes[i];
        key *= 1099511628211ull;
    }
}

bool floatPositions(const GpuMesh& mesh) {
    if (!mesh.layout) return true;
    const VertexAttributeFormat* format = mesh.layout->find(VertexSemantic::position);
    return format && format->componentType == GPU::ComponentType::ctFloat && format->accessorType == GPU::AccessorType::acVec3;
}

} // namespace

PathTracer::PathTracer(std::shared_ptr<GPU::Device> device)
    : device_(std::move(device)) {
#if defined(__APPLE__) && !TARGET_OS_SIMULATOR
    if (!device_ || !device_->getFeatures().count(GPU::Feature::raytracing)) return;
    auto module = device_->createShaderModule(shaders::kPathTracerMetalShader, shaders::kPathTracerMetalShaderSize);
    if (!module) return;

    // Trace: the scene (0), accumulation (1), uniforms (2), instances (3),
    // materials (4), normals (5), denoiser guides (6), texture coordinates
    // (7), environment sampling table (8), light portals (9), second moments
    // (10), converged pixel counter (11), vertex normals (12), tangents (13),
    // emissive triangles (14) and their distribution (15); textures: output (0),
    // environment (1), base colour textures (2..65).
    {
        GPU::BindGroupLayoutDescriptor desc{};
        GPU::EntryObject scene{};
        scene.binding = 0;
        scene.type = GPU::EntryObjectType::accelerationStructure;
        scene.visibility = GPU::ShaderStage::rayGeneration;
        desc.entries.push_back(scene);
        for (uint32_t binding = 1; binding <= 15; ++binding) {
            GPU::EntryObject buffer{};
            buffer.binding = binding;
            buffer.type = GPU::EntryObjectType::buffer;
            buffer.visibility = GPU::ShaderStage::rayGeneration;
            buffer.data.buffer.hasDinamicOffaset = false;
            buffer.data.buffer.minBindingSize = 0;
            buffer.data.buffer.type = binding == 2 ? GPU::EntryObjectBufferType::uniform : GPU::EntryObjectBufferType::storage;
            desc.entries.push_back(buffer);
        }
        for (uint32_t binding = 0; binding < FIRST_TEXTURE + MAX_TEXTURES; ++binding) {
            GPU::EntryObject texture{};
            texture.binding = binding;
            texture.type = GPU::EntryObjectType::texture;
            texture.visibility = GPU::ShaderStage::rayGeneration;
            texture.data.texture = {false, GPU::EntryObjectTextureType::ttFloat,
                                    binding == 1 ? GPU::TextureType::ttCube : GPU::TextureType::tt2d};
            desc.entries.push_back(texture);
        }
        // Reflections: the G-buffer's normal + roughness (66), depth (67), the output (68).
        for (uint32_t binding = 66; binding <= 68; ++binding) {
            GPU::EntryObject texture{};
            texture.binding = binding;
            texture.type = GPU::EntryObjectType::texture;
            texture.visibility = GPU::ShaderStage::rayGeneration;
            texture.data.texture = {false, binding == 67 ? GPU::EntryObjectTextureType::ttDepth : GPU::EntryObjectTextureType::ttFloat,
                                    GPU::TextureType::tt2d};
            desc.entries.push_back(texture);
        }
        traceLayout_ = device_->createBindGroupLayout(desc);
    }
    {
        GPU::BindGroupLayoutDescriptor desc{};
        for (uint32_t binding = 0; binding <= 8; ++binding) {
            GPU::EntryObject buffer{};
            buffer.binding = binding;
            buffer.type = GPU::EntryObjectType::buffer;
            buffer.visibility = GPU::ShaderStage::compute;
            buffer.data.buffer.hasDinamicOffaset = false;
            buffer.data.buffer.minBindingSize = 0;
            buffer.data.buffer.type = binding == 3 ? GPU::EntryObjectBufferType::uniform : GPU::EntryObjectBufferType::storage;
            desc.entries.push_back(buffer);
        }
        normalsLayout_ = device_->createBindGroupLayout(desc);
    }
    {
        // Environment luminance: weights (buffer 0), parameters (buffer 1),
        // the environment cube (texture 0). A ray generation stage: the
        // Metal backend's compute passes bind buffers only.
        GPU::BindGroupLayoutDescriptor desc{};
        for (uint32_t binding = 0; binding <= 1; ++binding) {
            GPU::EntryObject buffer{};
            buffer.binding = binding;
            buffer.type = GPU::EntryObjectType::buffer;
            buffer.visibility = GPU::ShaderStage::rayGeneration;
            buffer.data.buffer.hasDinamicOffaset = false;
            buffer.data.buffer.minBindingSize = 0;
            buffer.data.buffer.type = binding == 1 ? GPU::EntryObjectBufferType::uniform : GPU::EntryObjectBufferType::storage;
            desc.entries.push_back(buffer);
        }
        GPU::EntryObject texture{};
        texture.binding = 0;
        texture.type = GPU::EntryObjectType::texture;
        texture.visibility = GPU::ShaderStage::rayGeneration;
        texture.data.texture = {false, GPU::EntryObjectTextureType::ttFloat, GPU::TextureType::ttCube};
        desc.entries.push_back(texture);
        envLayout_ = device_->createBindGroupLayout(desc);
    }
    if (!traceLayout_ || !normalsLayout_) return;

    if (envLayout_) {
        // Optional: without it the sky is found by bounces only.
        GPU::PipelineLayoutDescriptor envPl{};
        envPl.bindGroupLayouts = {envLayout_};
        GPU::RayTracingPipelineDescriptor envDesc{};
        envDesc.rayGeneration = {module, "environmentLuminance"};
        envDesc.layout = device_->createPipelineLayout(envPl);
        envDesc.maxRecursionDepth = 1;
        envPipeline_ = device_->createRayTracingPipeline(envDesc);
    }

    GPU::PipelineLayoutDescriptor normalsPl{};
    normalsPl.bindGroupLayouts = {normalsLayout_};
    GPU::ComputePipelineDescriptor normalsDesc{};
    normalsDesc.compute = {module, "faceNormals"};
    normalsDesc.layout = device_->createPipelineLayout(normalsPl);
    normalsPipeline_ = device_->createComputePipeline(normalsDesc);
    {
        // Emissive triangles: positions (0), indices (1), out (2), parameters (3).
        GPU::BindGroupLayoutDescriptor desc{};
        for (uint32_t binding = 0; binding <= 3; ++binding) {
            GPU::EntryObject buffer{};
            buffer.binding = binding;
            buffer.type = GPU::EntryObjectType::buffer;
            buffer.visibility = GPU::ShaderStage::compute;
            buffer.data.buffer.hasDinamicOffaset = false;
            buffer.data.buffer.minBindingSize = 0;
            buffer.data.buffer.type = binding == 3 ? GPU::EntryObjectBufferType::uniform : GPU::EntryObjectBufferType::storage;
            desc.entries.push_back(buffer);
        }
        emissiveLayout_ = device_->createBindGroupLayout(desc);
        if (emissiveLayout_) {
            GPU::PipelineLayoutDescriptor pl{};
            pl.bindGroupLayouts = {emissiveLayout_};
            GPU::ComputePipelineDescriptor cd{};
            cd.compute = {module, "emissiveTriangles"};
            cd.layout = device_->createPipelineLayout(pl);
            emissivePipeline_ = device_->createComputePipeline(cd);  // optional: emitters found by bounces without it
        }
    }

    GPU::PipelineLayoutDescriptor tracePl{};
    tracePl.bindGroupLayouts = {traceLayout_};
    GPU::RayTracingPipelineDescriptor traceDesc{};
    traceDesc.rayGeneration = {module, "pathTrace"};
    traceDesc.layout = device_->createPipelineLayout(tracePl);
    traceDesc.maxRecursionDepth = 1;
    if (normalsPipeline_) {
        pipeline_ = device_->createRayTracingPipeline(traceDesc);
    }
#elif defined(__EMSCRIPTEN__)
    // WebGPU: campello_gpu's software ray tracing, inline queries from
    // compute shaders (shaders/webgpu/path_tracer*.wgsl).
    if (!device_ || device_->getRayTracingCapabilities().tier == GPU::RayTracingTier::none) return;
    using BufferType = GPU::EntryObjectBufferType;
    const auto buffer = [](uint32_t binding, BufferType type) {
        GPU::EntryObject e{};
        e.binding = binding;
        e.type = GPU::EntryObjectType::buffer;
        e.visibility = GPU::ShaderStage::compute;
        e.data.buffer.hasDinamicOffaset = false;
        e.data.buffer.minBindingSize = 0;
        e.data.buffer.type = type;
        return e;
    };
    const auto texture = [](uint32_t binding, GPU::TextureType dimension) {
        GPU::EntryObject e{};
        e.binding = binding;
        e.type = GPU::EntryObjectType::texture;
        e.visibility = GPU::ShaderStage::compute;
        e.data.texture = {false, GPU::EntryObjectTextureType::ttFloat, dimension};
        return e;
    };
    const auto sampler = [](uint32_t binding) {
        GPU::EntryObject e{};
        e.binding = binding;
        e.type = GPU::EntryObjectType::sampler;
        e.visibility = GPU::ShaderStage::compute;
        e.data.sampler.type = GPU::EntryObjectSamplerType::filtering;
        return e;
    };
    const auto compute = [&](const std::shared_ptr<GPU::ShaderModule>& module, const char* entry,
                             const std::shared_ptr<GPU::BindGroupLayout>& layout) -> std::shared_ptr<GPU::ComputePipeline> {
        if (!module || !layout) return nullptr;
        GPU::PipelineLayoutDescriptor pl{};
        pl.bindGroupLayouts = {layout};
        GPU::ComputePipelineDescriptor desc{};
        desc.compute = {module, entry};
        desc.layout = device_->createPipelineLayout(pl);
        return device_->createComputePipeline(desc);
    };
    // The trace shader's texture bindings and their switch.
    std::string source = shaders::kPathTracerWebGpuShader;
    std::string bindings;
    std::string cases;
    for (uint32_t i = 0; i < MAX_WEB_TEXTURES; ++i) {
        const std::string n = std::to_string(i);
        bindings += "@group(0) @binding(" + std::to_string(FIRST_WEB_TEXTURE + i) + ") var texture" + n + ": texture_2d<f32>;\n";
        cases += "        case " + n + ": { return textureSampleLevel(texture" + n + ", texSampler, uv, 0.0); }\n";
    }
    const auto fill = [&source](const std::string& marker, const std::string& text) {
        const size_t at = source.find(marker);
        if (at != std::string::npos) source.replace(at, marker.size(), text);
    };
    fill("//@TEXTURE_BINDINGS@", bindings);
    fill("//@TEXTURE_CASES@", cases);
    auto setup = device_->createShaderModule(shaders::kPathTracerSetupWebGpuShader);
    auto trace = device_->createShaderModule(source.c_str());
    if (!setup || !trace) return;
    {
        GPU::BindGroupLayoutDescriptor desc{};
        desc.entries = {buffer(0, BufferType::readOnlyStorage), buffer(1, BufferType::readOnlyStorage),
                        buffer(2, BufferType::storage),         buffer(3, BufferType::uniform),
                        buffer(4, BufferType::readOnlyStorage), buffer(5, BufferType::readOnlyStorage)};
        normalsLayout_ = device_->createBindGroupLayout(desc);
    }
    {
        GPU::BindGroupLayoutDescriptor desc{};
        desc.entries = {buffer(10, BufferType::readOnlyStorage), buffer(11, BufferType::readOnlyStorage),
                        buffer(12, BufferType::storage), buffer(13, BufferType::uniform)};
        emissiveLayout_ = device_->createBindGroupLayout(desc);
    }
    {
        GPU::BindGroupLayoutDescriptor desc{};
        desc.entries = {buffer(20, BufferType::storage), buffer(21, BufferType::uniform),
                        texture(22, GPU::TextureType::ttCube), sampler(23)};
        envLayout_ = device_->createBindGroupLayout(desc);
    }
    {
        GPU::BindGroupLayoutDescriptor desc{};
        GPU::EntryObject scene{};
        scene.binding = 0;
        scene.type = GPU::EntryObjectType::accelerationStructure;
        scene.visibility = GPU::ShaderStage::compute;
        desc.entries = {scene,
                        buffer(1, BufferType::storage),
                        buffer(2, BufferType::uniform),
                        buffer(3, BufferType::readOnlyStorage),
                        buffer(4, BufferType::readOnlyStorage),
                        buffer(5, BufferType::storage),
                        buffer(6, BufferType::storage),
                        texture(7, GPU::TextureType::ttCube),
                        sampler(8),
                        sampler(9)};
        for (uint32_t i = 0; i < MAX_WEB_TEXTURES; ++i) desc.entries.push_back(texture(FIRST_WEB_TEXTURE + i, GPU::TextureType::tt2d));
        traceLayout_ = device_->createBindGroupLayout(desc);
    }
    GPU::SamplerDescriptor linear{};
    linear.magFilter = GPU::FilterMode::fmLinear;
    linear.minFilter = GPU::FilterMode::fmLinearMipmapLinear;
    webEnvSampler_ = device_->createSampler(linear);
    linear.addressModeU = GPU::WrapMode::repeat;
    linear.addressModeV = GPU::WrapMode::repeat;
    webTexSampler_ = device_->createSampler(linear);
    if (!webEnvSampler_ || !webTexSampler_) return;
    normalsPipeline_ = compute(setup, "faceNormals", normalsLayout_);
    emissivePipeline_ = compute(setup, "emissiveTriangles", emissiveLayout_);  // optional, as on Metal
    webEnvPipeline_ = compute(setup, "environmentLuminance", envLayout_);       // optional
    if (normalsPipeline_) webPipeline_ = compute(trace, "pathTrace", traceLayout_);
    {
        // The denoiser (optional: without it, denoise() fails as without
        // Open Image Denoise).
        GPU::BindGroupLayoutDescriptor desc{};
        desc.entries = {buffer(40, BufferType::readOnlyStorage), buffer(41, BufferType::readOnlyStorage),
                        buffer(42, BufferType::uniform),         buffer(43, BufferType::readOnlyStorage),
                        buffer(44, BufferType::storage),         buffer(45, BufferType::storage)};
        webDenoiseLayout_ = device_->createBindGroupLayout(desc);
        webDenoisePrepare_ = compute(trace, "denoisePrepare", webDenoiseLayout_);
        webDenoiseAtrous_ = compute(trace, "denoiseAtrous", webDenoiseLayout_);
        webDenoiseFinish_ = compute(trace, "denoiseFinish", webDenoiseLayout_);
        if (!webDenoisePrepare_ || !webDenoiseAtrous_ || !webDenoiseFinish_) webDenoisePrepare_.reset();
    }
#endif
}

PathTracer::~PathTracer() {
    denoiseJob_.reset();  // its worker reads buffers of this device
    waitForSample();      // the GPU may still be using the buffers
}

std::vector<DrawCall> PathTracer::traced(const RenderScene& scene) const {
    std::vector<DrawCall> out;
    const auto& opaque = scene.shadowCasters.empty() ? scene.opaque : scene.shadowCasters;
    for (const auto* list : {&opaque, &scene.transparent}) {
        for (const auto& draw : *list) {
            if (!draw.mesh || !draw.material || draw.mesh->topology != GPU::PrimitiveTopology::triangleList ||
                !draw.mesh->vertexBuffers[Renderer::VERTEX_SLOT_POSITION] || !floatPositions(*draw.mesh) ||
                draw.mesh->vertexCount == 0) {
                continue;
            }
            out.push_back(draw);
        }
    }
    return out;
}

bool PathTracer::rebuild(const RenderScene& scene, const Renderer& renderer, bool transformsOnly) {
    const auto draws = traced(scene);
    if (draws.empty()) return false;

    // Acceleration structures of meshes not seen before (kept while the
    // mesh is in the scene).
    std::map<const GpuMesh*, MeshEntry> meshes;
    std::vector<std::pair<std::shared_ptr<GPU::AccelerationStructure>, GPU::BottomLevelAccelerationStructureDescriptor>> builds;
    for (const auto& draw : draws) {
        if (meshes.count(draw.mesh)) continue;
        const void* positions = draw.mesh->vertexBuffers[Renderer::VERTEX_SLOT_POSITION].get();
        const void* indices = draw.mesh->indexBuffer.get();
        if (auto it = meshes_.find(draw.mesh); !(skinned_ && skinned_->isPosed(draw.mesh)) && it != meshes_.end() &&
                                              it->second.positions == positions && it->second.indices == indices) {
            meshes.emplace(draw.mesh, it->second);
            continue;
        }
        GPU::AccelerationStructureGeometryDescriptor geometry{};
        geometry.type = GPU::AccelerationStructureGeometryType::triangles;
        // Not opaque at the geometry level: the instance decides (opaque
        // instances are forced opaque; alpha-masked ones get candidate
        // hits to test). On Metal a non-opaque instance has no option of
        // its own, so an opaque geometry would win.
        geometry.opaque = false;
        geometry.vertexBuffer = draw.mesh->vertexBuffers[Renderer::VERTEX_SLOT_POSITION];
        geometry.vertexStride = 12;
        geometry.vertexCount = draw.mesh->vertexCount;
        geometry.componentType = GPU::ComponentType::ctFloat;
        uint32_t triangles = draw.mesh->vertexCount / 3;
        if (draw.mesh->indexBuffer && draw.mesh->indexCount > 0) {
            geometry.indexBuffer = draw.mesh->indexBuffer;
            geometry.indexFormat = draw.mesh->indexFormat;
            geometry.indexCount = draw.mesh->indexCount;
            triangles = draw.mesh->indexCount / 3;
        }
        if (triangles == 0) continue;
        GPU::BottomLevelAccelerationStructureDescriptor desc{};
        desc.geometries = {geometry};
        desc.buildFlags = GPU::AccelerationStructureBuildFlag::preferFastTrace;
        auto blas = device_->createBottomLevelAccelerationStructure(desc);
        if (!blas) continue;
        meshes.emplace(draw.mesh, MeshEntry{blas, triangles, positions, indices});
        builds.emplace_back(blas, desc);
    }
    meshes_ = std::move(meshes);

    // Normal offsets per mesh, materials and instances.
    std::map<const GpuMesh*, uint32_t> normalOffsets;
    uint32_t triangleTotal = 0;
    for (const auto& [mesh, entry] : meshes_) {
        normalOffsets[mesh] = triangleTotal;
        triangleTotal += entry.triangleCount;
    }
    std::map<const GpuMaterial*, uint32_t> materialIndex;
    std::vector<MaterialInfo> materials;
    std::map<const GPU::Texture*, int32_t> textureIndex;
    std::vector<const GpuMaterial*> materialDraws;  // by material index
    textures_.clear();
    std::vector<InstanceInfo> instanceInfo;
    GPU::TopLevelAccelerationStructureDescriptor tlasDesc{};
    tlasDesc.buildFlags = GPU::AccelerationStructureBuildFlag::preferFastTrace;
    for (const auto& draw : draws) {
        const auto meshIt = meshes_.find(draw.mesh);
        if (meshIt == meshes_.end()) continue;
        auto [matIt, added] = materialIndex.emplace(draw.material, static_cast<uint32_t>(materials.size()));
        if (added) {
            MaterialInfo info{};
            info.baseColor[0] = info.baseColor[1] = info.baseColor[2] = info.baseColor[3] = 1.0f;
            info.roughness = 0.8f;
            info.ior = 1.5f;
            info.texture = -1;
            const auto& average = draw.material->baseColorTextureAverage;
            for (int c = 0; c < 3; ++c) info.average[c] = average[(size_t)c];
            info.average[3] = 1.0f;
            info.normalTexture = -1;
            info.mrTexture = -1;
            info.normalScale = 1.0f;
            // Textures are bound below, once every material is known.
            materialDraws.push_back(draw.material);
            if (const float* slot = renderer.materialUniforms(draw.material)) {
                for (int c = 0; c < 4; ++c) info.baseColor[c] = slot[c];
                for (int c = 0; c < 4; ++c) {
                    info.uvRow0[c] = slot[4 + c];
                    info.uvRow1[c] = slot[8 + c];
                }
                info.normalScale = slot[14];
                for (int c = 0; c < 4; ++c) {
                    info.normalUvRow0[c] = slot[84 + c];
                    info.normalUvRow1[c] = slot[88 + c];
                }
                info.worldMapping = slot[81];
                info.worldMappingUp = slot[82];
                info.macroVariation = slot[81] > 0.0f ? slot[83] : 0.0f;
                info.metallic = slot[12];
                info.roughness = slot[13];
                info.unlit = slot[17];
                info.doubleSided = draw.material->doubleSided ? 1.0f : 0.0f;
                for (int c = 0; c < 3; ++c) info.emissive[c] = slot[24 + c];
                info.ior = slot[28] > 1.0f ? slot[28] : 1.5f;
                info.transmission = draw.material->alphaBlend ? slot[57] : 0.0f;
                // Alpha-masked (slot 15: alpha mode 1): alpha-tested hits.
                info.alphaCutoff = std::abs(slot[15] - 1.0f) < 0.5f ? std::max(slot[16], 1e-4f) : 0.0f;
            }
            materials.push_back(info);
        }
        const double* m = draw.worldTransform.data;  // row-major
        GPU::AccelerationStructureInstance instance{};
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 4; ++c) instance.transform[r][c] = static_cast<float>(m[r * 4 + c]);
        }
        instance.instanceId = static_cast<uint32_t>(instanceInfo.size());
        const bool glass = materials[matIt->second].transmission > 0.0f;
        // Shadow catchers (unlit mode 2): camera rays only (path_tracer.metal's MASK_CATCHER).
        const bool catcher = materials[matIt->second].unlit > 1.5f;
        instance.mask = catcher ? 4 : glass ? 2 : 1;
        // Alpha-masked: candidate hits are alpha tested in the kernel.
        instance.opaque = materials[matIt->second].alphaCutoff <= 0.0f;
        instance.blas = meshIt->second.blas;
        tlasDesc.instances.push_back(instance);

        // Normal matrix: the inverse transpose of the 3x3.
        const double a = m[0], b = m[1], c = m[2], d = m[4], e = m[5], f = m[6], g = m[8], h = m[9], k = m[10];
        const double det = a * (e * k - f * h) - b * (d * k - f * g) + c * (d * h - e * g);
        const double inv = std::abs(det) > 1e-30 ? 1.0 / det : 0.0;
        const double cof[3][3] = {{(e * k - f * h), -(d * k - f * g), (d * h - e * g)},
                                  {-(b * k - c * h), (a * k - c * g), -(a * h - b * g)},
                                  {(b * f - c * e), -(a * f - c * d), (a * e - b * d)}};
        InstanceInfo info{};
        for (int r = 0; r < 3; ++r) {
            for (int cc = 0; cc < 3; ++cc) info.normalMatrix[r][cc] = static_cast<float>(cof[r][cc] * inv);
        }
        info.normalOffset = normalOffsets[draw.mesh];
        for (int r = 0; r < 3; ++r) {
            for (int cc = 0; cc < 3; ++cc) info.model[r][cc] = static_cast<float>(m[r * 4 + cc]);
        }
        info.material = matIt->second;
        instanceInfo.push_back(info);
    }
    // Textures, while there are bindings for them (WebGPU has 15): every
    // material's base colour first, then normal maps, then metallic-roughness,
    // so a scene with more textures than bindings keeps its colours (beyond
    // them: the base colour's average, no normal or roughness detail).
    const auto bind = [&](const std::shared_ptr<GPU::Texture>& texture) {
        if (!texture) return int32_t(-1);
        auto [texIt, newTexture] = textureIndex.emplace(texture.get(), static_cast<int32_t>(textures_.size()));
        if (newTexture) {
            if (textures_.size() < (webPipeline_ ? MAX_WEB_TEXTURES : MAX_TEXTURES)) {
                textures_.push_back(texture);
            } else {
                texIt->second = -1;
            }
        }
        return texIt->second;
    };
    for (size_t i = 0; i < materials.size(); ++i) {
        materials[i].texture = bind(materialDraws[i]->baseColorTexture);
        if (materials[i].texture < 0) {
            for (int c = 0; c < 3; ++c) materials[i].baseColor[c] *= materials[i].average[c];
        }
    }
    // (The tracer has TEXCOORD_0 only: textures on TEXCOORD_1 are left out.)
    const auto uv1Of = [&](size_t i) {
        const float* uniforms = renderer.materialUniforms(materialDraws[i]);
        return uniforms ? static_cast<uint32_t>(uniforms[92]) : 0u;
    };
    for (size_t i = 0; i < materials.size(); ++i) {
        if (!(uv1Of(i) & (1u << 2))) materials[i].normalTexture = bind(materialDraws[i]->normalTexture);
    }
    for (size_t i = 0; i < materials.size(); ++i) {
        if (!(uv1Of(i) & (1u << 1))) materials[i].mrTexture = bind(materialDraws[i]->metallicRoughnessTexture);
    }
    if (tlasDesc.instances.empty()) return false;

    // Emissive instances' triangles: the light list (also when only
    // transforms changed: it's in world space).
    struct EmissiveDraw {
        const GpuMesh* mesh;
        uint32_t offset;
        uint32_t triangles;
        const double* transform;
        float radiance[3];
        bool doubleSided;
    };
    std::vector<EmissiveDraw> emissiveDraws;
    uint32_t emissiveTotal = 0;
    if (emissivePipeline_) {
        size_t instance = 0;
        for (const auto& draw : draws) {
            const auto meshIt = meshes_.find(draw.mesh);
            if (meshIt == meshes_.end()) continue;
            InstanceInfo& info = instanceInfo[instance++];
            const MaterialInfo& material = materials[info.material];
            const float strength = std::max(material.emissive[0], std::max(material.emissive[1], material.emissive[2]));
            if (strength <= 0.0f || material.unlit > 0.5f || material.transmission > 0.0f) continue;
            const uint32_t triangles = meshIt->second.triangleCount;
            if (emissiveTotal + triangles > MAX_EMISSIVE_TRIANGLES) continue;
            info.lightOffset = emissiveTotal + 1;
            emissiveDraws.push_back({draw.mesh, emissiveTotal, triangles, draw.worldTransform.data,
                                     {material.emissive[0], material.emissive[1], material.emissive[2]},
                                     material.doubleSided > 0.5f});
            emissiveTotal += triangles;
        }
    }
    triangles_ = triangleTotal;
    instanceCount_ = static_cast<uint32_t>(tlasDesc.instances.size());

    // (Copied from on WebGPU, into webData_.)
    const auto tableUsage = (GPU::BufferUsage)(uint32_t(GPU::BufferUsage::storage) | uint32_t(GPU::BufferUsage::copySrc));
    if (!transformsOnly) {
        if (webPipeline_) {
            // One buffer of TRI_STRIDE vec4s per triangle (path_tracer.wgsl).
            normals_ = device_->createBuffer(std::max<uint64_t>(triangleTotal, 1) * WEB_TRI_BYTES, GPU::BufferUsage::storage);
            uvs_ = vertexNormals_ = tangents_ = normals_;
        } else {
            normals_ = device_->createBuffer(std::max<uint64_t>(triangleTotal, 1) * 16, GPU::BufferUsage::storage);
            uvs_ = device_->createBuffer(std::max<uint64_t>(triangleTotal, 1) * 32, GPU::BufferUsage::storage);
            vertexNormals_ = device_->createBuffer(std::max<uint64_t>(triangleTotal, 1) * 48, GPU::BufferUsage::storage);
            tangents_ = device_->createBuffer(std::max<uint64_t>(triangleTotal, 1) * 16, GPU::BufferUsage::storage);
        }
        if (!vertexNormals_ || !tangents_) return false;
        materials_ = device_->createBuffer(materials.size() * sizeof(MaterialInfo), tableUsage, materials.data());
        masked_ = std::any_of(materials.begin(), materials.end(), [](const MaterialInfo& m) { return m.alphaCutoff > 0.0f; });
    }
    instances_ = device_->createBuffer(instanceInfo.size() * sizeof(InstanceInfo), tableUsage, instanceInfo.data());
    tlas_ = device_->createTopLevelAccelerationStructure(tlasDesc);
    if (!normals_ || !uvs_ || !materials_ || !instances_ || !tlas_) return false;

    // Build: new mesh structures, then normals of every mesh, then the scene.
    auto encoder = device_->createCommandEncoder();
    if (!encoder) return false;
    std::vector<std::shared_ptr<GPU::Buffer>> keepAlive;
    for (auto& [blas, desc] : builds) {
        auto scratch = device_->createBuffer(std::max<uint64_t>(blas->getBuildScratchSize(), 16), GPU::BufferUsage::storage);
        keepAlive.push_back(scratch);
        encoder->buildAccelerationStructure(blas, desc, scratch);
    }
    std::vector<std::shared_ptr<GPU::BindGroup>> groups;
    // (The same meshes as before when only transforms changed: their
    // normals and coordinates are still in the buffers.)
    if (auto pass = transformsOnly ? nullptr : encoder->beginComputePass()) {
        pass->setPipeline(normalsPipeline_);
        for (const auto& [mesh, entry] : meshes_) {
            uint32_t uvStride = 8;
            const uint32_t uvKind = uvFormat(*mesh, uvStride);
            uint32_t normalStride = 12;
            const uint32_t normalKind = normalFormat(*mesh, normalStride);
            NormalParams params{entry.triangleCount, normalOffsets[mesh],
                                !mesh->indexBuffer || mesh->indexCount == 0
                                    ? 0u
                                    : (mesh->indexFormat == GPU::IndexFormat::uint16 ? 1u : 2u),
                                12u, uvKind, uvStride, normalKind, normalStride};
            auto paramsBuffer = device_->createBuffer(sizeof(params), GPU::BufferUsage::uniform, &params);
            keepAlive.push_back(paramsBuffer);
            const auto& positions = mesh->vertexBuffers[Renderer::VERTEX_SLOT_POSITION];
            const auto& indices = mesh->indexBuffer ? mesh->indexBuffer : positions;
            const auto& texcoords = uvKind != 0 ? mesh->vertexBuffers[Renderer::VERTEX_SLOT_TEXCOORD0] : positions;
            const auto& vertexNormalsIn = normalKind != 0 ? mesh->vertexBuffers[Renderer::VERTEX_SLOT_NORMAL] : positions;
            GPU::BindGroupDescriptor desc{};
            desc.layout = normalsLayout_;
            if (webPipeline_) {
                // (Storage bindings are whole 4-byte words; campello_gpu pads
                // WebGPU buffers to them, e.g. three 16-bit indices.)
                const auto words = [](const std::shared_ptr<GPU::Buffer>& b) { return (b->getLength() + 3) / 4 * 4; };
                desc.entries = {{0, GPU::BufferBinding{positions, 0, words(positions)}},
                                {1, GPU::BufferBinding{indices, 0, words(indices)}},
                                {2, GPU::BufferBinding{normals_, 0, normals_->getLength()}},
                                {3, GPU::BufferBinding{paramsBuffer, 0, sizeof(params)}},
                                {4, GPU::BufferBinding{texcoords, 0, words(texcoords)}},
                                {5, GPU::BufferBinding{vertexNormalsIn, 0, words(vertexNormalsIn)}}};
            } else {
                desc.entries = {{0, GPU::BufferBinding{positions, 0, positions->getLength()}},
                                {1, GPU::BufferBinding{indices, 0, indices->getLength()}},
                                {2, GPU::BufferBinding{normals_, 0, normals_->getLength()}},
                                {3, GPU::BufferBinding{paramsBuffer, 0, sizeof(params)}},
                                {4, GPU::BufferBinding{texcoords, 0, texcoords->getLength()}},
                                {5, GPU::BufferBinding{uvs_, 0, uvs_->getLength()}},
                                {6, GPU::BufferBinding{vertexNormalsIn, 0, vertexNormalsIn->getLength()}},
                                {7, GPU::BufferBinding{vertexNormals_, 0, vertexNormals_->getLength()}},
                                {8, GPU::BufferBinding{tangents_, 0, tangents_->getLength()}}};
            }
            auto group = device_->createBindGroup(desc);
            if (!group) continue;
            groups.push_back(group);
            pass->setBindGroup(0, group, {}, 0, 0);
            // Threadgroups are the pipeline's SIMD width (8 or more threads);
            // WebGPU's workgroups are 64.
            const uint32_t perGroup = webPipeline_ ? 64 : 8;
            pass->dispatchWorkgroups((entry.triangleCount + perGroup - 1) / perGroup, 1, 1);
        }
        pass->end();
    }
    {
        auto scratch = device_->createBuffer(std::max<uint64_t>(tlas_->getBuildScratchSize(), 16), GPU::BufferUsage::storage);
        keepAlive.push_back(scratch);
        encoder->buildAccelerationStructure(tlas_, tlasDesc, scratch);
    }
    std::shared_ptr<GPU::Buffer> emissives;
    if (emissiveTotal > 0) {
        emissives = device_->createBuffer(uint64_t(emissiveTotal) * sizeof(EmissiveTri),
                                          (GPU::BufferUsage)(uint32_t(GPU::BufferUsage::storage) | uint32_t(GPU::BufferUsage::copySrc)));
        if (emissives) {
            if (auto pass = encoder->beginComputePass()) {
                pass->setPipeline(emissivePipeline_);
                for (const auto& e : emissiveDraws) {
                    EmissiveParams params{};
                    params.triangleCount = e.triangles;
                    params.outOffset = e.offset;
                    params.indexFormat = !e.mesh->indexBuffer || e.mesh->indexCount == 0
                                             ? 0u
                                             : (e.mesh->indexFormat == GPU::IndexFormat::uint16 ? 1u : 2u);
                    params.vertexStride = 12;
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 4; ++c) params.model[r][c] = static_cast<float>(e.transform[r * 4 + c]);
                    }
                    for (int c = 0; c < 3; ++c) params.radiance[c] = e.radiance[c];
                    params.radiance[3] = e.doubleSided ? 1.0f : 0.0f;
                    auto paramsBuffer = device_->createBuffer(sizeof(params), GPU::BufferUsage::uniform, &params);
                    keepAlive.push_back(paramsBuffer);
                    const auto& positions = e.mesh->vertexBuffers[Renderer::VERTEX_SLOT_POSITION];
                    const auto& indices = e.mesh->indexBuffer ? e.mesh->indexBuffer : positions;
                    GPU::BindGroupDescriptor desc{};
                    desc.layout = emissiveLayout_;
                    // (WebGPU: bindings 10..13, whole words; path_tracer_setup.wgsl.)
                    const uint32_t first = webPipeline_ ? 10 : 0;
                    const auto bytes = [this](const std::shared_ptr<GPU::Buffer>& b) {
                        return webPipeline_ ? (b->getLength() + 3) / 4 * 4 : b->getLength();
                    };
                    desc.entries = {{first, GPU::BufferBinding{positions, 0, bytes(positions)}},
                                    {first + 1, GPU::BufferBinding{indices, 0, bytes(indices)}},
                                    {first + 2, GPU::BufferBinding{emissives, 0, emissives->getLength()}},
                                    {first + 3, GPU::BufferBinding{paramsBuffer, 0, sizeof(params)}}};
                    auto group = device_->createBindGroup(desc);
                    if (!group) continue;
                    groups.push_back(group);
                    pass->setBindGroup(0, group, {}, 0, 0);
                    const uint32_t perGroup = webPipeline_ ? 64 : 8;
                    pass->dispatchWorkgroups((e.triangles + perGroup - 1) / perGroup, 1, 1);
                }
                pass->end();
            }
        }
    }
    auto fence = device_->createFence();
    device_->submit(encoder->finish(), fence);
    if (fence) fence->wait();

    // The lights' distribution by power (luminance x area), each entry's
    // probability the step of the stored float distribution (as the sky's).
    emissiveCount_ = 0;
    emissives_.reset();
    lightTable_.reset();
    if (emissives) {
        std::vector<EmissiveTri> tris(emissiveTotal);
        if (emissives->download(0, tris.size() * sizeof(EmissiveTri), tris.data())) {
            std::vector<double> power(emissiveTotal);
            double total = 0.0;
            for (uint32_t i = 0; i < emissiveTotal; ++i) {
                const double luminance = 0.2126 * tris[i].radiance[0] + 0.7152 * tris[i].radiance[1] + 0.0722 * tris[i].radiance[2];
                power[i] = std::isfinite(luminance) && luminance > 0.0 && tris[i].radiance[3] > 0.0f ? luminance * tris[i].radiance[3] : 0.0;
                total += power[i];
            }
            if (total > 0.0) {
                std::vector<float> table(size_t(emissiveTotal) * 2);
                double running = 0.0;
                for (uint32_t i = 0; i < emissiveTotal; ++i) {
                    running += power[i];
                    table[i * 2] = static_cast<float>(running / total);
                }
                table[size_t(emissiveTotal - 1) * 2] = 1.0f;
                for (uint32_t i = 0; i < emissiveTotal; ++i) {
                    table[i * 2 + 1] = static_cast<float>(double(table[i * 2]) - (i > 0 ? double(table[(i - 1) * 2]) : 0.0));
                }
                lightTable_ = device_->createBuffer(table.size() * sizeof(float), tableUsage, table.data());
                if (lightTable_) {
                    emissives_ = emissives;
                    emissiveCount_ = emissiveTotal;
                }
            }
        }
    }
    return true;
}

bool PathTracer::sampleInFlight() const {
    return inFlight_.size() >= MAX_IN_FLIGHT && inFlight_.front().fence && !inFlight_.front().fence->isSignaled();
}

void PathTracer::retire(size_t keep) const {
    while (!inFlight_.empty()) {
        Dispatch& oldest = inFlight_.front();
        if (oldest.fence && !oldest.fence->isSignaled()) {
            if (inFlight_.size() <= keep) break;
            oldest.fence->wait();
        }
        timeDispatch(oldest);
        inFlight_.pop_front();
    }
}

void PathTracer::waitForSample() const {
    retire(0);
}

void PathTracer::collectTiming() const {
    retire(MAX_IN_FLIGHT);  // (only what finished)
}

void PathTracer::timeDispatch(const Dispatch& dispatch) const {
    if (!dispatch.commands) return;
    const uint64_t ns = dispatch.commands->getGPUExecutionTime();
    if (ns == 0) return;  // not measured by this backend
    const double samples = std::max<uint32_t>(dispatch.samples, 1);
    // (A band: its time scaled to the whole image's.)
    lastSampleGpuMs_ = static_cast<double>(ns) * 1e-6 / samples / dispatch.share;
    if (dispatch.pixels > 0) {
        nsPerPixelSample_ = static_cast<double>(ns) / samples / static_cast<double>(dispatch.pixels);
        for (uint32_t r = dispatch.row; r < dispatch.row + dispatch.rows && r < rowCost_.size(); ++r) rowCost_[r] = nsPerPixelSample_;
    }
    imageGpuMs_ += static_cast<double>(ns) * 1e-6;
    imageTimedSamples_ += dispatch.samples * dispatch.share;
    // The converged pixels (setNoiseTarget()): only with a target, as
    // reading the counter back waits for the GPU's queue.
    uint32_t count[4] = {0, 0, 0, 0};
    if (noiseTarget_ > 0.0f && dispatch.converged && dispatch.converged->download(0, sizeof(count), count)) {
        convergedPixels_ = count[0];
        convergedOf_ = static_cast<uint32_t>(dispatch.pixels);
    }
}

PathTracer::Stats PathTracer::stats() const {
    collectTiming();
    Stats out;
    out.sampleGpuMs = lastSampleGpuMs_;
    out.averageSampleGpuMs = imageTimedSamples_ > 0.0 ? imageGpuMs_ / imageTimedSamples_ : 0.0;
    out.rebuildMs = rebuildMs_;
    out.denoiseMs = denoiseMs_;
    out.firstDenoisedMs = firstDenoisedMs_;
    out.triangles = triangles_;
    out.instances = instanceCount_;
    out.samplesPerRender = lastRenderSamples_;
    out.convergedPixels = convergedPixels_;
    out.tracedPixels = convergedOf_;
    out.fullRebuilds = fullRebuilds_;
    out.transformRebuilds = transformRebuilds_;
    return out;
}

void PathTracer::setPortals(std::vector<Portal> portals) {
    portals_ = std::move(portals);
    portalsDirty_ = true;
    restart();
}

std::vector<PathTracer::Portal> PathTracer::portalsFromGlass(const RenderScene& scene, const Renderer& renderer) {
    std::vector<Portal> out;
    for (const auto& draw : scene.transparent) {
        if (!draw.mesh || !draw.material || !draw.mesh->hasBounds || !draw.material->alphaBlend) continue;
        const float* slot = renderer.materialUniforms(draw.material);
        if (!slot || slot[57] <= 0.0f) continue;  // not transmissive: not glass to the tracer
        const auto& lo = draw.mesh->boundsMin;
        const auto& hi = draw.mesh->boundsMax;
        const double extent[3] = {double(hi[0]) - lo[0], double(hi[1]) - lo[1], double(hi[2]) - lo[2]};
        int thin = 0;
        for (int a = 1; a < 3; ++a) {
            if (extent[a] < extent[thin]) thin = a;
        }
        const int a1 = (thin + 1) % 3, a2 = (thin + 2) % 3;
        if (extent[a1] <= 0.0 || extent[a2] <= 0.0 || extent[thin] > 0.1 * std::min(extent[a1], extent[a2])) continue;
        // The rectangle through the middle of the bounds, to world space
        // (row-major: world = M * p).
        double corner[3] = {lo[0], lo[1], lo[2]};
        corner[thin] = 0.5 * (double(lo[thin]) + hi[thin]);
        double e1[3] = {0, 0, 0}, e2[3] = {0, 0, 0};
        e1[a1] = extent[a1];
        e2[a2] = extent[a2];
        const double* m = draw.worldTransform.data;
        const auto point = [&](const double* p) {
            return VM::Vector3<double>(m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3],
                                       m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7],
                                       m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11]);
        };
        const auto vector = [&](const double* v) {
            return VM::Vector3<double>(m[0] * v[0] + m[1] * v[1] + m[2] * v[2], m[4] * v[0] + m[5] * v[1] + m[6] * v[2],
                                       m[8] * v[0] + m[9] * v[1] + m[10] * v[2]);
        };
        out.push_back(Portal{point(corner), vector(e1), vector(e2)});
    }
    return out;
}

bool PathTracer::buildEnvironmentTable(const std::shared_ptr<GPU::Texture>& environment) {
    envTableSource_ = environment.get();
    envResolution_ = 0;
    if ((!envPipeline_ && !webEnvPipeline_) || !environment) return false;
    constexpr uint32_t R = ENV_RESOLUTION;
    constexpr uint32_t count = 6 * R * R;
    auto weights = device_->createBuffer(count * sizeof(float), (GPU::BufferUsage)(uint32_t(GPU::BufferUsage::storage) |
                                                                                    uint32_t(GPU::BufferUsage::copySrc)));
    EnvParams params{R, {0, 0, 0}};
    auto paramsBuffer = device_->createBuffer(sizeof(params), GPU::BufferUsage::uniform, &params);
    if (!weights || !paramsBuffer) return false;
    GPU::BindGroupDescriptor desc{};
    desc.layout = envLayout_;
    if (webEnvPipeline_) {
        desc.entries = {{20, GPU::BufferBinding{weights, 0, weights->getLength()}},
                        {21, GPU::BufferBinding{paramsBuffer, 0, sizeof(params)}},
                        {22, environment},
                        {23, webEnvSampler_}};
    } else {
        desc.entries = {{0, GPU::BufferBinding{weights, 0, weights->getLength()}},
                        {1, GPU::BufferBinding{paramsBuffer, 0, sizeof(params)}},
                        {0, environment}};
    }
    auto group = device_->createBindGroup(desc);
    auto encoder = device_->createCommandEncoder();
    if (!group || !encoder) return false;
    if (webEnvPipeline_) {
        if (auto pass = encoder->beginComputePass()) {
            pass->setPipeline(webEnvPipeline_);
            pass->setBindGroup(0, group, {}, 0, 0);
            pass->dispatchWorkgroups((6 * R + 7) / 8, (R + 7) / 8, 1);
            pass->end();
        }
    } else if (auto pass = encoder->beginRayTracingPass()) {
        pass->setPipeline(envPipeline_);
        pass->setBindGroup(0, group);
        pass->traceRays(6 * R, R, 1);
        pass->end();
    }
    auto fence = device_->createFence();
    device_->submit(encoder->finish(), fence);
    if (fence) fence->wait();
    std::vector<float> w(count);
    if (!weights->download(0, count * sizeof(float), w.data())) return false;

    // Probabilities, with a floor so no texel is impossible (the BSDF's
    // directions cover the sky regardless: this only keeps the light
    // samples' densities finite).
    double total = 0.0;
    for (float& x : w) {
        if (!std::isfinite(x) || x < 0.0f) x = 0.0f;
        total += x;
    }
    if (total <= 0.0) return false;  // a black sky: nothing to sample
    const double floor = total / count * 1e-3;
    total = 0.0;
    for (float& x : w) {
        x = static_cast<float>(std::max<double>(x, floor));
        total += x;
    }

    // The cumulative distribution, inverted by a binary search in the
    // shader (sampleEnvironment()). Each texel's probability is the step
    // of the stored (float) distribution, so the densities the shader
    // reports are exactly those it samples with, even where rounding
    // leaves a texel no step (then never picked, density 0: the BSDF's
    // directions cover it alone).
    std::vector<EnvTexel> table(count);
    double running = 0.0;
    for (uint32_t i = 0; i < count; ++i) {
        running += w[i];
        table[i].cdf = static_cast<float>(running / total);
    }
    table[count - 1].cdf = 1.0f;  // whatever the rounding: every u < 1 finds a texel
    for (uint32_t i = 0; i < count; ++i) {
        table[i].pdf = static_cast<float>(double(table[i].cdf) - (i > 0 ? double(table[i - 1].cdf) : 0.0));
    }
    envTable_ = device_->createBuffer(table.size() * sizeof(EnvTexel),
                                      (GPU::BufferUsage)(uint32_t(GPU::BufferUsage::storage) | uint32_t(GPU::BufferUsage::copySrc)),
                                      table.data());
    if (!envTable_) return false;
    envResolution_ = R;
    return true;
}

bool PathTracer::gatherWebData(const std::shared_ptr<GPU::CommandEncoder>& encoder, bool envSampled, uint32_t portalCount) {
    // The sections, in order (path_tracer.wgsl): instances, materials, the
    // sky's table, portals, emissive triangles, their distribution; each
    // from a vec4 boundary.
    const std::shared_ptr<GPU::Buffer> sources[6] = {instances_, materials_, envSampled ? envTable_ : nullptr,
                                                     portalCount > 0 ? portalBuffer_ : nullptr,
                                                     emissiveCount_ > 0 ? emissives_ : nullptr,
                                                     emissiveCount_ > 0 ? lightTable_ : nullptr};
    uint64_t key = 1469598103934665603ull;
    for (const auto& source : sources) {
        const void* p = source.get();
        mix(key, &p, sizeof(p));
    }
    const uint32_t rebuilds[2] = {fullRebuilds_, transformRebuilds_};
    mix(key, rebuilds, sizeof(rebuilds));
    if (webData_ && key == webDataKey_) return true;
    uint64_t offsets[6] = {};
    uint64_t total = 0;
    for (int i = 0; i < 6; ++i) {
        offsets[i] = total;
        if (sources[i]) total += (sources[i]->getLength() + 15) / 16 * 16;
    }
    webData_ = device_->createBuffer(std::max<uint64_t>(total, 16),
                                     (GPU::BufferUsage)(uint32_t(GPU::BufferUsage::storage) | uint32_t(GPU::BufferUsage::copyDst)));
    if (!webData_) return false;
    for (int i = 0; i < 6; ++i) {
        if (sources[i]) encoder->copyBufferToBuffer(sources[i], 0, webData_, offsets[i], sources[i]->getLength() / 4 * 4);
    }
    // In vec4s: materials, the sky's table, portals, emissives, their distribution.
    for (int i = 0; i < 5; ++i) webOffsets_[i] = static_cast<uint32_t>(offsets[i + 1] / 16);
    webDataKey_ = key;
    return true;
}

bool PathTracer::traceReflections(const RenderScene& scene, const Renderer& renderer, const GBufferTargets& gbuffer) {
    if (webPipeline_) return false;  // (WebGPU: images only; path_tracer.wgsl)
    if (!supported() || !gbuffer.normalRoughness || !gbuffer.depth || gbuffer.width == 0 || gbuffer.height == 0) return false;
    reflectionGBuffer_ = &gbuffer;
    const bool ok = render(scene, renderer, gbuffer.width, gbuffer.height);
    reflectionGBuffer_ = nullptr;
    return ok;
}

bool PathTracer::traceGlobalIllumination(const RenderScene& scene, const Renderer& renderer, const GBufferTargets& gbuffer) {
    if (webPipeline_) return false;  // (WebGPU: images only; path_tracer.wgsl)
    if (!supported() || !gbuffer.normalRoughness || !gbuffer.depth || gbuffer.width == 0 || gbuffer.height == 0) return false;
    reflectionGBuffer_ = &gbuffer;
    giRequest_ = true;
    const bool ok = render(scene, renderer, gbuffer.width, gbuffer.height);
    giRequest_ = false;
    reflectionGBuffer_ = nullptr;
    return ok;
}

bool PathTracer::traceProbeRays(const RenderScene& scene, const Renderer& renderer, const ProbeRays& rays) {
    if (webPipeline_) return false;  // (WebGPU: images only; path_tracer.wgsl)
    const uint32_t probes = rays.count[0] * rays.count[1] * rays.count[2];
    if (!supported() || probes == 0 || rays.raysPerProbe == 0) return false;
    probeRequest_ = &rays;
    const bool ok = render(scene, renderer, rays.raysPerProbe, probes);
    probeRequest_ = nullptr;
    return ok;
}

bool PathTracer::render(const RenderScene& sceneIn, const Renderer& renderer, uint32_t width, uint32_t height) {
    if (!supported() || width == 0 || height == 0) return false;
    // Skinned draws posed this frame (SkinnedMeshes): their meshes change
    // every frame, so the structures and normals are rebuilt.
    if (!skinned_) skinned_ = std::make_unique<SkinnedMeshes>(device_);
    const RenderScene scene = skinned_->pose(sceneIn);
    const bool posed = skinned_->posedDraws() > 0;
    // Reflections and probe rays (one sample, their own output; the
    // progressive image's state untouched).
    const bool reflectionPass = reflectionGBuffer_ != nullptr || probeRequest_ != nullptr;
    // Room for this call's work: at most one earlier call's still on the
    // GPU (it uses the other slot's uniforms). Rebuilds and new buffers
    // below wait for all of it.
    retire(MAX_IN_FLIGHT - 1);

    // What the image depends on besides the camera, by the work a change
    // needs: the draws' meshes and materials (a full rebuild), their
    // transforms (the instances and the scene's structure), and the
    // lights and lighting settings (only a new image). Exposure isn't
    // among them: it applies to the average when it's shown.
    uint64_t geometryKey = 1469598103934665603ull;
    uint64_t transformKey = 1469598103934665603ull;
    for (const auto& draw : traced(scene)) {
        mix(geometryKey, &draw.mesh, sizeof(draw.mesh));
        const void* positions = draw.mesh->vertexBuffers[Renderer::VERTEX_SLOT_POSITION].get();
        mix(geometryKey, &positions, sizeof(positions));
        const void* indices = draw.mesh->indexBuffer.get();
        mix(geometryKey, &indices, sizeof(indices));
        mix(geometryKey, &draw.mesh->indexCount, sizeof(draw.mesh->indexCount));
        mix(geometryKey, &draw.material, sizeof(draw.material));
        const void* textures[3] = {draw.material->baseColorTexture.get(), draw.material->normalTexture.get(),
                                   draw.material->metallicRoughnessTexture.get()};
        mix(geometryKey, textures, sizeof(textures));
        if (const float* slot = renderer.materialUniforms(draw.material)) mix(geometryKey, slot, 93 * sizeof(float));
        mix(transformKey, draw.worldTransform.data, sizeof(double) * 16);
    }
    if (posed) {
        ++posedFrame_;
        mix(geometryKey, &posedFrame_, sizeof(posedFrame_));
    }
    uint64_t lightingKey = 1469598103934665603ull;
    for (const auto& light : scene.lights) {
        const double values[7] = {light.direction.x(), light.direction.y(), light.direction.z(),
                                  light.color.x(),     light.color.y(),     light.color.z(), light.intensity};
        mix(lightingKey, values, sizeof(values));
    }
    float clear[4];
    renderer.getClearColor(&clear[0], &clear[1], &clear[2], &clear[3]);
    const float settings[5] = {renderer.getEnvironmentIntensity(), clear[0], clear[1], clear[2],
                               renderer.getSkyboxEnabled() ? 1.0f : 0.0f};
    mix(lightingKey, settings, sizeof(settings));
    const auto environment = renderer.getEnvironmentMap();
    const void* envPtr = environment.get();
    mix(lightingKey, &envPtr, sizeof(envPtr));
    mix(lightingKey, &maxBounces_, sizeof(maxBounces_));

    uint64_t viewKey = 1469598103934665603ull;
    mix(viewKey, scene.camera.view.data, sizeof(double) * 16);
    mix(viewKey, scene.camera.projection.data, sizeof(double) * 16);
    mix(viewKey, &width, sizeof(width));
    mix(viewKey, &height, sizeof(height));
    mix(viewKey, &projection_, sizeof(projection_));

    if (!tlas_ || geometryKey != geometryKey_ || transformKey != transformKey_) {
        const bool transformsOnly = tlas_ && geometryKey == geometryKey_;
        waitForSample();  // (the structures and buffers in use)
        const auto start = std::chrono::steady_clock::now();
        if (!rebuild(scene, renderer, transformsOnly)) {
            tlas_.reset();  // a full rebuild next time
            return false;
        }
        rebuildMs_ = millisecondsSince(start);
        geometryKey_ = geometryKey;
        transformKey_ = transformKey;
        ++(transformsOnly ? transformRebuilds_ : fullRebuilds_);
        restart();
    }
    if (lightingKey != lightingKey_) {
        lightingKey_ = lightingKey;
        restart();
    }
    if (viewKey != viewKey_) {
        viewKey_ = viewKey;
        restart();
    }
    if (!environment) return false;
    if (environmentSampling_ && environment.get() != envTableSource_) {
        waitForSample();
        const auto start = std::chrono::steady_clock::now();
        buildEnvironmentTable(environment);
        rebuildMs_ += millisecondsSince(start);
        restart();
    }
    // (Reflections and probes don't use the image's buffers, only bind
    // them: no reallocation when their sizes alternate.)
    if (!accum_ || !output_ || (!reflectionPass && (width != width_ || height != height_))) {
        waitForSample();
        const auto readable = (GPU::BufferUsage)(uint32_t(GPU::BufferUsage::storage) | uint32_t(GPU::BufferUsage::copyDst) |
                                                 uint32_t(GPU::BufferUsage::copySrc));
        accum_ = device_->createBuffer((uint64_t)width * height * 16, readable);
        // (WebGPU: the moments after the guides, a vec4 each; path_tracer.wgsl.)
        aux_ = device_->createBuffer((uint64_t)width * height * (webPipeline_ ? 48 : 32), readable);
        moments_ = webPipeline_ ? aux_ : device_->createBuffer((uint64_t)width * height * 4, readable);
        if (webPipeline_) {
            webOut_ = device_->createBuffer(WEB_OUT_FIRST_BYTE + webRowBytes(width) * height, readable);
            if (!webOut_) return false;
        }
        output_ = device_->createTexture(GPU::TextureType::tt2d, GPU::PixelFormat::rgba8unorm, width, height, 1, 1, 1,
                                         (GPU::TextureUsage)(uint32_t(GPU::TextureUsage::storageBinding) |
                                                             uint32_t(GPU::TextureUsage::textureBinding) |
                                                             uint32_t(GPU::TextureUsage::copySrc) |
                                                             uint32_t(GPU::TextureUsage::copyDst)));
        width_ = width;
        height_ = height;
        restart();
        if (!accum_ || !aux_ || !moments_ || !output_) return false;
    }

    // The preview at reduced resolution (setPreviewResolution()): an
    // image's first samples, then it starts again at full resolution.
    // (Not for reflections: one sample per frame at the G-buffer's size.)
    const bool newImage = samples_ == 0 && bandRow_ == 0 && !reflectionPass;
    if (newImage) {
        previewActive_ = previewSamples_ > 0 && previewDivisor_ > 1;
        ++image_;
    } else if (!reflectionPass && previewActive_ && samples_ >= previewSamples_) {
        previewActive_ = false;
        restart();
        previewEnded_ = true;  // (the same image: its denoised preview still counts)
    }
    const uint32_t divisor = previewActive_ && !reflectionPass ? previewDivisor_ : 1;
    traceWidth_ = (width + divisor - 1) / divisor;
    traceHeight_ = (height + divisor - 1) / divisor;

    // Samples in this dispatch: the fixed count, or as many as the budget
    // holds at the last measured cost; never past the end of the preview
    // or of the first samples' fewer bounces (they change per phase).
    uint32_t samplesNow = samplesPerRender_;
    // Rows of the image this render() traces: all of them, or a band of
    // one sample when a whole sample doesn't fit the budget (and until a
    // sample started in bands is finished).
    uint32_t bandRows = traceHeight_;
    if (rowCost_.size() != traceHeight_) rowCost_.assign(traceHeight_, 0.0);  // (another size: measured again)
    if (bandRow_ >= traceHeight_) bandRow_ = 0;  // (the size changed)
    if (!reflectionPass && frameBudgetMs_ > 0.0) {
        const double pixelsPerRowMs = double(traceWidth_) * 1e-6;  // ns per pixel -> ms per row
        double imageMs = 0.0;  // one sample of the whole image, at the rows' measured costs
        for (uint32_t r = 0; r < traceHeight_; ++r) imageMs += rowCostNs(r) * pixelsPerRowMs;
        if (nsPerPixelSample_ <= 0.0) {
            samplesNow = 1;  // not measured yet: an eighth of the image to measure it
            bandRows = std::max<uint32_t>((traceHeight_ + 7) / 8, 1);
        } else if (bandRow_ == 0 && imageMs <= frameBudgetMs_) {
            samplesNow = static_cast<uint32_t>(std::clamp(std::floor(frameBudgetMs_ / imageMs), 1.0, 64.0));
        } else {
            samplesNow = 1;
            // As many rows as the budget holds at their costs; at least
            // 4k pixels and 8 rows (a dispatch has a fixed cost).
            const uint32_t minRows = std::max<uint32_t>(4096 / std::max<uint32_t>(traceWidth_, 1), 8);
            double ms = 0.0;
            uint32_t rows = 0;
            while (bandRow_ + rows < traceHeight_) {
                const double rowMs = rowCostNs(bandRow_ + rows) * pixelsPerRowMs;
                if (rows >= minRows && ms + rowMs > frameBudgetMs_) break;
                ms += rowMs;
                ++rows;
            }
            bandRows = std::max(rows, 1u);
        }
    } else if (bandRow_ > 0) {
        samplesNow = 1;  // the budget was turned off mid-sample: its remaining rows at once
    }
    bandRows = std::min(bandRows, traceHeight_ - bandRow_);
    if (previewActive_) samplesNow = std::min(samplesNow, previewSamples_ - samples_);
    if (samples_ < progressiveSamples_) samplesNow = std::min(samplesNow, progressiveSamples_ - samples_);
    samplesNow = reflectionPass ? 1u : std::max(samplesNow, 1u);

    TraceUniforms u{};
    const auto invViewProj = (scene.camera.projection * scene.camera.view).inverted();
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) u.invViewProj[c * 4 + r] = static_cast<float>(invViewProj.data[r * 4 + c]);
    }
    {
        // The eye from the view matrix (not CameraData::position, which a
        // caller may leave unset): camera rays start there.
        const auto eye = scene.camera.view.inverted() * VM::Vector4<double>(0.0, 0.0, 0.0, 1.0);
        u.cameraPos[0] = static_cast<float>(eye.x() / eye.w());
        u.cameraPos[1] = static_cast<float>(eye.y() / eye.w());
        u.cameraPos[2] = static_cast<float>(eye.z() / eye.w());
    }
    uint32_t lights = 0;
    for (const auto& light : scene.lights) {
        if (light.type != 0 || lights == 4) continue;  // directional lights, the first four
        const double len = std::sqrt(light.direction.x() * light.direction.x() + light.direction.y() * light.direction.y() +
                                     light.direction.z() * light.direction.z());
        if (len < 1e-12 || light.intensity <= 0.0f) continue;
        u.sunDirection[lights][0] = static_cast<float>(-light.direction.x() / len);
        u.sunDirection[lights][1] = static_cast<float>(-light.direction.y() / len);
        u.sunDirection[lights][2] = static_cast<float>(-light.direction.z() / len);
        u.sunDirection[lights][3] = std::cos(0.265f * 3.14159265f / 180.0f);  // the sun's disc
        u.sunRadiance[lights][0] = static_cast<float>(light.color.x()) * light.intensity;
        u.sunRadiance[lights][1] = static_cast<float>(light.color.y()) * light.intensity;
        u.sunRadiance[lights][2] = static_cast<float>(light.color.z()) * light.intensity;
        u.sunRadiance[lights][3] = 1.0f;
        ++lights;
    }
    u.params[0] = renderer.getEnvironmentIntensity();
    u.params[1] = renderer.getExposure();
    // Fewer bounces for the first samples (setProgressiveBounces()).
    const uint32_t bounces = samples_ < progressiveSamples_ ? std::min(progressiveBounces_, maxBounces_) : maxBounces_;
    u.params[2] = static_cast<float>(probeRequest_     ? probeBounces_ + 1
                                     : giRequest_     ? giBounces_ + 1
                                     : reflectionPass ? reflectionBounces_ + 1
                                                      : bounces);
    u.params[3] = static_cast<float>(reflectionPass ? reflectionFrame_++ : samples_);
    u.size[0] = traceWidth_;
    u.size[1] = traceHeight_;
    u.size[2] = renderer.getSkyboxEnabled() ? 1u : 0u;
    u.size[3] = probeRequest_ ? 3u : giRequest_ ? 4u : reflectionPass ? 2u : (projection_ == Projection::panorama ? 1u : 0u);
    if (probeRequest_) {
        const auto& r = *probeRequest_;
        u.probeOrigin[0] = static_cast<float>(r.origin.x());
        u.probeOrigin[1] = static_cast<float>(r.origin.y());
        u.probeOrigin[2] = static_cast<float>(r.origin.z());
        u.probeSpacing[0] = static_cast<float>(r.spacing.x());
        u.probeSpacing[1] = static_cast<float>(r.spacing.y());
        u.probeSpacing[2] = static_cast<float>(r.spacing.z());
        for (int k = 0; k < 3; ++k) u.probeCount[k] = r.count[k];
        u.probeCount[3] = r.raysPerProbe;
        std::copy(std::begin(r.rotation), std::end(r.rotation), u.probeRotation);
    }
    {
        // The camera's directions from its projection: straight ahead, and
        // towards the image's right and top edges (no handedness assumed).
        const auto unproject = [&](double x, double y) {
            const auto p = invViewProj * VM::Vector4<double>(x, y, 1.0, 1.0);
            const auto q = invViewProj * VM::Vector4<double>(x, y, 0.0, 1.0);
            return VM::Vector3<double>(p.x() / p.w() - q.x() / q.w(), p.y() / p.w() - q.y() / q.w(),
                                       p.z() / p.w() - q.z() / q.w());
        };
        const auto unit = [](VM::Vector3<double> v) {
            const double len = std::sqrt(v.x() * v.x() + v.y() * v.y() + v.z() * v.z());
            return len > 1e-30 ? VM::Vector3<double>(v.x() / len, v.y() / len, v.z() / len) : v;
        };
        const auto dot = [](const VM::Vector3<double>& a, const VM::Vector3<double>& b) {
            return a.x() * b.x() + a.y() * b.y() + a.z() * b.z();
        };
        const auto forward = unit(unproject(0.0, 0.0));
        auto up = unit(unproject(0.0, 0.5));
        up = unit(VM::Vector3<double>(up.x() - forward.x() * dot(up, forward), up.y() - forward.y() * dot(up, forward),
                                      up.z() - forward.z() * dot(up, forward)));
        auto right = unit(unproject(0.5, 0.0));
        right = unit(VM::Vector3<double>(right.x() - forward.x() * dot(right, forward) - up.x() * dot(right, up),
                                         right.y() - forward.y() * dot(right, forward) - up.y() * dot(right, up),
                                         right.z() - forward.z() * dot(right, forward) - up.z() * dot(right, up)));
        const auto store = [](float* out, const VM::Vector3<double>& v) {
            out[0] = static_cast<float>(v.x());
            out[1] = static_cast<float>(v.y());
            out[2] = static_cast<float>(v.z());
        };
        store(u.cameraForward, forward);
        store(u.cameraRight, right);
        store(u.cameraUp, up);
    }
    for (int c = 0; c < 3; ++c) u.clearColor[c] = std::pow(std::max(clear[c], 0.0f), 2.2f);  // display -> linear
    u.tuning[0] = indirectClamp_;
    u.tuning[2] = reflectionPass ? 0.0f : noiseTarget_;  // (reflections: every pixel every frame)
    u.tuning[3] = static_cast<float>(noiseMinSamples_);
    // This call's slot: the other slot's may still be read by the GPU.
    const uint32_t slot = slot_;
    slot_ = (slot_ + 1) % MAX_IN_FLIGHT;
    auto& converged = convergedSlots_[slot];
    if (!converged) {
        converged = device_->createBuffer(16, (GPU::BufferUsage)(uint32_t(GPU::BufferUsage::storage) |
                                                                 uint32_t(GPU::BufferUsage::copySrc) |
                                                                 uint32_t(GPU::BufferUsage::copyDst)));
        if (!converged) return false;
    }
    {
        uint32_t zero[4] = {0, 0, 0, 0};  // (this slot's last call is done: retired above)
        converged->upload(0, sizeof(zero), zero);
    }
    u.tuning[1] = sampler_ == Sampler::sobol ? 1.0f : 0.0f;
    const bool envSampled = environmentSampling_ && envResolution_ > 0 && envTable_;
    u.envSampling[0] = envSampled ? envResolution_ : 0u;
    if (portalsDirty_) {
        waitForSample();  // (the portal buffer is replaced)
        // Rectangles: unit, perpendicular axes and their lengths.
        std::vector<PortalInfo> infos;
        for (const auto& portal : portals_) {
            if (infos.size() == MAX_PORTALS) break;
            const double e1[3] = {portal.edge1.x(), portal.edge1.y(), portal.edge1.z()};
            double e2[3] = {portal.edge2.x(), portal.edge2.y(), portal.edge2.z()};
            const double l1 = std::sqrt(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]);
            if (l1 < 1e-9) continue;
            const double x[3] = {e1[0] / l1, e1[1] / l1, e1[2] / l1};
            const double along = e2[0] * x[0] + e2[1] * x[1] + e2[2] * x[2];
            for (int c = 0; c < 3; ++c) e2[c] -= x[c] * along;
            const double l2 = std::sqrt(e2[0] * e2[0] + e2[1] * e2[1] + e2[2] * e2[2]);
            if (l2 < 1e-9) continue;
            PortalInfo info{};
            info.corner[0] = static_cast<float>(portal.corner.x());
            info.corner[1] = static_cast<float>(portal.corner.y());
            info.corner[2] = static_cast<float>(portal.corner.z());
            for (int c = 0; c < 3; ++c) {
                info.axisX[c] = static_cast<float>(x[c]);
                info.axisY[c] = static_cast<float>(e2[c] / l2);
            }
            info.axisX[3] = static_cast<float>(l1);
            info.axisY[3] = static_cast<float>(l2);
            infos.push_back(info);
        }
        portalBuffer_ = infos.empty() ? nullptr
                                      : device_->createBuffer(infos.size() * sizeof(PortalInfo),
                                                              (GPU::BufferUsage)(uint32_t(GPU::BufferUsage::storage) |
                                                                                 uint32_t(GPU::BufferUsage::copySrc)),
                                                              infos.data());
        portalCount_ = portalBuffer_ ? static_cast<uint32_t>(infos.size()) : 0u;
        portalsDirty_ = false;
    }
    // Portals aim the sky's light samples: only with them on.
    const uint32_t portalCount = environmentSampling_ ? portalCount_ : 0u;
    u.envSampling[1] = portalCount;
    u.envSampling[2] = divisor;
    u.envSampling[3] = samplesNow;
    u.lights[0] = emissiveSampling_ ? emissiveCount_ : 0u;
    u.lights[1] = reflectionPass ? 0u : bandRow_;  // the band's first row
    u.lights[2] = masked_ ? 1u : 0u;  // else the plain intersector (Metal)
    u.camera[0] = projection_ == Projection::perspective ? apertureRadius_ : 0.0f;
    u.camera[1] = focusDistance_;
    u.camera[2] = static_cast<float>(toneMapping_);
    // WebGPU: the instances, materials and light tables gathered into one
    // buffer (before the trace, in its command encoder).
    std::shared_ptr<GPU::CommandEncoder> webEncoder;
    if (webPipeline_) {
        webEncoder = device_->createCommandEncoder();
        if (!webEncoder || !gatherWebData(webEncoder, envSampled, portalCount)) return false;
        std::copy(std::begin(webOffsets_), std::end(webOffsets_), u.webOffsets);
        u.webOffsets[5] = masked_ ? 1u : 0u;
        u.webOffsets[6] = width_;
        u.webOffsets[7] = height_;
    }
    auto& uniforms = uniformSlots_[slot];
    if (!uniforms) uniforms = device_->createBuffer(sizeof(TraceUniforms), GPU::BufferUsage::uniform);
    if (!uniforms) return false;
    uniforms->upload(0, sizeof(u), &u);

    std::shared_ptr<GPU::CommandEncoder> encoder;
    if (webPipeline_) {
        if (!blank_) {
            uint8_t white[4] = {255, 255, 255, 255};
            blank_ = device_->createTexture(GPU::TextureType::tt2d, GPU::PixelFormat::rgba8unorm, 1, 1, 1, 1, 1,
                                            (GPU::TextureUsage)(uint32_t(GPU::TextureUsage::textureBinding) |
                                                                uint32_t(GPU::TextureUsage::copyDst)));
            if (blank_) blank_->upload(0, 4, white);
        }
        GPU::BindGroupDescriptor desc{};
        desc.layout = traceLayout_;
        desc.entries = {{0, tlas_},
                        {1, GPU::BufferBinding{accum_, 0, accum_->getLength()}},
                        {2, GPU::BufferBinding{uniforms, 0, sizeof(TraceUniforms)}},
                        {3, GPU::BufferBinding{webData_, 0, webData_->getLength()}},
                        {4, GPU::BufferBinding{normals_, 0, normals_->getLength()}},
                        {5, GPU::BufferBinding{aux_, 0, aux_->getLength()}},
                        {6, GPU::BufferBinding{webOut_, 0, webOut_->getLength()}},
                        {7, environment},
                        {8, webEnvSampler_},
                        {9, webTexSampler_}};
        for (uint32_t i = 0; i < MAX_WEB_TEXTURES; ++i) {
            const auto& texture = i < textures_.size() ? textures_[i] : blank_;
            if (texture) desc.entries.push_back({FIRST_WEB_TEXTURE + i, texture});
        }
        auto group = device_->createBindGroup(desc);
        if (!group) return false;
        encoder = webEncoder;
        encoder->clearBuffer(webOut_, 0, 16);  // the converged-pixel count
        if (auto pass = encoder->beginComputePass()) {
            pass->setPipeline(webPipeline_);
            pass->setBindGroup(0, group, {}, 0, 0);
            pass->dispatchWorkgroups((traceWidth_ + 7) / 8, (bandRows + 7) / 8, 1);
            pass->end();
        }
        encoder->copyBufferToBuffer(webOut_, 0, converged, 0, 16);
        encoder->copyBufferToTexture(webOut_, WEB_OUT_FIRST_BYTE, webRowBytes(width_), output_, 0, 0);
    } else {
        GPU::BindGroupDescriptor desc{};
        desc.layout = traceLayout_;
        desc.entries = {{0, tlas_},
                        {1, GPU::BufferBinding{accum_, 0, accum_->getLength()}},
                        {2, GPU::BufferBinding{uniforms, 0, sizeof(TraceUniforms)}},
                        {3, GPU::BufferBinding{instances_, 0, instances_->getLength()}},
                        {4, GPU::BufferBinding{materials_, 0, materials_->getLength()}},
                        {5, GPU::BufferBinding{normals_, 0, normals_->getLength()}},
                        {6, GPU::BufferBinding{aux_, 0, aux_->getLength()}},
                        {7, GPU::BufferBinding{uvs_, 0, uvs_->getLength()}},
                        {8, envSampled ? GPU::BufferBinding{envTable_, 0, envTable_->getLength()}
                                       : GPU::BufferBinding{uvs_, 0, uvs_->getLength()}},  // unused without a table
                        {9, portalCount > 0 ? GPU::BufferBinding{portalBuffer_, 0, portalBuffer_->getLength()}
                                            : GPU::BufferBinding{uvs_, 0, uvs_->getLength()}},  // unused without portals
                        {10, GPU::BufferBinding{moments_, 0, moments_->getLength()}},
                        {11, GPU::BufferBinding{converged, 0, converged->getLength()}},
                        {12, GPU::BufferBinding{vertexNormals_, 0, vertexNormals_->getLength()}},
                        {13, GPU::BufferBinding{tangents_, 0, tangents_->getLength()}},
                        {14, emissiveCount_ > 0 ? GPU::BufferBinding{emissives_, 0, emissives_->getLength()}
                                                : GPU::BufferBinding{uvs_, 0, uvs_->getLength()}},  // unused without emitters
                        {15, emissiveCount_ > 0 ? GPU::BufferBinding{lightTable_, 0, lightTable_->getLength()}
                                                : GPU::BufferBinding{uvs_, 0, uvs_->getLength()}},
                        {0, output_},
                        {1, environment}};
        // Base colour textures; the rest of the bindings a 1x1 white texture.
        if (!blank_) {
            uint8_t white[4] = {255, 255, 255, 255};
            blank_ = device_->createTexture(GPU::TextureType::tt2d, GPU::PixelFormat::rgba8unorm, 1, 1, 1, 1, 1,
                                            (GPU::TextureUsage)(uint32_t(GPU::TextureUsage::textureBinding) |
                                                                uint32_t(GPU::TextureUsage::copyDst)));
            if (blank_) blank_->upload(0, 4, white);
        }
        for (uint32_t i = 0; i < MAX_TEXTURES; ++i) {
            const auto& texture = i < textures_.size() ? textures_[i] : blank_;
            if (texture) desc.entries.push_back({FIRST_TEXTURE + i, texture});
        }
        // Reflections' G-buffer and output, or 1 x 1 placeholders.
        if (!placeholderDepth_) {
            placeholderDepth_ = device_->createTexture(GPU::TextureType::tt2d, GPU::PixelFormat::depth32float, 1, 1, 1, 1, 1,
                                                       (GPU::TextureUsage)(uint32_t(GPU::TextureUsage::renderTarget) |
                                                                           uint32_t(GPU::TextureUsage::textureBinding)));
            placeholderReflection_ = device_->createTexture(GPU::TextureType::tt2d, GPU::PixelFormat::rgba16float, 1, 1, 1, 1, 1,
                                                            (GPU::TextureUsage)(uint32_t(GPU::TextureUsage::storageBinding) |
                                                                                uint32_t(GPU::TextureUsage::textureBinding)));
            if (!placeholderDepth_ || !placeholderReflection_) return false;
        }
        if (probeRequest_) {
            if (!probeRayTarget_ || probeRayTarget_->getWidth() != width || probeRayTarget_->getHeight() != height) {
                probeRayTarget_ = device_->createTexture(GPU::TextureType::tt2d, GPU::PixelFormat::rgba16float, width, height, 1, 1, 1,
                                                         (GPU::TextureUsage)(uint32_t(GPU::TextureUsage::storageBinding) |
                                                                             uint32_t(GPU::TextureUsage::textureBinding) |
                                                                             uint32_t(GPU::TextureUsage::copySrc)));
                if (!probeRayTarget_) return false;
            }
            desc.entries.push_back({66, placeholderReflection_});
            desc.entries.push_back({67, placeholderDepth_});
            desc.entries.push_back({68, probeRayTarget_});
        } else if (giRequest_) {
            if (!giTarget_ || giTarget_->getWidth() != 2 * width || giTarget_->getHeight() != height) {
                giTarget_ = device_->createTexture(GPU::TextureType::tt2d, GPU::PixelFormat::rgba16float, 2 * width, height, 1, 1, 1,
                                                   (GPU::TextureUsage)(uint32_t(GPU::TextureUsage::storageBinding) |
                                                                       uint32_t(GPU::TextureUsage::textureBinding) |
                                                                       uint32_t(GPU::TextureUsage::copySrc)));
                if (!giTarget_) return false;
            }
            desc.entries.push_back({66, reflectionGBuffer_->normalRoughness});
            desc.entries.push_back({67, reflectionGBuffer_->depth});
            desc.entries.push_back({68, giTarget_});
        } else if (reflectionPass) {
            if (!reflectionTarget_ || reflectionTarget_->getWidth() != width || reflectionTarget_->getHeight() != height) {
                reflectionTarget_ = device_->createTexture(GPU::TextureType::tt2d, GPU::PixelFormat::rgba16float, width, height, 1, 1, 1,
                                                           (GPU::TextureUsage)(uint32_t(GPU::TextureUsage::storageBinding) |
                                                                               uint32_t(GPU::TextureUsage::textureBinding) |
                                                                               uint32_t(GPU::TextureUsage::copySrc)));
                if (!reflectionTarget_) return false;
            }
            desc.entries.push_back({66, reflectionGBuffer_->normalRoughness});
            desc.entries.push_back({67, reflectionGBuffer_->depth});
            desc.entries.push_back({68, reflectionTarget_});
        } else {
            desc.entries.push_back({66, placeholderReflection_});
            desc.entries.push_back({67, placeholderDepth_});
            desc.entries.push_back({68, placeholderReflection_});
        }
        auto group = device_->createBindGroup(desc);
        encoder = device_->createCommandEncoder();
        if (!group || !encoder) return false;
        if (auto pass = encoder->beginRayTracingPass()) {
            pass->setPipeline(pipeline_);
            pass->setBindGroup(0, group);
            pass->traceRays(traceWidth_, reflectionPass ? traceHeight_ : bandRows, 1);
            pass->end();
        }
    }
    // Not waited for here: the GPU traces while the caller goes on (the next
    // render() and the readers wait). Work submitted later on the same queue
    // (e.g. copying output()) runs after it.
    if (newImage) {
        // A new image: its timings start here.
        imageGpuMs_ = 0.0;
        imageTimedSamples_ = 0;
        firstDenoisedMs_ = 0.0;
        imageStartNs_ = nowNs();
    }
    auto fence = device_->createFence();
    auto commands = encoder->finish();
    device_->submit(commands, fence);
    Dispatch dispatch;
    dispatch.fence = fence;
    if (reflectionPass) {
        inFlight_.push_back(dispatch);
        passTiming_.begin();
        passTiming_.submitted(commands, fence);
        return true;  // the progressive image's state is untouched
    }
    dispatch.commands = commands;
    dispatch.converged = converged;
    dispatch.samples = samplesNow;
    dispatch.pixels = uint64_t(traceWidth_) * bandRows;
    dispatch.share = double(bandRows) / double(traceHeight_);
    dispatch.row = bandRow_;
    dispatch.rows = bandRows;
    inFlight_.push_back(std::move(dispatch));
    lastRenderSamples_ = samplesNow;
    bandRow_ += bandRows;
    if (bandRow_ >= traceHeight_) {
        bandRow_ = 0;
        samples_ += samplesNow;  // every pixel has them now
    }
    exposure_ = renderer.getExposure();
    denoised_ = false;
    return true;
}

bool PathTracer::readOutput(std::vector<uint8_t>& rgba) const {
    if (!output_ || samples_ == 0) return false;
    waitForSample();
    rgba.resize((size_t)width_ * height_ * 4);
    device_->waitForIdle();
    return output_->download(0, 0, rgba.data(), rgba.size());
}

bool PathTracer::readLinear(std::vector<float>& rgb, std::vector<float>* albedo, std::vector<float>* normal) const {
    if (!readTraced(rgb, albedo, normal)) return false;
    if (traceWidth_ != width_ || traceHeight_ != height_) {
        // A preview: each traced pixel covers a block of the image.
        std::vector<float> small;
        for (std::vector<float>* image : {&rgb, albedo, normal}) {
            if (!image) continue;
            small.swap(*image);
            upscale(small, traceWidth_, traceHeight_, *image, width_, height_, false);
        }
    }
    return true;
}

namespace {
/// The accumulation's sums (rgb + count per pixel) as averages, scaled by
/// 2^exposure; the guides' sums (albedo, then normals) by their own counts.
void averageSums(const std::vector<float>& sums, const std::vector<float>* aux, size_t pixels, float exposure,
                 std::vector<float>& rgb, std::vector<float>* albedo, std::vector<float>* normal) {
    const float scale = std::exp2(exposure);
    rgb.resize(pixels * 3);
    for (size_t i = 0; i < pixels; ++i) {
        const float n = std::max(sums[i * 4 + 3], 1.0f);
        for (int c = 0; c < 3; ++c) rgb[i * 3 + c] = sums[i * 4 + c] / n * scale;
    }
    if (!aux) return;
    // Each pixel's own count (w): adaptive sampling stops pixels early.
    if (albedo) {
        albedo->resize(pixels * 3);
        for (size_t i = 0; i < pixels; ++i) {
            const float n = std::max((*aux)[i * 4 + 3], 1.0f);
            for (int c = 0; c < 3; ++c) (*albedo)[i * 3 + c] = (*aux)[i * 4 + c] / n;
        }
    }
    if (normal) {
        normal->resize(pixels * 3);
        for (size_t i = 0; i < pixels; ++i) {
            const float n = std::max((*aux)[(pixels + i) * 4 + 3], 1.0f);
            for (int c = 0; c < 3; ++c) (*normal)[i * 3 + c] = (*aux)[(pixels + i) * 4 + c] / n;
        }
    }
}
} // namespace

bool PathTracer::readTraced(std::vector<float>& rgb, std::vector<float>* albedo, std::vector<float>* normal) const {
    if (!accum_ || !aux_ || samples_ == 0) return false;
    waitForSample();
    const size_t pixels = (size_t)traceWidth_ * traceHeight_;
    std::vector<float> sums(pixels * 4);
    if (!accum_->download(0, sums.size() * 4, sums.data())) return false;
    std::vector<float> aux;
    if (albedo || normal) {
        aux.resize(pixels * 8);
        if (!aux_->download(0, aux.size() * 4, aux.data())) return false;
    }
    averageSums(sums, albedo || normal ? &aux : nullptr, pixels, exposure_, rgb, albedo, normal);
    return true;
}

float PathTracer::exposureForCamera(float fNumber, float shutterSeconds, float iso) noexcept {
    if (fNumber <= 0.0f || shutterSeconds <= 0.0f || iso <= 0.0f) return 0.0f;
    const float ev100 = std::log2(fNumber * fNumber / shutterSeconds * 100.0f / iso);
    return -ev100 - std::log2(1.2f);  // scale 1 / (1.2 * 2^EV100)
}

namespace {
// As toneMapAces() and toneMapAgx() in path_tracer.metal (linear in, linear out).
void toneMapAces(float* c) {
    const float i[3][3] = {{0.59719f, 0.35458f, 0.04823f}, {0.07600f, 0.90834f, 0.01566f}, {0.02840f, 0.13383f, 0.83777f}};
    const float o[3][3] = {{1.60475f, -0.53108f, -0.07367f}, {-0.10208f, 1.10813f, -0.00605f}, {-0.00327f, -0.07276f, 1.07602f}};
    float v[3];
    for (int r = 0; r < 3; ++r) {
        const float x = i[r][0] * c[0] + i[r][1] * c[1] + i[r][2] * c[2];
        v[r] = (x * (x + 0.0245786f) - 0.000090537f) / (x * (0.983729f * x + 0.4329510f) + 0.238081f);
    }
    for (int r = 0; r < 3; ++r) c[r] = std::clamp(o[r][0] * v[0] + o[r][1] * v[1] + o[r][2] * v[2], 0.0f, 1.0f);
}
void toneMapAgx(float* c) {
    const float i[3][3] = {{0.842479062253094f, 0.0784335999999992f, 0.0792237451477643f},
                           {0.0423282422610123f, 0.878468636469772f, 0.0791661274605434f},
                           {0.0423756549057051f, 0.0784336f, 0.879142973793104f}};
    const float o[3][3] = {{1.19687900512017f, -0.0980208811401368f, -0.0990297440797205f},
                           {-0.0528968517574562f, 1.15190312990417f, -0.0989611768448433f},
                           {-0.0529716355144438f, -0.0980434501171241f, 1.15107367264116f}};
    const float minEv = -12.47393f, maxEv = 4.026069f;
    float v[3];
    for (int r = 0; r < 3; ++r) {
        float x = i[r][0] * c[0] + i[r][1] * c[1] + i[r][2] * c[2];
        x = (std::clamp(std::log2(std::max(x, 1e-10f)), minEv, maxEv) - minEv) / (maxEv - minEv);
        const float x2 = x * x, x4 = x2 * x2;
        v[r] = 15.5f * x4 * x2 - 40.14f * x4 * x + 31.96f * x4 - 6.868f * x2 * x + 0.4298f * x2 + 0.1191f * x - 0.00232f;
    }
    for (int r = 0; r < 3; ++r) {
        c[r] = std::pow(std::clamp(o[r][0] * v[0] + o[r][1] * v[1] + o[r][2] * v[2], 0.0f, 1.0f), 2.2f);
    }
}
} // namespace

void PathTracer::toneMap(const float* rgb, size_t pixels, uint8_t* rgba, ToneMapping toneMapping) {
    // As the shader's tone mapping (path_tracer.metal).
    for (size_t i = 0; i < pixels; ++i) {
        float c[3] = {std::max(rgb[i * 3], 0.0f), std::max(rgb[i * 3 + 1], 0.0f), std::max(rgb[i * 3 + 2], 0.0f)};
        if (toneMapping != ToneMapping::pbrNeutral) {
            if (toneMapping == ToneMapping::aces) toneMapAces(c);
            else toneMapAgx(c);
            for (int k = 0; k < 3; ++k) {
                const float display = std::pow(std::max(c[k], 0.0f), 1.0f / 2.2f);
                rgba[i * 4 + k] = static_cast<uint8_t>(std::lround(std::clamp(display, 0.0f, 1.0f) * 255.0f));
            }
            rgba[i * 4 + 3] = 255;
            continue;
        }
        const float startCompression = 0.8f - 0.04f;
        const float desaturation = 0.15f;
        const float x = std::min(c[0], std::min(c[1], c[2]));
        const float offset = x < 0.08f ? x - 6.25f * x * x : 0.04f;
        for (float& v : c) v -= offset;
        const float peak = std::max(c[0], std::max(c[1], c[2]));
        if (peak >= startCompression) {
            const float d = 1.0f - startCompression;
            const float newPeak = 1.0f - d * d / (peak + d - startCompression);
            const float g = 1.0f - 1.0f / (desaturation * (peak - newPeak) + 1.0f);
            for (float& v : c) {
                v *= newPeak / peak;
                v = v + (newPeak - v) * g;
            }
        }
        for (int k = 0; k < 3; ++k) {
            const float display = std::pow(std::max(c[k], 0.0f), 1.0f / 2.2f);
            rgba[i * 4 + k] = static_cast<uint8_t>(std::lround(std::clamp(display, 0.0f, 1.0f) * 255.0f));
        }
        rgba[i * 4 + 3] = 255;
    }
}

#if defined(CAMPELLO_RENDERER_DENOISER)
namespace {
struct DenoiserState {
    std::string type;  // "cpu", "metal", ...
    oidn::DeviceRef device;
    oidn::FilterRef filter;
    oidn::FilterRef albedoFilter, normalFilter;  // the guides' prefilters (setDenoiserPrefilter())
    oidn::BufferRef color, albedo, normal, output;
    uint32_t width = 0;
    uint32_t height = 0;
    int quality = -1;  // the filters' settings
    bool prefilter = false;
};
const char* deviceTypeName(int type) {
    switch (type) {
        case OIDN_DEVICE_TYPE_CPU: return "cpu";
        case OIDN_DEVICE_TYPE_SYCL: return "sycl";
        case OIDN_DEVICE_TYPE_CUDA: return "cuda";
        case OIDN_DEVICE_TYPE_HIP: return "hip";
        case OIDN_DEVICE_TYPE_METAL: return "metal";
        default: return "unknown";
    }
}

/// A committed device: the first GPU one the library has (unless `want`
/// is cpu), else the CPU (unless `want` is gpu). Null when there's none.
oidn::DeviceRef newDenoiserDevice(PathTracer::DenoiserDevice want, std::string& type) {
    if (want != PathTracer::DenoiserDevice::cpu) {
        const int count = oidn::getNumPhysicalDevices();
        for (int i = 0; i < count; ++i) {
            oidn::PhysicalDeviceRef physical(i);
            const int kind = physical.get<int>("type");
            if (kind == OIDN_DEVICE_TYPE_CPU) continue;
            oidn::DeviceRef device = physical.newDevice();
            if (!device) continue;
            device.commit();
            const char* message = nullptr;
            if (device.getError(message) != oidn::Error::None) continue;
            type = deviceTypeName(kind);
            return device;
        }
        if (want == PathTracer::DenoiserDevice::gpu) return {};
    }
    oidn::DeviceRef device = oidn::newDevice(oidn::DeviceType::CPU);
    if (!device) return {};
    device.commit();
    const char* message = nullptr;
    if (device.getError(message) != oidn::Error::None) return {};
    type = "cpu";
    return device;
}
} // namespace
#endif

void PathTracer::setDenoiserDevice(DenoiserDevice device) {
    if (device != denoiserDevice_) denoiser_.reset();  // made again on the next denoise()
    denoiserDevice_ = device;
}

std::string PathTracer::denoiserDeviceType() const {
#if defined(CAMPELLO_RENDERER_DENOISER)
    if (const auto* state = static_cast<const DenoiserState*>(denoiser_.get())) return state->type;
#endif
    if (webDenoiseA_) return "webgpu";  // (its own filter, after a first denoise)
    return {};
}

bool PathTracer::denoiserAvailable() noexcept {
#if defined(CAMPELLO_RENDERER_DENOISER) || defined(__EMSCRIPTEN__)
    return true;  // (WebGPU: its own filter, path_tracer.wgsl)
#else
    return false;
#endif
}

#if defined(CAMPELLO_RENDERER_DENOISER)
namespace {
/// Filters `color` (w x h rgb, in place) guided by `albedo` and `normal`
/// on `state`'s device, making its filters and buffers when the size or
/// settings changed (committing a filter loads its weights) and keeping
/// them for the next call. False on an error: start afresh with a new
/// state. May throw (oidn).
bool filterImage(DenoiserState& state, std::vector<float>& color, std::vector<float>& albedo, std::vector<float>& normal,
                 uint32_t w, uint32_t h, int quality, bool prefilter) {
    const size_t bytes = color.size() * sizeof(float);
    if (state.width != w || state.height != h || state.quality != quality || state.prefilter != prefilter) {
        if (state.width != w || state.height != h || !state.color) {
            state.color = state.device.newBuffer(bytes);
            state.albedo = state.device.newBuffer(bytes);
            state.normal = state.device.newBuffer(bytes);
            state.output = state.device.newBuffer(bytes);
        }
        state.albedoFilter = {};
        state.normalFilter = {};
        if (prefilter) {
            // The guides denoised in place, each by itself.
            state.albedoFilter = state.device.newFilter("RT");
            state.albedoFilter.setImage("albedo", state.albedo, oidn::Format::Float3, w, h);
            state.albedoFilter.setImage("output", state.albedo, oidn::Format::Float3, w, h);
            state.albedoFilter.set("quality", quality);
            state.albedoFilter.commit();
            state.normalFilter = state.device.newFilter("RT");
            state.normalFilter.setImage("normal", state.normal, oidn::Format::Float3, w, h);
            state.normalFilter.setImage("output", state.normal, oidn::Format::Float3, w, h);
            state.normalFilter.set("quality", quality);
            state.normalFilter.commit();
        }
        state.filter = state.device.newFilter("RT");
        state.filter.setImage("color", state.color, oidn::Format::Float3, w, h);
        state.filter.setImage("albedo", state.albedo, oidn::Format::Float3, w, h);
        state.filter.setImage("normal", state.normal, oidn::Format::Float3, w, h);
        state.filter.setImage("output", state.output, oidn::Format::Float3, w, h);
        state.filter.set("hdr", true);
        state.filter.set("quality", quality);
        state.filter.set("cleanAux", prefilter);
        state.filter.commit();
        state.width = w;
        state.height = h;
        state.quality = quality;
        state.prefilter = prefilter;
    }
    state.color.write(0, bytes, color.data());
    state.albedo.write(0, bytes, albedo.data());
    state.normal.write(0, bytes, normal.data());
    if (state.albedoFilter) state.albedoFilter.execute();
    if (state.normalFilter) state.normalFilter.execute();
    state.filter.execute();
    const char* message = nullptr;
    if (state.device.getError(message) != oidn::Error::None) return false;
    state.output.read(0, bytes, color.data());
    return true;
}

int oidnQuality(PathTracer::DenoiserQuality quality) {
    return quality == PathTracer::DenoiserQuality::fast       ? int(oidn::Quality::Fast)
           : quality == PathTracer::DenoiserQuality::balanced ? int(oidn::Quality::Balanced)
                                                              : int(oidn::Quality::High);
}
} // namespace
#endif

namespace {
/// Linear rgb at the traced size (w x h) to the image's (W x H) rgba8:
/// scaled up (a preview), tone mapped.
std::vector<uint8_t> displayImage(std::vector<float>& color, uint32_t w, uint32_t h, uint32_t W, uint32_t H,
                                  PathTracer::ToneMapping toneMapping) {
    if (w != W || h != H) {
        std::vector<float> small;
        small.swap(color);
        upscale(small, w, h, color, W, H, true);
    }
    std::vector<uint8_t> rgba((size_t)W * H * 4);
    PathTracer::toneMap(color.data(), (size_t)W * H, rgba.data(), toneMapping);
    return rgba;
}

} // namespace

bool PathTracer::denoise() {
#if defined(CAMPELLO_RENDERER_DENOISER)
    denoiseJob_.reset();  // (joins a denoiseAsync() still running: it uses the filters)
    const auto start = std::chrono::steady_clock::now();
    // At the traced size (a preview's is smaller), scaled up after.
    std::vector<float> color, albedo, normal;
    if (!readTraced(color, &albedo, &normal)) return false;
    const uint32_t w = traceWidth_, h = traceHeight_;
    try {
        // A GPU device where the library has one, else the CPU
        // (setDenoiserDevice()); no sharing with campello_gpu's device. Its
        // filter and buffers are kept for the next image of the same size.
        auto* state = static_cast<DenoiserState*>(denoiser_.get());
        if (!state) {
            auto created = std::make_shared<DenoiserState>();
            created->device = newDenoiserDevice(denoiserDevice_, created->type);
            if (!created->device) return false;
            denoiser_ = created;
            state = created.get();
        }
        if (!filterImage(*state, color, albedo, normal, w, h, oidnQuality(denoiserQuality_), denoiserPrefilter_)) {
            denoiser_.reset();  // start afresh next time
            return false;
        }
    } catch (...) {
        denoiser_.reset();
        return false;
    }
    auto rgba = displayImage(color, w, h, width_, height_, toneMapping_);
    device_->waitForIdle();
    if (!output_->upload(0, rgba.size(), rgba.data())) return false;
    denoised_ = true;
    denoiseMs_ = millisecondsSince(start);
    if (firstDenoisedMs_ == 0.0) firstDenoisedMs_ = static_cast<double>(nowNs() - imageStartNs_) * 1e-6;
    return true;
#else
    // WebGPU: its own filter, into the output (a denoiseAsync() not
    // collected yet is dropped, as a running one is above).
    webDenoised_.reset();
    if (!webDenoisePrepare_ || !output_ || samples_ == 0) return false;
    const auto start = std::chrono::steady_clock::now();
    waitForSample();
    if (!webDenoise(output_)) return false;
    device_->waitForIdle();
    denoised_ = true;
    denoiseMs_ = millisecondsSince(start);
    if (firstDenoisedMs_ == 0.0) firstDenoisedMs_ = static_cast<double>(nowNs() - imageStartNs_) * 1e-6;
    return true;
#endif
}

bool PathTracer::webDenoise(const std::shared_ptr<GPU::Texture>& target) {
    if (!webDenoisePrepare_ || !accum_ || !aux_ || !target) return false;
    const uint32_t w = traceWidth_, h = traceHeight_;
    const uint64_t bytes = uint64_t(w) * h * 16;
    if (!webDenoiseA_ || webDenoiseA_->getLength() < bytes) {
        webDenoiseA_ = device_->createBuffer(bytes, GPU::BufferUsage::storage);
        webDenoiseB_ = device_->createBuffer(bytes, GPU::BufferUsage::storage);
    }
    const uint64_t outBytes = WEB_OUT_FIRST_BYTE + webRowBytes(width_) * height_;
    if (!webDenoiseOut_ || webDenoiseOut_->getLength() < outBytes) {
        webDenoiseOut_ = device_->createBuffer(outBytes, (GPU::BufferUsage)(uint32_t(GPU::BufferUsage::storage) |
                                                                            uint32_t(GPU::BufferUsage::copySrc)));
    }
    if (!webDenoiseA_ || !webDenoiseB_ || !webDenoiseOut_) return false;
    struct DenoiseParams {
        uint32_t size[2];
        uint32_t step;
        uint32_t toneMapping;
        float exposure;
        uint32_t scale;
        uint32_t outSize[2];
    };
    // Prepare, five levels (1, 2, 4, 8, 16 pixels apart), finish: each with
    // its own parameters; the levels alternate A -> B and B -> A.
    constexpr int LEVELS = 5;
    std::vector<std::shared_ptr<GPU::Buffer>> params;
    std::vector<std::shared_ptr<GPU::BindGroup>> groups;
    const auto group = [&](uint32_t step, const std::shared_ptr<GPU::Buffer>& src, const std::shared_ptr<GPU::Buffer>& dst) {
        DenoiseParams p{{w, h}, step, static_cast<uint32_t>(toneMapping_), exposure_, std::max<uint32_t>(width_ / std::max(w, 1u), 1),
                        {width_, height_}};
        auto buffer = device_->createBuffer(sizeof(p), GPU::BufferUsage::uniform, &p);
        if (!buffer) return std::shared_ptr<GPU::BindGroup>();
        params.push_back(buffer);
        GPU::BindGroupDescriptor desc{};
        desc.layout = webDenoiseLayout_;
        desc.entries = {{40, GPU::BufferBinding{accum_, 0, uint64_t(w) * h * 16}},
                        {41, GPU::BufferBinding{aux_, 0, aux_->getLength()}},
                        {42, GPU::BufferBinding{buffer, 0, sizeof(p)}},
                        {43, GPU::BufferBinding{src, 0, bytes}},
                        {44, GPU::BufferBinding{dst, 0, bytes}},
                        {45, GPU::BufferBinding{webDenoiseOut_, 0, webDenoiseOut_->getLength()}}};
        auto made = device_->createBindGroup(desc);
        if (made) groups.push_back(made);
        return made;
    };
    auto encoder = device_->createCommandEncoder();
    if (!encoder) return false;
    auto pass = encoder->beginComputePass();
    if (!pass) return false;
    const uint32_t gx = (w + 7) / 8, gy = (h + 7) / 8;
    auto prepare = group(1, webDenoiseB_, webDenoiseA_);
    if (!prepare) return false;
    pass->setPipeline(webDenoisePrepare_);
    pass->setBindGroup(0, prepare, {}, 0, 0);
    pass->dispatchWorkgroups(gx, gy, 1);
    bool inA = true;  // where the latest result is
    pass->setPipeline(webDenoiseAtrous_);
    for (int level = 0; level < LEVELS; ++level) {
        auto g = inA ? group(1u << level, webDenoiseA_, webDenoiseB_) : group(1u << level, webDenoiseB_, webDenoiseA_);
        if (!g) return false;
        pass->setBindGroup(0, g, {}, 0, 0);
        pass->dispatchWorkgroups(gx, gy, 1);
        inA = !inA;
    }
    auto finish = inA ? group(1, webDenoiseA_, webDenoiseB_) : group(1, webDenoiseB_, webDenoiseA_);
    if (!finish) return false;
    pass->setPipeline(webDenoiseFinish_);
    pass->setBindGroup(0, finish, {}, 0, 0);
    pass->dispatchWorkgroups(gx, gy, 1);
    pass->end();
    encoder->copyBufferToTexture(webDenoiseOut_, WEB_OUT_FIRST_BYTE, webRowBytes(width_), target, 0, 0);
    device_->submit(encoder->finish());
    return true;
}

// A denoiseAsync() in progress: its inputs (copies of the samples, made on
// the GPU), its worker thread and its result.
struct PathTracer::DenoiseJob {
    std::thread worker;
    std::atomic<bool> done{false};
    bool ok = false;
    std::shared_ptr<GPU::Buffer> accum, aux;  // the samples' copies (snapshotAccum_, snapshotAux_)
    std::shared_ptr<void> state;              // the denoiser (DenoiserState), made by the worker when null
    DenoiserDevice device = DenoiserDevice::automatic;  // the setting it was made for
    uint64_t image = 0;                       // the image and samples it denoises
    uint32_t samples = 0;
    bool preview = false;                     // of the image's preview (reduced resolution)
    uint32_t traceWidth = 0, traceHeight = 0, width = 0, height = 0;
    float exposure = 0.0f;
    std::vector<uint8_t> rgba;  // the result, width x height
    double ms = 0.0;            // wall clock, start to finish
    ~DenoiseJob() {
        if (worker.joinable()) worker.join();
    }
};

bool PathTracer::denoising() const {
    if (webDenoised_) return true;  // (WebGPU: until collected)
    return denoiseJob_ && !denoiseJob_->done.load(std::memory_order_acquire);
}

bool PathTracer::denoiseAsync() {
#if defined(CAMPELLO_RENDERER_DENOISER)
    if (!accum_ || !aux_ || samples_ == 0 || denoising()) return false;
    denoiseJob_.reset();  // a finished one nobody collected
    const auto start = std::chrono::steady_clock::now();
    const size_t pixels = (size_t)traceWidth_ * traceHeight_;
    // Copies of the samples so far, on the GPU after the samples submitted
    // (render() goes on writing the accumulation meanwhile).
    const auto readable = (GPU::BufferUsage)(uint32_t(GPU::BufferUsage::copySrc) | uint32_t(GPU::BufferUsage::copyDst));
    if (!snapshotAccum_ || snapshotAccum_->getLength() != accum_->getLength()) {
        snapshotAccum_ = device_->createBuffer(accum_->getLength(), readable);
        snapshotAux_ = device_->createBuffer(aux_->getLength(), readable);
        if (!snapshotAccum_ || !snapshotAux_) return false;
    }
    auto encoder = device_->createCommandEncoder();
    if (!encoder) return false;
    encoder->copyBufferToBuffer(accum_, 0, snapshotAccum_, 0, pixels * 16);
    encoder->copyBufferToBuffer(aux_, 0, snapshotAux_, 0, pixels * 32);
    device_->submit(encoder->finish());

    auto job = std::make_shared<DenoiseJob>();
    job->accum = snapshotAccum_;
    job->aux = snapshotAux_;
    // The filters of the last call, or of a device made afresh.
    job->state = denoiser_;
    job->device = denoiserDevice_;
    job->image = image_;
    job->samples = samples_;
    job->preview = previewActive_;
    job->traceWidth = traceWidth_;
    job->traceHeight = traceHeight_;
    job->width = width_;
    job->height = height_;
    job->exposure = exposure_;
    DenoiseJob* j = job.get();
    const DenoiserDevice want = denoiserDevice_;
    const int quality = oidnQuality(denoiserQuality_);
    const bool prefilter = denoiserPrefilter_;
    const ToneMapping toneMapping = toneMapping_;
    job->worker = std::thread([j, want, quality, prefilter, toneMapping, start] {
        const size_t pixels = (size_t)j->traceWidth * j->traceHeight;
        std::vector<float> sums(pixels * 4), aux(pixels * 8);
        // (Waits for the copies, on this thread: the queue's work before
        // them, a band of samples at most, finishes first.)
        if (j->accum->download(0, sums.size() * 4, sums.data()) && j->aux->download(0, aux.size() * 4, aux.data())) {
            std::vector<float> color, albedo, normal;
            averageSums(sums, &aux, pixels, j->exposure, color, &albedo, &normal);
            try {
                auto state = std::static_pointer_cast<DenoiserState>(j->state);
                if (!state) {
                    state = std::make_shared<DenoiserState>();
                    state->device = newDenoiserDevice(want, state->type);
                    if (!state->device) state.reset();
                }
                if (state && filterImage(*state, color, albedo, normal, j->traceWidth, j->traceHeight, quality, prefilter)) {
                    j->rgba = displayImage(color, j->traceWidth, j->traceHeight, j->width, j->height, toneMapping);
                    j->ok = true;
                    j->state = state;
                } else {
                    j->state.reset();  // start afresh next time
                }
            } catch (...) {
                j->state.reset();
            }
        }
        j->ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        j->done.store(true, std::memory_order_release);
    });
    denoiseJob_ = std::move(job);
    return true;
#else
    // WebGPU: on the GPU after the samples so far (the queue keeps the
    // order), into a new texture collectDenoised() hands out.
    if (!webDenoisePrepare_ || !accum_ || samples_ == 0 || webDenoised_) return false;  // (one not collected yet)
    const auto start = std::chrono::steady_clock::now();
    auto texture = device_->createTexture(GPU::TextureType::tt2d, GPU::PixelFormat::rgba8unorm, width_, height_, 1, 1, 1,
                                          (GPU::TextureUsage)(uint32_t(GPU::TextureUsage::textureBinding) |
                                                              uint32_t(GPU::TextureUsage::copySrc) |
                                                              uint32_t(GPU::TextureUsage::copyDst)));
    if (!texture || !webDenoise(texture)) return false;
    webDenoised_ = std::move(texture);
    webDenoisedSamples_ = samples_;
    webDenoisedImage_ = image_;
    webDenoisedPreview_ = previewActive_;
    denoiseMs_ = millisecondsSince(start);
    return true;
#endif
}

bool PathTracer::collectDenoised() {
    if (webDenoised_) {
        auto texture = std::move(webDenoised_);
        if (webDenoisedImage_ != image_ ||
            (samples_ < webDenoisedSamples_ && !(webDenoisedPreview_ && previewEnded_))) return false;
        denoisedOutput_ = std::move(texture);
        denoisedSamples_ = webDenoisedSamples_;
        denoisedPreview_ = webDenoisedPreview_;
        if (firstDenoisedMs_ == 0.0) firstDenoisedMs_ = static_cast<double>(nowNs() - imageStartNs_) * 1e-6;
        return true;
    }
    if (!denoiseJob_ || !denoiseJob_->done.load(std::memory_order_acquire)) return false;
    auto job = std::move(denoiseJob_);
    job->worker.join();
    // The filters it used or made, for the next call (none after an error:
    // made afresh), unless the device setting changed meanwhile.
    if (job->device == denoiserDevice_) denoiser_ = job->state;
    if (!job->ok) return false;
    // Another image since (restart(): view, size, settings; samples_ back
    // to 0), except the same image going on at full resolution after its
    // preview.
    if (job->image != image_ || (samples_ < job->samples && !(job->preview && previewEnded_))) return false;
    // A new texture (CPU-written, so its upload doesn't wait for the GPU),
    // not one a frame may still be copying from.
    auto texture = device_->createTexture(GPU::TextureType::tt2d, GPU::PixelFormat::rgba8unorm, job->width, job->height, 1, 1, 1,
                                          (GPU::TextureUsage)(uint32_t(GPU::TextureUsage::textureBinding) |
                                                              uint32_t(GPU::TextureUsage::copySrc) |
                                                              uint32_t(GPU::TextureUsage::copyDst)));
    if (!texture || !texture->upload(0, job->rgba.size(), job->rgba.data())) return false;
    denoisedOutput_ = std::move(texture);
    denoisedSamples_ = job->samples;
    denoisedPreview_ = job->preview;
    denoiseMs_ = job->ms;
    if (firstDenoisedMs_ == 0.0) firstDenoisedMs_ = static_cast<double>(nowNs() - imageStartNs_) * 1e-6;
    return true;
}

} // namespace systems::leal::campello_renderer
