#pragma once

#include <functional>
#include <atomic>
#include <map>
#include <memory>
#include <algorithm>
#include <optional>
#include <set>
#include <array>
#include <string>
#include <unordered_map>
#include <vector>
#include <gltf/gltf.hpp>
#include <campello_gpu/command_encoder.hpp>
#include <campello_gpu/device.hpp>
#include <campello_gpu/render_pass_encoder.hpp>
#include <campello_gpu/texture.hpp>
#include <campello_gpu/texture_view.hpp>
#include <campello_gpu/buffer.hpp>
#include <campello_gpu/bind_group.hpp>
#include <campello_gpu/bind_group_layout.hpp>
#include <campello_renderer/image.hpp>
#include <campello_renderer/animation.hpp>
#include <campello_renderer/procedural_texture_baker.hpp>
#include <campello_renderer/vertex_layout.hpp>
#include <campello_renderer/program.hpp>
#include <vector_math/vector_math.hpp>

namespace systems::leal::campello_image { class Image; }

namespace systems::leal::campello_renderer {
    /// An asset's images decoded ahead of Renderer::setAsset() (see
    /// Renderer::imageDecoder()); opaque.
    struct DecodedImages;
}

namespace systems::leal::campello_procedural {
    struct BakeResult;
}

namespace systems::leal::campello_renderer {

    struct GpuMesh {
        std::shared_ptr<systems::leal::campello_gpu::Buffer> indexBuffer;
        uint32_t indexCount = 0;
        systems::leal::campello_gpu::IndexFormat indexFormat =
            systems::leal::campello_gpu::IndexFormat::uint32;
        // One buffer per VertexSemantic (POSITION, NORMAL, TEXCOORD_0, TANGENT,
        // JOINTS_0, WEIGHTS_0, COLOR_0, TEXCOORD_1, custom0-3), tightly packed.
        std::array<std::shared_ptr<systems::leal::campello_gpu::Buffer>, kVertexSemanticCount> vertexBuffers;
        uint32_t vertexCount = 0;

        // Local-space axis-aligned bounds of the vertex positions. When set,
        // render_system() skips the draw if the box is entirely outside the
        // camera frustum. Unset (the default): never culled. uploadMesh()
        // fills them from a float POSITION accessor's min/max.
        // Vertex layout: which attributes vertexBuffers holds (indexed by
        // VertexSemantic) and their formats. nullptr = the renderer's standard
        // glTF/PBR layout (Renderer::standardVertexLayout()), with fallback
        // buffers bound for missing attributes. Any other layout is drawn only
        // if Renderer::supportsVertexLayout() accepts it, and must point at
        // storage that outlives the mesh (e.g. VertexLayout::positionOnly()).
        const VertexLayout* layout = nullptr;
        // Primitive topology. Lines (lineList, lineStrip) are drawn by the
        // built-in program with its line vertex stage (Metal, Vulkan, DirectX): one
        // pixel wide, nudged towards the camera so edges stay visible on
        // their faces, no culling; use an unlit material for a flat colour.
        // Clip planes apply to them too.
        systems::leal::campello_gpu::PrimitiveTopology topology =
            systems::leal::campello_gpu::PrimitiveTopology::triangleList;
        // Antialiased wide lines (Renderer::supportsWideLines()): built by
        // Renderer::expandLines(): vertexBuffers[POSITION] holds the
        // segments (two float4 each), the index buffer one quad (4 vertices,
        // 6 indices) per segment, layout VertexLayout::wideLine(). Drawn after opaque
        // geometry with the material's base colour (unlit), alpha-blended by
        // pixel coverage, the given width in output pixels at any SSAA
        // scale, nudged towards the camera like hardware lines; clip planes
        // apply.
        bool wideLines = false;

        bool hasBounds = false;
        std::array<float, 3> boundsMin{0.0f, 0.0f, 0.0f};
        std::array<float, 3> boundsMax{0.0f, 0.0f, 0.0f};

        /// Sets the bounds from tightly packed xyz positions.
        void setBoundsFromPositions(const float* xyz, size_t count) {
            hasBounds = count > 0;
            if (!hasBounds) return;
            boundsMin = {xyz[0], xyz[1], xyz[2]};
            boundsMax = boundsMin;
            for (size_t i = 1; i < count; ++i) {
                for (size_t a = 0; a < 3; ++a) {
                    const float v = xyz[i * 3 + a];
                    if (v < boundsMin[a]) boundsMin[a] = v;
                    if (v > boundsMax[a]) boundsMax[a] = v;
                }
            }
        }
        // topology — reserved for future phases
    };

    struct GpuMaterial {
        std::shared_ptr<systems::leal::campello_gpu::BindGroup> bindGroup;     // textures + samplers
        std::shared_ptr<systems::leal::campello_gpu::BindGroup> flatBindGroup; // fallback for flat pipeline
        uint32_t uniformSlot = 0; // index into the global material uniform buffer
        bool doubleSided = false;
        bool alphaBlend = false;
        bool alphaMask = false;
        // alphaMask: the cutoff, and the base colour factor's alpha (the
        // ray traced effects alpha test with them: RayTracingScene).
        float alphaCutoff = 0.5f;
        float baseColorAlpha = 1.0f;
        bool transmission = false; // true if KHR_materials_transmission is active
        bool shadowCatcher = false; // Renderer::setMaterialShadowCatcher()
        // The base colour texture's average colour (linear), white without
        // one: the path tracer shades with it (PathTracer).
        std::array<float, 3> baseColorTextureAverage{1.0f, 1.0f, 1.0f};
        // The base colour texture itself (8-bit RGBA images; null without
        // one, or for block-compressed ones): the path tracer samples it.
        std::shared_ptr<systems::leal::campello_gpu::Texture> baseColorTexture;
        // The normal and metallic-roughness textures (null without them):
        // the path tracer samples them too.
        std::shared_ptr<systems::leal::campello_gpu::Texture> normalTexture;
        std::shared_ptr<systems::leal::campello_gpu::Texture> metallicRoughnessTexture;
        // Shader program drawing this material (Renderer::registerProgram());
        // the built-in PBR shaders by default. The material's bind groups and
        // uniforms are bound either way (custom programs may read them).
        ProgramHandle program = kPbrProgram;
    };

    struct DrawCall {
        GpuMesh* mesh = nullptr;
        GpuMaterial* material = nullptr;
        systems::leal::vector_math::Matrix4<double> worldTransform;
        std::shared_ptr<systems::leal::campello_gpu::Buffer> jointMatrixBuffer; // nullptr if unskinned
        uint32_t jointCount = 0;
        /// Instances to draw. Above 1 the draw needs instanceTransformBuffer;
        /// without one (or one too small) it draws only the instances the
        /// buffer holds, one when there's none.
        uint32_t instanceCount = 1;
        /// Per-instance transforms (EXT_mesh_gpu_instancing style): one
        /// column-major float4x4 (64 bytes) per instance, applied in model
        /// space before worldTransform. Create it with BufferUsage::vertex
        /// (Vulkan reads it as a per-instance vertex attribute). Null:
        /// a single instance at worldTransform.
        std::shared_ptr<systems::leal::campello_gpu::Buffer> instanceTransformBuffer;
        /// Model-space bounds of what the draw covers, when that isn't the
        /// mesh's bounds: all its instances, or the poses of its skin. Sun
        /// shadows are fitted to them. Unset: the mesh's bounds, so instances
        /// or a pose that leave them may fall outside the shadow map.
        std::optional<std::array<double, 6>> localBounds;  // min xyz, max xyz
        /// The previous frame's world transform, for motion vectors
        /// (Renderer::renderGBuffer()). Unset: it didn't move.
        std::optional<systems::leal::vector_math::Matrix4<double>> previousWorldTransform;
        /// The previous frame's joint matrices (skinned motion), laid out
        /// as jointMatrixBuffer. Null: the current ones (no skinned motion).
        std::shared_ptr<systems::leal::campello_gpu::Buffer> previousJointMatrixBuffer;
    };

    /// The G-buffer (Renderer::renderGBuffer()): renderWidth x renderHeight
    /// textures of the opaque draws' nearest surfaces.
    struct GBufferTargets {
        /// rgba16float: xyz world-space unit normal (normal textures applied,
        /// towards the viewer), w perceptual roughness.
        std::shared_ptr<systems::leal::campello_gpu::Texture> normalRoughness;
        /// rgba8unorm: rgb linear base colour, a metallic.
        std::shared_ptr<systems::leal::campello_gpu::Texture> albedoMetallic;
        /// rg16float: where the surface was a frame ago minus where it is,
        /// in image uv units (1 = the image's width / height, y down):
        /// multiply by the size for pixels. Camera and object motion
        /// (previousWorldTransform), skinning (previousJointMatrixBuffer).
        std::shared_ptr<systems::leal::campello_gpu::Texture> motion;
        /// depth32float: the depth buffer (0 near .. 1 far, cleared to 1).
        std::shared_ptr<systems::leal::campello_gpu::Texture> depth;
        uint32_t width = 0;
        uint32_t height = 0;
    };

    struct CameraData {
        systems::leal::vector_math::Matrix4<double> view;
        systems::leal::vector_math::Matrix4<double> projection;
        systems::leal::vector_math::Vector3<double> position;
    };

    struct LightData {
        systems::leal::vector_math::Vector3<double> direction;
        systems::leal::vector_math::Vector3<double> position;
        systems::leal::vector_math::Vector3<double> color;
        float intensity = 0.0f;
        float range = 0.0f;
        float innerConeAngle = 0.0f;
        float outerConeAngle = 0.0f;
        int type = 0; // 0 = directional, 1 = point, 2 = spot
        bool castShadows = false;  // directional: the first one casts the shadow map (setShadowsEnabled())
    };

    struct RenderScene {
        CameraData camera;
        std::vector<LightData> lights;
        std::vector<DrawCall> opaque;
        std::vector<DrawCall> transparent;
        /// Sun shadow casters: every opaque mesh, whatever the camera sees
        /// (render_system() fills it before culling, when shadows are on).
        /// Empty: the opaque draws cast.
        std::vector<DrawCall> shadowCasters;
    };


    enum class ViewMode : uint32_t {
        normal = 0,
        worldNormal = 1,
        baseColor = 2,
        metallic = 3,
        roughness = 4,
        occlusion = 5,
        emissive = 6,
        alpha = 7,
        uv0 = 8,
        specularFactor = 9,
        specularColor = 10,
        sheenColor = 11,
        sheenRoughness = 12,
        clearcoat = 13,
        clearcoatRoughness = 14,
        clearcoatNormal = 15,
        transmission = 16,
        environment = 17,
        iridescence = 18,
        anisotropy = 19,
        dispersion = 20,
    };

    /// Order of opaque draws within a frame. `byState` (default) groups draws
    /// by material and mesh to minimise state changes. `frontToBack` keeps the
    /// pipeline classes (single/double-sided) together and draws nearer meshes
    /// first, so early depth testing skips hidden fragments on GPUs that shade
    /// in submission order (most desktop GPUs; tile-based Apple GPUs remove
    /// hidden surfaces themselves).
    enum class OpaqueOrder { byState, frontToBack };
    /// The temporal anti-aliasing / upscaling implementation
    /// (Renderer::setUpscaler()). `builtin`: the renderer's own resolve
    /// (every backend with a G-buffer). `metalFX`: Apple's MetalFX temporal
    /// scaler (Metal, macOS 13 / iOS 16 and later; campello_gpu's
    /// TemporalUpscaler).
    enum class Upscaler { builtin, metalFX };

    /// Haze or fog between the camera and what it sees (Renderer::setHaze()).
    struct Haze {
        std::array<float, 3> color{0.62f, 0.72f, 0.84f};  // linear, before exposure
        float density = 0.0f;        // per world unit at baseHeight; 0: no haze. A surface at distance d keeps exp(-density * d)
        float scaleHeight = 0.0f;    // it gets thinner upwards, to 37 % every so many units; 0: the same at every height
        float baseHeight = 0.0f;     // where `density` is measured, along the up axis (setEnvironmentUpAxis())
        float startDistance = 0.0f;  // none nearer to the camera than this
    };

    struct RenderStats {
        uint32_t opaqueDrawCount = 0;
        uint32_t transparentDrawCount = 0;
        uint32_t totalDrawCount = 0;
        // render(RenderScene): the draws skipped by view culling
        // (Renderer::setViewCulling()) and those drawn.
        uint32_t culledNodeCount = 0;
        uint32_t visibleNodeCount = 0;
        uint32_t instanceCount = 0;
        double cpuFrameTimeMs = 0.0;
        // GPU execution time of the most recent render() whose command buffer
        // has completed (frames in flight: usually two or three frames old).
        // 0 when the backend doesn't report it (Metal does). The G-buffer
        // pass (renderGBuffer()) isn't in it: gbufferGpuTimeMs.
        double gpuFrameTimeMs = 0.0;
        // GPU execution time of the most recent completed renderGBuffer().
        double gbufferGpuTimeMs = 0.0;
        // Sun shadows (render(RenderScene)): the casters drawn into the far
        // shadow map the last time it was redrawn (it's kept while nothing
        // changes), and how many casters there were then. Fewer drawn than
        // listed: the rest can't shadow anything in view.
        uint32_t shadowCastersDrawn = 0;
        uint32_t shadowCasterCount = 0;
    };

    using OverlayCallback = std::function<void(
        const std::shared_ptr<systems::leal::campello_gpu::CommandEncoder>& encoder,
        const std::shared_ptr<systems::leal::campello_gpu::TextureView>& colorView,
        uint32_t frameIndex)>;

    class Renderer {
    public:
        /// The world's up axis, for environment maps (setEnvironmentUpAxis()).
        enum class UpAxis { y, z };

        uint32_t getRenderWidth() const  { return renderWidth; }
        uint32_t getRenderHeight() const { return renderHeight; }

        // Logical vertex/raw buffer slots. Attributes 0-7 are VertexSemantic
        // values (also their shader locations); 15-23 are per-draw data. The
        // physical slot comes from each pipeline's slot map (meshPipeline()):
        // attributes take compact slots 0..n-1 in semantic order, then the
        // per-draw buffers; on Metal 15-23 are [[buffer(n)]] arguments at
        // their own index.
        static constexpr uint32_t VERTEX_SLOT_POSITION   = 0;  // float3 POSITION
        static constexpr uint32_t VERTEX_SLOT_NORMAL     = 1;  // float3 NORMAL
        static constexpr uint32_t VERTEX_SLOT_TEXCOORD0  = 2;  // float2 TEXCOORD_0
        static constexpr uint32_t VERTEX_SLOT_TANGENT    = 3;  // float4 TANGENT
        static constexpr uint32_t VERTEX_SLOT_JOINTS     = 4;  // uint4  JOINTS_0  (joint indices)
        static constexpr uint32_t VERTEX_SLOT_WEIGHTS    = 5;  // float4 WEIGHTS_0 (joint weights)
        static constexpr uint32_t VERTEX_SLOT_COLOR0     = 6;  // float4 COLOR_0
        static constexpr uint32_t VERTEX_SLOT_TEXCOORD1  = 7;  // float2 TEXCOORD_1
        static constexpr uint32_t VERTEX_SLOT_MVP        = 16; // float4x4, row-major MVP matrix (per-node)
        static constexpr uint32_t VERTEX_SLOT_MATERIAL   = 17; // MaterialUniforms (112 bytes, 256 stride)
        static constexpr uint32_t VERTEX_SLOT_CAMERA     = 18; // CameraPosition (float3 world space)
        static constexpr uint32_t VERTEX_SLOT_LIGHTS     = 15; // LightsUniforms - use slot 15 to avoid conflict
        static constexpr uint32_t VERTEX_SLOT_INSTANCE_MATRIX = 19; // float4x4 per-instance transform (EXT_mesh_gpu_instancing)
        static constexpr uint32_t VERTEX_SLOT_JOINT_MATRICES  = 20; // float4x4[] joint matrix palette (per-skin)
        // Morph targets: these are raw device buffers (not part of the
        // [[stage_in]] vertex descriptor, since target count varies per
        // primitive), read directly in vertexMain via [[vertex_id]] indexing.
        static constexpr uint32_t VERTEX_SLOT_MORPH_INFO      = 21; // MorphInfo (targetCount, hasNormal, vertexCount, weights[8])
        static constexpr uint32_t VERTEX_SLOT_MORPH_POSITION  = 22; // float3[targetCount * vertexCount] position deltas
        static constexpr uint32_t VERTEX_SLOT_MORPH_NORMAL    = 23; // float3[targetCount * vertexCount] normal deltas
        static constexpr uint32_t kWideLineSegmentSlot        = 26; // Metal [[buffer(26)]]: wide line segments (GpuMesh::wideLines)
        static constexpr uint32_t kGBufferPreviousTransformSlot = 27; // Metal [[buffer(27)]]: the G-buffer's previous transforms
        static constexpr uint32_t kGBufferPreviousJointSlot     = 28; // Metal [[buffer(28)]]: the G-buffer's previous joints
                                                               //   [0..15]  baseColorFactor
                                                               //   [16..31] uvTransformRow0 (.w = hasTransform)
                                                               //   [32..47] uvTransformRow1
                                                               //   [48..51] metallicFactor
                                                               //   [52..55] roughnessFactor
                                                               //   [56..59] normalScale
                                                               //   [60..63] alphaMode (0=opaque,1=mask,2=blend)
                                                               //   [64..67] alphaCutoff
                                                               //   [68..71] unlit (0=lit,1=unlit)
                                                               //   [72..75] hasNormalTexture (0=no,1=yes)

    private:
        std::shared_ptr<systems::leal::campello_gpu::Device> device;
        std::shared_ptr<systems::leal::gltf::GLTF> asset;   // setAsset()'s working copy
        const systems::leal::gltf::GLTF *sourceAsset = nullptr;  // the glTF setAsset() was given (identity only)
        std::string assetBasePath;
        // Images decoded ahead of setAsset() (imageDecoder()); each is
        // released once uploaded.
        std::shared_ptr<DecodedImages> decodedImages;
        void setAssetImpl(std::shared_ptr<systems::leal::gltf::GLTF> asset);
        uint32_t sceneIndex  = 0;
        uint32_t cameraIndex = 0;
        std::vector<std::shared_ptr<Image>> images;

        std::vector<std::shared_ptr<systems::leal::campello_gpu::Buffer>>  gpuBuffers;
        std::vector<std::shared_ptr<systems::leal::campello_gpu::Texture>> gpuTextures;

        // Per-GLTF-sampler GPU samplers and per-material bind groups.
        std::vector<std::shared_ptr<systems::leal::campello_gpu::Sampler>>        gpuSamplers;
        std::vector<std::shared_ptr<systems::leal::campello_gpu::BindGroup>>      materialBindGroups;

        // Engine-native resource pools — owned by the renderer, independent of glTF lifetime.
        std::vector<std::unique_ptr<GpuMesh>>     meshPool;
        std::vector<std::unique_ptr<GpuMaterial>> materialPool;

        // Look-up caches from glTF indices/handles to engine-native handles.
        std::unordered_map<const systems::leal::gltf::Primitive*, GpuMesh*>     meshCache;
        std::unordered_map<int64_t, GpuMaterial*>                               materialCache;
        // uploadMaterial() of glTFs other than the scene's: by (asset, index).
        // The assets must outlive their materials (as for the scene's).
        std::map<std::pair<const void*, int64_t>, GpuMaterial*> foreignMaterialCache;
        // setMaterialShadowCatcher(): the uniform slots that catch shadows,
        // with their own unlit flag (restored when they stop).
        std::map<uint32_t, float> materialShadowCatchers;
        // setMaterialWorldMapping(): world units per repeat, by uniform slot
        // (applied whenever the slot is written).
        std::map<uint32_t, float> materialWorldMappings;
        // setMaterialWorldMappingCurved(): the slots where it's on.
        std::set<uint32_t> materialWorldMappingsCurved;
        // setMaterialMacroVariation(): strength by uniform slot (as above).
        std::map<uint32_t, float> materialMacroVariations;
        // setMaterialSimpleLighting(): uniform slots that take simple lighting.
        std::set<uint32_t> materialSimpleLightings;
        // Vulkan/WebGPU bind groups that hold materialUniformBuffer (binding
        // 24), by owner ("default", "scene:<m>", "slot:<n>"): rebuilt when the
        // buffer grows (rebindMaterialBuffer()).
        struct MaterialBufferBindGroup {
            systems::leal::campello_gpu::BindGroupDescriptor descriptor;
            std::shared_ptr<systems::leal::campello_gpu::BindGroup> group;
        };
        std::map<std::string, MaterialBufferBindGroup> materialBufferBindGroups;
        void rememberMaterialBufferBindGroup(const std::string& key,
                                             const systems::leal::campello_gpu::BindGroupDescriptor& descriptor,
                                             const std::shared_ptr<systems::leal::campello_gpu::BindGroup>& group);
        void rebindMaterialBuffer();
        std::map<std::pair<const void*, int64_t>, std::shared_ptr<systems::leal::campello_gpu::Texture>> foreignTextures;
        std::map<std::pair<const void*, int64_t>, std::shared_ptr<systems::leal::campello_gpu::Sampler>> foreignSamplers;
        // Average linear colour of 8-bit images uploaded by uploadMaterial(),
        // by texture (GpuMaterial::baseColorTextureAverage).
        std::map<const systems::leal::campello_gpu::Texture*, std::array<float, 3>> textureAverages;

        // Minimal bind groups for flat pipeline variants (no textures/samplers).
        // Only contains the material uniform buffer at binding 17 so the fragment
        // shader can read mat.baseColorFactor without triggering unused-binding
        // asserts for texture/sampler slots.
        std::shared_ptr<systems::leal::campello_gpu::BindGroup>        defaultFlatBindGroup;
        std::vector<std::shared_ptr<systems::leal::campello_gpu::BindGroup>>      flatMaterialBindGroups;

        // Draco-compressed primitive GPU buffers (primitive pointer → index buffer + attribute buffers).
        // Populated in setScene() after calling GLTF::decompressDraco().
        struct DracoBuffers {
            std::shared_ptr<systems::leal::campello_gpu::Buffer> indexBuffer;
            std::unordered_map<std::string, std::shared_ptr<systems::leal::campello_gpu::Buffer>> attributeBuffers;
            uint32_t indexCount = 0;  // Number of indices for drawing
        };
        std::unordered_map<const systems::leal::gltf::Primitive *, DracoBuffers> dracoPrimitiveBuffers;

        // Morph target (mesh.primitives[].targets) GPU data, built once per
        // primitive in setScene(). Position deltas are supported for any
        // primitive with targets; normal deltas only when every target
        // supplies a NORMAL accessor. TANGENT morphing is not implemented —
        // rare in practice relative to POSITION/NORMAL (facial/blend-shape
        // rigs almost never morph tangents). Target deltas are frequently
        // sparse (most vertices unaffected by a given target), resolved via
        // the same resolveAccessorBytes() used for sparse vertex attributes.
        static constexpr uint32_t kMaxMorphTargets = 8;
        struct MorphGpuData {
            std::shared_ptr<systems::leal::campello_gpu::Buffer> positionDeltas; // [target][vertex] float3, packed
            std::shared_ptr<systems::leal::campello_gpu::Buffer> normalDeltas;   // same layout, null if unavailable
            uint32_t targetCount = 0;
            uint32_t vertexCount = 0;
        };
        std::unordered_map<const systems::leal::gltf::Primitive *, MorphGpuData> morphBuffers;

        // Per-node morph weights (mesh.weights default, node.weights override,
        // animation "weights" channel override on top of that), packed as
        // MorphInfo and re-uploaded once per frame for every node that has
        // morph targets. One small buffer per such node, updated in place
        // (not recreated) each frame — see uploadVisibleNodeTransforms.
        std::unordered_map<uint64_t, std::shared_ptr<systems::leal::campello_gpu::Buffer>> morphNodeUniformBuffers;
        // Shared MorphInfo(targetCount=0) buffer bound for primitives with no
        // morph targets, so the vertex shader's blend loop is a no-op without
        // needing a separate "hasMorphTargets" branch/uniform.
        std::shared_ptr<systems::leal::campello_gpu::Buffer> defaultMorphInfoBuffer;

        // Deinterleaved vertex attribute buffers for accessors in buffer views with
        // byteStride > 0. Key is accessor index; value is a contiguous GPU buffer.
        std::unordered_map<int64_t, std::shared_ptr<systems::leal::campello_gpu::Buffer>> deinterleavedBuffers;

        // Widened index buffers for UNSIGNED_BYTE (componentType 5121) index
        // accessors — glTF explicitly allows this, but neither Metal nor
        // campello_gpu::IndexFormat has an 8-bit index type, so 1-byte-per-
        // index data is expanded to uint16 once here. Key is the index
        // accessor's own index (primitive.indices), not a vertex accessor.
        std::unordered_map<int64_t, std::shared_ptr<systems::leal::campello_gpu::Buffer>> widenedIndexBuffers;

        // COLOR_0 accessors normalized to a canonical float4 GPU buffer.
        // glTF allows COLOR_0 as VEC3 or VEC4, float or normalized ubyte/ushort
        // — rather than adding componentType/VEC3-vs-VEC4 as yet another
        // pipeline-variant axis (on top of quantized/doubleSided/blend), every
        // representation is converted to float4 (VEC3 gets alpha=1, integers
        // are divided by their normalized max) once here. Key is the COLOR_0
        // accessor's own index.
        std::unordered_map<int64_t, std::shared_ptr<systems::leal::campello_gpu::Buffer>> color0Buffers;

        // Shared resources created on first setScene() call.
        std::shared_ptr<systems::leal::campello_gpu::Sampler>          defaultSampler;
        std::shared_ptr<systems::leal::campello_gpu::Texture>          defaultTexture;        // White (1,1,1,1) for baseColor
        std::shared_ptr<systems::leal::campello_gpu::Texture>          defaultMetallicRoughnessTexture; // (0,1,1,1) - G=roughness, B=metallic
        std::shared_ptr<systems::leal::campello_gpu::Texture>          defaultNormalTexture;            // (0.5,0.5,1,1) - flat normal
        std::shared_ptr<systems::leal::campello_gpu::Texture>          defaultEmissiveTexture;          // (0,0,0,1) - black (no emission)
        std::shared_ptr<systems::leal::campello_gpu::Texture>          defaultOcclusionTexture;         // (1,1,1,1) - white (no occlusion)
        std::shared_ptr<systems::leal::campello_gpu::Texture>          defaultSpecularTexture;          // (1,1,1,1) - white alpha = full specularFactor passthrough
        std::shared_ptr<systems::leal::campello_gpu::Texture>          defaultSpecularColorTexture;     // (1,1,1,1) sRGB - white = no specular color tint
        std::shared_ptr<systems::leal::campello_gpu::Texture>          defaultSheenColorTexture;        // (0,0,0,1) sRGB - black = no sheen (default sheenColor=[0,0,0])
        std::shared_ptr<systems::leal::campello_gpu::Texture>          defaultSheenRoughnessTexture;    // (1,1,1,1) linear - white R = factor passes through unchanged
        std::shared_ptr<systems::leal::campello_gpu::Texture>          defaultClearcoatTexture;         // (1,1,1,1) linear - white R = factor passes through (default factor=0)
        std::shared_ptr<systems::leal::campello_gpu::Texture>          defaultClearcoatRoughnessTexture; // (1,1,1,1) linear - white G = factor passes through
        std::shared_ptr<systems::leal::campello_gpu::Texture>          defaultClearcoatNormalTexture;   // (0.5,0.5,1,1) linear - flat normal
        
        // Default identity matrix for non-instanced rendering (EXT_mesh_gpu_instancing).
        // Always bound to slot 19; instanced objects override with their own buffer.
        std::shared_ptr<systems::leal::campello_gpu::Buffer>           defaultInstanceMatrixBuffer;
        
        std::shared_ptr<systems::leal::campello_gpu::BindGroupLayout>  bindGroupLayout;
        std::shared_ptr<systems::leal::campello_gpu::BindGroup>        defaultBindGroup;

        // Vulkan-only PBR bind group layouts — see ensureVulkanPbrBindGroupLayouts().
        // GpuMaterial::bindGroup/flatBindGroup and frameBindGroup[] are built
        // against these instead of the shared bindGroupLayout on Vulkan, WebGPU
        // and DirectX builds (CAMPELLO_RENDERER_PBR_BIND_GROUPS).
        std::shared_ptr<systems::leal::campello_gpu::BindGroupLayout>  vulkanMaterialBindGroupLayout;
        std::shared_ptr<systems::leal::campello_gpu::BindGroupLayout>  vulkanFrameBindGroupLayout;

        // Mesh pipelines (docs/design/programmable-pipelines.md, phase 1).
        // createDefaultPipelines() fills a per-backend recipe; pipelines are
        // built from it on first use per (program, vertex layout, culling,
        // blending) and cached. The combinations the built-in paths use are
        // created up front, so the first frame doesn't stall.
        // Fragment variants of a program: the built-in PBR program has three;
        // app programs have one (textured).
        enum class MeshProgram : uint8_t { flat, textured, debug };
        struct MeshVertexStage {
            uint32_t readMask = 0;  // semantics the shader reads (semanticBit())
            std::shared_ptr<systems::leal::campello_gpu::ShaderModule> module;
            std::string entryPoint;
            bool lines = false;     // stage for line/point topologies (vs triangles)
            bool wide = false;      // stage for wide line quads (GpuMesh::wideLines)
            bool instanced = false; // stage for instanced draws (WebGPU's vs_instanced)
        };
        // One registered program: its shaders (index = ProgramHandle;
        // 0 = built-in PBR, rebuilt by createDefaultPipelines(), app programs
        // kept across it).
        struct ProgramState {
            std::string name;
            std::vector<MeshVertexStage> vertexStages;
            std::shared_ptr<systems::leal::campello_gpu::ShaderModule> fragmentModule;
            // DirectX: the PBR fragment with haze (setHaze()), a module of its
            // own; the other backends take it as constant 1 (kHaze).
            std::shared_ptr<systems::leal::campello_gpu::ShaderModule> hazeFragmentModule;
            // DirectX: simple lighting (setSimpleLighting()), without and with haze.
            std::shared_ptr<systems::leal::campello_gpu::ShaderModule> simpleFragmentModule;
            std::shared_ptr<systems::leal::campello_gpu::ShaderModule> simpleHazeFragmentModule;
            // Fragment entry point per MeshProgram variant; empty = no
            // separate shader for that variant (the textured one is used).
            std::array<std::string, 3> fragmentEntries;
            bool supportsBlend = false;  // false: blend draws use the opaque state
            std::string wideLineFragment;  // fragment entry for wide lines; empty: none
            // App programs: their own G-buffer stages (ShaderProgramDesc::
            // metalGBuffer*EntryPoint), behind appGBufferProgram(handle).
            std::shared_ptr<ProgramState> gbuffer;
        };
        std::vector<ProgramState> programs;
        // Shared by all programs on this backend.
        struct MeshPipelineRecipe {
            bool ready = false;
            // Everything but the vertex stage, fragment entry, culling and
            // blending: pipeline layout, depth, topology, winding.
            systems::leal::campello_gpu::RenderPipelineDescriptor base;
            systems::leal::campello_gpu::ColorState colorTarget;  // default format and write mask
            bool supportsBlend = false;  // the backend has blend state at all
            systems::leal::campello_gpu::BlendState alphaBlend;
            systems::leal::campello_gpu::DepthStencilDescriptor blendDepthStencil;
            // Per-draw data read as vertex buffers (Vulkan/DirectX: the
            // per-instance NodeTransforms), by logical slot (VERTEX_SLOT_*).
            // They take the vertex buffer slots right after the attributes.
            std::vector<std::pair<uint32_t, systems::leal::campello_gpu::VertexLayout>> perDrawBuffers;
            // Metal: logical slots 8-23 are raw [[buffer(n)]] arguments, bound
            // at their own index. Elsewhere they aren't vertex buffers and
            // binding them is skipped.
            bool rawBufferSlots = false;
            // The G-buffer's previous transforms read as a per-instance
            // vertex buffer (Vulkan: gbuffer.vert's previous clip transform
            // and jitter), after the per-draw buffers; G-buffer pipelines only.
            std::optional<systems::leal::campello_gpu::VertexLayout> gbufferPreviousTransforms;
            // The PBR textured fragment takes the material feature mask as
            // its constant 0 (Metal's kMaterialFeatures, Vulkan's constant_id 0).
            bool materialFeatureConstant = false;
        };
        // A cached pipeline and where its vertex buffers go: physical slot per
        // logical slot (VERTEX_SLOT_*), -1 = not read by this pipeline.
        // Attributes take compact slots 0..n-1 in semantic order (WebGPU
        // allows 8 vertex buffers), then the per-draw buffers.
        static constexpr size_t kLogicalSlotCount = 24;
        struct MeshPipelineEntry {
            std::shared_ptr<systems::leal::campello_gpu::RenderPipeline> pipeline;
            std::array<int8_t, kLogicalSlotCount> slots{};
            // MeshPipelineRecipe::gbufferPreviousTransforms' vertex buffer slot (-1: none).
            int8_t previousTransformSlot = -1;
            // The vertex stage reads JOINTS_0/WEIGHTS_0 (skins). On Vulkan it
            // also morphs: the draw binds its joint palette at set 2
            // (bindSkin()) and its morph targets at set 3 (bindMorph()).
            bool skinned = false;
            // WebGPU: vs_instanced (EXT_mesh_gpu_instancing): the draw binds
            // its transform with bindWebGpuInstanced() and draws from instance 0.
            bool instanced = false;
            // WebGPU: an app program's pipeline. Its group 2 has the program's
            // parameters beside the transforms (webgpuProgramDrawBindGroupLayout).
            bool programDraw = false;
        };
        MeshPipelineRecipe meshRecipe;
        std::unordered_map<uint64_t, MeshPipelineEntry> meshPipelineCache;
        // meshPipeline()'s last request and answer (cleared with the cache).
        struct LastMeshPipeline {
            const MeshPipelineEntry* entry = nullptr;
            ProgramHandle program = 0;
            MeshProgram variant{};
            uint64_t layoutHash = 0;
            bool doubleSided = false, blend = false;
            systems::leal::campello_gpu::PixelFormat colorFormat{};
            systems::leal::campello_gpu::PrimitiveTopology topology{};
            bool wideLines = false, skinned = false;
            uint32_t features = 0;
            bool instanced = false;
            bool haze = false;
        } lastMeshPipeline;
        // Slot map of the pipeline renderPrimitive() bound; nullptr = identity.
        const std::array<int8_t, kLogicalSlotCount>* activeMeshSlots = nullptr;
        // Binds a mesh vertex/raw buffer by logical slot through activeMeshSlots.
        void bindMeshBuffer(const std::shared_ptr<systems::leal::campello_gpu::RenderPassEncoder> &rpe,
                            uint32_t logicalSlot,
                            const std::shared_ptr<systems::leal::campello_gpu::Buffer> &buffer,
                            uint64_t offset);
        // KHR_mesh_quantization (Metal): the standard layout with the scene's
        // integer POSITION/NORMAL/TEXCOORD_0/TANGENT formats; unset when the
        // scene has none. Set by detectQuantizedLayout().
        std::optional<VertexLayout> quantizedLayout;
        bool quantizedLayoutDetected = false;
        VertexLayout standardLayout = VertexLayout::standard();

        // excludeMask: semantics the layout has that the stage mustn't read
        // (an unskinned draw's JOINTS_0/WEIGHTS_0 on Vulkan). instanced: only
        // the stages for instanced draws (MeshVertexStage::instanced, WebGPU).
        const MeshVertexStage* vertexStageFor(ProgramHandle program, const VertexLayout& layout, bool lines = false,
                                              bool wide = false, uint32_t excludeMask = 0, bool instanced = false) const;
        // colorFormat: invalid = the recipe's (createDefaultPipelines()) format.
        // features: the built-in PBR textured fragment's specialization
        // (kAllMaterialFeatures: the general pipeline; other programs and
        // variants ignore it).
        const MeshPipelineEntry* meshPipeline(
            ProgramHandle program, MeshProgram variant, const VertexLayout& layout, bool doubleSided, bool blend,
            systems::leal::campello_gpu::PixelFormat colorFormat = systems::leal::campello_gpu::PixelFormat::invalid,
            systems::leal::campello_gpu::PrimitiveTopology topology =
                systems::leal::campello_gpu::PrimitiveTopology::triangleList,
            bool wideLines = false, bool skinned = true, uint32_t features = 0xFFFFFFFFu,
            bool instanced = false);  // instanced: an EXT_mesh_gpu_instancing draw (only WebGPU distinguishes it)
        const MeshPipelineEntry* meshPipeline(
            MeshProgram variant, const VertexLayout& layout, bool doubleSided, bool blend, bool skinned = true,
            uint32_t features = 0xFFFFFFFFu, bool instanced = false) {
            return meshPipeline(kPbrProgram, variant, layout, doubleSided, blend,
                                systems::leal::campello_gpu::PixelFormat::invalid,
                                systems::leal::campello_gpu::PrimitiveTopology::triangleList, false, skinned, features,
                                instanced);
        }
        // Material specialization (setMaterialSpecialization()): the
        // optional PBR features each material slot uses (kMaterialFeature*
        // bits, from its uniforms; written by writeMaterialUniform()), and
        // the mask for a slot's draw (plus the debug views when on).
        static constexpr uint32_t kAllMaterialFeatures = 0xFFFFFFFFu;
        static constexpr uint32_t kSimpleLightingFeature = 1u << 11;
        static uint32_t materialFeaturesOf(const float* slot);
        std::vector<uint32_t> materialSlotFeatures;
        uint32_t drawMaterialFeatures(uint32_t uniformSlot) const;
        bool materialSpecialization = true;
        bool simpleLighting = false;
        // Vulkan: binds a skinned draw's joint palettes (this frame's and the
        // previous frame's, for G-buffer motion) as set 2. A size of 0 binds
        // the rest of the buffer from the offset. Bind groups are cached per
        // (buffers, ranges).
        void bindSkin(const std::shared_ptr<systems::leal::campello_gpu::RenderPassEncoder> &rpe,
                            const std::shared_ptr<systems::leal::campello_gpu::Buffer> &current, uint64_t currentOffset,
                            uint64_t currentSize, const std::shared_ptr<systems::leal::campello_gpu::Buffer> &previous,
                            uint64_t previousOffset, uint64_t previousSize);
        struct SkinBindGroup {
            std::weak_ptr<systems::leal::campello_gpu::Buffer> current;
            std::weak_ptr<systems::leal::campello_gpu::Buffer> previous;
            std::shared_ptr<systems::leal::campello_gpu::BindGroup> group;
        };
        std::unordered_map<uint64_t, SkinBindGroup> skinBindGroups;
        // Set 2 of the Vulkan mesh pipelines: the joint palettes (storage buffers).
        std::shared_ptr<systems::leal::campello_gpu::BindGroupLayout> skinBindGroupLayout;
        // Vulkan: binds a morphed draw's MorphInfo and POSITION/NORMAL deltas
        // (whole buffers) as set 3 of the deforming stages; cached per buffers.
        void bindMorph(const std::shared_ptr<systems::leal::campello_gpu::RenderPassEncoder> &rpe,
                             const std::shared_ptr<systems::leal::campello_gpu::Buffer> &info,
                             const std::shared_ptr<systems::leal::campello_gpu::Buffer> &positions,
                             const std::shared_ptr<systems::leal::campello_gpu::Buffer> &normals);
        struct MorphBindGroup {
            std::weak_ptr<systems::leal::campello_gpu::Buffer> info;
            std::weak_ptr<systems::leal::campello_gpu::Buffer> positions;
            std::weak_ptr<systems::leal::campello_gpu::Buffer> normals;
            std::shared_ptr<systems::leal::campello_gpu::BindGroup> group;
        };
        std::unordered_map<uint64_t, MorphBindGroup> morphBindGroups;
        // Set 3 of the Vulkan mesh pipelines: the morph targets (storage buffers).
        std::shared_ptr<systems::leal::campello_gpu::BindGroupLayout> morphBindGroupLayout;
        void prewarmMeshPipelines();
        // True when the backend has a separate flat fragment shader (Metal);
        // elsewhere "flat" draws use the textured shader and its bind group.
        bool hasFlatProgram() const { return !programs.empty() && !programs[0].fragmentEntries[0].empty(); }
        // renderProgramPass() in progress (render() draws in its mode).
        const ProgramPassOptions* activeProgramPass = nullptr;
        // G-buffer: a built-in program behind a reserved handle (its
        // pipelines have three colour targets), renderGBuffer() in progress,
        // its targets, the previous transforms per frame in flight and the
        // previous camera.
        static constexpr ProgramHandle kGBufferProgram = 0xFFFFFFFEu;
        // An app program's own G-buffer stages: kAppGBufferProgramBase + its handle.
        static constexpr ProgramHandle kAppGBufferProgramBase = 0xF0000000u;
        static bool isGBufferProgram(ProgramHandle program) {
            return program >= kAppGBufferProgramBase && program <= kGBufferProgram;
        }
        ProgramState gbufferProgram;
        bool gbufferPassActive = false;
        GBufferTargets gbufferTargets;
        std::shared_ptr<systems::leal::campello_gpu::TextureView> gbufferAlbedoView, gbufferMotionView, gbufferDepthView;
        std::array<std::shared_ptr<systems::leal::campello_gpu::Buffer>, 3> gbufferPreviousTransforms;
        systems::leal::vector_math::Matrix4<double> gbufferPreviousViewProj;
        bool gbufferHistoryValid = false;
        const ProgramState* programState(ProgramHandle program) const {
            if (program == kGBufferProgram) return &gbufferProgram;
            if (program >= kAppGBufferProgramBase && program < kGBufferProgram) {
                const size_t app = program - kAppGBufferProgramBase;
                return app < programs.size() ? programs[app].gbuffer.get() : nullptr;
            }
            return program < programs.size() ? &programs[program] : nullptr;
        }
        // Clip planes (setClipPlanes()); uploaded after the camera block.
        std::vector<std::array<double, 4>> clipPlanes;
        bool sectionCapsEnabled = true;
        std::array<float, 4> sectionCapColor{0.35f, 0.35f, 0.38f, 1.0f};
        bool clippingActive() const { return !clipPlanes.empty() && supportsClipPlanes(); }
        void uploadClipUniforms(const std::shared_ptr<systems::leal::campello_gpu::Buffer>& buffer) const;
        // CameraUniforms: camera (160 bytes), clip block (128), shadow block
        // (two cascades and the view parameters: 176), haze (32).
        static constexpr uint64_t kCameraClipEnd = 288;
        static constexpr uint64_t kCameraHazeOffset = 464;
        static constexpr uint64_t kCameraUniformSize = 496;
        void uploadHazeUniforms(const std::shared_ptr<systems::leal::campello_gpu::Buffer>& buffer) const;
        std::shared_ptr<systems::leal::campello_gpu::Texture> programPassDepthTexture;
        std::shared_ptr<systems::leal::campello_gpu::TextureView> programPassDepthView;

        // Skybox pipeline — fullscreen triangle that samples an environment cubemap.
        std::shared_ptr<systems::leal::campello_gpu::RenderPipeline> pipelineSkybox;
        std::shared_ptr<systems::leal::campello_gpu::BindGroupLayout> skyboxBindGroupLayout;

        // FXAA post-process pipeline — fullscreen triangle that samples scene color texture.
        std::shared_ptr<systems::leal::campello_gpu::RenderPipeline> pipelineFxaa;
        std::shared_ptr<systems::leal::campello_gpu::BindGroupLayout> fxaaBindGroupLayout;
        // TAA (setTemporalAntiAliasing()): the resolve pipeline, the two
        // history textures it alternates, this frame's jitter.
        std::shared_ptr<systems::leal::campello_gpu::RenderPipeline> pipelineTaa;
        std::shared_ptr<systems::leal::campello_gpu::BindGroupLayout> taaBindGroupLayout;
        std::array<std::shared_ptr<systems::leal::campello_gpu::Texture>, 2> taaHistory;
        std::array<std::shared_ptr<systems::leal::campello_gpu::TextureView>, 2> taaHistoryView;
        std::array<std::shared_ptr<systems::leal::campello_gpu::Buffer>, 3> taaUniformBuffer;
        uint32_t taaHistoryIndex = 0;
        bool taaHistoryValid = false;
        bool taaEnabled = false;
        float taaBlend = 0.1f;
        bool taaJitterActive = false;  // this frame's draws (main and G-buffer pass) are jittered
        double taaJitter[2] = {0.0, 0.0};  // clip x / w, clip y / w
        uint32_t taaFrame = 0;
        // setUpscaler(): the selected implementation; MetalFX's scaler (made
        // for the current sizes and format) and the output it writes, copied
        // to the frame's target.
        Upscaler upscaler = Upscaler::builtin;
        std::shared_ptr<systems::leal::campello_gpu::TemporalUpscaler> metalFxUpscaler;
        std::shared_ptr<systems::leal::campello_gpu::Texture> metalFxOutput;
        bool metalFxFailed = false;  // the scaler couldn't be made for these sizes: builtin (until they change)
        Upscaler lastUpscaler = Upscaler::builtin;

        // SSAA downsample pipeline — bilinear downsample from scaled scene texture.
        std::shared_ptr<systems::leal::campello_gpu::RenderPipeline> pipelineDownsample;
        std::shared_ptr<systems::leal::campello_gpu::BindGroupLayout> downsampleBindGroupLayout;

        // IBL precompute pipeline (Vulkan) — fullscreen triangle that bakes the
        // BRDF LUT / GGX-prefiltered specular cubemap / diffuse irradiance
        // cubemap from the current environmentMap. See bakeIblResources().
        std::shared_ptr<systems::leal::campello_gpu::RenderPipeline> pipelineIblBake;
        std::shared_ptr<systems::leal::campello_gpu::BindGroupLayout> iblBakeBindGroupLayout;

        // Vulkan-only: explicit PipelineLayouts for pipelineTextured/pipelineFxaa/
        // pipelineDownsample (see createDefaultPipelines()'s Vulkan branch). Must
        // outlive the RenderPipelines built from them — Vulkan's PipelineLayout
        // destructor calls vkDestroyPipelineLayout(), and vkCmdBindDescriptorSets()
        // at draw time still needs that handle valid (a VkPipeline itself doesn't,
        // once built, but the encoder's later bind calls do) — a local variable
        // that only lived for the createRenderPipeline() call left every draw
        // after the first referencing an already-destroyed VkPipelineLayout.
        std::shared_ptr<systems::leal::campello_gpu::PipelineLayout> vulkanDefaultPipelineLayout;
        std::shared_ptr<systems::leal::campello_gpu::PipelineLayout> vulkanFxaaPipelineLayout;
        std::shared_ptr<systems::leal::campello_gpu::PipelineLayout> vulkanTaaPipelineLayout;
        std::shared_ptr<systems::leal::campello_gpu::PipelineLayout> vulkanDownsamplePipelineLayout;
        std::shared_ptr<systems::leal::campello_gpu::PipelineLayout> vulkanIblBakePipelineLayout;
        std::shared_ptr<systems::leal::campello_gpu::PipelineLayout> vulkanSkyboxPipelineLayout;

        // DirectX-only: same purpose as the vulkan* pipeline layouts above —
        // D3D12, like Vulkan, needs an explicit PipelineLayout/root signature
        // (Metal needs neither).
        std::shared_ptr<systems::leal::campello_gpu::PipelineLayout> directxPbrPipelineLayout;
        // DirectX: app programs' parameters (setProgramParameters()), a
        // constant buffer in group 4 of directxPbrPipelineLayout (register
        // space 4, CAMPELLO_PROGRAM_PARAMETERS in program_interface.hlsli).
        // The built-in shaders don't declare it. A group per buffer (each
        // program's copy per frame in flight, and the zeros for a program
        // without parameters).
        std::shared_ptr<systems::leal::campello_gpu::BindGroupLayout> directxProgramParametersBindGroupLayout;
        std::shared_ptr<systems::leal::campello_gpu::Buffer> directxDefaultProgramParameters;
        std::unordered_map<const systems::leal::campello_gpu::Buffer*,
                           std::pair<std::shared_ptr<systems::leal::campello_gpu::Buffer>,
                                     std::shared_ptr<systems::leal::campello_gpu::BindGroup>>>
            directxProgramParametersGroups;
        std::shared_ptr<systems::leal::campello_gpu::PipelineLayout> directxFxaaPipelineLayout;
        std::shared_ptr<systems::leal::campello_gpu::PipelineLayout> directxTaaPipelineLayout;
        std::shared_ptr<systems::leal::campello_gpu::PipelineLayout> directxDownsamplePipelineLayout;
        std::shared_ptr<systems::leal::campello_gpu::PipelineLayout> directxIblBakePipelineLayout;
        std::shared_ptr<systems::leal::campello_gpu::PipelineLayout> directxSkyboxPipelineLayout;

        // Environment map / IBL
        std::shared_ptr<systems::leal::campello_gpu::Texture>          environmentMap;
        std::shared_ptr<systems::leal::campello_gpu::TextureView>      environmentMapView;
        std::shared_ptr<systems::leal::campello_gpu::Sampler>          environmentSampler;
        std::shared_ptr<systems::leal::campello_gpu::BindGroup>        environmentBindGroup;
        bool skyboxEnabled = true;
        float skyboxBlur = 0.0f;
        std::shared_ptr<systems::leal::campello_gpu::Sampler> skyboxSampler;
        std::shared_ptr<systems::leal::campello_gpu::Texture> backgroundMap;
        // What the sky draws now, and at which mip level.
        std::shared_ptr<systems::leal::campello_gpu::Texture> skyboxSource(float &lod) const;
        UpAxis environmentUpAxis = UpAxis::y;
        bool environmentIsBuiltin = false;  // environmentMap is createBuiltinDefaultEnvironmentMap()'s
        bool iblEnabled = true;
        float environmentIntensity = 1.0f;
        OverlayCallback overlayCallback;
        bool fxaaEnabled = false;
        float ssaaScale = 1.0f;
        float renderScale = 1.0f;  // setRenderScale()

        // IBL precompute outputs (Vulkan) — see bakeIblResources(). Sampled by
        // the PBR fragment shader in place of a raw environmentMap sample
        // (frame bind group bindings 6/7/8), falling back to environmentMap
        // itself (diffuse) or being skipped (LUT) until the first bake runs.
        std::shared_ptr<systems::leal::campello_gpu::Texture> prefilteredEnvironmentMap;
        std::shared_ptr<systems::leal::campello_gpu::Texture> irradianceEnvironmentMap;
        std::shared_ptr<systems::leal::campello_gpu::Texture> brdfLutTexture;
        std::shared_ptr<systems::leal::campello_gpu::Buffer>  iblBakeUniformBuffer;

        // Runs the three IBL precompute bakes above against the current
        // environmentMap. Called wherever environmentMap is (re)assigned
        // (Vulkan only for now — see checkpoint 2 of the PBR-parity plan).
        void bakeIblResources();
        // The built-in environment and its bake, shared by the renderers of
        // one device (same up axis): the bake is the costliest part of
        // loading, and every renderer's is the same.
        bool adoptSharedBuiltinEnvironment();
        void shareBuiltinEnvironment();

        // Active shading / inspection mode.
        ViewMode viewMode = ViewMode::normal;

        // Cached color format from createDefaultPipelines() — used to build
        // quantized pipeline variants on demand in setScene().
        systems::leal::campello_gpu::PixelFormat cachedColorFormat =
            systems::leal::campello_gpu::PixelFormat::invalid;

        // Detected component types for skinning attributes. Used to create matching
        // vertex descriptors in pipeline creation. Defaults are the most common case
        // (UNSIGNED_BYTE for JOINTS_0, FLOAT for WEIGHTS_0).
        systems::leal::campello_gpu::ComponentType jointsComponentType =
            systems::leal::campello_gpu::ComponentType::ctUnsignedByte;
        systems::leal::campello_gpu::ComponentType weightsComponentType =
            systems::leal::campello_gpu::ComponentType::ctFloat;
        bool weightsNormalized = false;

        // Per-draw buffers: material uniforms (baseColorFactor per material slot)
        // and a fallback zero-UV buffer for primitives without TEXCOORD_0.
        std::shared_ptr<systems::leal::campello_gpu::Buffer> fallbackUVBuffer;
        std::shared_ptr<systems::leal::campello_gpu::Buffer> fallbackTangentBuffer;
        // Fallback for primitives without NORMAL, filled with a unit vector
        // (0,0,1) rather than zero — the Vulkan shader normalize()s it.
        std::shared_ptr<systems::leal::campello_gpu::Buffer> fallbackNormalBuffer;
        // Fallback for primitives without TEXCOORD_1 (zero UV — harmless since
        // it's only sampled by textures that explicitly opt into texCoord=1).
        std::shared_ptr<systems::leal::campello_gpu::Buffer> fallbackTexCoord1Buffer;
        // Fallback for primitives without COLOR_0, filled with (1,1,1,1) rather
        // than zero so the shader can unconditionally multiply baseColor by
        // whatever's bound at this slot without a separate "hasColor0" branch.
        std::shared_ptr<systems::leal::campello_gpu::Buffer> fallbackColor0Buffer;

        // Frame-in-flight ring buffer (3 frames) — prevents CPU overwriting GPU data.
        static constexpr uint32_t kMaxFramesInFlight = 3;


        // Per-frame uniform buffer for skybox: invVP (64) + screenSize (8) + cameraPos (12) + pad = 96 bytes.
        std::shared_ptr<systems::leal::campello_gpu::Buffer>           skyboxUniformBuffer[kMaxFramesInFlight];
        std::shared_ptr<systems::leal::campello_gpu::BindGroup>        skyboxBindGroup[kMaxFramesInFlight];
        // The cube map each skyboxBindGroup was made with (rebuilt when the
        // sky's source changes: environment, prefiltered map, background).
        std::shared_ptr<systems::leal::campello_gpu::Texture> skyboxBoundTexture[kMaxFramesInFlight];

        // FXAA / SSAA resources — intermediate scene texture + per-frame bind groups.
        // sceneColorTexture/View are per-frame-in-flight (not single instances): the
        // opaque/transparent passes render into this texture every render() call, and
        // with kMaxFramesInFlight overlapping frames on the GPU timeline, a single
        // shared texture would let frame N's write race frame N-1/N-2's still-in-flight
        // read of the same image — visible as corrupted/torn output on any animated
        // scene using FXAA/SSAA (the content differs frame to frame, so the race
        // becomes visible; a static scene would race too but reads the same content).
        std::shared_ptr<systems::leal::campello_gpu::Texture>          sceneColorTexture[kMaxFramesInFlight];
        std::shared_ptr<systems::leal::campello_gpu::TextureView>      sceneColorView[kMaxFramesInFlight];
        std::shared_ptr<systems::leal::campello_gpu::Sampler>          fxaaSampler;
        std::shared_ptr<systems::leal::campello_gpu::Buffer>           fxaaUniformBuffer[kMaxFramesInFlight];
        std::shared_ptr<systems::leal::campello_gpu::BindGroup>        fxaaBindGroup[kMaxFramesInFlight];
        // The smoothed frame before it's scaled up (FXAA with a render scale).
        std::shared_ptr<systems::leal::campello_gpu::Texture>          fxaaTexture[kMaxFramesInFlight];
        std::shared_ptr<systems::leal::campello_gpu::TextureView>      fxaaView[kMaxFramesInFlight];
        std::shared_ptr<systems::leal::campello_gpu::BindGroup>        fxaaScaleBindGroup[kMaxFramesInFlight];
        systems::leal::campello_gpu::PixelFormat                       fxaaTextureFormat[kMaxFramesInFlight]{};
        std::shared_ptr<systems::leal::campello_gpu::BindGroup>        downsampleBindGroup[kMaxFramesInFlight];

        // Screen-space refraction resources — per-frame-in-flight for the same reason
        // as sceneColorTexture above: the opaque pass writes this every render() call
        // and the transparent pass reads it back for KHR_materials_transmission.
        std::shared_ptr<systems::leal::campello_gpu::Texture>          opaqueSceneTexture[kMaxFramesInFlight];
        std::shared_ptr<systems::leal::campello_gpu::TextureView>      opaqueSceneView[kMaxFramesInFlight];
        std::shared_ptr<systems::leal::campello_gpu::BindGroup>        copyBindGroup[kMaxFramesInFlight];
        struct FrameResources {
            std::shared_ptr<systems::leal::campello_gpu::Buffer> transformBuffer;
            std::shared_ptr<systems::leal::campello_gpu::Buffer> cameraPositionBuffer;
            std::shared_ptr<systems::leal::campello_gpu::Buffer> lightsUniformBuffer;
            std::shared_ptr<systems::leal::campello_gpu::Buffer> jointMatrixBuffer;
            std::shared_ptr<systems::leal::campello_gpu::Fence>  fence;
            // render()'s command buffer, kept to read its GPU time once the
            // fence says it completed.
            std::shared_ptr<systems::leal::campello_gpu::CommandBuffer> commandBuffer;
            bool gbuffer = false;  // it was renderGBuffer()'s
        };
        FrameResources frameResources[kMaxFramesInFlight];
        // setAssetProgram() / setProgramParameters().
        ProgramHandle assetProgram = kPbrProgram;
        struct ProgramParameters {
            std::vector<uint8_t> bytes;
            uint64_t version = 0;
            std::shared_ptr<systems::leal::campello_gpu::Buffer> buffers[kMaxFramesInFlight];
            uint64_t uploaded[kMaxFramesInFlight] = {};
        };
        std::unordered_map<ProgramHandle, ProgramParameters> programParameters;
        // Binds `program`'s parameters (this frame's copy) for the next draws.
        void bindProgramParameters(const std::shared_ptr<systems::leal::campello_gpu::RenderPassEncoder>& rpe,
                                   ProgramHandle program);
        uint32_t currentFrameIndex = 0;

        // Per-frame bind groups for lights (10) and camera (18).
        // Bound at setBindGroup index 1; textures/material remain at index 0.
        std::shared_ptr<systems::leal::campello_gpu::BindGroup> frameBindGroup[kMaxFramesInFlight];

        // Aliases to the current frame's buffers — updated at the top of each render().
        // These exist so existing code referencing e.g. transformBuffer continues to work.
        std::shared_ptr<systems::leal::campello_gpu::Buffer> transformBuffer;
        std::shared_ptr<systems::leal::campello_gpu::Buffer> materialUniformBuffer;
        std::shared_ptr<systems::leal::campello_gpu::Buffer> cameraPositionBuffer;
        std::shared_ptr<systems::leal::campello_gpu::Buffer> lightsUniformBuffer;

        // EXT_mesh_gpu_instancing: per-node instance data.
        // Each node with the extension gets a GPU buffer containing per-instance
        // transform matrices (float4x4 per instance, column-major).
        struct InstanceData {
            std::shared_ptr<systems::leal::campello_gpu::Buffer> matrixBuffer;
            uint32_t instanceCount = 0;
            std::vector<systems::leal::vector_math::Matrix4<double>> cpuMatrices;
            std::vector<float> visibleMatrices;
            uint32_t visibleCount = 0;
        };
        std::unordered_map<uint64_t, InstanceData> nodeInstanceData;

        // Skeletal mesh skinning data.
        struct SkinData {
            std::vector<float> inverseBindMatrices; // float4x4 per joint, column-major for shader
            std::vector<uint64_t> jointNodeIndices; // node indices for each joint
            uint64_t jointCount = 0;
            uint64_t gpuOffset = 0; // byte offset into jointMatrixBuffer (256-byte aligned)
        };
        std::vector<SkinData> skinData;
        std::vector<int64_t> nodeSkinIndex; // nodeIndex -> skinIndex, -1 if none
        uint64_t totalJointMatrixBytes = 0;
        std::vector<float> jointMatrixData; // CPU-side flattened joint matrices for current frame

        // Fallback buffers for primitives without JOINTS_0 / WEIGHTS_0.
        std::shared_ptr<systems::leal::campello_gpu::Buffer> fallbackJointBuffer;
        std::shared_ptr<systems::leal::campello_gpu::Buffer> fallbackWeightBuffer;
        // Default identity joint matrix for non-skinned draws (bound to slot 20).
        std::shared_ptr<systems::leal::campello_gpu::Buffer> defaultJointMatrixBuffer;

        uint32_t renderWidth  = 0;
        uint32_t renderHeight = 0;

        // Depth buffer — recreated in resize().
        std::shared_ptr<systems::leal::campello_gpu::Texture>     depthTexture;
        std::shared_ptr<systems::leal::campello_gpu::TextureView> depthView;
        // Sun shadows (setShadowsEnabled()): a depth map rendered from the
        // first shadow-casting directional light, fitted to the opaque draws.
        std::shared_ptr<systems::leal::campello_gpu::Texture> shadowMap;
        std::shared_ptr<systems::leal::campello_gpu::TextureView> shadowMapView;
        std::shared_ptr<systems::leal::campello_gpu::Texture> shadowMapPlaceholder;  // 1x1, bound when off
        std::shared_ptr<systems::leal::campello_gpu::RenderPipeline> shadowPipeline;
        // Casters with instances or a skin (Metal and Vulkan): depth-only
        // pipelines with shadowVertexInstanced / shadowVertexSkinned
        // (shadow.vert, shadow_skinned.vert), built from shadowDeformBase on
        // first use, per JOINTS_0/WEIGHTS_0 format (shadowDeformPipeline()).
        systems::leal::campello_gpu::RenderPipelineDescriptor shadowDeformBase;
        std::shared_ptr<systems::leal::campello_gpu::ShaderModule> shadowInstancedModule, shadowSkinnedModule;
        std::string shadowInstancedEntry, shadowSkinnedEntry;
        std::unordered_map<uint64_t, std::shared_ptr<systems::leal::campello_gpu::RenderPipeline>> shadowDeformPipelines;
        // The pipeline for a deforming caster; `skinned` comes back false when
        // it can't be skinned (no skin stage, or no JOINTS_0/WEIGHTS_0).
        std::shared_ptr<systems::leal::campello_gpu::RenderPipeline> shadowDeformPipeline(
            const systems::leal::campello_renderer::DrawCall& draw, bool& skinned);
        // The map is redrawn only when its inputs change (light, resolution,
        // casters and their transforms): their hash, and the matrix it used.
        uint64_t shadowMapKey = 0;
        uint64_t shadowSkinnedRedraws = 0;  // mixed into the key: skinned casters redraw every frame
        bool shadowMapValid = false;
        systems::leal::vector_math::Matrix4<double> shadowLightViewProj;
        /// Draws `casters` into `target` with `lightViewProj`; their
        /// transforms go into the transform buffer from `transformsOffset`.
        /// Returns the offset after them.
        uint64_t encodeShadowPass(const std::shared_ptr<systems::leal::campello_gpu::CommandEncoder>& encoder,
                                  const std::shared_ptr<systems::leal::campello_gpu::TextureView>& target,
                                  const std::vector<const systems::leal::campello_renderer::DrawCall*>& casters,
                                  const systems::leal::vector_math::Matrix4<double>& lightViewProj,
                                  uint64_t transformsOffset);
        // render(RenderScene) scratch, kept across frames (no per-frame
        // allocation): the sorted opaque draws, the shadow casters, the
        // staged transforms (uploaded once per frame) and their offsets.
        std::vector<const systems::leal::campello_renderer::DrawCall*> sortedOpaqueScratch;
        std::vector<uint8_t> drawVisibleScratch;  // per draw: in view (setViewCulling())
        std::vector<const systems::leal::campello_renderer::DrawCall*> shadowCasterScratch;
        std::vector<const systems::leal::campello_renderer::DrawCall*> shadowFarCasterScratch;
        std::vector<const systems::leal::campello_renderer::DrawCall*> shadowNearCasterScratch;
        uint32_t shadowCastersDrawn = 0, shadowCasterCount = 0;  // RenderStats
        std::vector<float> drawTransformStaging, drawPreviousStaging, shadowTransformStaging;
        std::vector<uint64_t> drawTransformOffsets;
        // Vulkan/WebGPU: the comparison sampler of the shadow lookup (frame
        // binding 10). Metal declares its sampler in the shader.
        std::shared_ptr<systems::leal::campello_gpu::Sampler> shadowSampler;
        // Exposure (setExposure()), EV: colour x 2^EV before tone mapping.
        float exposureEv = 0.0f;
        Haze haze_;  // setHaze()
        // Screen-space ambient occlusion (setAmbientOcclusion()): AO from the
        // scene depth at the output size, then blurred and multiplied into
        // the finished frame (encodeAmbientOcclusion()).
        bool aoEnabled = false;
        float aoRadius = 0.5f;
        float aoIntensity = 1.5f;
        float aoBias = 0.02f;
        uint32_t aoSamples = 12;
        std::shared_ptr<systems::leal::campello_gpu::Texture> aoTexture;
        std::shared_ptr<systems::leal::campello_gpu::TextureView> aoView;
        std::shared_ptr<systems::leal::campello_gpu::RenderPipeline> aoPipeline;
        std::shared_ptr<systems::leal::campello_gpu::RenderPipeline> aoApplyPipeline;
        std::shared_ptr<systems::leal::campello_gpu::BindGroupLayout> aoBindGroupLayout;
        std::shared_ptr<systems::leal::campello_gpu::Sampler> aoSampler;  // point, binding 3
        std::shared_ptr<systems::leal::campello_gpu::Buffer> aoUniformBuffer[kMaxFramesInFlight];
        /// Creates the AO pipelines: a fullscreen vertex stage and the two
        /// fragment stages (AO, apply) of the backend; `colorFormat` is the frame's.
        void createAmbientOcclusionPipelines(const std::shared_ptr<systems::leal::campello_gpu::ShaderModule>& vertexModule,
                                             const char* vertexEntry,
                                             const std::shared_ptr<systems::leal::campello_gpu::ShaderModule>& aoModule,
                                             const char* aoEntry,
                                             const std::shared_ptr<systems::leal::campello_gpu::ShaderModule>& applyModule,
                                             const char* applyEntry,
                                             systems::leal::campello_gpu::PixelFormat colorFormat);
        /// The AO passes into the finished frame `colorView` (after anti-aliasing).
        /// Uploads an RGBA8 image with a box-filtered mip chain (linear light
        /// when `srgb`).
        void uploadWithMips(const std::shared_ptr<systems::leal::campello_gpu::Texture>& texture, const uint8_t* rgba,
                            uint32_t width, uint32_t height, uint32_t mipLevels, bool srgb);
        void encodeAmbientOcclusion(const std::shared_ptr<systems::leal::campello_gpu::CommandEncoder>& encoder,
                                    const std::shared_ptr<systems::leal::campello_gpu::TextureView>& colorView,
                                    const systems::leal::vector_math::Matrix4<double>& projection);
        // WebGPU: the shadow pipeline's groups 0 and 1 (empty).
        std::shared_ptr<systems::leal::campello_gpu::BindGroupLayout> shadowEmptyBindGroupLayout;
        std::shared_ptr<systems::leal::campello_gpu::BindGroup> shadowEmptyBindGroup;
        // The shadow map, or the 1x1 placeholder while there's none (created
        // on first use), for the frame bind groups.
        std::shared_ptr<systems::leal::campello_gpu::Texture> shadowMapBinding();
        std::shared_ptr<systems::leal::campello_gpu::Sampler> shadowSamplerBinding();
        uint32_t shadowMapResolution = 2048;
        bool shadowsEnabled = true;
        bool ensureShadowMap();
        // Light view-projection for the shadow map, fitted to the bounds of
        // `draws` seen from `toLight`; false if there's nothing to fit.
        // Sun shadow cascades. The light's view is fixed by the casters'
        // bounds and the light direction (so it doesn't move with the
        // camera); the far cascade covers all casters (`full`), the near
        // cascade a rectangle around the part of the view nearest the camera.
        struct ShadowFit {
            systems::leal::vector_math::Matrix4<double> lightView;
            double full[4] = {0, 0, 0, 0};  ///< left, right, bottom, top of the casters in light view
            double n = 0.0, f = 1.0, sign = 1.0;  ///< depth range along the light, lookAt's z sign
            double lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};  ///< casters' world bounds
        };
        bool fitShadowLight(const std::vector<const systems::leal::campello_renderer::DrawCall*>& casters,
                            const systems::leal::vector_math::Vector3<double>& toLight, ShadowFit& fit) const;
        static systems::leal::vector_math::Matrix4<double> shadowProjection(const ShadowFit& fit, const double rect[4]);
        /// The light-view rectangle of the view's nearest part (from the
        /// camera to halfway between the logarithmic and uniform split of the
        /// casters' depth range),
        /// or false when a near cascade wouldn't be much finer than the far one.
        /// wholeView: the rectangle of the whole view up to the far end of
        /// fit.lo..hi instead (the far map's caster culling), false only when
        /// it can't be found (the view misses fit.lo..hi, or no projection).
        static bool nearShadowRect(const ShadowFit& fit, const CameraData& camera, double rect[4], bool wholeView = false);
        std::shared_ptr<systems::leal::campello_gpu::Texture> shadowMapNear;
        std::shared_ptr<systems::leal::campello_gpu::TextureView> shadowMapNearView;
        std::shared_ptr<systems::leal::campello_gpu::Texture> shadowMapNearBinding();
        // setShadowMask(): the mask, packed each frame into a depth texture
        // bound where the near cascade is; on for this frame's main pass.
        std::shared_ptr<systems::leal::campello_gpu::Texture> shadowMask;
        std::shared_ptr<systems::leal::campello_gpu::Texture> shadowMaskDepth;
        std::shared_ptr<systems::leal::campello_gpu::TextureView> shadowMaskDepthView;
        std::shared_ptr<systems::leal::campello_gpu::RenderPipeline> pipelineShadowMaskPack;
        std::shared_ptr<systems::leal::campello_gpu::BindGroupLayout> shadowMaskPackLayout;
        bool shadowMaskBound = false;
        std::shared_ptr<systems::leal::campello_gpu::Texture> aoMask;  // setAmbientOcclusionMask()
        // setReflections(): the radiance, its cut-off, and the frame bind
        // group with it in the scene colour slot (22) for the opaque draws.
        std::shared_ptr<systems::leal::campello_gpu::Texture> reflections;
        float reflectionMaxRoughness = 0.6f;
        std::shared_ptr<systems::leal::campello_gpu::BindGroup> reflectionFrameBindGroup;
        // setIndirectDiffuse(), setDirectLighting(); the texture they go
        // into each frame side by side (reflections, indirect diffuse, direct
        // light), bound for the opaque draws.
        std::shared_ptr<systems::leal::campello_gpu::Texture> indirectDiffuse;
        std::shared_ptr<systems::leal::campello_gpu::Texture> directLighting;
        bool screenLightingActive() const { return reflections || indirectDiffuse || directLighting; }
        std::shared_ptr<systems::leal::campello_gpu::Texture> screenLighting;
        bool shadowCascades = true;
        bool shadowNearValid = false;
        uint64_t shadowNearKey = 0;
        double shadowNearRect[4] = {0, 0, 0, 0};
        // The far map holds only the casters meeting this light-view
        // rectangle (the view and a margin; render(RenderScene) without
        // RenderScene::shadowCasters). false: it holds all of them.
        bool shadowFarPartial = false;
        double shadowFarRect[4] = {0, 0, 0, 0};
        systems::leal::vector_math::Matrix4<double> shadowNearViewProj;

        // Per-node matrices uploaded to the GPU at the start of each render().
        // Each node gets 32 floats: 16 for MVP (clip space), 16 for Model (world space).
        std::vector<float> nodeTransforms; // 32 floats per node

        // Lights uniform buffer — uploaded each frame with active punctual lights from KHR_lights_punctual.
        // Supports up to 4 lights (directional, point, or spot). Bound via bind group at binding 10.

        // Camera override — set by setCameraMatrices(), cleared by clearCameraOverride().
        bool hasCameraOverride = false;
        systems::leal::vector_math::Matrix4<double> overrideView;
        systems::leal::vector_math::Matrix4<double> overrideProj;

        // View-projection matrix recomputed from the active camera each frame.
        systems::leal::vector_math::Matrix4<double> vpMatrix;
        systems::leal::vector_math::Matrix4<double> lastViewMatrix = systems::leal::vector_math::Matrix4<double>::identity();
        systems::leal::vector_math::Matrix4<double> lastProjectionMatrix = systems::leal::vector_math::Matrix4<double>(0.0);
        /// pick(): each primitive's triangles (object space, xyz per vertex, 3 vertices per triangle).
        mutable std::unordered_map<const systems::leal::gltf::Primitive*, std::vector<float>> pickTriangles;
        // Each pickTriangles entry's bounds: min xyz, max xyz.
        mutable std::unordered_map<const systems::leal::gltf::Primitive*, std::array<float, 6>> pickBounds;
        const std::vector<float>& pickGeometry(const systems::leal::gltf::Primitive& primitive) const;

        // Approximate bounding radius of the current scene (computed in setScene()).
        float boundsRadius = 1.0f;

        struct Bounds {
            bool valid = false;
            systems::leal::vector_math::Vector3<double> min;
            systems::leal::vector_math::Vector3<double> max;
        };

        // World-space center of the current scene's mesh geometry bounding box
        // (computed in setScene(), once nodeLocalBounds is populated — see
        // computeSceneAABB()). Defaults to the origin for an empty/boundless scene.
        systems::leal::vector_math::Vector3<double> boundsCenter =
            systems::leal::vector_math::Vector3<double>(0.0, 0.0, 0.0);

        // Recursively computes nodeIndex's subtree world-space AABB from
        // nodeLocalBounds (resting pose — no animation applied), for the
        // one-time post-load bounds-center calculation. Distinct from
        // nodeWorldBounds/computeNodeTransform(), which refresh per-frame
        // during render() and require a render to have already happened.
        Bounds computeSceneAABB(
            uint64_t nodeIndex,
            const systems::leal::vector_math::Matrix4<double> &parentWorld) const;

        // Cached local-space bounds per primitive and per-node bounds used by
        // visibility systems. World bounds are refreshed during transform updates.
        std::unordered_map<const systems::leal::gltf::Primitive *, Bounds> primitiveBounds;
        std::vector<Bounds> nodeMeshLocalBounds;
        std::vector<Bounds> nodeLocalBounds;
        std::vector<Bounds> nodeWorldBounds;
        std::vector<systems::leal::vector_math::Matrix4<double>> nodeWorldMatrices;
        std::vector<uint8_t> visibleNodeMask;

        struct Plane {
            systems::leal::vector_math::Vector3<double> normal;
            double distance = 0.0;
        };
        std::array<Plane, 6> frustumPlanes{};
        bool hasFrustumPlanes = false;

        // Tracks which pipeline variant is currently bound within a render pass
        // to avoid redundant setPipeline() calls.
        // 0 = none, 1 = flat, 2 = textured, 3 = debug, 4 = flat double-sided, 5 = textured double-sided
        int currentPipelineVariant = 0;
        const void* currentPipelineObject = nullptr;  // the pipeline last bound by renderPrimitive()
        // WebGPU (programmable pipelines phase 7): per-draw transforms are a
        // storage buffer (group 2) indexed by firstInstance, because WebGPU
        // vertex inputs stop at location 15. Unused elsewhere.
        std::shared_ptr<systems::leal::campello_gpu::BindGroupLayout> webgpuDrawBindGroupLayout;
        // Keyed by the buffer's address; each entry holds the buffer too, so
        // that address can't be reused by a new buffer while the entry exists
        // (a BindGroup doesn't keep its buffers alive). setScene() clears it.
        struct WebGpuDrawGroup {
            std::shared_ptr<systems::leal::campello_gpu::Buffer> buffer;
            std::shared_ptr<systems::leal::campello_gpu::BindGroup> group;
        };
        std::unordered_map<const void*, WebGpuDrawGroup> webgpuDrawBindGroups;
        const void* webgpuBoundDrawGroup = nullptr;
        // WebGPU: skinned and morphed draws (vs_skinned). WebGPU allows four
        // bind groups and group 2 holds the transforms, so the joint palette
        // and the morph targets share group 3 (bindings 0: palette, 1:
        // MorphInfo, 2/3: POSITION/NORMAL deltas). Only vs_skinned's
        // pipelines have group 3 in their layout (WebGPU requires every group
        // of a pipeline's layout to be bound). bindSkin() keeps the palette
        // for the bindMorph() call that follows it, which binds the group.
        std::shared_ptr<systems::leal::campello_gpu::BindGroupLayout> webgpuDeformBindGroupLayout;
        std::shared_ptr<systems::leal::campello_gpu::PipelineLayout> webgpuSkinnedPipelineLayout;
        struct WebGpuDeformBindGroup {
            std::weak_ptr<systems::leal::campello_gpu::Buffer> palette;
            std::weak_ptr<systems::leal::campello_gpu::Buffer> info;
            std::weak_ptr<systems::leal::campello_gpu::Buffer> positions;
            std::weak_ptr<systems::leal::campello_gpu::Buffer> normals;
            std::shared_ptr<systems::leal::campello_gpu::BindGroup> group;
        };
        std::unordered_map<uint64_t, WebGpuDeformBindGroup> webgpuDeformBindGroups;
        // WebGPU: instanced draws (vs_instanced). The draw's transforms are
        // found through firstInstance, which instancing needs for the
        // instance index, so an instanced draw takes its transform from a
        // uniform slot instead: group 2 of webgpuInstancedPipelineLayout,
        // binding 1, a 256-byte slot of webgpuInstanceTransformBuffer filled
        // from the CPU copy of the transform (slots reset per render() call,
        // never reused within one submit). The instance matrices stay a
        // per-instance vertex buffer (locations 8-11), read from instance 0.
        std::shared_ptr<systems::leal::campello_gpu::BindGroupLayout> webgpuInstancedDrawBindGroupLayout;
        std::shared_ptr<systems::leal::campello_gpu::PipelineLayout> webgpuInstancedPipelineLayout;
        std::shared_ptr<systems::leal::campello_gpu::Buffer> webgpuInstanceTransformBuffer;
        uint32_t webgpuInstanceSlot = 0;
        std::unordered_map<uint64_t, std::shared_ptr<systems::leal::campello_gpu::BindGroup>> webgpuInstancedGroups;
        // WebGPU: app programs' parameters (setProgramParameters()). Every
        // group is taken (2: transforms, 3: deformation), so they're binding
        // 2 of an app program's own group 2 layout, beside the transforms
        // (binding 0): a 256-byte uniform, read by both stages. App programs
        // whose vertex stage reads JOINTS_0 always take the deform group 3
        // (webgpuProgramSkinnedPipelineLayout), with the default palette and
        // no morph targets for draws that don't deform. bindProgramParameters()
        // chooses the buffer (webgpuDefaultProgramParameters, zeros, for a
        // program without any); bindWebGpuTransforms() binds the group.
        std::shared_ptr<systems::leal::campello_gpu::BindGroupLayout> webgpuProgramDrawBindGroupLayout;
        std::shared_ptr<systems::leal::campello_gpu::PipelineLayout> webgpuProgramPipelineLayout;
        std::shared_ptr<systems::leal::campello_gpu::PipelineLayout> webgpuProgramSkinnedPipelineLayout;
        std::shared_ptr<systems::leal::campello_gpu::Buffer> webgpuDefaultProgramParameters;
        std::shared_ptr<systems::leal::campello_gpu::Buffer> webgpuProgramParametersBuffer;  // the next draw's
        bool webgpuProgramDraw = false;  // the bound pipeline is an app program's
        struct WebGpuProgramDrawGroup {
            std::shared_ptr<systems::leal::campello_gpu::Buffer> transforms;
            std::shared_ptr<systems::leal::campello_gpu::Buffer> parameters;
            std::shared_ptr<systems::leal::campello_gpu::BindGroup> group;
        };
        std::unordered_map<uint64_t, WebGpuProgramDrawGroup> webgpuProgramDrawGroups;
        // Binds `transform` (32 floats: clip from local, world from local,
        // column-major) for an instanced draw and makes it draw from instance 0.
        void bindWebGpuInstanced(const std::shared_ptr<systems::leal::campello_gpu::RenderPassEncoder> &rpe,
                                 const float* transform);
        std::shared_ptr<systems::leal::campello_gpu::Buffer> webgpuPendingPalette;
        uint64_t webgpuPendingPaletteOffset = 0;
        uint64_t webgpuPendingPaletteSize = 0;
        // The mesh bind groups (sets 0-3) bound on the current render pass
        // encoder, so the draw loops skip rebinding the same ones; reset
        // wherever the encoder's bindings are unknown (with
        // webgpuBoundDrawGroup). Held, so a freed group's address isn't
        // mistaken for a new group's.
        std::array<std::shared_ptr<systems::leal::campello_gpu::BindGroup>, 4> boundMeshGroups;
        void setMeshBindGroup(const std::shared_ptr<systems::leal::campello_gpu::RenderPassEncoder> &rpe, uint32_t index,
                              const std::shared_ptr<systems::leal::campello_gpu::BindGroup> &group);
        uint32_t webgpuFirstInstance = 0;
        void bindWebGpuTransforms(const std::shared_ptr<systems::leal::campello_gpu::RenderPassEncoder> &rpe,
                                  const std::shared_ptr<systems::leal::campello_gpu::Buffer> &buffer,
                                  uint64_t offset);
        // firstInstance for mesh draws: the transform index on WebGPU, 0 elsewhere.
        uint32_t drawFirstInstance() const {
#if defined(__EMSCRIPTEN__)
            return webgpuFirstInstance;
#else
            return 0;
#endif
        }

        // Tracks last-bound vertex buffer per slot within a render pass to avoid
        // redundant setVertexBuffer() calls (Metal debug layer asserts on these).
        //
        // Must be cleared exactly once per *distinct Metal encoder*, not once per
        // draw-pass call or once per frame: callers that draw opaque then transparent
        // on the SAME encoder (single-pass path) must NOT clear between them, or the
        // next setVertexBuffer() call becomes redundant from Metal's point of view;
        // callers that draw on genuinely DIFFERENT encoders (two-pass path's
        // opaqueRpe/transRpe, or the next frame's encoder) MUST clear, or the cache
        // wrongly thinks slots are already bound on an encoder that has nothing bound
        // yet, and required setVertexBuffer() calls get skipped ("missing
        // vertexDescriptor buffer binding"). This can't be inferred from the
        // encoder's pointer at runtime: RenderPassEncoder objects are short-lived and
        // the allocator routinely reuses a just-freed one's address for the next one
        // (both across frames and within one frame's own opaque/copy/transparent
        // sub-passes), so callers must say explicitly whether they're continuing on
        // the same encoder as their last draw call.
        struct BoundVertexBuffer {
            const systems::leal::campello_gpu::Buffer *buffer = nullptr;
            uint64_t offset = 0;
        };
        std::array<BoundVertexBuffer, 32> lastBoundVertexBuffers{};

        // Camera world position extracted each frame — used to depth-sort transparent draws.
        float cameraWorldPos[3] = {0.0f, 0.0f, 3.0f};

        // Transparent (BLEND) draws collected during opaque traversal, sorted and drawn after.
        // Internal DrawCall — carries legacy glTF fields until Phase 3.
        // Shadows the public DrawCall defined above.
        struct DrawCall {
            GpuMesh* mesh = nullptr;
            GpuMaterial* material = nullptr;
            systems::leal::vector_math::Matrix4<double> worldTransform;
            std::shared_ptr<systems::leal::campello_gpu::Buffer> jointMatrixBuffer;
            uint32_t jointCount = 0;
            uint32_t instanceCount = 1;
            // Legacy fields — will be removed in Phase 3 when renderPrimitive() is refactored.
            const systems::leal::gltf::Primitive* primitive = nullptr;
            uint64_t nodeIndex = 0;
            int64_t materialIndex = -1;
            bool transparent = false;
        };
        std::vector<DrawCall> opaqueQueue;
        std::vector<DrawCall> transparentQueue;

        // Active KHR_materials_variants index. -1 = use each primitive's default material.
        int32_t activeVariant = -1;

        // ------------------------------------------------------------------
        // Scene presentation controls
        // ------------------------------------------------------------------
        float clearColor[4] = {0.08f, 0.08f, 0.10f, 1.0f};
        bool punctualLightsEnabled = true;

        RenderStats lastFrameStats;
        // CPU copy of materialUniformBuffer's written slots, re-uploaded when
        // uploadMaterial() grows the buffer (see writeMaterialUniform()).
        std::vector<uint8_t> materialUniformShadow;
        // The buffer materialUniformShadow mirrors (writeMaterialUniform() skips unchanged slots of it).
        const void* materialUniformShadowBuffer = nullptr;
        void writeMaterialUniform(uint64_t offset, const float* slot);
        double gpuFrameTimeMs = 0.0;  // latest completed render() command buffer
        double gbufferGpuTimeMs = 0.0;  // latest completed renderGBuffer() command buffer
        OpaqueOrder opaqueOrder = OpaqueOrder::byState;
        bool viewCulling = true;
        bool defaultLightEnabled = true;

        // KHR_texture_procedurals (proceduralTexture()): baked textures by
        // graph content, output, encoding and size, so materials with the
        // same graph and values share them; the bakes (every output of a
        // graph, float) while a setScene() or uploadMaterial() needs them;
        // their sampler (repeat, trilinear).
        std::unordered_map<std::string, std::shared_ptr<systems::leal::campello_gpu::Texture>> proceduralBakedTextures;
        std::unordered_map<std::string, std::shared_ptr<const campello_procedural::BakeResult>> proceduralBakes;
        std::shared_ptr<systems::leal::campello_gpu::Sampler> proceduralSampler;
        int proceduralBakeSize = 1024;
        bool textureCompression = false;  // setTextureCompression()
        // RGBA8 pixels as a compressed texture with mips (setTextureCompression()),
        // or null where compression doesn't apply (the caller uploads RGBA8).
        std::shared_ptr<systems::leal::campello_gpu::Texture> compressedTexture(const uint8_t* rgba, uint32_t width,
                                                                                uint32_t height, bool srgb);
        // The texture a procedural texture slot bakes to (null when the slot
        // has no graph or the graph doesn't compile).
        std::shared_ptr<systems::leal::campello_gpu::Texture> proceduralTexture(
            const systems::leal::gltf::GLTF& asset, const systems::leal::gltf::TextureInfo& info, bool srgb);

        // Standalone animation helper — extracted in Phase 5.
        std::unique_ptr<GltfAnimator> animator;

        // Animation sampling helpers (legacy, kept for internal use).
        void applyAnimatedTRS(uint64_t nodeIndex);

        static systems::leal::vector_math::Matrix4<double> nodeLocalMatrix(
            const systems::leal::gltf::Node &node);

        bool findCameraNode(
            uint64_t nodeIndex,
            const systems::leal::vector_math::Matrix4<double> &parentWorld,
            uint32_t camIndex,
            systems::leal::vector_math::Matrix4<double> &outWorld);

        void computeNodeTransform(
            uint64_t nodeIndex,
            const systems::leal::vector_math::Matrix4<double> &parentWorld);

        void computeSceneBounds(
            uint64_t nodeIndex,
            const systems::leal::vector_math::Matrix4<double> &parentWorld);

        void gatherVisibleDraws(
            uint64_t nodeIndex);

        void renderPrimitive(
            const std::shared_ptr<systems::leal::campello_gpu::RenderPassEncoder> &rpe,
            const systems::leal::gltf::Primitive &primitive,
            uint64_t nodeIndex);

        // New ECS-path primitive renderer.
        void renderPrimitive(
            const std::shared_ptr<systems::leal::campello_gpu::RenderPassEncoder> &rpe,
            const systems::leal::campello_renderer::DrawCall& draw,
            uint64_t transformOffset);

        void setVertexBufferIfChanged(
            const std::shared_ptr<systems::leal::campello_gpu::RenderPassEncoder> &rpe,
            uint32_t slot,
            const std::shared_ptr<systems::leal::campello_gpu::Buffer> &buffer,
            uint64_t offset);

        int64_t resolvePrimitiveMaterial(const systems::leal::gltf::Primitive &primitive) const;
        bool isTransparentMaterial(int64_t materialIndex) const;
        Bounds computePrimitiveBounds(const systems::leal::gltf::Primitive &primitive) const;
        Bounds transformBounds(const Bounds &bounds,
                               const systems::leal::vector_math::Matrix4<double> &world) const;
        static Bounds mergeBounds(const Bounds &a, const Bounds &b);
        void updateFrustumPlanes();
        bool isBoundsVisible(const Bounds &bounds) const;
        void uploadVisibleNodeTransforms();
        void updateVisibleInstances(uint64_t nodeIndex);
        void updateMorphWeights(uint64_t nodeIndex);

        // Skeletal mesh skinning.
        void computeSkinningTransforms();
        void uploadJointMatrices();

        // Core render implementation — shared by both render() overloads.
        // useDeviceSwapchain: true for render()'s no-arg overload — colorView is
        // null and every color attachment that would otherwise target it targets
        // the device's own swapchain instead (see render()'s doc comment for why).
        void renderToTarget(
            std::shared_ptr<systems::leal::campello_gpu::TextureView> colorView,
            bool useDeviceSwapchain = false);

        // Upload Draco-decompressed primitive data to GPU buffers.
        void uploadDracoBuffers(std::shared_ptr<systems::leal::gltf::RuntimeInfo> &info);

    public:
        Renderer(std::shared_ptr<systems::leal::campello_gpu::Device> device);
        // Waits for every in-flight frame's GPU work to finish before the
        // implicit member destructors below release the buffers/textures/bind
        // groups those submissions reference — see the definition for why this
        // can't rely on Device's own vkDeviceWaitIdle instead.
        ~Renderer();

        /// The glTF to draw. The renderer keeps a working copy of it: what it
        /// writes as it plays animations, poses them or runs KHR_interactivity
        /// (node transforms and morph weights, material, camera and light
        /// values) is its own, so several renderers can show one glTF at
        /// different poses and the given glTF is never changed. Its buffers,
        /// meshes, images and animations are shared, not copied.
        void setAsset(std::shared_ptr<systems::leal::gltf::GLTF> asset);
        /// setAsset() with images decoded beforehand by imageDecoder()'s
        /// function; those it lacks are decoded here, as by setAsset(asset).
        void setAsset(std::shared_ptr<systems::leal::gltf::GLTF> asset, std::shared_ptr<DecodedImages> decoded);
        /// The renderer's working copy of the glTF given to setAsset(), with
        /// its current pose: change it to change what's drawn.
        std::shared_ptr<systems::leal::gltf::GLTF> getAsset();

        /// A function that decodes an asset's images on any thread, so that
        /// setAsset() only uploads them: PNG, JPEG and WebP to RGBA, KTX2 /
        /// Basis Universal transcoded to the formats this device samples.
        /// Decoding is most of setAsset()'s time for a textured model, and it
        /// blocks the thread that owns the device. The function touches no
        /// GPU state and doesn't refer to the renderer (it may outlive it);
        /// external image URIs resolve against getAssetBasePath() as it is now.
        std::function<std::shared_ptr<DecodedImages>(const systems::leal::gltf::GLTF&)> imageDecoder() const;

        // Sets the base directory for resolving relative external image URIs
        // in .gltf files (e.g. "textures/baseColor.png"). Must be called before
        // setScene() or uploadMaterial() for external textures to load.
        void setAssetBasePath(const std::string& path);
        std::string getAssetBasePath() const;

        // Upload a single primitive's geometry and return an engine-native handle.
        GpuMesh* uploadMesh(const systems::leal::gltf::Primitive& primitive,
                            const systems::leal::gltf::GLTF& asset);

        // Upload a material's textures/uniforms and return an engine-native handle.
        GpuMaterial* uploadMaterial(const systems::leal::gltf::Material& material,
                                    const systems::leal::gltf::GLTF& asset);

        // Re-upload a single material slot to the GPU material uniform buffer.
        // Used by KHR_animation_pointer to sync animated material properties.
        void reuploadMaterialSlot(uint32_t uniformSlot,
                                  const systems::leal::gltf::Material& material,
                                  const systems::leal::gltf::GLTF& asset);

        /// The asset's material `materialIndex` was changed in place (its
        /// factors, KHR_texture_transform, ...): re-uploads its uniforms.
        void materialChanged(uint64_t materialIndex);

        /// Which nodes pick() can hit.
        enum class PickFilter {
            selectable, ///< KHR_node_selectability (clicks, KHR_interactivity's onSelect)
            hoverable,  ///< KHR_node_hoverability (onHoverIn, onHoverOut)
        };
        /// What pick() hit.
        struct PickResult {
            int64_t node = -1;           ///< the glTF node hit, -1 when none
            double point[3] = {0, 0, 0}; ///< world-space hit point
            double rayOrigin[3] = {0, 0, 0};
            double distance = 0;         ///< from rayOrigin to point
        };
        /// The node whose geometry the ray through (x, y) hits first, in the
        /// last rendered frame (camera and node transforms). x, y in 0..1 of
        /// the rendered image, from its top left. KHR_node_selectability (or,
        /// with PickFilter::hoverable, KHR_node_hoverability): nodes that
        /// aren't (false on the node or an ancestor) are skipped; visibility
        /// doesn't matter. Triangles of each node's mesh in their rest pose
        /// (no skinning or morphing; one instance).
        PickResult pick(double x, double y, PickFilter filter = PickFilter::selectable) const;

        /// A node's world matrix in the last rendered frame (row-major, as
        /// vector_math). False when there's no such node.
        bool getNodeWorldMatrix(uint64_t nodeIndex, systems::leal::vector_math::Matrix4<double>& out) const;
        /// The view matrix of the last rendered frame (row-major).
        const systems::leal::vector_math::Matrix4<double>& getLastViewMatrix() const { return lastViewMatrix; }
        /// The projection matrix of the last rendered frame (row-major; all zeros before the first frame).
        const systems::leal::vector_math::Matrix4<double>& getLastProjectionMatrix() const { return lastProjectionMatrix; }

        void setCamera(uint32_t index);
        void setScene(uint32_t index);

        // Notify the renderer of the current swapchain dimensions.
        // Must be called once after creation and whenever the surface resizes.
        void resize(uint32_t width, uint32_t height);

        // Creates all built-in shader pipeline variants for the given color format.
        // Must be called once before render(). Replaces createDefaultPipeline().
        void createDefaultPipelines(systems::leal::campello_gpu::PixelFormat colorFormat);

        // Detects KHR_mesh_quantization accessors in the scene (setScene())
        // and sets quantizedLayout (Metal only; pipelines come from the cache).
        void detectQuantizedLayout();

        // Render to the device's swapchain (Android / platforms where the device
        // owns the surface).
        void render();

        // Render to an externally provided color target (e.g., an MTKView drawable
        // texture on macOS). The renderer's own depth buffer (from resize()) is used.
        void render(std::shared_ptr<systems::leal::campello_gpu::TextureView> colorView);

        // Render a fully-prepared scene description (ECS-driven path).
        void render(const RenderScene& scene,
                    std::shared_ptr<systems::leal::campello_gpu::TextureView> colorView);

        void update(double dt);

        // Override the camera used by render(). Both matrices are column-major
        // float[16] (the standard layout for simd_float4x4 and most graphics APIs).
        // Overrides the GLTF camera until clearCameraOverride() is called.
        void setCameraMatrices(const float *viewColMajor16, const float *projColMajor16);
        void clearCameraOverride();

        // Returns the approximate bounding radius of the current scene,
        // computed from node world-space positions in setScene().
        float getBoundsRadius() const;

        // Returns the world-space center of the current scene's mesh geometry
        // bounding box, computed in setScene() — mirrors the glTF Sample
        // Viewer's default of pointing the camera at the scene's actual visual
        // center rather than assuming it's at the origin. (0,0,0) for an
        // empty/boundless scene.
        void getBoundsCenter(float *outX, float *outY, float *outZ) const;

        void setViewMode(ViewMode mode);
        ViewMode getViewMode() const;

        // Compatibility wrapper for the old debug toggle.
        // `true` maps to `ViewMode::worldNormal`, `false` maps to `ViewMode::normal`.
        void setDebugMode(bool enabled);
        bool isDebugModeEnabled() const;

        // KHR_materials_variants — switch the active named material variant.
        // variantIndex selects an entry from asset->khrMaterialsVariants.
        // Pass -1 to restore each primitive's default material (the asset default).
        void setMaterialVariant(int32_t variantIndex);
        uint32_t getMaterialVariantCount() const;
        std::string getMaterialVariantName(uint32_t variantIndex) const;

        // Animation control — multi-animation support.
        // Multiple animations can play simultaneously on different node sets.
        uint32_t getAnimationCount() const;
        std::string getAnimationName(uint32_t animationIndex) const;
        double getAnimationDuration(uint32_t animationIndex) const;

        // Per-animation playback control.
        void playAnimation(uint32_t animationIndex);            // Start/resume specific animation
        void pauseAnimation(uint32_t animationIndex);           // Pause specific animation
        void stopAnimation(uint32_t animationIndex);            // Stop and reset specific animation to time 0
        void stopAllAnimations();                               // Stop all animations

        // Per-animation state queries.
        bool isAnimationPlaying(uint32_t animationIndex) const; // Get playback state
        void setAnimationLoop(uint32_t animationIndex, bool loop);  // Set loop mode
        bool isAnimationLooping(uint32_t animationIndex) const;   // Get loop mode

        // Per-animation time control.
        void setAnimationTime(uint32_t animationIndex, double time);  // Seek to specific time
        double getAnimationTime(uint32_t animationIndex) const;       // Get current time

        /// Shows animation `animationIndex` at `time` seconds (within its
        /// keyframes) now, and keeps it there on every update() until
        /// releaseAnimation(): for an application that decides the time
        /// itself (KHR_interactivity's animation/start). Stops its playback.
        void poseAnimation(uint32_t animationIndex, double time);
        /// Ends poseAnimation(): the properties it animated keep their values.
        void releaseAnimation(uint32_t animationIndex);

        // Scene presentation controls (clear color, lighting layers).
        void setClearColor(float r, float g, float b, float a);
        void getClearColor(float *outR, float *outG, float *outB, float *outA) const;

        void setPunctualLightsEnabled(bool enabled);
        bool isPunctualLightsEnabled() const;

        void setDefaultLightEnabled(bool enabled);
        bool isDefaultLightEnabled() const;

        // Environment map / IBL controls.
        void setEnvironmentMap(std::shared_ptr<systems::leal::campello_gpu::Texture> cubemap);

        // Load 6 face images (+X, -X, +Y, -Y, +Z, -Z) into a cube texture.
        // Supports PNG, JPEG, WebP, HDR, EXR. Returns nullptr on failure.
        std::shared_ptr<systems::leal::campello_gpu::Texture> loadEnvironmentMap(
            const std::string &px, const std::string &nx,
            const std::string &py, const std::string &ny,
            const std::string &pz, const std::string &nz);

        // Load a single equirectangular image (2:1 aspect ratio) and convert
        // it to a cubemap on the CPU. Supports PNG, JPEG, HDR, EXR.
        // faceSize is the desired size of each cubemap face; 0 means auto
        // (half the equirectangular height). rotation turns the map about
        // the world's up axis (setEnvironmentUpAxis()), radians
        // counter-clockwise seen from above: with Z up, the image's centre
        // column faces +X at 0 and +Y at a quarter turn. Returns nullptr on
        // failure.
        std::shared_ptr<systems::leal::campello_gpu::Texture> loadEquirectangularEnvironmentMap(
            const std::string &path, uint32_t faceSize = 0, float rotation = 0.0f);
        // The same from an encoded image in memory (a map embedded in a
        // document, or fetched): `size` bytes at `data`.
        std::shared_ptr<systems::leal::campello_gpu::Texture> loadEquirectangularEnvironmentMap(
            const uint8_t *data, size_t size, uint32_t faceSize = 0, float rotation = 0.0f);

        /// An equirectangular map as the six faces of a cube map, made on the
        /// CPU: +X, -X, +Y, -Y, +Z, -Z, each `size` x `size` pixels of RGBA
        /// (half floats, or 8-bit for 8-bit images).
        struct EnvironmentFaces {
            uint32_t size = 0;
            bool halfFloat = false;
            std::vector<uint8_t> pixels;
        };
        /// The slow part of loadEquirectangularEnvironmentMap() (decoding and
        /// resampling; seconds for an 8K map), without the GPU: callable from
        /// any thread, so an app can keep drawing while a large map loads.
        /// The faces bake on threads of their own where there are threads.
        /// nullptr if the bytes don't decode.
        static std::shared_ptr<EnvironmentFaces> prepareEquirectangularEnvironmentMap(
            const uint8_t *data, size_t size, UpAxis upAxis, uint32_t faceSize = 0, float rotation = 0.0f);
        /// The sun in an environment, if it has one: the direction towards it
        /// (world space, as the faces are: prepared with their up axis and
        /// rotation) from the centre of its brightest spot, weighted by
        /// brightness. An environment has a sun when its brightest texel is
        /// at least `minContrast` times its average luminance (over the
        /// sphere) and the texels within 10% of it lie within about 8 degrees
        /// of their centre (one disc, not a bright overcast sky or a clipped
        /// 8-bit image). A sun clipped in the image is found too, by its
        /// plateau; its intensity isn't known then, only its direction.
        struct SunEstimate {
            std::array<float, 3> direction{0.0f, 0.0f, 1.0f};
            float contrast = 0.0f;  ///< brightest texel / average luminance
        };
        static std::optional<SunEstimate> estimateSun(const EnvironmentFaces& faces, float minContrast = 10.0f);
        /// Uploads prepared faces as a cube map (with its mip chain) for
        /// setEnvironmentMap(). nullptr if they're empty.
        std::shared_ptr<systems::leal::campello_gpu::Texture> createEnvironmentMap(const EnvironmentFaces &faces);

        // The world's up axis for equirectangular environments: their zenith
        // (top row) is drawn towards +Y (default, glTF) or +Z (CAD, BIM, IFC).
        // Applies to loadEquirectangularEnvironmentMap() and the built-in
        // default map, which is rebuilt if it's already in use; cube faces
        // given to loadEnvironmentMap() or setEnvironmentMap() are used as they are.
        void setEnvironmentUpAxis(UpAxis axis);
        UpAxis getEnvironmentUpAxis() const { return environmentUpAxis; }

        void setSkyboxEnabled(bool enabled);
        void setIBLEnabled(bool enabled);
        void setEnvironmentIntensity(float intensity);
        bool isSkyboxEnabled() const;
        bool isIBLEnabled() const;
        float getEnvironmentIntensity() const;
        /// The environment cube map (before prefiltering), or nullptr.
        std::shared_ptr<systems::leal::campello_gpu::Texture> getEnvironmentMap() const { return environmentMap; }
        bool getSkyboxEnabled() const { return skyboxEnabled; }

        /// How blurred the environment is drawn behind the scene, 0 (sharp,
        /// the default) to 1 (as the roughest reflection). Above 0 the sky
        /// samples the GGX-prefiltered environment at blur * (its mip levels
        /// - 1), as the Khronos glTF Sample Viewer does (it uses 0.6). Not
        /// applied to a background map, nor on DirectX yet (sharp there).
        void setSkyboxBlur(float blur);
        float getSkyboxBlur() const { return skyboxBlur; }

        /// A cube map drawn behind the scene instead of the environment, which
        /// still lights it; nullptr (the default) draws the environment. See
        /// prepareEquirectangularBackground() and createEnvironmentMap().
        void setBackgroundMap(std::shared_ptr<systems::leal::campello_gpu::Texture> cubemap);
        std::shared_ptr<systems::leal::campello_gpu::Texture> getBackgroundMap() const { return backgroundMap; }
        /// prepareEquirectangularEnvironmentMap() for a background: an 8-bit
        /// image (PNG, JPEG, WebP) is sRGB, so its faces are decoded to linear
        /// half floats and look as the image does behind the scene (tone
        /// mapped and exposed as the sky is). HDR and EXR images as they are.
        static std::shared_ptr<EnvironmentFaces> prepareEquirectangularBackground(
            const uint8_t *data, size_t size, UpAxis upAxis, uint32_t faceSize = 0, float rotation = 0.0f);
        /// A material's constants as uploaded: the floats of its uniform
        /// slot (layout in buildSlotRaw()), or nullptr. For the path tracer.
        const float* materialUniforms(const GpuMaterial* material) const;

        // Draws on top of the finished frame, for example a stats display. Called once per
        // render() just before the frame is submitted, with the frame's encoder and color
        // target (null means the device's swapchain) and a frame index below
        // kMaxFramesInFlight. The callback begins and ends its own render pass, using
        // LoadOp::load to keep the frame. Pass nullptr to remove it.
        void setOverlayCallback(OverlayCallback callback);

        /// Order of opaque draws within a frame (see OpaqueOrder).
        void setOpaqueOrder(OpaqueOrder order) { opaqueOrder = order; }
        OpaqueOrder getOpaqueOrder() const { return opaqueOrder; }

        /// render(RenderScene): skip the draws the camera can't see (their
        /// world-space bounds outside the view). On by default; a caller that
        /// already culls (render_system()) loses only the CPU test. Draws
        /// with no bounds, and instanced or skinned draws without
        /// DrawCall::localBounds, are always drawn. Sun shadows take every
        /// caster either way. RenderStats::culledNodeCount counts the draws
        /// skipped, visibleNodeCount those drawn.
        void setViewCulling(bool enabled) { viewCulling = enabled; }
        bool getViewCulling() const { return viewCulling; }

        /// True when meshes with this vertex layout (GpuMesh::layout) can be
        /// drawn: the backend's shaders have a vertex stage that reads only
        /// attributes the layout has (call after createDefaultPipelines()).
        /// VertexLayout::positionOnly() is supported on Metal, Vulkan and DirectX.
        bool supportsVertexLayout(const VertexLayout& layout) const {
            return supportsProgram(kPbrProgram, layout);
        }

        /// Registers an app shader program (call after createDefaultPipelines();
        /// see program.hpp for the shader contract). Returns kInvalidProgram
        /// when the desc has no binary for this backend or it doesn't load.
        ProgramHandle registerProgram(const ShaderProgramDesc& desc);
        /// Draws the loaded asset (setAsset(), render(colorView)) with an
        /// app program instead of the built-in PBR shaders: every primitive,
        /// with its material's bindings, culling and blending as for PBR,
        /// skinned and morphed meshes included if the program deforms them
        /// (campello::deform(), program_interface.metal.h). kPbrProgram (the
        /// default) goes back to PBR; an unknown handle draws PBR. The debug
        /// views (setViewMode()) stay built-in. Scenes given to
        /// render(RenderScene) choose per material (GpuMaterial::program).
        void setAssetProgram(ProgramHandle program) { assetProgram = program; }
        ProgramHandle getAssetProgram() const { return assetProgram; }
        /// App data for every draw of `program` (at most
        /// kProgramParametersMaxSize bytes, copied): a tint, a time, a
        /// strength. Metal: the vertex stage reads it at [[buffer(
        /// CAMPELLO_PROGRAM_PARAMETERS_BUFFER)]]. Vulkan: push constants, both
        /// stages (CAMPELLO_PROGRAM_PARAMETERS in program_interface.glsl).
        /// WebGPU: a uniform at group 2 binding 2, both stages
        /// (program_interface.wgsl). DirectX: a constant buffer in register
        /// space 4, both stages (program_interface.hlsli). Takes effect from
        /// the next render(); size 0 removes it. False when too big or for
        /// the built-in program.
        bool setProgramParameters(ProgramHandle program, const void* data, size_t size);
        /// 128 bytes on Vulkan (what every device takes as push constants),
        /// 256 elsewhere: parameters that must work everywhere fit in 128.
#if (defined(ANDROID) || defined(__linux__)) && !defined(__EMSCRIPTEN__)
        static constexpr size_t kProgramParametersMaxSize = 128;
#else
        static constexpr size_t kProgramParametersMaxSize = 256;
#endif
        static constexpr uint32_t kProgramParametersSlot = 24;  ///< Metal [[buffer(24)]]
        /// True when meshes with this layout can be drawn by the program.
        bool supportsProgram(ProgramHandle program, const VertexLayout& layout) const {
            return meshRecipe.ready && program < programs.size() && vertexStageFor(program, layout) != nullptr;
        }
        /// True when wide line meshes (GpuMesh::wideLines) can be drawn
        /// (Metal). Elsewhere, draw the lines as a lineList instead.
        bool supportsWideLines() const {
            return meshRecipe.ready && !programs.empty() && !programs[kPbrProgram].wideLineFragment.empty() &&
                   vertexStageFor(kPbrProgram, VertexLayout::wideLine(), false, true) != nullptr;
        }
        /// Data for a wide line mesh (GpuMesh::wideLines,
        /// VertexLayout::wideLine()).
        struct WideLineVertices {
            /// Per segment, 8 floats: start xyz, half width in output pixels,
            /// end xyz, 0. The mesh's POSITION buffer.
            std::vector<float> segments;
            /// 6 per segment (two triangles over its 4 vertices 4s..4s+3).
            std::vector<uint32_t> indices;
            [[nodiscard]] uint32_t vertexCount() const { return (uint32_t)(segments.size() / 8 * 4); }
        };
        /// Expands a line list (xyz `positions`, pairs of `indices`) into
        /// wide line quads `widthPixels` wide (output pixels). Degenerate
        /// segments are dropped.
        static WideLineVertices expandLines(const float* positions, size_t vertexCount, const uint32_t* indices,
                                            size_t indexCount, float widthPixels);
        /// True when line meshes (GpuMesh::topology lineList/lineStrip) with
        /// this layout can be drawn by the built-in program (Metal, Vulkan, DirectX).
        bool supportsLines(const VertexLayout& layout = VertexLayout::positionOnly()) const {
            return meshRecipe.ready && vertexStageFor(kPbrProgram, layout, true) != nullptr;
        }
        /// Draws the scene with one program into colorView (a texture of
        /// options.colorFormat, renderWidth x renderHeight as set by
        /// resize()): no skybox, anti-aliasing or transmission. Draws whose
        /// layout the program can't read are skipped. Typical use: element
        /// ids into an r32uint target, read back for picking.
        void renderProgramPass(const RenderScene& scene,
                               std::shared_ptr<systems::leal::campello_gpu::TextureView> colorView,
                               const ProgramPassOptions& options);
        /// Whether renderGBuffer() works on this backend (Metal, Vulkan, DirectX).
        bool supportsGBuffer() const { return gbufferProgram.fragmentModule != nullptr && meshRecipe.ready; }
        /// Draws the scene's opaque draws into the G-buffer (gBuffer()) at
        /// renderWidth x renderHeight (resize()): normals, roughness, base
        /// colour, metallic, motion vectors, depth. The input for screen-
        /// space and ray traced effects, temporal reuse, denoising and
        /// upscaling. Motion is against the previous renderGBuffer() call's
        /// camera (none on the first call or after resetMotionHistory()) and
        /// each draw's DrawCall::previousWorldTransform /
        /// previousJointMatrixBuffer. Pass unjittered projections (or the
        /// same jitter both frames). Submitted, not waited for.
        void renderGBuffer(const RenderScene& scene);
        const GBufferTargets& gBuffer() const { return gbufferTargets; }
        /// Forgets the previous camera (a camera cut): the next
        /// renderGBuffer() reports object motion only.
        void resetMotionHistory() {
            gbufferHistoryValid = false;
            taaHistoryValid = false;
        }
        /// The layout of meshes with GpuMesh::layout == nullptr (glTF/PBR;
        /// joint and weight formats follow the loaded asset).
        const VertexLayout& standardVertexLayout() const { return standardLayout; }
        /// Clip planes (world space, up to 6): fragments where n.p + d < 0 for
        /// any plane are discarded; planes are {nx, ny, nz, d} (normalised
        /// here). While planes are set, built-in materials draw without
        /// back-face culling, so the inside of cut solids shows; with section
        /// caps on, back faces of single-sided materials are painted in the
        /// cap colour (a solid-looking cut). Empty = no clipping. Only on
        /// backends where supportsClipPlanes() (Metal, Vulkan, DirectX).
        void setClipPlanes(const std::vector<std::array<double, 4>>& planes);
        const std::vector<std::array<double, 4>>& getClipPlanes() const { return clipPlanes; }
        void setSectionCaps(bool enabled, float r = 0.35f, float g = 0.35f, float b = 0.38f);
        bool supportsClipPlanes() const;
        static constexpr size_t kMaxClipPlanes = 6;

        /// Mesh pipelines created so far (cache size; for statistics and tests).
        size_t meshPipelineCount() const { return meshPipelineCache.size(); }

        /// FXAA: smooths edges in a pass over the finished frame. With a render
        /// scale (setRenderScale()) the reduced frame is smoothed, then scaled up
        /// by a second pass. Not used with TAA or SSAA. Default off.
        void setFxaaEnabled(bool enabled);
        /// Temporal anti-aliasing (render(RenderScene, view), where
        /// supportsGBuffer()): each frame's projection is jittered by a
        /// sub-pixel Halton(2, 3) offset, the G-buffer pass (renderGBuffer())
        /// runs first for motion, and a resolve pass blends the frame into a
        /// history reprojected along the motion, clamped to the frame's
        /// neighbourhood against ghosting. Replaces FXAA while on; off with
        /// SSAA (setSsaaScale() > 1). The history restarts on resize, when
        /// toggled and with resetMotionHistory(). Default off.
        void setTemporalAntiAliasing(bool enabled) {
            if (enabled != taaEnabled) taaHistoryValid = false;
            taaEnabled = enabled;
        }
        bool getTemporalAntiAliasing() const { return taaEnabled; }
        /// Sun shadows from a screen-space visibility mask (Metal) instead of
        /// the shadow maps: `visibility`'s red channel, 1 lit .. 0 shadowed,
        /// at renderWidth x renderHeight (e.g. RayTracedShadows' output,
        /// denoised by RealtimeDenoiser). Applies to the first shadow-casting
        /// directional light (LightData::castShadows) whether or not
        /// setShadowsEnabled() is on; the shadow map passes are skipped.
        /// Null: back to the shadow maps. Kept until replaced.
        void setShadowMask(std::shared_ptr<systems::leal::campello_gpu::Texture> visibility) {
            shadowMask = std::move(visibility);
        }
        /// Ambient occlusion from a screen-space mask (Metal) instead of
        /// SSAO's estimate: `occlusion`'s red channel, 1 open .. 0 occluded,
        /// at renderWidth x renderHeight (e.g. RayTracedAmbientOcclusion's
        /// output, denoised), applied as SSAO is (an edge-aware 4 x 4 blur,
        /// the frame darkened), whether or not SSAO is on. Null: SSAO (when
        /// on) as before. Kept until replaced.
        void setAmbientOcclusionMask(std::shared_ptr<systems::leal::campello_gpu::Texture> occlusion) {
            aoMask = std::move(occlusion);
        }
        /// Ray traced reflections (Metal): `radiance` (linear, before
        /// exposure, at renderWidth x renderHeight; e.g. PathTracer::
        /// traceReflections() denoised) replaces the prefiltered environment
        /// in the specular term of opaque, non-transmissive surfaces up to
        /// `maxRoughness` (fading back to the environment towards it; above,
        /// rough surfaces keep the environment). Needs image-based lighting
        /// on. Null: off. Kept until replaced.
        void setReflections(std::shared_ptr<systems::leal::campello_gpu::Texture> radiance, float maxRoughness = 0.6f) {
            reflections = std::move(radiance);
            reflectionMaxRoughness = std::clamp(maxRoughness, 0.01f, 1.0f);
        }
        /// Indirect diffuse light (Metal): `irradiance` (rgba16float, at
        /// renderWidth x renderHeight, as the irradiance map: what a white
        /// diffuse surface reflects, before exposure; e.g. DdgiVolume's)
        /// replaces the irradiance map in opaque, non-transmissive surfaces'
        /// diffuse term. Needs image-based lighting on. Null: off.
        /// (setReflections() too takes rgba16float: both are copied side by
        /// side into one texture the shaders read.)
        void setIndirectDiffuse(std::shared_ptr<systems::leal::campello_gpu::Texture> irradiance) {
            indirectDiffuse = std::move(irradiance);
        }
        /// Direct light (Metal): `radiance` (rgba16float, the same size as
        /// the other screen lighting textures, linear, before exposure; e.g.
        /// RestirDirectLighting's, denoised) replaces the punctual light loop
        /// (at most 4 lights, sun shadows only) in opaque, non-transmissive
        /// surfaces: their diffuse and specular direct light. Sheen and
        /// clearcoat lose their direct term while it's on. Null: off. Kept
        /// until replaced.
        void setDirectLighting(std::shared_ptr<systems::leal::campello_gpu::Texture> radiance) {
            directLighting = std::move(radiance);
        }
        /// The current frame's weight in the TAA history (0..1, default 0.1):
        /// lower is smoother and slower to follow change.
        void setTemporalAntiAliasingBlend(float blend) { taaBlend = std::clamp(blend, 0.01f, 1.0f); }
        /// The temporal anti-aliasing / upscaling implementation used while
        /// setTemporalAntiAliasing() is on (default Upscaler::builtin). One
        /// the device doesn't support (supportsUpscaler()), or that refuses
        /// the current sizes (MetalFX: up to Device::
        /// getTemporalUpscalerMaxScale() per axis, 2 or 3 by GPU, so render
        /// scales down to 0.5 or 0.34), falls back to the built-in resolve. The
        /// history restarts when it changes. setTemporalAntiAliasingBlend()
        /// applies to the built-in one only.
        void setUpscaler(Upscaler value) {
            if (value != upscaler) taaHistoryValid = false;
            upscaler = value;
            metalFxFailed = false;
        }
        Upscaler getUpscaler() const { return upscaler; }
        bool supportsUpscaler(Upscaler value) const;
        /// The implementation the last frame used (getUpscaler(), or builtin
        /// after a fallback).
        Upscaler activeUpscaler() const { return lastUpscaler; }
        bool isFxaaEnabled() const;

        void setSsaaScale(float scale);
        /// Render scale (0.25 .. 1, default 1): the scene (and the G-buffer,
        /// so the ray traced effects and denoisers that use it) is drawn at
        /// this fraction of renderWidth x renderHeight in each direction and
        /// scaled up to the output: with setTemporalAntiAliasing() on, by
        /// the temporal upscaler (the frames' jittered samples accumulated at
        /// the output size along the motion vectors: detail close to native
        /// resolution after a few frames), else bilinearly (after FXAA when it's on). Ignored while
        /// SSAA is on (setSsaaScale() > 1).
        void setRenderScale(float scale);
        float getRenderScale() const { return renderScale; }
        /// The size the scene is drawn at (renderWidth x renderHeight times the
        /// render scale; the G-buffer's size).
        uint32_t internalWidth() const;
        uint32_t internalHeight() const;
        /// Sun shadows: the first directional light with castShadows casts a
        /// shadow map over the opaque draws (Metal, Vulkan, DirectX; supportsShadows()).
        /// On by default.
        void setShadowsEnabled(bool enabled) { shadowsEnabled = enabled; }
        bool getShadowsEnabled() const { return shadowsEnabled; }
        /// Shadow map width and height in texels (default 2048).
        void setShadowMapResolution(uint32_t texels);
        bool supportsShadows() const { return shadowPipeline != nullptr; }
        /// The shadow map is redrawn only when the light, its resolution or
        /// the casters (meshes, their buffers and transforms) change; call
        /// this after rewriting a mesh's (or a draw's instanceTransformBuffer)
        /// buffers in place. Skinned casters redraw it every frame.
        void invalidateShadowMap() {
            shadowMapValid = false;
            shadowNearValid = false;
        }
        /// Material specialization (on by default): the built-in PBR shader
        /// is compiled per set of optional features a material uses
        /// (specular, sheen, clearcoat, transmission/volume, iridescence,
        /// anisotropy, world mapping, unlit, the debug views), with the
        /// unused ones left out, which makes plain materials much cheaper to
        /// shade. A combination's pipeline is created the first time it's
        /// drawn. Off: one pipeline that decides every feature at run time.
        /// Metal (and Vulkan); a no-op elsewhere.
        void setMaterialSpecialization(bool enabled) { materialSpecialization = enabled; }
        bool getMaterialSpecialization() const { return materialSpecialization; }
        /// Simple lighting (off by default), for slow graphics cards: rough,
        /// non-metallic, opaque or alpha-masked materials (by their factors:
        /// roughness over 0.45, metallic under 0.5) without optional features
        /// are lit by the sky's diffuse light and the lights only: no normal
        /// maps, occlusion maps, highlights or reflections, and harder shadow
        /// edges. Other materials (water, glass, metal), app programs, the
        /// debug views and frames with ray traced light are drawn as always.
        /// Needs material specialization on. Metal, Vulkan, DirectX; a no-op
        /// on WebGPU. The first frame after a change may make pipelines.
        void setSimpleLighting(bool enabled) { simpleLighting = enabled; }
        bool getSimpleLighting() const { return simpleLighting; }
        /// Simple lighting for `material` only, while setSimpleLighting() is
        /// off: for the surfaces that fill most of a picture and hardly shine
        /// (leaves, distant ground), so the others keep their full lighting.
        /// The same conditions as setSimpleLighting(); materials that don't
        /// meet them are drawn as always. Free to change at any time.
        void setMaterialSimpleLighting(GpuMaterial* material, bool enabled);
        /// A finer shadow map for the part of the view nearest the camera
        /// (two cascades; on by default). Off: one map over the whole scene.
        void setShadowCascades(bool enabled) { shadowCascades = enabled; }

        /// World-space box mapping for `material`'s textures (base colour,
        /// normal, metallic-roughness, occlusion, emissive), for geometry
        /// without texture coordinates: faces facing up or down use the plan
        /// projection, the others a projection along their own horizontal
        /// direction (v down), one repeat per `repeatSize` world units, so
        /// textures run on across separate meshes. The up axis is the
        /// environment's (setEnvironmentUpAxis()). 0 turns it off.
        void setMaterialWorldMapping(GpuMaterial* material, float repeatSize);

        /// World mapping for curved, steep surfaces far from the origin
        /// (cliffs, rock): off (the default), a steep face is mapped along
        /// its own horizontal direction, exact on flat walls, but where the
        /// normal turns from pixel to pixel the texture is torn. On, it takes
        /// the nearest of eight fixed directions (at most 8 % stretched), with
        /// ragged borders between them. The same number of texture samples.
        /// The path tracer keeps the plain mapping, by the triangles' own
        /// normals. Without world mapping it does nothing.
        void setMaterialWorldMappingCurved(GpuMaterial* material, bool curved);

        /// Macro variation for `material`'s world-mapped base colour texture
        /// (setMaterialWorldMapping()), so its tiling doesn't show over large
        /// areas (lawns, paving, earth seen from above): a second sample of
        /// the texture, rotated and scaled, shows through in patches about
        /// two repeats across, and brightness and warmth drift over about
        /// three, by `strength` (0..1; 0 turns it off). Base colour only:
        /// normal and other textures keep the plain mapping. The path tracer
        /// applies the same variation. Without world mapping it does nothing.
        void setMaterialMacroVariation(GpuMaterial* material, float strength);

        /// Makes `material` a shadow catcher, as for a ground under a model
        /// seen against a photographed background: it draws only the sun's
        /// shadow, as black at its base colour's alpha (0.6: shadows take 60%
        /// of what's behind them), and nothing where the sun reaches it, so
        /// the background shows through. Upload it as a BLEND material (its
        /// draws go in the transparent pass). The path tracer sees it from
        /// the camera only: its rays darken what they see through it where a
        /// shadow ray towards the sun is blocked, and nothing else hits it
        /// (bounces, shadow and sky rays pass). false makes it a plain
        /// material again.
        void setMaterialShadowCatcher(GpuMaterial* material, bool shadowCatcher);

        /// Exposure in EV: colours are multiplied by 2^ev before tone mapping
        /// (meshes and sky). 0 by default (unchanged).
        void setExposure(float ev) { exposureEv = ev; }
        float getExposure() const { return exposureEv; }

        /// Haze: distant surfaces fade towards its colour (struct Haze). Off by
        /// default (density 0), where it costs nothing: with haze the materials
        /// are drawn by pipelines of their own, created at the first frame that
        /// needs them (keep a tiny density rather than 0 to switch often). It covers
        /// what the built-in materials draw, unlit ones too, on every backend;
        /// not the sky, so take its colour from the sky at the horizon, and not
        /// section caps or wide lines. App shader programs on Metal have
        /// campello::applyHaze(). SSAO is applied to the finished frame, so it
        /// darkens haze as well. The path tracer doesn't see it.
        void setHaze(const Haze& haze) { haze_ = haze; }
        const Haze& getHaze() const { return haze_; }

        /// Screen-space ambient occlusion: darkens creases, corners and
        /// contact areas of opaque geometry. Computed from the scene depth at
        /// the output size and multiplied into the finished frame (after
        /// anti-aliasing), so it affects direct light too: a viewport effect.
        /// Off by default. `radius` is in world units (metres for BIM; 0.5),
        /// `intensity` a power applied to the result (1.5).
        void setAmbientOcclusion(bool enabled) { aoEnabled = enabled; }
        bool getAmbientOcclusion() const { return aoEnabled; }
        void setAmbientOcclusionRadius(float radius) { aoRadius = radius; }
        void setAmbientOcclusionIntensity(float intensity) { aoIntensity = intensity; }
        bool supportsAmbientOcclusion() const { return aoPipeline != nullptr && aoApplyPipeline != nullptr; }
        float getSsaaScale() const;

        // KHR_texture_procedurals bake controls.
        // Sets the resolution for load-time procedural texture baking.
        // Default is 1024. Must be called before setScene() to take effect.
        void setProceduralBakeSize(int size);

        /// Compress 8-bit textures for the GPU (off by default):
        /// uploadMaterial()'s images and baked procedural textures are
        /// encoded once (KTX2 UASTC, campello_image) and uploaded as the
        /// device's compressed format (BC7, ASTC 4x4 or ETC2) with their mip
        /// chain, about a quarter of the memory of RGBA8. Encoding costs
        /// about 0.1 s per 512x512 texture on a desktop CPU (more on one
        /// thread, as on the web), once per texture. Textures stay RGBA8
        /// where it doesn't apply: no compressed format on the device,
        /// linear data where the format is sRGB-only (ASTC here), alpha on
        /// ETC2 RGB, sizes that aren't whole 4x4 blocks. Set before the
        /// textures are uploaded.
        void setTextureCompression(bool enabled) { textureCompression = enabled; }
        bool getTextureCompression() const { return textureCompression; }

        /// True when this device keeps KTX2 (Basis) textures of this kind
        /// compressed on the GPU: colour data (`srgb`) or linear data (normal
        /// maps...). Linear data on a GPU whose compressed format is ASTC (Apple,
        /// most mobile GPUs) is transcoded to RGBA8, since campello_gpu has ASTC
        /// only as sRGB; an app encoding its own KTX2 textures can skip those.
        bool canCompressTextures(bool srgb) const;
        int getProceduralBakeSize() const;

        std::shared_ptr<systems::leal::campello_gpu::Device> getDevice() const { return device; }

        // Returns statistics from the last completed frame.
        RenderStats getLastFrameStats() const;

    private:
        void ensureSceneColorTexture();
        // (Re)creates the depth buffer at the scene target size (see
        // sceneTargetWidth()). Waits for the GPU before releasing the old one.
        void ensureDepthTexture();
        // Drops the cached FXAA / SSAA downsample bind groups of every frame
        // slot: they reference the scene color textures, so they must be
        // rebuilt whenever those textures are recreated or released.
        void invalidatePostProcessBindGroups();
        void drawFxaa(const std::shared_ptr<systems::leal::campello_gpu::CommandEncoder> &encoder,
                      const std::shared_ptr<systems::leal::campello_gpu::TextureView> &colorView);
        // Size of the target the scene passes render into: the output size,
        // or the output size times ssaaScale when SSAA is active (the scene
        // is then rendered into a scaled intermediate texture and
        // downsampled). Viewports, scissors, the depth buffer and the
        // skybox's screen-size uniforms must all use this size.
        uint32_t sceneTargetWidth() const;
        uint32_t sceneTargetHeight() const;

        // Lazily creates the shared material BindGroupLayout (26 entries: base
        // color/metallic-roughness/normal/emissive/occlusion/specular/sheen/
        // clearcoat/transmission/volume/iridescence/anisotropy textures+samplers,
        // the punctual-lights UBO, and the screen-space-refraction scene color
        // texture). Idempotent — a no-op once bindGroupLayout exists. Normally
        // first triggered by setScene(), but createDefaultPipelines()'s Vulkan
        // branch also needs it (to build the pipeline's descriptor set layout)
        // and — per the documented call order (createDefaultPipelines() before
        // setAsset()) — may run before setScene() ever has.
        void ensureBindGroupLayout();

        // Vulkan-only: lazily creates vulkanMaterialBindGroupLayout (set 0: 24
        // texture/sampler entries + a MaterialUniforms UBO) and
        // vulkanFrameBindGroupLayout (set 1: LightsUniform + CameraUniforms UBOs,
        // environmentMap cube texture + sampler, sceneColorTexture + sampler).
        // Separate from the shared bindGroupLayout Metal also uses — the shared
        // layout has binding-number collisions (17/18 are declared as textures
        // there but need to also carry MaterialUniforms/CameraUniforms buffers,
        // which is legal on Metal's independent texture/buffer argument-index
        // spaces but not on Vulkan's single-descriptor-type-per-binding model;
        // campello_gpu's Device::createBindGroup() silently drops the mismatched
        // buffer writes rather than erroring, so this was a silent no-op, not a
        // crash). Idempotent — a no-op once vulkanMaterialBindGroupLayout exists.
        void ensureVulkanPbrBindGroupLayouts();

        // Grows (or lazily creates) a zero-filled fallback vertex buffer so it can
        // cover at least `requiredBytes`. These buffers stand in for missing
        // per-vertex attributes (TANGENT, TEXCOORD_0, JOINTS_0, WEIGHTS_0) and must
        // be at least as large as the biggest primitive in the current scene needs —
        // a fixed size silently under-covers large meshes, which Metal's draw
        // validation catches as a "vertex buffer too small for maxVertexID" abort.
        void ensureFallbackBuffer(std::shared_ptr<systems::leal::campello_gpu::Buffer> &buf,
                                   uint64_t requiredBytes);

        // Shared equirectangular-to-cubemap conversion, used by both
        // loadEquirectangularEnvironmentMap() and the built-in default map.
        // intensityScale multiplies radiance values during the bake (not the
        // same knob as setEnvironmentIntensity(), which scales at render
        // time for every environment map, built-in or user-loaded) — it
        // exists so the built-in map's specific exposure calibration can be
        // corrected once here without changing what environmentIntensity=1.0
        // means for a user's own loaded HDRI.
        std::shared_ptr<systems::leal::campello_gpu::Texture> convertEquirectangularImageToCubemap(
            const std::shared_ptr<systems::leal::campello_image::Image> &img, uint32_t faceSize,
            float intensityScale = 1.0f, float rotation = 0.0f);
        // Its CPU half (prepareEquirectangularEnvironmentMap()).
        static std::shared_ptr<EnvironmentFaces> bakeEquirectangularFaces(
            const std::shared_ptr<systems::leal::campello_image::Image> &img, uint32_t faceSize,
            UpAxis upAxis, float intensityScale, float rotation, bool decodeSrgb = false);

        // Decodes the embedded default skybox (a small real photo, not a flat
        // placeholder) so IBL has something plausible to reflect out of the box.
        std::shared_ptr<systems::leal::campello_gpu::Texture> createBuiltinDefaultEnvironmentMap();

        // Accessors for uploaded GPU resources.
        std::shared_ptr<systems::leal::campello_gpu::Buffer>  getGpuBuffer(uint32_t index) const;
        std::shared_ptr<systems::leal::campello_gpu::Texture> getGpuTexture(uint32_t index) const;
        uint32_t getGpuBufferCount()  const;
        uint32_t getGpuTextureCount() const;

        std::shared_ptr<systems::leal::campello_gpu::BindGroup> getBindGroup(uint32_t index) const;
        uint32_t getBindGroupCount() const;
        std::shared_ptr<systems::leal::campello_gpu::BindGroup> getDefaultBindGroup() const;
    };

    std::string getVersion();

}
