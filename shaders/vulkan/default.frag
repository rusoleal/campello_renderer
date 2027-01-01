#version 450

// campello_renderer default Vulkan fragment shader — full glTF PBR, transliterated
// directly from shaders/metal/default.metal's fragmentMain_textured (the single
// source of truth for this math). Implements: metallic-roughness Cook-Torrance
// GGX BRDF, image-based lighting (diffuse irradiance + roughness-blurred specular
// reflection from an environment cubemap), normal mapping, and KHR_materials_
// specular/anisotropy/iridescence/clearcoat/sheen/transmission.
//
// MaterialUniforms/CameraUniforms/LightsUniform are read as std140 UBOs here
// (set 0 binding 24, set 1 bindings 1/0) instead of Metal's `constant`/argument-
// buffer reads — binding numbers are fresh/Vulkan-only (see campello_renderer.cpp's
// ensureVulkanPbrBindGroupLayouts()) because the shared bindGroupLayout Metal also
// uses has real 17/18 binding-number collisions with two of the clearcoat texture
// bindings that are legal on Metal's independent texture/buffer argument-index
// spaces but not on Vulkan's single-descriptor-type-per-binding model.
//
// KHR_texture_transform is applied here in the fragment stage (not the vertex
// stage, unlike the vertex-attribute-based placeholder this replaces) — affine 2D
// transforms commute with barycentric interpolation, so this is exact, not an
// approximation, and keeps MaterialUniforms fragment-stage-only.

// --- Material (set 0, binding 24) ---------------------------------------------
// Byte-exact mirror of MaterialUniforms in default.metal (and the authoritative
// C++ writer, Renderer::buildSlotRaw() in campello_renderer.cpp) — every scalar
// gap below is a deliberate, explicitly-sized padding run reproducing Metal's own
// (non-minimal) manual alignment, not GLSL's default std140 packing. Do not
// remove the _padN fields or reorder members — offsets must match byte-for-byte
// since both platforms read the same uploaded buffer.
layout(std140, set = 0, binding = 24) uniform MaterialUniforms {
    vec4  baseColorFactor;           // 0
    vec4  uvTransformRow0;           // 16   [a, b, tx, hasTransform]
    vec4  uvTransformRow1;           // 32   [c, d, ty, 0]
    float metallicFactor;            // 48
    float roughnessFactor;           // 52
    float normalScale;               // 56
    float alphaMode;                 // 60   0=opaque, 1=mask, 2=blend
    float alphaCutoff;               // 64
    float unlit;                     // 68
    float hasNormalTexture;          // 72
    float hasEmissiveTexture;        // 76
    float hasOcclusionTexture;       // 80
    float occlusionStrength;         // 84
    float doubleSided;               // 88: 1 = double-sided material (no section cap)
    float _pad1;                     // 92
    vec4  emissiveFactor;            // 96
    float ior;                       // 112
    float specularFactor;            // 116
    float hasSpecularTexture;        // 120
    float hasSpecularColorTexture;   // 124
    float _pad2;                     // 128
    float _pad3;                     // 132
    float _pad4;                     // 136
    float _pad5;                     // 140
    vec4  specularColorFactor;       // 144
    float _pad6;                     // 160
    float _pad7;                     // 164
    float _pad8;                     // 168
    float _pad9;                     // 172
    vec4  sheenColorFactor;          // 176
    float sheenRoughnessFactor;      // 192
    float hasSheenColorTexture;      // 196
    float hasSheenRoughnessTexture;  // 200
    float clearcoatFactor;           // 204
    float clearcoatRoughnessFactor;  // 208
    float hasClearcoatTexture;       // 212
    float hasClearcoatRoughnessTexture; // 216
    float hasClearcoatNormalTexture; // 220
    float clearcoatNormalScale;      // 224
    float transmissionFactor;        // 228
    float hasTransmissionTexture;    // 232
    float thicknessFactor;           // 236
    float attenuationDistance;       // 240
    float hasThicknessTexture;       // 244
    float _pad10;                    // 248
    float _pad11;                    // 252
    vec4  attenuationColor;          // 256
    float viewMode;                  // 272
    float environmentIntensity;      // 276
    float iblEnabled;                // 280
    float iridescenceFactor;         // 284
    float iridescenceIor;            // 288
    float iridescenceThicknessMin;   // 292
    float iridescenceThicknessMax;   // 296
    float hasIridescenceTexture;     // 300
    float hasIridescenceThicknessTexture; // 304
    float anisotropyStrength;        // 308
    float anisotropyRotation;        // 312
    float hasAnisotropicTexture;     // 316
    float dispersion;                // 320
    float worldMapping;              // 324  world-space box mapping: world units per repeat (0: off)
    float worldMappingUp;            // 328  1: z up, 0: y up; 2, -1: the same on curved ground
    float macroVariation;            // 332  world mapping's macro variation strength (0: off)
    vec4  normalUvTransformRow0;     // 336  independent KHR_texture_transform for normalTexture
    vec4  normalUvTransformRow1;     // 352
    float texCoord1Mask;             // 368
    // KHR_texture_transform of these textures, each its own.
    vec4  metallicRoughnessUvTransformRow0; // 384
    vec4  metallicRoughnessUvTransformRow1; // 400
    vec4  occlusionUvTransformRow0;  // 416
    vec4  occlusionUvTransformRow1;  // 432
    vec4  emissiveUvTransformRow0;   // 448
    vec4  emissiveUvTransformRow1;   // 464
} mat;

// Material specialization (as default.metal's specializedMaterial()): the
// optional features as specialization constant 0, a bit mask set per
// pipeline from the material's own uniforms (Renderer::materialFeaturesOf()).
// A bit is clear only when the material's values already switch its feature
// off, so MAT_<field> gives the value the uniform holds anyway, but as a
// constant the driver folds, dropping the feature's code. The default (no
// constant): every feature, read from the uniforms at run time. (Fields are
// read through these macros, not copied: a copy of the block into a local
// struct went to scratch memory on an Adreno 642L, 7x slower.)
layout(constant_id = 0) const uint kMaterialFeatures = 0xFFFFFFFFu;
layout(constant_id = 1) const uint kHaze = 0u;  // 1: Renderer::setHaze() is on
const uint kFeatureSpecular     = 1u << 0;
const uint kFeatureSheen        = 1u << 1;
const uint kFeatureClearcoat    = 1u << 2;
const uint kFeatureTransmission = 1u << 3;
const uint kFeatureIridescence  = 1u << 4;
const uint kFeatureAnisotropy   = 1u << 5;
const uint kFeatureWorldMapping = 1u << 6;
const uint kFeatureUnlit        = 1u << 7;
const uint kFeatureViewMode     = 1u << 8;
const uint kFeatureAlphaMask    = 1u << 9;   // alphaMode MASK: discards
const uint kFeatureClipping     = 1u << 10;  // clip planes, section caps (set per frame)
const uint kFeatureSimple       = 1u << 11;  // setSimpleLighting(); never in the general pipeline
const bool kSimpleLighting = kMaterialFeatures != 0xFFFFFFFFu && (kMaterialFeatures & kFeatureSimple) != 0u;
#define MAT_specularFactor ((kMaterialFeatures & kFeatureSpecular) != 0u ? mat.specularFactor : 1.0)
#define MAT_hasSpecularTexture ((kMaterialFeatures & kFeatureSpecular) != 0u ? mat.hasSpecularTexture : 0.0)
#define MAT_hasSpecularColorTexture ((kMaterialFeatures & kFeatureSpecular) != 0u ? mat.hasSpecularColorTexture : 0.0)
#define MAT_specularColorFactor ((kMaterialFeatures & kFeatureSpecular) != 0u ? mat.specularColorFactor : vec4(1.0, 1.0, 1.0, mat.specularColorFactor.w))
#define MAT_sheenColorFactor ((kMaterialFeatures & kFeatureSheen) != 0u ? mat.sheenColorFactor : vec4(0.0, 0.0, 0.0, mat.sheenColorFactor.w))
#define MAT_hasSheenColorTexture ((kMaterialFeatures & kFeatureSheen) != 0u ? mat.hasSheenColorTexture : 0.0)
#define MAT_hasSheenRoughnessTexture ((kMaterialFeatures & kFeatureSheen) != 0u ? mat.hasSheenRoughnessTexture : 0.0)
#define MAT_clearcoatFactor ((kMaterialFeatures & kFeatureClearcoat) != 0u ? mat.clearcoatFactor : 0.0)
#define MAT_hasClearcoatTexture ((kMaterialFeatures & kFeatureClearcoat) != 0u ? mat.hasClearcoatTexture : 0.0)
#define MAT_hasClearcoatRoughnessTexture ((kMaterialFeatures & kFeatureClearcoat) != 0u ? mat.hasClearcoatRoughnessTexture : 0.0)
#define MAT_hasClearcoatNormalTexture ((kMaterialFeatures & kFeatureClearcoat) != 0u ? mat.hasClearcoatNormalTexture : 0.0)
#define MAT_transmissionFactor ((kMaterialFeatures & kFeatureTransmission) != 0u ? mat.transmissionFactor : 0.0)
#define MAT_hasTransmissionTexture ((kMaterialFeatures & kFeatureTransmission) != 0u ? mat.hasTransmissionTexture : 0.0)
#define MAT_thicknessFactor ((kMaterialFeatures & kFeatureTransmission) != 0u ? mat.thicknessFactor : 0.0)
#define MAT_hasThicknessTexture ((kMaterialFeatures & kFeatureTransmission) != 0u ? mat.hasThicknessTexture : 0.0)
#define MAT_dispersion ((kMaterialFeatures & kFeatureTransmission) != 0u ? mat.dispersion : 0.0)
#define MAT_iridescenceFactor ((kMaterialFeatures & kFeatureIridescence) != 0u ? mat.iridescenceFactor : 0.0)
#define MAT_hasIridescenceTexture ((kMaterialFeatures & kFeatureIridescence) != 0u ? mat.hasIridescenceTexture : 0.0)
#define MAT_hasIridescenceThicknessTexture ((kMaterialFeatures & kFeatureIridescence) != 0u ? mat.hasIridescenceThicknessTexture : 0.0)
#define MAT_anisotropyStrength ((kMaterialFeatures & kFeatureAnisotropy) != 0u ? mat.anisotropyStrength : 0.0)
#define MAT_hasAnisotropicTexture ((kMaterialFeatures & kFeatureAnisotropy) != 0u ? mat.hasAnisotropicTexture : 0.0)
#define MAT_worldMapping ((kMaterialFeatures & kFeatureWorldMapping) != 0u ? mat.worldMapping : 0.0)
#define MAT_unlit ((kMaterialFeatures & kFeatureUnlit) != 0u ? mat.unlit : 0.0)
#define MAT_viewMode ((kMaterialFeatures & kFeatureViewMode) != 0u ? mat.viewMode : 0.0)


// --- Per-frame (set 1) ----------------------------------------------------------
struct Light {
    vec4 position;   // xyz = position/dir, w = type (0=dir, 1=point, 2=spot)
    vec4 color;      // xyz = rgb, w = intensity
    vec4 direction;  // xyz = spot dir, w = range
    vec4 spotAngles; // x = innerCone, y = outerCone, z = casts the shadow map
};
layout(std140, set = 1, binding = 0) uniform LightsUniform {
    uint  lightCount;
    uint  _lpad0;
    uint  _lpad1;
    uint  _lpad2;
    Light lights[4];
} lightsBlock;

layout(std140, set = 1, binding = 1) uniform CameraUniforms {
    vec4 cameraPos;    // xyz used, w unused
    mat4 viewMatrix;
    mat4 projMatrix;
    vec2 screenSize;
    vec2 _cpad;
    // Clip block (Renderer::uploadClipUniforms()).
    uvec4 clipInfo;       // x = plane count, y = section caps on
    vec4  capColor;
    vec4  clipPlanes[6];  // xyz = unit normal, w = d: kept where dot(n, p) + d >= 0
    // Sun shadows (Renderer::render()): shadow map clip from world.
    mat4  shadowViewProj;
    vec4  shadowParams;   // x = on, y = texel size (uv)
    vec4  viewParams;     // x = exposure in EV (colour x 2^EV before tone mapping)
    mat4  shadowNearViewProj;  // the near cascade (sun shadows)
    vec4  shadowNearParams;    // x = near cascade on
    vec4  hazeColor;           // rgb linear, w = density at the camera's height (0: no haze)
    vec4  hazeFalloff;         // xyz = up / scale height, w = where it starts
} camera;

layout(set = 1, binding = 2) uniform textureCube environmentMap;
layout(set = 1, binding = 3) uniform sampler     environmentSampler;
layout(set = 1, binding = 4) uniform texture2D   sceneColorTexture;
layout(set = 1, binding = 5) uniform sampler     sceneColorSampler;
// IBL precompute resources — see Renderer::bakeIblResources() /
// shaders/vulkan/ibl_bake.frag. environmentMap above (binding 2) is now the
// GGX-prefiltered specular cubemap (bakeIblResources() rebinds it there);
// irradianceMap is the separate Lambertian-convolved diffuse cubemap.
layout(set = 1, binding = 6) uniform textureCube irradianceMap;
layout(set = 1, binding = 7) uniform texture2D   brdfLutTexture;
layout(set = 1, binding = 8) uniform sampler     brdfLutSampler;
layout(set = 1, binding = 9)  uniform texture2D     shadowMap;     // sun shadows (depth)
layout(set = 1, binding = 10) uniform samplerShadow shadowSampler; // compare less-or-equal
layout(set = 1, binding = 11) uniform texture2D     shadowMapNear; // sun shadows, near cascade

// --- Per-material textures/samplers (set 0) -------------------------------------
layout(set = 0, binding = 0)  uniform texture2D baseColorTexture;
layout(set = 0, binding = 1)  uniform sampler   baseColorSampler;
layout(set = 0, binding = 2)  uniform texture2D metallicRoughnessTexture;
layout(set = 0, binding = 3)  uniform sampler   metallicRoughnessSampler;
layout(set = 0, binding = 4)  uniform texture2D normalTexture;
layout(set = 0, binding = 5)  uniform sampler   normalSampler;
layout(set = 0, binding = 6)  uniform texture2D emissiveTexture;
layout(set = 0, binding = 7)  uniform sampler   emissiveSampler;
layout(set = 0, binding = 8)  uniform texture2D occlusionTexture;
layout(set = 0, binding = 9)  uniform sampler   occlusionSampler;
layout(set = 0, binding = 10) uniform texture2D specularTexture;
layout(set = 0, binding = 11) uniform sampler   specularSampler;
layout(set = 0, binding = 12) uniform texture2D specularColorTexture;
layout(set = 0, binding = 13) uniform sampler   specularColorSampler;
layout(set = 0, binding = 14) uniform texture2D sheenColorTexture;          // reuses baseColorSampler
layout(set = 0, binding = 15) uniform texture2D sheenRoughnessTexture;      // reuses baseColorSampler
layout(set = 0, binding = 16) uniform texture2D clearcoatTexture;           // reuses baseColorSampler
layout(set = 0, binding = 17) uniform texture2D clearcoatRoughnessTexture;  // reuses baseColorSampler
layout(set = 0, binding = 18) uniform texture2D clearcoatNormalTexture;     // reuses baseColorSampler
layout(set = 0, binding = 19) uniform texture2D transmissionTexture;        // reuses baseColorSampler
layout(set = 0, binding = 20) uniform texture2D thicknessTexture;           // reuses baseColorSampler
layout(set = 0, binding = 21) uniform texture2D iridescenceTexture;         // reuses baseColorSampler
layout(set = 0, binding = 22) uniform texture2D iridescenceThicknessTexture;// reuses baseColorSampler
layout(set = 0, binding = 23) uniform texture2D anisotropicTexture;         // reuses baseColorSampler

// --- Vertex stage inputs ---------------------------------------------------------
layout(location = 0) in vec3 worldPos;
layout(location = 1) in vec3 worldNormalRaw;
layout(location = 2) in vec3 worldTangentRaw;
layout(location = 3) in vec3 worldBitangentRaw;

// The geometric frame the shading uses: the interpolated vertex frame, or for
// position-only meshes (default_lean.vert, zero normal) the flat face normal
// derived from screen-space derivatives of worldPos. Filled at the top of main().
vec3 worldNormalIn;
vec3 worldTangentIn;
vec3 worldBitangentIn;
layout(location = 4) in vec2 fragTexcoord0;
layout(location = 5) in vec2 fragTexcoord1;
layout(location = 6) in vec4 fragColor0;

layout(location = 0) out vec4 outColor;

const float PI = 3.14159265359;

// --- KHR_texture_transform / TEXCOORD_1 selection -------------------------------
const uint kUV1BaseColor            = 1u << 0;
const uint kUV1MetallicRoughness    = 1u << 1;
const uint kUV1Normal               = 1u << 2;
const uint kUV1Emissive             = 1u << 3;
const uint kUV1Occlusion            = 1u << 4;
const uint kUV1Specular             = 1u << 5;
const uint kUV1SpecularColor        = 1u << 6;
const uint kUV1SheenColor           = 1u << 7;
const uint kUV1SheenRoughness       = 1u << 8;
const uint kUV1Clearcoat            = 1u << 9;
const uint kUV1ClearcoatRoughness   = 1u << 10;
const uint kUV1ClearcoatNormal      = 1u << 11;
const uint kUV1Transmission         = 1u << 12;
const uint kUV1Thickness            = 1u << 13;
const uint kUV1Iridescence          = 1u << 14;
const uint kUV1IridescenceThickness = 1u << 15;
const uint kUV1Anisotropic          = 1u << 16;

vec2 selectUV(vec2 uv0, vec2 uv1, float packedMask, uint bit) {
    return (uint(packedMask) & bit) != 0u ? uv1 : uv0;
}

vec2 applyUvTransform(vec2 uv, vec4 row0, vec4 row1) {
    vec3 uv3 = vec3(uv, 1.0);
    return vec2(dot(row0.xyz, uv3), dot(row1.xyz, uv3));
}

// A texture's coordinates: its UV set (by its bit in the mask), then its own
// KHR_texture_transform when it has one (row0.w).
vec2 textureUV(vec2 uv0, vec2 uv1, float packedMask, uint bit, vec4 row0, vec4 row1) {
    vec2 uv = selectUV(uv0, uv1, packedMask, bit);
    return row0.w > 0.5 ? applyUvTransform(uv, row0, row1) : uv;
}

// --- BRDF helper functions (verbatim transliteration of default.metal) ---------
float D_GGX(float roughness, float NdotH) {
    float a  = roughness * roughness;
    float a2 = a * a;
    float d  = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d + 0.0001);
}

float V_SmithGGX(float NdotL, float NdotV, float roughness) {
    float a  = roughness * roughness;
    float GL = NdotV * sqrt(NdotL * NdotL * (1.0 - a) + a);
    float GV = NdotL * sqrt(NdotV * NdotV * (1.0 - a) + a);
    return 0.5 / max(GL + GV, 0.0001);
}

float F_Schlick_scalar(float F0, float cosTheta) {
    float x = 1.0 - cosTheta;
    return F0 + (1.0 - F0) * (x * x * x * x * x);
}

const mat3 kXyzToRec709 = mat3(
    3.2404542, -0.9692660,  0.0556434,
   -1.5371385,  1.8760108, -0.2040259,
   -0.4985314,  0.0415560,  1.0572252
);

vec3 Fresnel0ToIor(vec3 fresnel0) {
    vec3 sqrtF0 = sqrt(clamp(fresnel0, 0.0, 0.9999));
    return (vec3(1.0) + sqrtF0) / (vec3(1.0) - sqrtF0);
}

float FresnelDielectric(float cosTheta1, float n1, float n2) {
    float sinTheta2Sq = (n1 * n1) / (n2 * n2) * (1.0 - cosTheta1 * cosTheta1);
    if (sinTheta2Sq > 1.0) return 1.0;
    float cosTheta2 = sqrt(1.0 - sinTheta2Sq);
    float r_s = (n1 * cosTheta1 - n2 * cosTheta2) / (n1 * cosTheta1 + n2 * cosTheta2);
    float r_p = (n2 * cosTheta1 - n1 * cosTheta2) / (n2 * cosTheta1 + n1 * cosTheta2);
    return 0.5 * (r_s * r_s + r_p * r_p);
}

vec3 FresnelDielectric3(float cosTheta1, float n1, vec3 n2) {
    vec3 sinTheta2Sq = (vec3(n1 * n1) / (n2 * n2)) * (1.0 - cosTheta1 * cosTheta1);
    vec3 cosTheta2 = sqrt(clamp(vec3(1.0) - sinTheta2Sq, vec3(0.0), vec3(1.0)));
    vec3 r_s = (n1 * cosTheta1 - n2 * cosTheta2) / (n1 * cosTheta1 + n2 * cosTheta2);
    vec3 r_p = (n2 * cosTheta1 - n1 * cosTheta2) / (n2 * cosTheta1 + n1 * cosTheta2);
    return 0.5 * (r_s * r_s + r_p * r_p);
}

vec3 EvalSensitivity(float opd, vec3 shift) {
    float phase = 2.0 * PI * opd * 1.0e-9;
    vec3 val = vec3(5.4856e-13, 4.4201e-13, 5.2481e-13);
    vec3 pos = vec3(1.6810e+06, 1.7953e+06, 2.2084e+06);
    vec3 var = vec3(4.3278e+09, 9.3046e+09, 6.6121e+09);

    vec3 xyz = val * sqrt(2.0 * PI * var) * cos(pos * phase + shift) * exp(-phase * phase * var);
    xyz.x += 9.7470e-14 * sqrt(2.0 * PI * 4.5282e+09) * cos(2.2399e+06 * phase + shift.x) * exp(-4.5282e+09 * phase * phase);
    xyz /= 1.0685e-7;

    return kXyzToRec709 * xyz;
}

vec3 EvalIridescence(float outsideIOR, float eta2, float cosTheta1, float thinFilmThickness, vec3 baseF0) {
    float iridescenceIor = mix(outsideIOR, eta2, smoothstep(0.0, 0.03, thinFilmThickness));
    float sinTheta2Sq = (outsideIOR * outsideIOR) / (iridescenceIor * iridescenceIor)
                        * (1.0 - cosTheta1 * cosTheta1);
    float cosTheta2Sq = 1.0 - sinTheta2Sq;
    if (cosTheta2Sq < 0.0) {
        return vec3(1.0);
    }
    float cosTheta2 = sqrt(cosTheta2Sq);

    float R12   = FresnelDielectric(cosTheta1, outsideIOR, iridescenceIor);
    float T121  = 1.0 - R12;
    float phi12 = (iridescenceIor < outsideIOR) ? PI : 0.0;
    float phi21 = PI - phi12;

    vec3 baseIOR = Fresnel0ToIor(baseF0);
    vec3 R23   = FresnelDielectric3(cosTheta2, iridescenceIor, baseIOR);
    vec3 phi23 = vec3(baseIOR.x < iridescenceIor ? PI : 0.0,
                       baseIOR.y < iridescenceIor ? PI : 0.0,
                       baseIOR.z < iridescenceIor ? PI : 0.0);

    float opd = 2.0 * iridescenceIor * thinFilmThickness * cosTheta2;
    vec3  phi = vec3(phi21) + phi23;

    vec3 R123 = clamp(vec3(R12) * R23, vec3(1e-5), vec3(0.9999));
    vec3 r123 = sqrt(R123);
    vec3 Rs   = (T121 * T121) * R23 / (vec3(1.0) - R123);

    vec3 C0 = vec3(R12) + Rs;
    vec3 I  = C0;

    vec3 Cm = Rs - vec3(T121);
    for (int m = 1; m <= 2; ++m) {
        Cm *= r123;
        vec3 Sm = 2.0 * EvalSensitivity(float(m) * opd, float(m) * phi);
        I += Cm * Sm;
    }

    return max(I, vec3(0.0));
}

float D_GGX_Anisotropic(float NdotH, float HdotT, float HdotB, float ax, float ay) {
    float X = HdotT / ax;
    float Y = HdotB / ay;
    float tmp = X * X + Y * Y + NdotH * NdotH;
    return 1.0 / (PI * ax * ay * tmp * tmp);
}

float D_Charlie(float roughness, float NdotH) {
    float invAlpha = 1.0 / max(roughness * roughness, 0.0001);
    float cos2h    = NdotH * NdotH;
    float sin2h    = max(1.0 - cos2h, 0.0078125);
    return (2.0 + invAlpha) * pow(sin2h, invAlpha * 0.5) / (2.0 * PI);
}

float V_Neubelt(float NdotV, float NdotL) {
    return clamp(1.0 / (4.0 * (NdotL + NdotV - NdotL * NdotV)), 0.0, 1.0);
}

// Roughness-aware IBL Fresnel with single-scattering (FssEss) + multi-scattering
// (FmsEms) energy compensation — glTF-Sample-Renderer's getIBLGGXFresnel
// (ibl.glsl), from Fdez-Aguera's "A Multiple-Scattering Microfacet Model for
// Real-Time Image-based Lighting" (https://bruop.github.io/ibl/#single_scattering_results).
// Replaces the plain pow(1-NdotV,5) Schlick this used to use for IBL specular,
// which had no roughness dependence at all (rough dielectrics kept a bright
// grazing rim they shouldn't, and rough metals lost energy with no
// compensation).
vec3 iblGGXFresnel(float NdotV, float roughness, vec3 F0) {
    vec2 fAB = texture(sampler2D(brdfLutTexture, brdfLutSampler), clamp(vec2(NdotV, roughness), 0.0, 1.0)).rg;
    vec3 Fr = max(vec3(1.0 - roughness), F0) - F0;
    vec3 kS = F0 + Fr * pow(clamp(1.0 - NdotV, 0.0, 1.0), 5.0);
    vec3 FssEss = kS * fAB.x + fAB.y;

    float Ems = 1.0 - (fAB.x + fAB.y);
    vec3 Favg = F0 + (vec3(1.0) - F0) / 21.0;
    vec3 FmsEms = Ems * FssEss * Favg / (vec3(1.0) - Favg * Ems);

    return FssEss + FmsEms;
}

// Khronos PBR Neutral tone mapping — the glTF-Sample-Renderer's actual current
// default (see GltfState.ToneMaps.KHR_PBR_NEUTRAL), not the plain Reinhard this
// replaces. Ported verbatim from the reference's tonemapping.glsl.
vec3 toneMapKhronosPbrNeutral(vec3 color) {
    const float startCompression = 0.8 - 0.04;
    const float desaturation = 0.15;

    float x = min(color.r, min(color.g, color.b));
    float offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
    color -= offset;

    float peak = max(color.r, max(color.g, color.b));
    if (peak < startCompression) return color;

    float d = 1.0 - startCompression;
    float newPeak = 1.0 - d * d / (peak + d - startCompression);
    color *= newPeak / peak;

    float g = 1.0 - 1.0 / (desaturation * (peak - newPeak) + 1.0);
    return mix(color, vec3(newPeak), g);
}

// The swapchain target is plain (non-sRGB-tagged) unorm — see
// Device::getSwapchainPixelFormat() picking VK_FORMAT_B8G8R8A8_UNORM — so, as in
// the reference's own toneMap() wrapper, linear-to-sRGB encoding must happen here
// rather than relying on the hardware to do it on write.
vec3 linearToSRGBFast(vec3 color) {
    return pow(color, vec3(1.0 / 2.2));
}

// One shadow map's verdict on P: 1 lit .. 0 shadowed, 3x3 percentage-closer
// filtering; `inside` false where the map doesn't cover P. Receiver bias as
// shaders/metal/default.metal's shadowLookup().
float shadowLookup(texture2D map, mat4 M, float texel, vec3 P, vec3 N, vec3 L, out bool inside) {
    float worldTexel = 2.0 * texel / max(length(vec3(M[0][0], M[1][0], M[2][0])), 1e-6);
    float depthPerWorld = length(vec3(M[0][2], M[1][2], M[2][2]));
    float NdotL = clamp(dot(N, L), 0.0, 1.0);
    float slope = sqrt(1.0 - NdotL * NdotL) / max(NdotL, 0.2);
    vec4 clip = M * vec4(P + N * worldTexel * (1.0 + slope), 1.0);
    vec3 ndc = clip.xyz / clip.w;
    vec2 uv = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    inside = all(greaterThanEqual(uv, vec2(2.0 * texel))) && all(lessThanEqual(uv, vec2(1.0 - 2.0 * texel)));
    if (!inside) {
        return 1.0;
    }
    // Beyond the far plane (receivers farther from the light than every
    // caster, as a ground under a long shadow): at it, so the casters
    // still shade it and empty texels (cleared to 1) don't.
    float depth = min(ndc.z - depthPerWorld * worldTexel, 1.0);
    float lit = 0.0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            lit += textureLod(sampler2DShadow(map, shadowSampler), vec3(uv + vec2(x, y) * texel, depth), 0.0);
        }
    }
    return lit / 9.0;
}

// How lit P is by the shadow-casting light: the near cascade where it covers
// P, else the far one (the whole scene); outside both, lit.
float sunShadow(vec3 P, vec3 N, vec3 L) {
    if (camera.shadowParams.x < 0.5) {
        return 1.0;
    }
    bool inside = false;
    if (camera.shadowNearParams.x > 0.5) {
        float lit = shadowLookup(shadowMapNear, camera.shadowNearViewProj, camera.shadowParams.y, P, N, L, inside);
        if (inside) {
            return lit;
        }
    }
    return shadowLookup(shadowMap, camera.shadowViewProj, camera.shadowParams.y, P, N, L, inside);
}

// One bilinear comparison instead of nine, for simple lighting.
float shadowLookupFast(texture2D map, mat4 M, float texel, vec3 P, vec3 N, vec3 L, out bool inside) {
    float worldTexel = 2.0 * texel / max(length(vec3(M[0][0], M[1][0], M[2][0])), 1e-6);
    float depthPerWorld = length(vec3(M[0][2], M[1][2], M[2][2]));
    float slope = 1.5 - clamp(dot(N, L), 0.0, 1.0);
    vec4 clip = M * vec4(P + N * worldTexel * (0.5 + slope), 1.0);
    vec2 uv = vec2(clip.x * 0.5 + 0.5, 0.5 - clip.y * 0.5);
    inside = all(greaterThanEqual(uv, vec2(2.0 * texel))) && all(lessThanEqual(uv, vec2(1.0 - 2.0 * texel)));
    if (!inside) return 1.0;
    return textureLod(sampler2DShadow(map, shadowSampler), vec3(uv, min(clip.z - depthPerWorld * worldTexel, 1.0)), 0.0);
}
float sunShadowFast(vec3 P, vec3 N, vec3 L) {
    if (camera.shadowParams.x < 0.5) return 1.0;
    bool inside = false;
    if (camera.shadowNearParams.x > 0.5) {
        float lit = shadowLookupFast(shadowMapNear, camera.shadowNearViewProj, camera.shadowParams.y, P, N, L, inside);
        if (inside) return lit;
    }
    return shadowLookupFast(shadowMap, camera.shadowViewProj, camera.shadowParams.y, P, N, L, inside);
}

// Macro variation (Renderer::setMaterialMacroVariation()): a world-mapped
// texture breaks up its tiling over a few repeats. A second sample, rotated
// and scaled, shows through in large patches, and brightness and warmth
// drift, by the material's strength (0..1). The same integer hash in every
// backend and in the path tracers, so traced and drawn images agree.
float macroHash(vec2 c) {
    ivec2 i = ivec2(c);
    uint h = (uint(i.x) * 0x8da6b343u) ^ (uint(i.y) * 0xd8163841u);
    h ^= h >> 15; h *= 0x2c1b3c6du; h ^= h >> 12; h *= 0x297a2d39u; h ^= h >> 15;
    return float(h) * (1.0 / 4294967296.0);
}
float macroNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = p - i;
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(macroHash(i), macroHash(i + vec2(1.0, 0.0)), u.x),
               mix(macroHash(i + vec2(0.0, 1.0)), macroHash(i + vec2(1.0, 1.0)), u.x), u.y);
}
float macroFbm(vec2 p) {
    return 0.5 * macroNoise(p) + 0.3 * macroNoise(p * 2.03 + 17.1) + 0.2 * macroNoise(p * 4.01 + 41.7);
}
// The second sample's coordinates: rotated (3-4-5) and 0.87 times the size.
vec2 macroSecondUV(vec2 uv) {
    return vec2(0.8 * uv.x - 0.6 * uv.y, 0.6 * uv.x + 0.8 * uv.y) * 0.87 + vec2(0.37, 0.71);
}
// How much of the second sample shows (patches about two repeats across).
float macroBlend(vec2 uv) {
    return smoothstep(0.4, 0.6, macroFbm(uv * 0.45 + 7.7));
}
// Brightness and warmth drifting over about three repeats.
vec3 macroTint(vec2 uv, float strength) {
    float b = macroFbm(uv * 0.33) - 0.5;
    float w = macroFbm(uv * 0.33 + 31.3) - 0.5;
    return (1.0 + strength * 1.2 * b) * vec3(1.0 + strength * 0.6 * w, 1.0, 1.0 - strength * 0.6 * w);
}

// World-space box mapping (Renderer::setMaterialWorldMapping()), for
// geometry without texture coordinates (CAD, BIM): faces facing up or down
// take the plan projection (u east, v south), the others a projection along
// their own horizontal direction (u to the right seen from outside, v down),
// one repeat per `size` world units, so textures run continuously across
// elements. T and B are the directions u and v grow in (normal mapping).
// On curved ground (Renderer::setMaterialWorldMappingCurved(), told by
// MaterialUniforms::worldMappingUp) a direction of each point's own would tear
// the texture: far from the origin a small turn moves it by many repeats.
// There it's the nearest of eight fixed directions, and waves make the borders
// between them ragged, so that they don't show as lines. No more samples than
// without. No macroFbm(), no angle: they cost an Adreno 642L 7 ms a frame.
void worldMappingFrame(vec3 P, vec3 N, float size, float up, out vec2 uv, out vec3 T, out vec3 B) {
    bool zUp = up > 0.5;
    bool curved = up < -0.5 || up > 1.5;
    float ragged = 0.0;
    if (curved) {
        vec2 q = ((zUp ? P.xy : P.xz) + 0.7 * (zUp ? P.z : P.y)) * (5.0 / size);
        ragged = 0.22 * (sin(1.7 * q.x + 2.0 * sin(1.3 * q.y)) + sin(2.9 * q.y + 2.0 * sin(2.3 * q.x)));
    }
    vec3 U = zUp ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0);
    float nu = dot(N, U);
    if (abs(nu) > (curved ? 0.7071 + 0.2 * ragged : 0.7071)) {
        T = vec3(1.0, 0.0, 0.0);
        B = zUp ? vec3(0.0, -1.0, 0.0) : vec3(0.0, 0.0, 1.0);
    } else {
        vec3 h;
        if (curved) {
            vec2 d = zUp ? N.xy : N.xz;
            d += 0.7854 * ragged * vec2(-d.y, d.x);
            vec2 a = abs(d);
            if (min(a.x, a.y) > 0.41421 * max(a.x, a.y)) d = sign(d) * 0.70710678;
            else d = a.x > a.y ? vec2(sign(d.x), 0.0) : vec2(0.0, sign(d.y));
            h = zUp ? vec3(d, 0.0) : vec3(d.x, 0.0, d.y);
        } else {
            h = normalize(N - U * nu);
        }
        T = cross(U, h);
        B = -U;
    }
    uv = vec2(dot(P, T), dot(P, B)) / size;
}

// Haze (Renderer::setHaze()): how much of what's at p it hides, 0 to 1. Its
// density falls with height, summed along the way from the camera. Only called
// in the hazed pipelines (kHaze): without haze it costs nothing.
float hazeAmount(vec3 p) {
    vec3 way = p - camera.cameraPos.xyz;
    float climb = max(dot(way, camera.hazeFalloff.xyz), -80.0);
    float thinning = abs(climb) < 1e-3 ? 1.0 - 0.5 * climb : (1.0 - exp(-climb)) / climb;
    return 1.0 - exp(-camera.hazeColor.w * max(length(way) - camera.hazeFalloff.w, 0.0) * thinning);
}

void main() {
    vec2 texcoord0In = fragTexcoord0;  // world mapping replaces it
    // Derivatives are taken unconditionally (uniform control flow).
    vec3 faceNormal = cross(dFdx(worldPos), dFdy(worldPos));
    worldNormalIn    = worldNormalRaw;
    worldTangentIn   = worldTangentRaw;
    worldBitangentIn = worldBitangentRaw;
    if (dot(worldNormalRaw, worldNormalRaw) < 1e-8) {
        vec3 N = length(faceNormal) > 1e-20 ? normalize(faceNormal) : vec3(0.0, 0.0, 1.0);
        if (dot(N, camera.cameraPos.xyz - worldPos) < 0.0) {
            N = -N;
        }
        vec3 T = abs(N.y) < 0.999 ? normalize(cross(vec3(0.0, 1.0, 0.0), N)) : normalize(cross(vec3(1.0, 0.0, 0.0), N));
        worldNormalIn    = N;
        worldTangentIn   = T;
        worldBitangentIn = cross(N, T);
    }
    if (MAT_worldMapping > 0.0) {
        vec3 T, B;
        worldMappingFrame(worldPos, normalize(worldNormalIn), MAT_worldMapping, mat.worldMappingUp, texcoord0In, T, B);
        worldTangentIn   = T;
        worldBitangentIn = B;
    }

    // Clip planes (Renderer::setClipPlanes()): discard the clipped side. With
    // section caps on, back faces of single-sided surfaces (the inside of a
    // cut solid, visible through the cut) take the cap colour.
    // Only in the pipelines that need it: with a discard anywhere in it, a
    // fragment shader is run for hidden surfaces too (Apple's and other tile
    // based GPUs can't remove them first, early depth writes are off).
    if ((kMaterialFeatures & kFeatureClipping) != 0u) for (uint i = 0u; i < camera.clipInfo.x; ++i) {
        if (dot(camera.clipPlanes[i].xyz, worldPos) + camera.clipPlanes[i].w < 0.0) {
            discard;
        }
    }
    if ((kMaterialFeatures & kFeatureClipping) != 0u && camera.clipInfo.y != 0u && !gl_FrontFacing && mat.doubleSided < 0.5) {
        outColor = vec4(camera.capColor.rgb, 1.0);
        return;
    }

    vec2 uv0 = texcoord0In;
    if (mat.uvTransformRow0.w > 0.5) {
        uv0 = applyUvTransform(texcoord0In, mat.uvTransformRow0, mat.uvTransformRow1);
    }
    vec2 baseColorUV = (mat.uvTransformRow0.w > 0.5)
        ? uv0 : selectUV(uv0, fragTexcoord1, mat.texCoord1Mask, kUV1BaseColor);

    vec4 baseSample = texture(sampler2D(baseColorTexture, baseColorSampler), baseColorUV);
    if (MAT_worldMapping > 0.0 && mat.macroVariation > 0.0) {
        vec4 second = texture(sampler2D(baseColorTexture, baseColorSampler), macroSecondUV(baseColorUV));
        baseSample = mix(baseSample, second, macroBlend(baseColorUV));
        baseSample.rgb *= macroTint(baseColorUV, mat.macroVariation);
    }
    vec4 baseColor = baseSample * mat.baseColorFactor * fragColor0;

    float transmission = MAT_transmissionFactor;
    if (MAT_hasTransmissionTexture > 0.5) {
        vec2 transUV = selectUV(uv0, fragTexcoord1, mat.texCoord1Mask, kUV1Transmission);
        transmission *= texture(sampler2D(transmissionTexture, baseColorSampler), transUV).r;
    }

    // Alpha mask. The pixel is discarded where main() ends, not here: an Adreno
    // 642L (Android 14) ignores a discard this early in a shader this long, and
    // drew the cut-out parts of leaves.
    bool cutOut = (kMaterialFeatures & kFeatureAlphaMask) != 0u && mat.alphaMode > 0.5 && mat.alphaMode < 1.5 && baseColor.a < mat.alphaCutoff;

    // Debug views that don't need the lighting (the others follow it).
    if (MAT_viewMode > 0.5 && MAT_viewMode < 2.5) {
        outColor = vec4(MAT_viewMode < 1.5 ? normalize(worldNormalIn) * 0.5 + 0.5 : baseColor.rgb, 1.0);
        return;
    }

    // A shadow catcher (Renderer::setMaterialShadowCatcher()): black at the
    // base colour's alpha where the sun is blocked, clear where it reaches,
    // so what's behind (the background) shows through.
    if (MAT_unlit > 1.5) {
        float shadowed = 0.0;
        vec3 Ng = normalize(worldNormalIn);
        for (uint i = 0u; i < lightsBlock.lightCount && i < 4u; i++) {
            Light light = lightsBlock.lights[i];
            if (light.spotAngles.z < 0.5 || light.position.w > 0.5) continue;
            vec3 L = normalize(light.position.xyz);
            if (dot(Ng, L) > 0.0 && light.color.w > 0.0) {
                shadowed = 1.0 - sunShadow(worldPos, Ng, L);
            }
            break;
        }
        if (kHaze != 0u) shadowed *= 1.0 - hazeAmount(worldPos);
        outColor = vec4(0.0, 0.0, 0.0, baseColor.a * shadowed);
        if (cutOut) discard;
        return;
    }

    // Unlit: return base color without lighting.
    if (MAT_unlit > 0.5) {
        if (kHaze != 0u) {  // unlit colours are display colours
            vec3 haze = linearToSRGBFast(toneMapKhronosPbrNeutral(camera.hazeColor.rgb * exp2(camera.viewParams.x)));
            baseColor.rgb = mix(baseColor.rgb, haze, hazeAmount(worldPos));
        }
        outColor = baseColor;
        if (cutOut) discard;
        return;
    }

    // Simple lighting (Renderer::setSimpleLighting()): a rough dielectric under
    // the sky and the lights, without normal map, highlights or reflections
    // (default.metal).
    if (kSimpleLighting) {
        vec3 Ns = normalize(worldNormalIn);
        // Back faces are lit as front faces (as below).
        vec3 toCamera = camera.cameraPos.xyz - worldPos;
        if (dot(Ns, toCamera) < 0.0 && dot(Ns, faceNormal) * dot(faceNormal, toCamera) <= 0.0) Ns = -Ns;
        // The 0.03: the sky's share of a rough surface's reflection.
        vec3 lit = mat.iblEnabled > 0.5
            ? (baseColor.rgb + 0.03) * textureLod(samplerCube(irradianceMap, environmentSampler), Ns, 0.0).rgb * mat.environmentIntensity
            : baseColor.rgb * 0.25;
        for (uint i = 0u; i < lightsBlock.lightCount && i < 4u; i++) {
            Light light = lightsBlock.lights[i];
            vec3 L = light.position.xyz;
            float strength = light.color.w;
            if (light.position.w > 0.5) {
                L -= worldPos;
                float d2 = max(dot(L, L), 0.0001);
                strength /= d2;
                if (light.direction.w > 0.0) {
                    float n2 = d2 / (light.direction.w * light.direction.w);
                    float falloff = clamp(1.0 - n2 * n2, 0.0, 1.0);
                    strength *= falloff * falloff;
                }
            }
            L = normalize(L);
            if (light.position.w > 1.5) {
                strength *= smoothstep(cos(light.spotAngles.y), cos(light.spotAngles.x), dot(-L, normalize(light.direction.xyz)));
            }
            float NdotL = dot(Ns, L);
            if (NdotL <= 0.0 || strength <= 0.0) continue;
            if (light.spotAngles.z > 0.5) strength *= sunShadowFast(worldPos, Ns, L);
            lit += baseColor.rgb * (NdotL * strength * 0.96 / PI) * light.color.xyz;
        }
        vec3 glow = mat.emissiveFactor.xyz;
        if (mat.hasEmissiveTexture > 0.5) {
            vec2 glowUV = textureUV(texcoord0In, fragTexcoord1, mat.texCoord1Mask, kUV1Emissive,
                                    mat.emissiveUvTransformRow0, mat.emissiveUvTransformRow1);
            glow *= texture(sampler2D(emissiveTexture, emissiveSampler), glowUV).rgb;
        }
        lit += glow;
        if (kHaze != 0u) lit = mix(lit, camera.hazeColor.rgb, hazeAmount(worldPos));
        outColor = vec4(linearToSRGBFast(toneMapKhronosPbrNeutral(lit * exp2(camera.viewParams.x))), 1.0);
        if (cutOut) discard;
        return;
    }

    // Metallic-roughness.
    vec2 mrUV = textureUV(texcoord0In, fragTexcoord1, mat.texCoord1Mask, kUV1MetallicRoughness,
                          mat.metallicRoughnessUvTransformRow0, mat.metallicRoughnessUvTransformRow1);
    vec4 mrSample = texture(sampler2D(metallicRoughnessTexture, metallicRoughnessSampler), mrUV);
    float metallic  = mrSample.b * mat.metallicFactor;
    float roughness = clamp(mrSample.g * mat.roughnessFactor, 0.04, 1.0);

    // Tangent frame (needed for normal mapping and anisotropy).
    vec3 T = normalize(worldTangentIn);
    vec3 B = normalize(worldBitangentIn);
    vec3 N;
    if (mat.hasNormalTexture > 0.5) {
        vec2 normalUV = (mat.normalUvTransformRow0.w > 0.5)
            ? applyUvTransform(texcoord0In, mat.normalUvTransformRow0, mat.normalUvTransformRow1)
            : selectUV(texcoord0In, fragTexcoord1, mat.texCoord1Mask, kUV1Normal);
        vec3 ns = texture(sampler2D(normalTexture, normalSampler), normalUV).rgb * 2.0 - 1.0;
        ns.xy *= mat.normalScale;
        vec3 Nbase = normalize(worldNormalIn);
        N = normalize(mat3(T, B, Nbase) * normalize(ns));
    } else {
        N = normalize(worldNormalIn);
    }

    // Occlusion.
    float occlusion = 1.0;
    if (mat.hasOcclusionTexture > 0.5) {
        vec2 occUV = textureUV(texcoord0In, fragTexcoord1, mat.texCoord1Mask, kUV1Occlusion,
                               mat.occlusionUvTransformRow0, mat.occlusionUvTransformRow1);
        float occ = texture(sampler2D(occlusionTexture, occlusionSampler), occUV).r;
        occlusion = mix(1.0, occ, mat.occlusionStrength);
    }

    // Emissive.
    vec3 emissive = mat.emissiveFactor.xyz;
    if (mat.hasEmissiveTexture > 0.5) {
        vec2 emisUV = textureUV(texcoord0In, fragTexcoord1, mat.texCoord1Mask, kUV1Emissive,
                                mat.emissiveUvTransformRow0, mat.emissiveUvTransformRow1);
        emissive *= texture(sampler2D(emissiveTexture, emissiveSampler), emisUV).rgb;
    }

    float specularFactor = MAT_specularFactor;
    if (MAT_hasSpecularTexture > 0.5) {
        vec2 specUV = selectUV(uv0, fragTexcoord1, mat.texCoord1Mask, kUV1Specular);
        specularFactor *= texture(sampler2D(specularTexture, specularSampler), specUV).a;
    }

    vec3 specularColorFactorSampled = MAT_specularColorFactor.xyz;
    if (MAT_hasSpecularColorTexture > 0.5) {
        vec2 specColUV = selectUV(uv0, fragTexcoord1, mat.texCoord1Mask, kUV1SpecularColor);
        specularColorFactorSampled *= texture(sampler2D(specularColorTexture, specularColorSampler), specColUV).rgb;
    }

    // Anisotropy.
    float anisoStrength = MAT_anisotropyStrength;
    float anisoRotation = mat.anisotropyRotation;
    if (MAT_hasAnisotropicTexture > 0.5) {
        vec2 anisoUV = selectUV(uv0, fragTexcoord1, mat.texCoord1Mask, kUV1Anisotropic);
        vec2 anisoTex = texture(sampler2D(anisotropicTexture, baseColorSampler), anisoUV).rg;
        anisoStrength *= anisoTex.r;
        anisoRotation += anisoTex.g * 2.0 * PI;
    }

    // KHR_materials_iridescence.
    float iridescenceFactor = MAT_iridescenceFactor;
    if (MAT_hasIridescenceTexture > 0.5) {
        vec2 iridUV = selectUV(uv0, fragTexcoord1, mat.texCoord1Mask, kUV1Iridescence);
        iridescenceFactor *= texture(sampler2D(iridescenceTexture, baseColorSampler), iridUV).r;
    }
    float iridescenceThickness = mat.iridescenceThicknessMax;
    if (MAT_hasIridescenceThicknessTexture > 0.5) {
        vec2 iridThickUV = selectUV(uv0, fragTexcoord1, mat.texCoord1Mask, kUV1IridescenceThickness);
        iridescenceThickness = mix(mat.iridescenceThicknessMin, mat.iridescenceThicknessMax,
            texture(sampler2D(iridescenceThicknessTexture, baseColorSampler), iridThickUV).g);
    }

    // KHR_materials_sheen.
    vec3 sheenColor = MAT_sheenColorFactor.xyz;
    if (MAT_hasSheenColorTexture > 0.5) {
        vec2 sheenColUV = selectUV(uv0, fragTexcoord1, mat.texCoord1Mask, kUV1SheenColor);
        sheenColor *= texture(sampler2D(sheenColorTexture, baseColorSampler), sheenColUV).rgb;
    }
    float sheenRoughness = clamp(mat.sheenRoughnessFactor, 0.07, 1.0);
    if (MAT_hasSheenRoughnessTexture > 0.5) {
        vec2 sheenRoughUV = selectUV(uv0, fragTexcoord1, mat.texCoord1Mask, kUV1SheenRoughness);
        sheenRoughness = clamp(sheenRoughness * texture(sampler2D(sheenRoughnessTexture, baseColorSampler), sheenRoughUV).r, 0.07, 1.0);
    }

    // KHR_materials_clearcoat.
    float ccFactor = MAT_clearcoatFactor;
    if (MAT_hasClearcoatTexture > 0.5) {
        vec2 ccUV = selectUV(uv0, fragTexcoord1, mat.texCoord1Mask, kUV1Clearcoat);
        ccFactor *= texture(sampler2D(clearcoatTexture, baseColorSampler), ccUV).r;
    }
    ccFactor = clamp(ccFactor, 0.0, 1.0);

    float ccRoughness = clamp(mat.clearcoatRoughnessFactor, 0.001, 1.0);
    if (MAT_hasClearcoatRoughnessTexture > 0.5) {
        vec2 ccRoughUV = selectUV(uv0, fragTexcoord1, mat.texCoord1Mask, kUV1ClearcoatRoughness);
        ccRoughness = clamp(ccRoughness * texture(sampler2D(clearcoatRoughnessTexture, baseColorSampler), ccRoughUV).g, 0.001, 1.0);
    }

    vec3 ccN = normalize(worldNormalIn);
    if (MAT_hasClearcoatNormalTexture > 0.5) {
        vec2 ccNormUV = selectUV(uv0, fragTexcoord1, mat.texCoord1Mask, kUV1ClearcoatNormal);
        vec3 ccNS = texture(sampler2D(clearcoatNormalTexture, baseColorSampler), ccNormUV).rgb * 2.0 - 1.0;
        ccNS.xy *= mat.clearcoatNormalScale;
        vec3 T2    = normalize(worldTangentIn);
        vec3 B2    = normalize(worldBitangentIn);
        vec3 Nbase = normalize(worldNormalIn);
        ccN = normalize(mat3(T2, B2, Nbase) * normalize(ccNS));
    }

    // View direction & double-sided normal flip.
    vec3 camPos  = camera.cameraPos.xyz;
    vec3 viewDir = normalize(camPos - worldPos);

    // Back faces of two-sided surfaces are lit as front faces. The face's own
    // direction decides, not the shading normal's: near a silhouette a smooth
    // normal leans away from the camera on a face that looks at it, and turning
    // it round lit a hill's crest from below the ground. (A line has no face:
    // its normal always turns towards the camera.)
    float faceSide = dot(faceNormal, viewDir);
    if (dot(N, viewDir) < 0.0 && dot(N, faceNormal) * faceSide <= 0.0) N = -N;
    if (dot(ccN, viewDir) < 0.0 && dot(ccN, faceNormal) * faceSide <= 0.0) ccN = -ccN;

    float NdotV   = max(dot(N, viewDir), 0.0001);
    float ccNdotV = max(dot(ccN, viewDir), 0.0001);

    // --- IBL (image-based lighting) from environment cubemap ---
    vec3 iblDiffuse   = vec3(0.0);
    vec3 iblSpecular  = vec3(0.0);
    vec3 iblClearcoat = vec3(0.0);
    if (mat.iblEnabled > 0.5) {
        // Lambertian-convolved diffuse irradiance (bakeIblResources() mode 2) —
        // not a raw environmentMap sample, so no hand-tuned brightness fudge
        // factor is needed the way the old raw-sample approximation required.
        vec3 envDiffuse = texture(samplerCube(irradianceMap, environmentSampler), N).rgb;
        iblDiffuse = baseColor.rgb * (1.0 - metallic) * envDiffuse * mat.environmentIntensity;

        // environmentMap here is the GGX-prefiltered specular cubemap
        // (bakeIblResources() mode 1) — same roughness*envMaxLod mip selection
        // as before, but each mip now actually holds that roughness's GGX
        // lobe instead of a box-filtered downsample.
        float envMaxLod = max(float(textureQueryLevels(samplerCube(environmentMap, environmentSampler))) - 1.0, 0.0);

        vec3 R = reflect(-viewDir, N);
        vec3 envSpecular = textureLod(samplerCube(environmentMap, environmentSampler), R, roughness * envMaxLod).rgb;
        float f0_scalar = (mat.ior - 1.0) / (mat.ior + 1.0);
        f0_scalar *= f0_scalar;
        vec3 F0 = mix(vec3(f0_scalar) * MAT_specularColorFactor.xyz, baseColor.rgb, metallic);
        if (iridescenceFactor > 0.0) {
            vec3 iridF0 = EvalIridescence(1.0, mat.iridescenceIor, NdotV, iridescenceThickness, F0);
            F0 = mix(F0, iridF0, iridescenceFactor);
        }
        vec3 F = iblGGXFresnel(NdotV, roughness, F0);
        iblSpecular = envSpecular * F * mat.environmentIntensity;

        if (ccFactor > 0.0) {
            vec3 ccR = reflect(-viewDir, ccN);
            vec3 envCC = textureLod(samplerCube(environmentMap, environmentSampler), ccR, ccRoughness * envMaxLod).rgb;
            float ccFresnel = F_Schlick_scalar(0.04, ccNdotV);
            iblClearcoat = envCC * ccFresnel * ccFactor * mat.environmentIntensity;
        }
    }

    // --- KHR_materials_transmission: screen-space refraction ---
    vec3  transmitted   = vec3(0.0);
    float transmittance = 0.0;
    if (transmission > 0.0 && metallic < 0.99) {
        float eta = 1.0 / mat.ior;
        vec3 Trefr = refract(-viewDir, N, eta);
        if (all(equal(Trefr, vec3(0.0)))) Trefr = -viewDir;

        float thickness = MAT_thicknessFactor;
        if (MAT_hasThicknessTexture > 0.5) {
            vec2 thickUV = selectUV(uv0, fragTexcoord1, mat.texCoord1Mask, kUV1Thickness);
            thickness *= texture(sampler2D(thicknessTexture, baseColorSampler), thickUV).r;
        }

        vec2 sampleUV[3];
        bool uvValid[3];
        sampleUV[0] = sampleUV[1] = sampleUV[2] = vec2(0.0);
        uvValid[0] = uvValid[1] = uvValid[2] = true;
        if (thickness > 0.0) {
            vec3 viewPos = (camera.viewMatrix * vec4(worldPos, 1.0)).xyz;
            vec3 viewNormal = normalize((camera.viewMatrix * vec4(N, 0.0)).xyz);
            vec3 viewIncident = normalize(viewPos);
            if (MAT_dispersion > 0.0) {
                float dispersionScale = MAT_dispersion * 0.02;
                vec3 iorRGB = vec3(mat.ior + dispersionScale, mat.ior, max(mat.ior - dispersionScale, 1.001));
                for (int ch = 0; ch < 3; ch++) {
                    float etaCh = 1.0 / iorRGB[ch];
                    vec3 viewRefractCh = refract(viewIncident, viewNormal, etaCh);
                    if (all(equal(viewRefractCh, vec3(0.0)))) viewRefractCh = viewIncident;
                    vec3 backPosCh = viewPos + viewRefractCh * thickness;
                    vec4 backClipCh = camera.projMatrix * vec4(backPosCh, 1.0);
                    sampleUV[ch] = backClipCh.xy / backClipCh.w * 0.5 + 0.5;
                    sampleUV[ch].y = 1.0 - sampleUV[ch].y;
                    uvValid[ch] = all(greaterThanEqual(sampleUV[ch], vec2(0.0))) && all(lessThanEqual(sampleUV[ch], vec2(1.0)));
                }
            } else {
                vec3 viewRefract = refract(viewIncident, viewNormal, eta);
                if (all(equal(viewRefract, vec3(0.0)))) viewRefract = viewIncident;
                vec3 backPos = viewPos + viewRefract * thickness;
                vec4 backClip = camera.projMatrix * vec4(backPos, 1.0);
                sampleUV[0] = sampleUV[1] = sampleUV[2] = backClip.xy / backClip.w * 0.5 + 0.5;
                sampleUV[0].y = 1.0 - sampleUV[0].y;
                uvValid[0] = uvValid[1] = uvValid[2] = all(greaterThanEqual(sampleUV[0], vec2(0.0))) && all(lessThanEqual(sampleUV[0], vec2(1.0)));
            }
        } else {
            sampleUV[0] = sampleUV[1] = sampleUV[2] = gl_FragCoord.xy / camera.screenSize;
        }

        // Official glTF-Sample-Viewer LOD formula.
        float iorScale = clamp(mat.ior * 2.0 - 2.0, 0.0, 1.0);
        float lod = log2(camera.screenSize.x) * roughness * iorScale;

        for (int ch = 0; ch < 3; ch++) {
            if (uvValid[ch]) {
                // Stored display-encoded (tone mapped, sRGB): back to linear.
                transmitted[ch] = pow(max(textureLod(sampler2D(sceneColorTexture, sceneColorSampler), sampleUV[ch], lod)[ch], 0.0), 2.2);
            } else {
                transmitted[ch] = texture(samplerCube(environmentMap, environmentSampler), Trefr)[ch];
            }
        }

        if (thickness > 0.0 && mat.attenuationDistance > 0.0 && !isinf(mat.attenuationDistance)) {
            vec3 attn = (vec3(1.0) - mat.attenuationColor.xyz) / mat.attenuationDistance;
            transmitted *= exp(-thickness * attn);
        }

        transmitted *= baseColor.rgb;

        float f0 = (mat.ior - 1.0) / (mat.ior + 1.0);
        f0 *= f0;
        float fresnelT = f0 + (1.0 - f0) * pow(1.0 - NdotV, 5.0);
        transmittance = transmission * (1.0 - fresnelT) * (1.0 - metallic);
    }

    // The debug views (Renderer::setViewMode(), ViewMode's values), as in
    // default.metal.
    if (MAT_viewMode > 0.5) {
        vec3 view = vec3(0.0);
        switch (int(MAT_viewMode + 0.5)) {
            case 3: view = vec3(metallic); break;  // metallic
            case 4: view = vec3(roughness); break;  // roughness
            case 5: view = vec3(occlusion); break;  // occlusion
            case 6: view = emissive; break;  // emissive
            case 7: view = vec3(baseColor.a); break;  // alpha
            case 8: view = vec3(fract(uv0), 0.0); break;  // uv0
            case 9: view = vec3(specularFactor); break;  // specularFactor
            case 10: view = specularColorFactorSampled; break;  // specularColor
            case 11: view = sheenColor; break;  // sheenColor
            case 12: view = vec3(sheenRoughness); break;  // sheenRoughness
            case 13: view = vec3(ccFactor); break;  // clearcoat
            case 14: view = vec3(ccRoughness); break;  // clearcoatRoughness
            case 15: view = ccN * 0.5 + 0.5; break;  // clearcoatNormal
            case 16: view = vec3(transmission); break;  // transmission
            case 17: view = iblDiffuse + iblSpecular; break;  // environment
            case 18: {  // iridescence
                float f0v = (mat.ior - 1.0) / (mat.ior + 1.0);
                vec3 baseF0 = mix(vec3(f0v * f0v) * mat.specularColorFactor.xyz, baseColor.rgb, metallic);
                view = EvalIridescence(1.0, mat.iridescenceIor, NdotV, iridescenceThickness, baseF0) * iridescenceFactor;
                break;
            }
            case 19: view = vec3(anisoStrength); break;  // anisotropy
            case 20: view = vec3(MAT_dispersion); break;  // dispersion
        }
        outColor = vec4(view, 1.0);
        if (cutOut) discard;
        return;
    }

    // --- Punctual light loop (up to 4 lights) ---
    vec3 totalDiffuse   = vec3(0.0);
    vec3 totalSpecular  = vec3(0.0);
    vec3 totalSheen     = vec3(0.0);
    vec3 totalClearcoat = vec3(0.0);

    uint lightCount = lightsBlock.lightCount;
    for (uint i = 0u; i < lightCount && i < 4u; i++) {
        Light light = lightsBlock.lights[i];

        vec3  lightDir;
        float attenuation = 1.0;
        float spotFactor   = 1.0;
        float typeVal       = light.position.w;

        if (typeVal < 0.5) {
            lightDir = normalize(light.position.xyz);
        } else {
            vec3 toLight = light.position.xyz - worldPos;
            float dist = length(toLight);
            lightDir = normalize(toLight);

            float distSq = max(dist * dist, 0.0001);
            attenuation = 1.0 / distSq;

            float rangeVal = light.direction.w;
            if (rangeVal > 0.0) {
                float nd  = dist / rangeVal;
                float nd4 = nd * nd * nd * nd;
                float falloff = clamp(1.0 - nd4, 0.0, 1.0);
                attenuation *= falloff * falloff;
            }

            if (typeVal > 1.5) {
                float cosAngle = dot(-lightDir, normalize(light.direction.xyz));
                float innerCos = cos(light.spotAngles.x);
                float outerCos = cos(light.spotAngles.y);
                spotFactor = smoothstep(outerCos, innerCos, cosAngle);
            }
        }

        float NdotL      = max(dot(N, lightDir), 0.0);
        // The sun (spotAngles.z): darkened where the shadow map says so.
        float shadow     = light.spotAngles.z > 0.5 ? sunShadow(worldPos, N, lightDir) : 1.0;
        vec3  lightColor = light.color.xyz * light.color.w * attenuation * spotFactor * shadow;

        vec3  halfDir = normalize(lightDir + viewDir);
        float NdotH   = max(dot(N, halfDir), 0.0);
        float VdotH   = max(dot(viewDir, halfDir), 0.0);

        float f0_scalarL = (mat.ior - 1.0) / (mat.ior + 1.0);
        f0_scalarL *= f0_scalarL;

        float spec = specularFactor;
        vec3 specColor = specularColorFactorSampled;

        vec3 F0_dielectric = min(vec3(f0_scalarL) * specColor, vec3(1.0)) * spec;
        vec3 F0 = mix(F0_dielectric, baseColor.rgb, metallic);
        if (iridescenceFactor > 0.0) {
            vec3 iridF0 = EvalIridescence(1.0, mat.iridescenceIor, NdotV, iridescenceThickness, F0);
            F0 = mix(F0, iridF0, iridescenceFactor);
        }
        // Schlick Fresnel at this light's half-vector angle (F90 = 1, per the
        // reference's F_Schlick default) — used both to weight specular's
        // grazing-angle brightening and, via energy conservation, to reduce the
        // diffuse response by the same amount (glTF-Sample-Renderer pbr.frag:
        // l_dielectric_brdf = mix(l_diffuse, l_specular, dielectric_fresnel)).
        vec3 fresnel = F0 + (vec3(1.0) - F0) * pow(clamp(1.0 - VdotH, 0.0, 1.0), 5.0);

        float D, V;
        if (anisoStrength > 0.001) {
            float aspect = sqrt(1.0 - 0.9 * anisoStrength);
            float alphaX = max(0.001, roughness * roughness / aspect);
            float alphaY = max(0.001, roughness * roughness * aspect);
            float cosR = cos(anisoRotation);
            float sinR = sin(anisoRotation);
            vec3 anisoT = cosR * T + sinR * B;
            vec3 anisoB = -sinR * T + cosR * B;
            float HdotT = dot(halfDir, anisoT);
            float HdotB = dot(halfDir, anisoB);
            D = D_GGX_Anisotropic(NdotH, HdotT, HdotB, alphaX, alphaY);
        } else {
            D = D_GGX(roughness, NdotH);
        }
        V = V_SmithGGX(NdotL, NdotV, roughness);

        // BRDF_lambertian(baseColor) = baseColor / PI (glTF-Sample-Renderer brdf.glsl).
        vec3 lDiffuse  = (baseColor.rgb / PI) * NdotL * lightColor;
        vec3 lSpecular = fresnel * D * V * NdotL * lightColor;

        // Metals have no diffuse response at all; dielectrics split energy
        // between diffuse and specular by the Fresnel reflectance instead of
        // adding both unconditionally (which double-counts energy at grazing
        // angles).
        totalDiffuse  += lDiffuse * (vec3(1.0) - fresnel) * (1.0 - metallic);
        totalSpecular += lSpecular;

        float sheenD = D_Charlie(sheenRoughness, NdotH);
        float sheenV = V_Neubelt(NdotV, max(NdotL, 0.0001));
        totalSheen += sheenColor * sheenD * sheenV * NdotL * lightColor;

        float ccNdotH = max(dot(ccN, halfDir), 0.0);
        float ccNdotL = max(dot(ccN, lightDir), 0.0);
        float cc_D    = D_GGX(ccRoughness, ccNdotH);
        float cc_V    = V_SmithGGX(ccNdotL, ccNdotV, ccRoughness);
        float cc_F    = F_Schlick_scalar(0.04, VdotH);
        totalClearcoat += vec3(cc_D * cc_V * cc_F) * ccFactor * ccNdotL * lightColor;
    }

    // --- Final composition ---
    // The flat ambient-color hack is only a stand-in for real indirect
    // lighting when IBL is off; with IBL on, iblDiffuse already supplies the
    // ambient term and this would otherwise double-count it.
    vec3 ambientColor = (mat.iblEnabled > 0.5) ? vec3(0.0) : baseColor.rgb * 0.25 * occlusion;
    vec3 diffuse      = totalDiffuse;
    iblDiffuse  *= occlusion;
    iblSpecular *= occlusion;

    float diffuseScale = 1.0 - transmittance;
    ambientColor *= diffuseScale;
    diffuse      *= diffuseScale;
    iblDiffuse   *= diffuseScale;

    float ccAmbientAtten = 1.0 - ccFactor * F_Schlick_scalar(0.04, ccNdotV);
    vec3 finalColor = (ambientColor + diffuse + totalSpecular + totalSheen + iblDiffuse + iblSpecular
                       + emissive + transmitted * transmittance) * ccAmbientAtten
                      + totalClearcoat + iblClearcoat;

    if (kHaze != 0u) {
        finalColor = mix(finalColor, camera.hazeColor.rgb, hazeAmount(worldPos));
    }
    finalColor *= exp2(camera.viewParams.x);  // exposure
    finalColor = toneMapKhronosPbrNeutral(finalColor);
    finalColor = linearToSRGBFast(finalColor);

    // glTF spec: alphaMode OPAQUE (0) and MASK (1) must render fully opaque
    // -- alpha is ignored (OPAQUE) or only used for the cutoff test already
    // applied above (MASK); only BLEND (2) actually blends by baseColor.a.
    float outAlpha = (mat.alphaMode < 1.5) ? 1.0 : baseColor.a;
    outColor = vec4(finalColor, outAlpha);
    if (cutOut) discard;
}
