// GltfAnimator: which keyframes a time falls between, for node channels and
// for KHR_animation_pointer ones (they're sampled separately).

#include <campello_renderer/animation.hpp>
#include <gltf/gltf.hpp>

#include <gtest/gtest.h>

#include <cstring>
#include <future>
#include <limits>
#include <string>
#include <vector>

namespace animation_test {

using systems::leal::campello_renderer::GltfAnimator;
using systems::leal::gltf::GLTF;

// Translation x of each keyframe: its index squared, so every pair of
// keyframes gives other values.
float valueOf(size_t keyframe) { return (float)(keyframe * keyframe); }

// Animation 0 moves node 0, animation 1 node 1 through a JSON pointer, both
// with these keyframe times.
std::shared_ptr<GLTF> animated(const std::vector<float>& times) {
    std::vector<uint8_t> bytes(times.size() * 16);
    std::memcpy(bytes.data(), times.data(), times.size() * 4);
    for (size_t i = 0; i < times.size(); ++i) {
        const float v[3] = {valueOf(i), 0.0f, 0.0f};
        std::memcpy(bytes.data() + times.size() * 4 + i * 12, v, 12);
    }
    const std::string count = std::to_string(times.size()), split = std::to_string(times.size() * 4),
                      values = std::to_string(times.size() * 12), total = std::to_string(bytes.size());
    const std::string sampler = R"("samplers": [{"input": 0, "output": 1, "interpolation": "LINEAR"}])";
    const std::string json = R"({"asset": {"version": "2.0"}, "extensionsUsed": ["KHR_animation_pointer"],
        "scene": 0, "scenes": [{"nodes": [0, 1]}], "nodes": [{}, {}],
        "animations": [
            {)" + sampler + R"(, "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}]},
            {)" + sampler + R"(, "channels": [{"sampler": 0, "target": {"path": "pointer",
                "extensions": {"KHR_animation_pointer": {"pointer": "/nodes/1/translation"}}}}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": )" + count + R"(, "type": "SCALAR"},
            {"bufferView": 1, "componentType": 5126, "count": )" + count + R"(, "type": "VEC3"}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": )" + split + R"(},
            {"buffer": 0, "byteOffset": )" + split + R"(, "byteLength": )" + values + R"(}],
        "buffers": [{"uri": "keys.bin", "byteLength": )" + total + "}]}";
    return GLTF::loadGLTF(json, [bytes](const std::string&) {
        return std::async(std::launch::deferred, [bytes] { return bytes; });
    });
}

// Translation x of both nodes at `time`; they must agree.
float sampled(GltfAnimator& animator, double time) {
    animator.poseAnimation(0, time);
    animator.poseAnimation(1, time);
    animator.update(0.0);
    const auto& nodes = animator.getAnimatedNodes();
    const auto a = nodes.find(0), b = nodes.find(1);
    if (a == nodes.end() || b == nodes.end()) {
        ADD_FAILURE() << "a node isn't animated";
        return std::numeric_limits<float>::quiet_NaN();
    }
    EXPECT_EQ(a->second.translation.x(), b->second.translation.x()) << "at " << time;
    return (float)a->second.translation.x();
}

// The same by looking at every keyframe in turn.
float scanned(const std::vector<float>& times, float time) {
    if (time <= times.front()) return valueOf(0);
    if (time >= times.back()) return valueOf(times.size() - 1);
    for (size_t i = 0; i + 1 < times.size(); ++i) {
        if (time >= times[i] && time < times[i + 1]) {
            const float t = (time - times[i]) / (times[i + 1] - times[i]);
            return valueOf(i) + (valueOf(i + 1) - valueOf(i)) * t;
        }
    }
    return std::numeric_limits<float>::quiet_NaN();
}

}  // namespace animation_test

TEST(AnimationKeyframes, BetweenBeforeAfterAndExactlyOn) {
    using namespace animation_test;
    GltfAnimator animator(animated({1.0f, 2.0f, 4.0f, 5.0f}));
    EXPECT_FLOAT_EQ(sampled(animator, 0.0), 0.0f);   // before the first
    EXPECT_FLOAT_EQ(sampled(animator, 1.0), 0.0f);
    EXPECT_FLOAT_EQ(sampled(animator, 1.5), 0.5f);
    EXPECT_FLOAT_EQ(sampled(animator, 2.0), 1.0f);   // on one
    EXPECT_FLOAT_EQ(sampled(animator, 3.0), 2.5f);
    EXPECT_FLOAT_EQ(sampled(animator, 4.5), 6.5f);
    EXPECT_FLOAT_EQ(sampled(animator, 5.0), 9.0f);
    EXPECT_FLOAT_EQ(sampled(animator, 80.0), 9.0f);  // after the last
}

TEST(AnimationKeyframes, OneKeyframeIsItsValueAtAnyTime) {
    using namespace animation_test;
    // Two at one time, the second with a value other than 0.
    GltfAnimator pair(animated({1.0f, 1.0f}));
    EXPECT_FLOAT_EQ(sampled(pair, 2.0), 1.0f);
    GltfAnimator one(animated({1.0f}));
    for (double time : {0.0, 1.0, 2.0}) EXPECT_FLOAT_EQ(sampled(one, time), 0.0f);
}

TEST(AnimationKeyframes, ARepeatedTimeIsAJumpToItsLastKeyframe) {
    using namespace animation_test;
    GltfAnimator animator(animated({0.0f, 1.0f, 1.0f, 1.0f, 2.0f}));
    EXPECT_FLOAT_EQ(sampled(animator, 0.5), 0.5f);
    EXPECT_FLOAT_EQ(sampled(animator, 1.0), 9.0f);
    EXPECT_FLOAT_EQ(sampled(animator, 1.5), 12.5f);
}

TEST(AnimationKeyframes, ATimeThatIsNotANumberTakesTheFirst) {
    using namespace animation_test;
    GltfAnimator animator(animated({1.0f, 2.0f, 3.0f}));
    EXPECT_FLOAT_EQ(sampled(animator, std::numeric_limits<double>::quiet_NaN()), 0.0f);
}

TEST(AnimationKeyframes, TheSameAsLookingAtEveryKeyframe) {
    using namespace animation_test;
    for (size_t count : {2, 3, 7, 64, 301}) {
        std::vector<float> times;
        float at = 0.25f;
        for (size_t i = 0; i < count; ++i) {
            times.push_back(at);
            at += 0.01f * (float)(i * 7 % 5);  // some repeat
        }
        GltfAnimator animator(animated(times));
        for (size_t i = 0; i < count; ++i) {
            for (float time : {times[i], times[i] + 0.004f, times[i] - 0.004f}) {
                EXPECT_FLOAT_EQ(sampled(animator, time), scanned(times, time)) << count << " keyframes, at " << time;
            }
        }
    }
}
