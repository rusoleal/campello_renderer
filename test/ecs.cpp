// Tests of the ECS bridge (ecs.hpp). Built only with
// -DCAMPELLO_RENDERER_TEST_CORE_DIR=<campello_core checkout>.
#include <gtest/gtest.h>
#include <campello_renderer/ecs.hpp>
#include <campello_gpu/device.hpp>
#include <campello_gpu/texture.hpp>
#include <campello_gpu/texture_view.hpp>

#include <memory>
#include <vector>

namespace ecs_test {

namespace CR = systems::leal::campello_renderer;
namespace GPU = systems::leal::campello_gpu;

struct RenderSystem : ::testing::Test {
    std::shared_ptr<GPU::Device> device = GPU::Device::createDefaultDevice(nullptr);
    std::unique_ptr<CR::Renderer> renderer;
    std::shared_ptr<GPU::Texture> texture;
    campello::core::World world;
    CR::GpuMesh mesh;
    CR::GpuMaterial material;

    void SetUp() override {
        if (!device) GTEST_SKIP() << "No GPU device available";
        renderer = std::make_unique<CR::Renderer>(device);
        renderer->createDefaultPipelines(GPU::PixelFormat::rgba8unorm);
        renderer->resize(64, 64);
        texture = device->createTexture(GPU::TextureType::tt2d, GPU::PixelFormat::rgba8unorm, 64, 64, 1, 1, 1,
                                        GPU::TextureUsage::renderTarget);
        ASSERT_NE(texture, nullptr);
        const float positions[] = {-0.4f, -0.4f, 0, 0.4f, -0.4f, 0, 0, 0.4f, 0};
        mesh.vertexBuffers[CR::Renderer::VERTEX_SLOT_POSITION] =
            device->createBuffer(sizeof(positions), GPU::BufferUsage::vertex, const_cast<float*>(positions));
        mesh.vertexCount = 3;
        mesh.layout = &CR::VertexLayout::positionOnly();
        mesh.setBoundsFromPositions(positions, 3);
    }

    campello::core::Entity spawn(double x) {
        CR::Transform transform;
        transform.translation = {x, 0.0, 0.0};
        CR::MeshRenderer meshRenderer;
        meshRenderer.mesh = &mesh;
        meshRenderer.material = &material;
        return world.spawn_with(transform, meshRenderer);
    }

    CR::RenderSystemStats render() {
        CR::RenderSystemStats stats;
        CR::transform_hierarchy_system(world);
        CR::render_system(world, *renderer, texture->createView(GPU::PixelFormat::rgba8unorm, 1), 64, 64, nullptr, &stats);
        return stats;
    }
};

// The lists are reused from one frame to the next: no draw of an earlier
// frame is left in them.
TEST_F(RenderSystem, DrawsOnlyThisFramesEntities) {
    const auto first = spawn(-0.5);
    spawn(0.5);
    EXPECT_EQ(render().drawn, 2u);
    EXPECT_EQ(renderer->getLastFrameStats().visibleNodeCount, 2u);
    EXPECT_EQ(render().drawn, 2u);
    EXPECT_EQ(renderer->getLastFrameStats().visibleNodeCount, 2u);
    world.despawn(first);
    EXPECT_EQ(render().drawn, 1u);
    EXPECT_EQ(renderer->getLastFrameStats().visibleNodeCount, 1u);
    EXPECT_EQ(CR::build_render_scene(world, *renderer, 64, 64).opaque.size(), 1u);
}

// Only their memory is kept, not the draws, which hold GPU buffers.
TEST_F(RenderSystem, KeepsNoDrawsAfterRendering) {
    for (int i = 0; i < 10; ++i) spawn(0.0);
    render();
    const auto& scene = world.resource<CR::detail::RenderSystemScene>().scene;
    EXPECT_TRUE(scene.opaque.empty());
    EXPECT_TRUE(scene.transparent.empty());
    EXPECT_TRUE(scene.shadowCasters.empty());
    EXPECT_TRUE(scene.lights.empty());
    EXPECT_GE(scene.opaque.capacity(), 10u);
}

}  // namespace ecs_test
