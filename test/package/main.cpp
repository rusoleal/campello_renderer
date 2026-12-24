#include <campello_gpu/device.hpp>
#include <campello_renderer/animation.hpp>
#include <campello_renderer/campello_renderer.hpp>
#include <gltf/gltf.hpp>

// What an app uses: the renderer, and campello_gpu and gltf through it.
extern "C" void* packageTest() {
    auto device = systems::leal::campello_gpu::Device::createDefaultDevice(nullptr);
    auto* renderer = new systems::leal::campello_renderer::Renderer(device);
    renderer->setAsset(systems::leal::gltf::GLTF::loadGLTF("{}"));
    renderer->createDefaultPipelines(systems::leal::campello_gpu::PixelFormat::rgba8unorm);
    renderer->render();
    return renderer;
}
