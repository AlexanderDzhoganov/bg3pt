// Minimal offscreen graphics pass using the two skydome materials.
#pragma once
#include "sky_vertex.h"

struct SkyTest {
    Device& d;
    GpuImage target{d};
    GpuBuffer body{d};
    VkShaderModule vertex{};
    VkRenderPass pass{};
    VkFramebuffer fb{};
    VkDescriptorPool pool{};
    std::array<VkDescriptorSetLayout, 6> layouts{};
    std::array<VkDescriptorSet, 6> sets{};
    VkPipelineLayout layout{};

    explicit SkyTest(Device& d) : d(d) {}
    ~SkyTest() {
        auto& vk = d.vk;
        vk.DestroyFramebuffer(d.handle, fb, nullptr);
        vk.DestroyRenderPass(d.handle, pass, nullptr);
        vk.DestroyShaderModule(d.handle, vertex, nullptr);
        vk.DestroyPipelineLayout(d.handle, layout, nullptr);
        vk.DestroyDescriptorPool(d.handle, pool, nullptr);
        for (auto set : layouts)
            vk.DestroyDescriptorSetLayout(d.handle, set, nullptr);
    }
    void setup(const Descriptor& world, const Descriptor& air, const Descriptor& exposure,
               const GpuImage& texture, VkSampler sampler, const GpuImage* scene = nullptr) {
        auto& vk = d.vk;
        // The probe vertex shader lives in the test executable so this
        // test can also load the production archive without extra files.
        static_assert(sizeof(skyVertex) % 4 == 0);
        std::vector<u32> words(sizeof(skyVertex) / 4);
        std::memcpy(words.data(), skyVertex, sizeof(skyVertex));
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mi.codeSize = 4 * words.size();
        mi.pCode = words.data();
        require(!words.empty() && vk.CreateShaderModule(d.handle, &mi, nullptr, &vertex) == VK_SUCCESS,
                "sky vertex");
        require(target.create(1, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 1, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT),
                "sky output");
        require(body.create(96, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true), "sky body");
        std::memset(body.ptr, 0, 96);
        constexpr auto samplerType = VK_DESCRIPTOR_TYPE_SAMPLER;
        std::array<std::vector<VkDescriptorSetLayoutBinding>, 6> spec;
        struct Resource {
            u32 set, binding;
            VkDescriptorType type;
            Arg arg;
        };
        VkDescriptorImageInfo s{sampler, {}, {}};
        Resource resources[] = {{0, 1, UBO, world},         {5, 0, UBO, air},
                                {2, 0, SSBO, exposure},     {2, 1, ReadImage, texture},
                                {2, 2, ReadImage, texture}, {2, 3, samplerType, s},
                                {1, 0, samplerType, s},     {1, 1, UBO, body},
                                {1, 2, ReadImage, texture}, {1, 3, ReadImage, scene ? *scene : texture},
                                {1, 4, ReadImage, texture}, {1, 5, ReadImage, texture}};
        for (auto& item : resources)
            spec[item.set].push_back({item.binding, item.type, 1, VK_SHADER_STAGE_FRAGMENT_BIT});
        for (size_t i = 0; i < layouts.size(); ++i) {
            VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            li.bindingCount = u32(spec[i].size());
            li.pBindings = spec[i].data();
            require(vk.CreateDescriptorSetLayout(d.handle, &li, nullptr, &layouts[i]) == VK_SUCCESS,
                    "sky descriptor layout");
        }
        VkDescriptorPoolSize sizes[] = {{samplerType, 2}, {ReadImage, 6}, {UBO, 3}, {SSBO, 1}};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.maxSets = u32(layouts.size());
        pi.poolSizeCount = 4;
        pi.pPoolSizes = sizes;
        require(vk.CreateDescriptorPool(d.handle, &pi, nullptr, &pool) == VK_SUCCESS, "sky pool");
        VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        alloc.descriptorPool = pool;
        alloc.descriptorSetCount = pi.maxSets;
        alloc.pSetLayouts = layouts.data();
        require(vk.AllocateDescriptorSets(d.handle, &alloc, sets.data()) == VK_SUCCESS, "sky sets");
        for (auto& item : resources) {
            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstSet = sets[item.set];
            w.dstBinding = item.binding;
            w.descriptorCount = 1;
            w.descriptorType = item.type;
            w.pImageInfo = &item.arg.image;
            w.pBufferInfo = &item.arg.buffer;
            vk.UpdateDescriptorSets(d.handle, 1, &w, 0, nullptr);
        }
        VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        li.setLayoutCount = pi.maxSets;
        li.pSetLayouts = layouts.data();
        require(vk.CreatePipelineLayout(d.handle, &li, nullptr, &layout) == VK_SUCCESS, "sky layout");
        VkAttachmentDescription colour{};
        colour.format = target.format;
        colour.samples = VK_SAMPLE_COUNT_1_BIT;
        colour.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        colour.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        colour.finalLayout = VK_IMAGE_LAYOUT_GENERAL;
        VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1;
        sub.pColorAttachments = &ref;
        VkRenderPassCreateInfo rp{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        rp.attachmentCount = rp.subpassCount = 1;
        rp.pAttachments = &colour;
        rp.pSubpasses = &sub;
        VkSubpassDependency readback{0,
                                     VK_SUBPASS_EXTERNAL,
                                     VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                     VK_ACCESS_TRANSFER_READ_BIT};
        rp.dependencyCount = 1;
        rp.pDependencies = &readback;
        require(vk.CreateRenderPass(d.handle, &rp, nullptr, &pass) == VK_SUCCESS, "sky pass");
        VkFramebufferCreateInfo fi{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fi.renderPass = pass;
        fi.width = fi.height = fi.layers = fi.attachmentCount = 1;
        fi.pAttachments = &target.view;
        require(vk.CreateFramebuffer(d.handle, &fi, nullptr, &fb) == VK_SUCCESS, "sky framebuffer");
    }
    std::shared_ptr<ForwardVariant> material(Hash id) {
        VkPipelineShaderStageCreateInfo stages[] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT,
             vertex, "main"},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT}};
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkViewport vp{0, 0, 1, 1, 0, 1};
        VkRect2D rect{{0, 0}, {1, 1}};
        VkPipelineViewportStateCreateInfo view{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        view.viewportCount = view.scissorCount = 1;
        view.pViewports = &vp;
        view.pScissors = &rect;
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.lineWidth = 1;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineColorBlendAttachmentState blend{};
        blend.colorWriteMask = 15;
        VkPipelineColorBlendStateCreateInfo colour{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        colour.attachmentCount = 1;
        colour.pAttachments = &blend;
        VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        ci.stageCount = 2;
        ci.pStages = stages;
        ci.pVertexInputState = &vi;
        ci.pInputAssemblyState = &ia;
        ci.pViewportState = &view;
        ci.pRasterizationState = &rs;
        ci.pMultisampleState = &ms;
        ci.pColorBlendState = &colour;
        ci.renderPass = pass;
        ci.layout = layout;
        Forward forward(d);
        auto pair = forward.createReplacement(ci, nullptr, 1, id);
        if (identify(id) == Program::GodRaysCombine)
            require(pair && !pair->emissionOnly && pair->pipeline && forward.canCopyScene.load(),
                    "HDR scene copy pipeline");
        else
            require(pair && pair->emissionOnly && pair->pipeline, "sky graphics pipeline");
        return pair;
    }
    void render(VkCommandBuffer cb, VkPipeline pipeline, VkBuffer dst) {
        auto& vk = d.vk;
        VkRenderPassBeginInfo info{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        info.renderPass = pass;
        info.framebuffer = fb;
        info.renderArea.extent = {1, 1};
        vk.CmdBeginRenderPass(cb, &info, VK_SUBPASS_CONTENTS_INLINE);
        vk.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        vk.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, u32(sets.size()),
                                 sets.data(), 0, nullptr);
        vk.CmdDraw(cb, 3, 1, 0, 0);
        vk.CmdEndRenderPass(cb);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {1, 1, 1};
        vk.CmdCopyImageToBuffer(cb, target.image, VK_IMAGE_LAYOUT_GENERAL, dst, 1, &copy);
        barrier(d, cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    }
};
