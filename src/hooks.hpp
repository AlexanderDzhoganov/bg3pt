#pragma once
#include "dispatch.hpp"
namespace pt {
void VKAPI_CALL onCmdNextSubpass(VkCommandBuffer, VkSubpassContents);
VkResult VKAPI_CALL onCreatePipelineLayout(VkDevice, const VkPipelineLayoutCreateInfo*,
                                           const VkAllocationCallbacks*, VkPipelineLayout*);
void VKAPI_CALL onDestroyPipelineLayout(VkDevice, VkPipelineLayout, const VkAllocationCallbacks*);
void VKAPI_CALL onCmdClearAttachments(VkCommandBuffer, uint32_t, const VkClearAttachment*, uint32_t,
                                      const VkClearRect*);
void VKAPI_CALL onDestroyDevice(VkDevice device, const VkAllocationCallbacks* pAllocator);
VkResult VKAPI_CALL onCreateShaderModule(VkDevice device, const VkShaderModuleCreateInfo* pCreateInfo,
                                         const VkAllocationCallbacks* pAllocator,
                                         VkShaderModule* pShaderModule);
void VKAPI_CALL onDestroyShaderModule(VkDevice device, VkShaderModule shaderModule,
                                      const VkAllocationCallbacks* pAllocator);
VkResult VKAPI_CALL onCreateGraphicsPipelines(VkDevice device, VkPipelineCache pipelineCache,
                                              uint32_t createInfoCount,
                                              const VkGraphicsPipelineCreateInfo* pCreateInfos,
                                              const VkAllocationCallbacks* pAllocator,
                                              VkPipeline* pPipelines);
VkResult VKAPI_CALL onCreateComputePipelines(VkDevice device, VkPipelineCache pipelineCache,
                                             uint32_t createInfoCount,
                                             const VkComputePipelineCreateInfo* pCreateInfos,
                                             const VkAllocationCallbacks* pAllocator, VkPipeline* pPipelines);
void VKAPI_CALL onDestroyPipeline(VkDevice device, VkPipeline pipeline,
                                  const VkAllocationCallbacks* pAllocator);
VkResult VKAPI_CALL onCreateRenderPass(VkDevice device, const VkRenderPassCreateInfo* pCreateInfo,
                                       const VkAllocationCallbacks* pAllocator, VkRenderPass* pRenderPass);
void VKAPI_CALL onDestroyRenderPass(VkDevice device, VkRenderPass renderPass,
                                    const VkAllocationCallbacks* pAllocator);
VkResult VKAPI_CALL onCreateFramebuffer(VkDevice device, const VkFramebufferCreateInfo* pCreateInfo,
                                        const VkAllocationCallbacks* pAllocator, VkFramebuffer* pFramebuffer);
void VKAPI_CALL onDestroyFramebuffer(VkDevice device, VkFramebuffer framebuffer,
                                     const VkAllocationCallbacks* pAllocator);
VkResult VKAPI_CALL onCreateImage(VkDevice device, const VkImageCreateInfo* pCreateInfo,
                                  const VkAllocationCallbacks* pAllocator, VkImage* pImage);
void VKAPI_CALL onDestroyImage(VkDevice device, VkImage image, const VkAllocationCallbacks* pAllocator);
VkResult VKAPI_CALL onCreateImageView(VkDevice device, const VkImageViewCreateInfo* pCreateInfo,
                                      const VkAllocationCallbacks* pAllocator, VkImageView* pView);
void VKAPI_CALL onDestroyImageView(VkDevice device, VkImageView imageView,
                                   const VkAllocationCallbacks* pAllocator);
VkResult VKAPI_CALL onCreateBuffer(VkDevice device, const VkBufferCreateInfo* pCreateInfo,
                                   const VkAllocationCallbacks* pAllocator, VkBuffer* pBuffer);
void VKAPI_CALL onDestroyBuffer(VkDevice device, VkBuffer buffer, const VkAllocationCallbacks* pAllocator);
VkResult VKAPI_CALL onAllocateMemory(VkDevice device, const VkMemoryAllocateInfo* pAllocateInfo,
                                     const VkAllocationCallbacks* pAllocator, VkDeviceMemory* pMemory);
void VKAPI_CALL onFreeMemory(VkDevice device, VkDeviceMemory memory, const VkAllocationCallbacks* pAllocator);
VkResult VKAPI_CALL onMapMemory(VkDevice device, VkDeviceMemory memory, VkDeviceSize offset,
                                VkDeviceSize size, VkMemoryMapFlags flags, void** ppData);
void VKAPI_CALL onUnmapMemory(VkDevice device, VkDeviceMemory memory);
VkResult VKAPI_CALL onBindBufferMemory(VkDevice device, VkBuffer buffer, VkDeviceMemory memory,
                                       VkDeviceSize memoryOffset);
VkResult VKAPI_CALL onBindImageMemory(VkDevice device, VkImage image, VkDeviceMemory memory,
                                      VkDeviceSize memoryOffset);
VkResult VKAPI_CALL onBindBufferMemory2(VkDevice device, uint32_t bindInfoCount,
                                        const VkBindBufferMemoryInfo* pBindInfos);
VkResult VKAPI_CALL onBindImageMemory2(VkDevice device, uint32_t bindInfoCount,
                                       const VkBindImageMemoryInfo* pBindInfos);
VkResult VKAPI_CALL onCreateDescriptorSetLayout(VkDevice device,
                                                const VkDescriptorSetLayoutCreateInfo* pCreateInfo,
                                                const VkAllocationCallbacks* pAllocator,
                                                VkDescriptorSetLayout* pSetLayout);
void VKAPI_CALL onDestroyDescriptorSetLayout(VkDevice device, VkDescriptorSetLayout descriptorSetLayout,
                                             const VkAllocationCallbacks* pAllocator);
VkResult VKAPI_CALL onAllocateDescriptorSets(VkDevice device,
                                             const VkDescriptorSetAllocateInfo* pAllocateInfo,
                                             VkDescriptorSet* pDescriptorSets);
VkResult VKAPI_CALL onFreeDescriptorSets(VkDevice device, VkDescriptorPool descriptorPool,
                                         uint32_t descriptorSetCount, const VkDescriptorSet* pDescriptorSets);
VkResult VKAPI_CALL onResetDescriptorPool(VkDevice device, VkDescriptorPool descriptorPool,
                                          VkDescriptorPoolResetFlags flags);
void VKAPI_CALL onDestroyDescriptorPool(VkDevice device, VkDescriptorPool descriptorPool,
                                        const VkAllocationCallbacks* pAllocator);
void VKAPI_CALL onUpdateDescriptorSets(VkDevice device, uint32_t descriptorWriteCount,
                                       const VkWriteDescriptorSet* pDescriptorWrites,
                                       uint32_t descriptorCopyCount,
                                       const VkCopyDescriptorSet* pDescriptorCopies);
VkResult VKAPI_CALL onAllocateCommandBuffers(VkDevice device,
                                             const VkCommandBufferAllocateInfo* pAllocateInfo,
                                             VkCommandBuffer* pCommandBuffers);
void VKAPI_CALL onFreeCommandBuffers(VkDevice device, VkCommandPool commandPool, uint32_t commandBufferCount,
                                     const VkCommandBuffer* pCommandBuffers);
void VKAPI_CALL onDestroyCommandPool(VkDevice device, VkCommandPool commandPool,
                                     const VkAllocationCallbacks* pAllocator);
VkResult VKAPI_CALL onBeginCommandBuffer(VkCommandBuffer commandBuffer,
                                         const VkCommandBufferBeginInfo* pBeginInfo);
VkResult VKAPI_CALL onEndCommandBuffer(VkCommandBuffer commandBuffer);
void VKAPI_CALL onCmdBeginRenderPass(VkCommandBuffer commandBuffer,
                                     const VkRenderPassBeginInfo* pRenderPassBegin,
                                     VkSubpassContents contents);
void VKAPI_CALL onCmdEndRenderPass(VkCommandBuffer commandBuffer);
void VKAPI_CALL onCmdBindPipeline(VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint,
                                  VkPipeline pipeline);
void VKAPI_CALL onCmdBindDescriptorSets(VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint,
                                        VkPipelineLayout layout, uint32_t firstSet,
                                        uint32_t descriptorSetCount, const VkDescriptorSet* pDescriptorSets,
                                        uint32_t dynamicOffsetCount, const uint32_t* pDynamicOffsets);
void VKAPI_CALL onCmdDraw(VkCommandBuffer commandBuffer, uint32_t vertexCount, uint32_t instanceCount,
                          uint32_t firstVertex, uint32_t firstInstance);
void VKAPI_CALL onCmdDrawIndexed(VkCommandBuffer commandBuffer, uint32_t indexCount, uint32_t instanceCount,
                                 uint32_t firstIndex, int32_t vertexOffset, uint32_t firstInstance);
void VKAPI_CALL onCmdDrawIndirect(VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
                                  uint32_t drawCount, uint32_t stride);
void VKAPI_CALL onCmdDrawIndexedIndirect(VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
                                         uint32_t drawCount, uint32_t stride);
void VKAPI_CALL onCmdDispatch(VkCommandBuffer commandBuffer, uint32_t groupCountX, uint32_t groupCountY,
                              uint32_t groupCountZ);
void VKAPI_CALL onCmdDispatchIndirect(VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset);
void VKAPI_CALL onCmdCopyImage(VkCommandBuffer commandBuffer, VkImage srcImage, VkImageLayout srcImageLayout,
                               VkImage dstImage, VkImageLayout dstImageLayout, uint32_t regionCount,
                               const VkImageCopy* pRegions);
void VKAPI_CALL onCmdBlitImage(VkCommandBuffer commandBuffer, VkImage srcImage, VkImageLayout srcImageLayout,
                               VkImage dstImage, VkImageLayout dstImageLayout, uint32_t regionCount,
                               const VkImageBlit* pRegions, VkFilter filter);
void VKAPI_CALL onCmdCopyBuffer(VkCommandBuffer commandBuffer, VkBuffer srcBuffer, VkBuffer dstBuffer,
                                uint32_t regionCount, const VkBufferCopy* pRegions);
void VKAPI_CALL onCmdBindVertexBuffers(VkCommandBuffer commandBuffer, uint32_t firstBinding,
                                       uint32_t bindingCount, const VkBuffer* pBuffers,
                                       const VkDeviceSize* pOffsets);
void VKAPI_CALL onCmdBindIndexBuffer(VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
                                     VkIndexType indexType);
void VKAPI_CALL onCmdPipelineBarrier(VkCommandBuffer commandBuffer, VkPipelineStageFlags srcStageMask,
                                     VkPipelineStageFlags dstStageMask, VkDependencyFlags dependencyFlags,
                                     uint32_t memoryBarrierCount, const VkMemoryBarrier* pMemoryBarriers,
                                     uint32_t bufferMemoryBarrierCount,
                                     const VkBufferMemoryBarrier* pBufferMemoryBarriers,
                                     uint32_t imageMemoryBarrierCount,
                                     const VkImageMemoryBarrier* pImageMemoryBarriers);
void VKAPI_CALL onCmdExecuteCommands(VkCommandBuffer commandBuffer, uint32_t commandBufferCount,
                                     const VkCommandBuffer* pCommandBuffers);
VkResult VKAPI_CALL onGetFenceStatus(VkDevice device, VkFence fence);
VkResult VKAPI_CALL onWaitForFences(VkDevice device, uint32_t count, const VkFence* fences, VkBool32 all,
                                    uint64_t timeout);
VkResult VKAPI_CALL onDeviceWaitIdle(VkDevice device);
VkResult VKAPI_CALL onQueueWaitIdle(VkQueue queue);
VkResult VKAPI_CALL onAcquireNextImageKHR(VkDevice device, VkSwapchainKHR swapchain, uint64_t timeout,
                                          VkSemaphore semaphore, VkFence fence, uint32_t* index);
VkResult VKAPI_CALL onAcquireNextImage2KHR(VkDevice device, const VkAcquireNextImageInfoKHR* info,
                                           uint32_t* index);
VkResult VKAPI_CALL onWaitSemaphores(VkDevice device, const VkSemaphoreWaitInfo* info, uint64_t timeout);
VkResult VKAPI_CALL onWaitSemaphoresKHR(VkDevice device, const VkSemaphoreWaitInfo* info, uint64_t timeout);
VkResult VKAPI_CALL onQueueSubmit(VkQueue queue, uint32_t submitCount, const VkSubmitInfo* pSubmits,
                                  VkFence fence);
VkResult VKAPI_CALL onQueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* pPresentInfo);
VkResult VKAPI_CALL onCreateSwapchainKHR(VkDevice device, const VkSwapchainCreateInfoKHR* pCreateInfo,
                                         const VkAllocationCallbacks* pAllocator, VkSwapchainKHR* pSwapchain);
VkResult VKAPI_CALL onGetSwapchainImagesKHR(VkDevice device, VkSwapchainKHR swapchain,
                                            uint32_t* pSwapchainImageCount, VkImage* pSwapchainImages);

void VKAPI_CALL onCmdCopyImageToBuffer(VkCommandBuffer, VkImage, VkImageLayout, VkBuffer, uint32_t,
                                       const VkBufferImageCopy*);
void VKAPI_CALL onCmdCopyBufferToImage(VkCommandBuffer, VkBuffer, VkImage, VkImageLayout, uint32_t,
                                       const VkBufferImageCopy*);
void VKAPI_CALL onCmdClearColorImage(VkCommandBuffer, VkImage, VkImageLayout, const VkClearColorValue*,
                                     uint32_t, const VkImageSubresourceRange*);
void VKAPI_CALL onCmdClearDepthStencilImage(VkCommandBuffer, VkImage, VkImageLayout,
                                            const VkClearDepthStencilValue*, uint32_t,
                                            const VkImageSubresourceRange*);
void VKAPI_CALL onCmdResolveImage(VkCommandBuffer, VkImage, VkImageLayout, VkImage, VkImageLayout, uint32_t,
                                  const VkImageResolve*);
void VKAPI_CALL onCmdFillBuffer(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, uint32_t);
void VKAPI_CALL onCmdUpdateBuffer(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, const void*);
VkResult VKAPI_CALL onQueueSubmit2KHR(VkQueue queue, uint32_t count, const VkSubmitInfo2* submits,
                                      VkFence fence);
VkResult VKAPI_CALL onQueueSubmit2(VkQueue queue, uint32_t count, const VkSubmitInfo2* submits,
                                   VkFence fence);
void VKAPI_CALL onCmdPipelineBarrier2KHR(VkCommandBuffer cb, const VkDependencyInfo* info);
void VKAPI_CALL onCmdPipelineBarrier2(VkCommandBuffer cb, const VkDependencyInfo* info);
} // namespace pt
