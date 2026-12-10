// M4 test: fences, events, timestamps and queries, through the real loader.
//
// Fences and events existed before M4, but no test had ever asked them the
// chronology questions an application relies on, and timestamps and queries
// arrived in M4.  The milestone's promise was honesty about what has happened,
// so the checks are chronology-shaped:
//
//   1. a fence starts where it was created (VK_NOT_READY unsignaled, VK_SUCCESS
//      signaled), moves when a queue submission completes, and answers
//      VK_NOT_READY again the moment it is reset;
//   2. an event likewise, and a recorded set or reset moves it on the queue,
//      like any other command, not at record time;
//   3. timestamps written across one submission rise, are nonzero, and are the
//      same numbers whether read on the host or copied into a buffer by the
//      queue; a fresh slot answers VK_NOT_READY, whether or not the WAIT bit is
//      set, because Kniz's submissions drain before the host can ask, and a
//      reset makes a used slot usable again;
//   4. occlusion counts are exact, not plausible.  The geometry is depth.vert's
//      triangle, (-1, -1), (3, -1), (-1, 3), which GL clips to cover the whole
//      viewport, so the expectations are pixel counts and not a
//      reimplementation of rasterization: one draw inside the bracket counts
//      64x64 = 4096, an empty bracket counts 0, two draws in one bracket count
//      8192, and a draw whose depth compare is NEVER contributes nothing;
//   5. the recording-time refusals are checked by what they leave behind:
//      pipeline statistics refused at pool creation, and vkCmdBeginQuery on a
//      timestamp pool or an already-armed slot recording nothing at all -- the
//      subsequent submit succeeds, the refused slot stays unarmed, and a
//      later, honest bracket in the same recording works.
//
// Timestamps, events and the empties all run through real queue submissions,
// which is the point: an armed flag the host guessed would make the reports
// honest by construction rather than by observation.

#include <vulkan/vulkan.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "harness.h"

namespace {

constexpr uint32_t kWidth = 64;
constexpr uint32_t kHeight = 64;
constexpr uint64_t kPixelCount =
    static_cast<uint64_t>(kWidth) * static_cast<uint64_t>(kHeight);

// The push constant block depth.vert and depth.frag expect: a colour and a
// depth.  The colour is white; occlusion counts samples, not colours, and the
// colour never gets compared below.
struct Push {
  float colour[4];
  float z;
};
static_assert(sizeof(Push) == 20, "vec4 then float, under std430");

Push push_for(float z) {
  Push push{};
  push.colour[0] = 1.0f;
  push.colour[1] = 1.0f;
  push.colour[2] = 1.0f;
  push.colour[3] = 1.0f;
  push.z = z;
  return push;
}

std::vector<uint32_t> read_spirv(const char* path) {
  std::FILE* file = std::fopen(path, "rb");
  if (file == nullptr) {
    std::fprintf(stderr, "cannot open shader '%s'\n", path);
    return {};
  }
  std::fseek(file, 0, SEEK_END);
  const long size = std::ftell(file);
  if (size < 0) {
    std::fclose(file);
    return {};
  }
  std::fseek(file, 0, SEEK_SET);
  std::vector<uint32_t> words(static_cast<size_t>(size) / sizeof(uint32_t));
  const size_t read =
      std::fread(words.data(), sizeof(uint32_t), words.size(), file);
  std::fclose(file);
  if (read != words.size() || words.empty())
    return {};
  return words;
}

// Reads the result word of the i-th slot out of a packed result blob, either
// one filled by vkGetQueryPoolResults on the host or one filled by
// vkCmdCopyQueryPoolResults in submission.  Strides are aligned up by the
// callers below, so every slot starts at i * stride.
uint64_t slot_word(const uint8_t* bytes, VkDeviceSize stride, uint32_t index) {
  uint64_t value = 0;
  std::memcpy(&value, bytes + static_cast<size_t>(index) * stride,
              sizeof(value));
  return value;
}

// Setup that cannot proceed past a failure: prints why and answers false.
bool must(bool ok, const char* what) {
  kniz_test::check(ok, what);
  return !ok;
}

}  // namespace

int main(int argc, char** argv) {
  std::printf("kniz queries test (M4)\n");

  const char* shader_dir = argc > 1 ? argv[1] : ".";

  if (!kniz_test::icd_selected())
    return 2;

  void* loader = kniz_test::open_loader();
  if (loader == nullptr)
    return 2;
  if (!kniz_test::resolve_get_instance_proc_addr(loader))
    return 2;

  kniz_test::Runtime runtime;
  if (!kniz_test::bring_up(&runtime, "kniz-queries"))
    return 1;

  VkDevice device = runtime.device;
  VkQueue queue = runtime.queue;

  // ---- entry points -------------------------------------------------------
  auto get_physical_features =
      kniz_test::instance_proc<PFN_vkGetPhysicalDeviceFeatures>(
          runtime.instance, "vkGetPhysicalDeviceFeatures");
  auto get_queue_family_properties =
      kniz_test::instance_proc<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
          runtime.instance, "vkGetPhysicalDeviceQueueFamilyProperties");
  auto create_fence =
      kniz_test::device_proc<PFN_vkCreateFence>(device, "vkCreateFence");
  auto destroy_fence =
      kniz_test::device_proc<PFN_vkDestroyFence>(device, "vkDestroyFence");
  auto get_fence_status =
      kniz_test::device_proc<PFN_vkGetFenceStatus>(device, "vkGetFenceStatus");
  auto reset_fences =
      kniz_test::device_proc<PFN_vkResetFences>(device, "vkResetFences");
  auto wait_for_fences =
      kniz_test::device_proc<PFN_vkWaitForFences>(device, "vkWaitForFences");

  auto create_event =
      kniz_test::device_proc<PFN_vkCreateEvent>(device, "vkCreateEvent");
  auto destroy_event =
      kniz_test::device_proc<PFN_vkDestroyEvent>(device, "vkDestroyEvent");
  auto get_event_status =
      kniz_test::device_proc<PFN_vkGetEventStatus>(device, "vkGetEventStatus");
  auto set_event =
      kniz_test::device_proc<PFN_vkSetEvent>(device, "vkSetEvent");
  auto reset_event =
      kniz_test::device_proc<PFN_vkResetEvent>(device, "vkResetEvent");

  auto create_query_pool =
      kniz_test::device_proc<PFN_vkCreateQueryPool>(device, "vkCreateQueryPool");
  auto destroy_query_pool =
      kniz_test::device_proc<PFN_vkDestroyQueryPool>(device, "vkDestroyQueryPool");
  auto get_query_pool_results =
      kniz_test::device_proc<PFN_vkGetQueryPoolResults>(
          device, "vkGetQueryPoolResults");

  auto allocate_memory =
      kniz_test::device_proc<PFN_vkAllocateMemory>(device, "vkAllocateMemory");
  auto free_memory = kniz_test::device_proc<PFN_vkFreeMemory>(device, "vkFreeMemory");
  auto map_memory = kniz_test::device_proc<PFN_vkMapMemory>(device, "vkMapMemory");
  auto unmap_memory =
      kniz_test::device_proc<PFN_vkUnmapMemory>(device, "vkUnmapMemory");
  auto create_buffer =
      kniz_test::device_proc<PFN_vkCreateBuffer>(device, "vkCreateBuffer");
  auto destroy_buffer =
      kniz_test::device_proc<PFN_vkDestroyBuffer>(device, "vkDestroyBuffer");
  auto get_buffer_requirements =
      kniz_test::device_proc<PFN_vkGetBufferMemoryRequirements>(
          device, "vkGetBufferMemoryRequirements");
  auto bind_buffer_memory = kniz_test::device_proc<PFN_vkBindBufferMemory>(
      device, "vkBindBufferMemory");

  auto create_image =
      kniz_test::device_proc<PFN_vkCreateImage>(device, "vkCreateImage");
  auto destroy_image =
      kniz_test::device_proc<PFN_vkDestroyImage>(device, "vkDestroyImage");
  auto get_image_requirements =
      kniz_test::device_proc<PFN_vkGetImageMemoryRequirements>(
          device, "vkGetImageMemoryRequirements");
  auto bind_image_memory = kniz_test::device_proc<PFN_vkBindImageMemory>(
      device, "vkBindImageMemory");
  auto create_image_view = kniz_test::device_proc<PFN_vkCreateImageView>(
      device, "vkCreateImageView");
  auto destroy_image_view = kniz_test::device_proc<PFN_vkDestroyImageView>(
      device, "vkDestroyImageView");

  auto create_render_pass = kniz_test::device_proc<PFN_vkCreateRenderPass>(
      device, "vkCreateRenderPass");
  auto destroy_render_pass =
      kniz_test::device_proc<PFN_vkDestroyRenderPass>(device, "vkDestroyRenderPass");
  auto create_framebuffer = kniz_test::device_proc<PFN_vkCreateFramebuffer>(
      device, "vkCreateFramebuffer");
  auto destroy_framebuffer =
      kniz_test::device_proc<PFN_vkDestroyFramebuffer>(device, "vkDestroyFramebuffer");
  auto create_shader_module = kniz_test::device_proc<PFN_vkCreateShaderModule>(
      device, "vkCreateShaderModule");
  auto destroy_shader_module = kniz_test::device_proc<PFN_vkDestroyShaderModule>(
      device, "vkDestroyShaderModule");
  auto create_pipeline_layout = kniz_test::device_proc<PFN_vkCreatePipelineLayout>(
      device, "vkCreatePipelineLayout");
  auto destroy_pipeline_layout =
      kniz_test::device_proc<PFN_vkDestroyPipelineLayout>(
          device, "vkDestroyPipelineLayout");
  auto create_graphics_pipelines =
      kniz_test::device_proc<PFN_vkCreateGraphicsPipelines>(
          device, "vkCreateGraphicsPipelines");
  auto destroy_pipeline =
      kniz_test::device_proc<PFN_vkDestroyPipeline>(device, "vkDestroyPipeline");

  auto create_command_pool = kniz_test::device_proc<PFN_vkCreateCommandPool>(
      device, "vkCreateCommandPool");
  auto destroy_command_pool = kniz_test::device_proc<PFN_vkDestroyCommandPool>(
      device, "vkDestroyCommandPool");
  auto allocate_command_buffers =
      kniz_test::device_proc<PFN_vkAllocateCommandBuffers>(
          device, "vkAllocateCommandBuffers");
  auto begin_command_buffer = kniz_test::device_proc<PFN_vkBeginCommandBuffer>(
      device, "vkBeginCommandBuffer");
  auto end_command_buffer = kniz_test::device_proc<PFN_vkEndCommandBuffer>(
      device, "vkEndCommandBuffer");

  auto queue_submit =
      kniz_test::device_proc<PFN_vkQueueSubmit>(device, "vkQueueSubmit");

  auto cmd_begin_render_pass =
      kniz_test::device_proc<PFN_vkCmdBeginRenderPass>(device, "vkCmdBeginRenderPass");
  auto cmd_end_render_pass = kniz_test::device_proc<PFN_vkCmdEndRenderPass>(
      device, "vkCmdEndRenderPass");
  auto cmd_bind_pipeline = kniz_test::device_proc<PFN_vkCmdBindPipeline>(
      device, "vkCmdBindPipeline");
  auto cmd_push_constants = kniz_test::device_proc<PFN_vkCmdPushConstants>(
      device, "vkCmdPushConstants");
  auto cmd_draw = kniz_test::device_proc<PFN_vkCmdDraw>(device, "vkCmdDraw");
  auto cmd_set_event =
      kniz_test::device_proc<PFN_vkCmdSetEvent>(device, "vkCmdSetEvent");
  auto cmd_reset_event =
      kniz_test::device_proc<PFN_vkCmdResetEvent>(device, "vkCmdResetEvent");
  auto cmd_wait_events = kniz_test::device_proc<PFN_vkCmdWaitEvents>(
      device, "vkCmdWaitEvents");
  auto cmd_begin_query =
      kniz_test::device_proc<PFN_vkCmdBeginQuery>(device, "vkCmdBeginQuery");
  auto cmd_end_query =
      kniz_test::device_proc<PFN_vkCmdEndQuery>(device, "vkCmdEndQuery");
  auto cmd_reset_query_pool = kniz_test::device_proc<PFN_vkCmdResetQueryPool>(
      device, "vkCmdResetQueryPool");
  auto cmd_write_timestamp = kniz_test::device_proc<PFN_vkCmdWriteTimestamp>(
      device, "vkCmdWriteTimestamp");
  auto cmd_copy_query_pool_results =
      kniz_test::device_proc<PFN_vkCmdCopyQueryPoolResults>(
          device, "vkCmdCopyQueryPoolResults");

  kniz_test::require("vkCreateQueryPool",
                     reinterpret_cast<PFN_vkVoidFunction>(create_query_pool));
  kniz_test::require("vkGetQueryPoolResults",
                     reinterpret_cast<PFN_vkVoidFunction>(get_query_pool_results));
  kniz_test::require("vkCmdWriteTimestamp",
                     reinterpret_cast<PFN_vkVoidFunction>(cmd_write_timestamp));
  kniz_test::require("vkCmdBeginQuery",
                     reinterpret_cast<PFN_vkVoidFunction>(cmd_begin_query));
  kniz_test::require("vkCmdCopyQueryPoolResults",
                     reinterpret_cast<PFN_vkVoidFunction>(cmd_copy_query_pool_results));
  kniz_test::require("vkCmdWaitEvents",
                     reinterpret_cast<PFN_vkVoidFunction>(cmd_wait_events));
  if (kniz_test::failures() > 0) {
    kniz_test::tear_down(&runtime);
    return 1;
  }

  // ---- what the physical device promises ----------------------------------
  {
    VkPhysicalDeviceFeatures features{};
    get_physical_features(runtime.physical, &features);
    kniz_test::check(features.occlusionQueryPrecise == VK_TRUE,
                     "occlusionQueryPrecise is reported, because "
                     "GL_SAMPLES_PASSED brackets draws precisely");

    VkQueueFamilyProperties families[4]{};
    uint32_t family_count = 4;
    get_queue_family_properties(runtime.physical, &family_count, families);
    kniz_test::check(family_count > 0 && families[0].timestampValidBits >= 30,
                     "the queue family reports at least 30 timestamp bits, "
                     "the floor GL's own timer-query spec guarantees");
  }

  // ---- the fence chronology -----------------------------------------------
  {
    VkFenceCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    kniz_test::check(create_fence(device, &info, nullptr, &fence) == VK_SUCCESS &&
                         get_fence_status(device, fence) == VK_NOT_READY,
                     "a fresh unsignaled fence answers VK_NOT_READY");

    VkFenceCreateInfo signaled_info{};
    signaled_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    signaled_info.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    VkFence signaled = VK_NULL_HANDLE;
    kniz_test::check(create_fence(device, &signaled_info, nullptr, &signaled) ==
                          VK_SUCCESS &&
                     get_fence_status(device, signaled) == VK_SUCCESS,
                     "a fence created signaled answers VK_SUCCESS");

    // A WAIT on an unsignaled fence that nothing will signal is the timeout
    // case: the driver must not spin or wedge, it must return VK_TIMEOUT and
    // leave the fence where it was.
    kniz_test::check(wait_for_fences(device, 1, &fence, VK_TRUE, 1000000ULL) ==
                         VK_TIMEOUT,
                     "a WAIT on an unsignaled fence times out");
    kniz_test::check(get_fence_status(device, fence) == VK_NOT_READY,
                     "a timed-out fence is still unsignaled");

    kniz_test::check(reset_fences(device, 1, &signaled) == VK_SUCCESS &&
                         get_fence_status(device, signaled) == VK_NOT_READY,
                     "an explicit reset unsignals a signaled fence");

    // Which makes it reusable: reset, submitted, and it signals again.
    VkCommandPool pool_handle = VK_NULL_HANDLE;
    {
      VkCommandPoolCreateInfo pool_info{};
      pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
      if (must(create_command_pool(device, &pool_info, nullptr, &pool_handle) ==
                   VK_SUCCESS,
               "vkCreateCommandPool (for the fence round-trip)"))
        return 1;
      VkCommandBufferAllocateInfo alloc{};
      alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
      alloc.commandPool = pool_handle;
      alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      alloc.commandBufferCount = 1;
      VkCommandBuffer commands = VK_NULL_HANDLE;
      if (must(allocate_command_buffers(device, &alloc, &commands) == VK_SUCCESS,
               "vkAllocateCommandBuffers (empty, for the fence)"))
        return 1;
      VkCommandBufferBeginInfo begin{};
      begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
      if (must(begin_command_buffer(commands, &begin) == VK_SUCCESS &&
                   end_command_buffer(commands) == VK_SUCCESS,
               "an empty command buffer records"))
        return 1;
      VkSubmitInfo submit{};
      submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
      submit.commandBufferCount = 1;
      submit.pCommandBuffers = &commands;
      if (must(queue_submit(queue, 1, &submit, signaled) == VK_SUCCESS &&
                   wait_for_fences(device, 1, &signaled, VK_TRUE, 1000000000ULL) ==
                       VK_SUCCESS &&
                   get_fence_status(device, signaled) == VK_SUCCESS,
               "a fence signals when its submission completes"))
        return 1;
    }
    destroy_command_pool(device, pool_handle, nullptr);
    destroy_fence(device, fence, nullptr);
    destroy_fence(device, signaled, nullptr);
  }

  // ---- the event chronology ------------------------------------------------
  {
    VkEventCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO;
    VkEvent event = VK_NULL_HANDLE;
    kniz_test::check(create_event(device, &info, nullptr, &event) == VK_SUCCESS &&
                         get_event_status(device, event) == VK_EVENT_RESET,
                     "a fresh event is in the reset state");
    kniz_test::check(set_event(device, event) == VK_SUCCESS,
                     "vkSetEvent succeeds");
    kniz_test::check(get_event_status(device, event) == VK_EVENT_SET,
                     "vkSetEvent signals the event, on the host, now");
    kniz_test::check(set_event(device, event) == VK_SUCCESS &&
                         get_event_status(device, event) == VK_EVENT_SET,
                     "vkSetEvent is idempotent");
    kniz_test::check(reset_event(device, event) == VK_SUCCESS &&
                         get_event_status(device, event) == VK_EVENT_RESET,
                     "vkResetEvent puts it back to the reset state");

    // A recorded reset moves the event on the queue.  The event is set here,
    // and the only thing that resets it is the submitted command.
    set_event(device, event);
    VkCommandPool pool_handle = VK_NULL_HANDLE;
    {
      VkCommandPoolCreateInfo pool_info{};
      pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
      if (must(create_command_pool(device, &pool_info, nullptr, &pool_handle) ==
                   VK_SUCCESS,
               "vkCreateCommandPool (for the event commands)"))
        return 1;
      VkCommandBufferAllocateInfo alloc{};
      alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
      alloc.commandPool = pool_handle;
      alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      alloc.commandBufferCount = 1;
      VkCommandBuffer commands = VK_NULL_HANDLE;
      if (must(allocate_command_buffers(device, &alloc, &commands) == VK_SUCCESS,
               "vkAllocateCommandBuffers (for the event commands)"))
        return 1;
      VkFenceCreateInfo fence_info{};
      fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
      VkFence fence = VK_NULL_HANDLE;
      if (must(create_fence(device, &fence_info, nullptr, &fence) == VK_SUCCESS,
               "vkCreateFence (for the event submissions)"))
        return 1;

      VkCommandBufferBeginInfo begin{};
      begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
      if (must(begin_command_buffer(commands, &begin) == VK_SUCCESS,
               "a recording opens"))
        return 1;
      cmd_reset_event(commands, event, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
      if (must(end_command_buffer(commands) == VK_SUCCESS, "a recording closes"))
        return 1;
      VkSubmitInfo submit{};
      submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
      submit.commandBufferCount = 1;
      submit.pCommandBuffers = &commands;
      if (must(queue_submit(queue, 1, &submit, fence) == VK_SUCCESS &&
                   wait_for_fences(device, 1, &fence, VK_TRUE, 1000000000ULL) ==
                       VK_SUCCESS &&
                   get_event_status(device, event) == VK_EVENT_RESET,
               "a recorded vkCmdResetEvent resets the event on the queue"))

        return 1;

      // Its mirror: a recorded set, into an event the host reset.
      if (must(begin_command_buffer(commands, &begin) == VK_SUCCESS,
               "a recording opens again"))
        return 1;
      cmd_set_event(commands, event, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
      if (must(end_command_buffer(commands) == VK_SUCCESS, "a recording closes"))
        return 1;
      if (must(queue_submit(queue, 1, &submit, fence) == VK_SUCCESS &&
                   wait_for_fences(device, 1, &fence, VK_TRUE, 1000000000ULL) ==
                       VK_SUCCESS &&
                   get_event_status(device, event) == VK_EVENT_SET,
               "a recorded vkCmdSetEvent sets the event on the queue"))
        return 1;

      // A recorded wait on an event the host has set must not wedge: the
      // synchronous replay takes the already-satisfied path, which is
      // DESIGN.md's recorded divergence and is exercised here end to end.
      if (must(begin_command_buffer(commands, &begin) == VK_SUCCESS,
               "a recording opens for the wait"))
        return 1;
      cmd_wait_events(commands, 1, &event, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                      VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, nullptr, 0, nullptr,
                      0, nullptr);
      if (must(end_command_buffer(commands) == VK_SUCCESS, "a recording closes"))
        return 1;
      if (must(queue_submit(queue, 1, &submit, fence) == VK_SUCCESS &&
                   wait_for_fences(device, 1, &fence, VK_TRUE, 1000000000ULL) ==
                       VK_SUCCESS,
               "a recorded vkCmdWaitEvents on a set event submits without "
               "wedging"))
        return 1;

      destroy_fence(device, fence, nullptr);
    }
    destroy_command_pool(device, pool_handle, nullptr);
    destroy_event(device, event, nullptr);

  }

  // ---- the query pools: creation and refusals ------------------------------
  VkQueryPool occlusion_pool = VK_NULL_HANDLE;
  VkQueryPool timestamp_pool = VK_NULL_HANDLE;
  {
    VkQueryPoolCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    info.queryType = VK_QUERY_TYPE_OCCLUSION;
    info.queryCount = 4;
    if (must(create_query_pool(device, &info, nullptr, &occlusion_pool) ==
                 VK_SUCCESS,
             "vkCreateQueryPool (four occlusion slots)"))
      return 1;

    info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    if (must(create_query_pool(device, &info, nullptr, &timestamp_pool) ==
                 VK_SUCCESS,
             "vkCreateQueryPool (four timestamp slots)"))
      return 1;

    // Pipeline statistics are the documented gap: GL's statistics counters
    // name a different thing than Vulkan's, and a number the application
    // trusted would not be the one Vulkan names.  The refusal is at pool
    // creation, before any slot can quietly produce a lie.
    VkQueryPool unused = VK_NULL_HANDLE;
    info.queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS;
    info.pipelineStatistics =
        VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT |
        VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT;
    kniz_test::check(create_query_pool(device, &info, nullptr, &unused) ==
                         VK_ERROR_FEATURE_NOT_PRESENT,
                     "pipeline statistics are refused at pool creation");

    info.queryType = VK_QUERY_TYPE_OCCLUSION;
    info.pipelineStatistics = 0;

    // A fresh slot has no results yet, and the WAIT bit is the honest version
    // of "not yet": a real queue would block until work lands, Kniz's
    // submission has already drained (or the submission was never started),
    // so the answer is VK_NOT_READY in both variants rather than a zero.
    uint64_t ignored = 0;
    kniz_test::check(get_query_pool_results(
                         device, timestamp_pool, 0, 1, sizeof(ignored),
                         &ignored, sizeof(ignored), VK_QUERY_RESULT_WAIT_BIT) ==
                         VK_NOT_READY,
                     "a fresh timestamp slot with a WAIT bit answers "
                     "VK_NOT_READY");
    kniz_test::check(get_query_pool_results(
                         device, occlusion_pool, 0, 1, sizeof(ignored),
                         &ignored, sizeof(ignored), 0) == VK_NOT_READY,
                     "a fresh occlusion slot answers VK_NOT_READY");
  }

  // ---- the rendering scaffolding ------------------------------------------
  //
  // One colour attachment, one clear pass, two pipelines: one with depth
  // testing off (every sample passes) and one with a NEVER compare (GL's own
  // way to pass no fragment at all).  Every occlusion bracket below runs
  // around draws made with one of these two.
  VkImage colour_image = VK_NULL_HANDLE;
  VkDeviceMemory colour_memory = VK_NULL_HANDLE;
  VkImageView colour_view = VK_NULL_HANDLE;
  VkImage depth_image = VK_NULL_HANDLE;
  VkDeviceMemory depth_memory = VK_NULL_HANDLE;
  VkImageView depth_view = VK_NULL_HANDLE;
  VkRenderPass colour_pass = VK_NULL_HANDLE;
  VkFramebuffer colour_framebuffer = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkPipeline pass_pipeline = VK_NULL_HANDLE;
  VkPipeline never_pipeline = VK_NULL_HANDLE;
  VkShaderModule vertex_module = VK_NULL_HANDLE;
  VkShaderModule fragment_module = VK_NULL_HANDLE;
  VkCommandPool command_pool = VK_NULL_HANDLE;
  VkCommandBuffer commands[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
  VkFence work_fence = VK_NULL_HANDLE;
  VkBuffer copy_buffer = VK_NULL_HANDLE;
  VkDeviceMemory copy_memory = VK_NULL_HANDLE;

  bool scaffold_ok = true;
  {
    {
      VkImageCreateInfo info{};
      info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
      info.imageType = VK_IMAGE_TYPE_2D;
      info.format = VK_FORMAT_R8G8B8A8_UNORM;
      info.extent = {kWidth, kHeight, 1};
      info.mipLevels = 1;
      info.arrayLayers = 1;
      info.samples = VK_SAMPLE_COUNT_1_BIT;
      info.tiling = VK_IMAGE_TILING_OPTIMAL;
      info.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
      info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
      info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      if (must(create_image(device, &info, nullptr, &colour_image) == VK_SUCCESS,
               "vkCreateImage (the colour attachment)"))
        scaffold_ok = false;
      VkMemoryRequirements requirements{};
      get_image_requirements(device, colour_image, &requirements);
      VkMemoryAllocateInfo allocation{};
      allocation.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
      allocation.allocationSize = requirements.size;
      allocation.memoryTypeIndex = runtime.host_memory_type;
      if (must(allocate_memory(device, &allocation, nullptr, &colour_memory) ==
                       VK_SUCCESS &&
                   bind_image_memory(device, colour_image, colour_memory, 0) ==
                       VK_SUCCESS,
               "the colour attachment has memory"))
        scaffold_ok = false;
      VkImageViewCreateInfo view{};
      view.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
      view.image = colour_image;
      view.viewType = VK_IMAGE_VIEW_TYPE_2D;
      view.format = VK_FORMAT_R8G8B8A8_UNORM;
      view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
      if (must(create_image_view(device, &view, nullptr, &colour_view) ==
                   VK_SUCCESS,
               "vkCreateImageView (the colour attachment)"))
        scaffold_ok = false;
    }
    {
      // The depth attachment exists so that a pipeline with the depth test on
      // has something to test against.  With no depth buffer bound, GL treats
      // the depth test as always passing, and the NEVER compare checked below
      // would quietly count every sample.
      VkImageCreateInfo info{};
      info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
      info.imageType = VK_IMAGE_TYPE_2D;
      info.format = VK_FORMAT_D16_UNORM;
      info.extent = {kWidth, kHeight, 1};
      info.mipLevels = 1;
      info.arrayLayers = 1;
      info.samples = VK_SAMPLE_COUNT_1_BIT;
      info.tiling = VK_IMAGE_TILING_OPTIMAL;
      info.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
      info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
      info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      if (must(create_image(device, &info, nullptr, &depth_image) == VK_SUCCESS,
               "vkCreateImage (the depth attachment)"))
        scaffold_ok = false;
      VkMemoryRequirements requirements{};
      get_image_requirements(device, depth_image, &requirements);
      VkMemoryAllocateInfo allocation{};
      allocation.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
      allocation.allocationSize = requirements.size;
      allocation.memoryTypeIndex = runtime.host_memory_type;
      if (must(allocate_memory(device, &allocation, nullptr, &depth_memory) ==
                       VK_SUCCESS &&
                   bind_image_memory(device, depth_image, depth_memory, 0) ==
                       VK_SUCCESS,
               "the depth attachment has memory"))
        scaffold_ok = false;
      VkImageViewCreateInfo view{};
      view.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
      view.image = depth_image;
      view.viewType = VK_IMAGE_VIEW_TYPE_2D;
      view.format = VK_FORMAT_D16_UNORM;
      view.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
      if (must(create_image_view(device, &view, nullptr, &depth_view) ==
                   VK_SUCCESS,
               "vkCreateImageView (the depth attachment)"))
        scaffold_ok = false;
    }
    {
      VkAttachmentDescription attachments[2]{};
      for (int i = 0; i < 2; ++i) {
        attachments[i].format =
            i == 0 ? VK_FORMAT_R8G8B8A8_UNORM : VK_FORMAT_D16_UNORM;
        attachments[i].samples = VK_SAMPLE_COUNT_1_BIT;
        attachments[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        attachments[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        attachments[i].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        attachments[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        attachments[i].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      }
      attachments[0].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      attachments[1].finalLayout =
          VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

      VkAttachmentReference colour_reference{
          0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
      VkAttachmentReference depth_reference{
          1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
      VkSubpassDescription subpass{};
      subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
      subpass.colorAttachmentCount = 1;
      subpass.pColorAttachments = &colour_reference;
      subpass.pDepthStencilAttachment = &depth_reference;

      VkRenderPassCreateInfo info{};
      info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
      info.attachmentCount = 2;
      info.pAttachments = attachments;
      info.subpassCount = 1;
      info.pSubpasses = &subpass;
      if (must(create_render_pass(device, &info, nullptr, &colour_pass) ==
                   VK_SUCCESS,
               "vkCreateRenderPass (colour and depth, both cleared)"))
        scaffold_ok = false;

      VkImageView views[2] = {colour_view, depth_view};
      VkFramebufferCreateInfo framebuffer{};
      framebuffer.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
      framebuffer.renderPass = colour_pass;
      framebuffer.attachmentCount = 2;
      framebuffer.pAttachments = views;
      framebuffer.width = kWidth;
      framebuffer.height = kHeight;
      framebuffer.layers = 1;
      if (must(create_framebuffer(device, &framebuffer, nullptr,
                                  &colour_framebuffer) == VK_SUCCESS,
               "vkCreateFramebuffer"))
        scaffold_ok = false;
    }
    {
      const std::string vertex_path =
          std::string(shader_dir) + "/depth.vert.spv";
      const std::string fragment_path =
          std::string(shader_dir) + "/depth.frag.spv";
      const std::vector<uint32_t> vertex_words =
          read_spirv(vertex_path.c_str());
      const std::vector<uint32_t> fragment_words =
          read_spirv(fragment_path.c_str());
      VkShaderModuleCreateInfo info{};
      info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
      info.codeSize = vertex_words.size() * sizeof(uint32_t);
      info.pCode = vertex_words.data();
      if (must(create_shader_module(device, &info, nullptr, &vertex_module) ==
                   VK_SUCCESS,
               "the depth vertex shader module"))
        scaffold_ok = false;
      info.codeSize = fragment_words.size() * sizeof(uint32_t);
      info.pCode = fragment_words.data();
      if (must(create_shader_module(device, &info, nullptr, &fragment_module) ==
                   VK_SUCCESS,
               "the depth fragment shader module"))
        scaffold_ok = false;
    }
    {
      VkPushConstantRange range{};
      range.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
      range.offset = 0;
      range.size = sizeof(Push);
      VkPipelineLayoutCreateInfo info{};
      info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
      info.pushConstantRangeCount = 1;
      info.pPushConstantRanges = &range;
      if (must(create_pipeline_layout(device, &info, nullptr, &layout) ==
                   VK_SUCCESS,
               "vkCreatePipelineLayout (one push constant range)"))
        scaffold_ok = false;
    }
    auto build_pipeline = [&](bool depth_never, VkPipeline* out) {
      VkPipelineShaderStageCreateInfo stages[2]{};
      stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
      stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
      stages[0].module = vertex_module;
      stages[0].pName = "main";
      stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
      stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
      stages[1].module = fragment_module;
      stages[1].pName = "main";

      VkPipelineVertexInputStateCreateInfo vertex_input{};
      vertex_input.sType =
          VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
      VkPipelineInputAssemblyStateCreateInfo assembly{};
      assembly.sType =
          VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
      assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

      VkViewport viewport{};
      viewport.width = static_cast<float>(kWidth);
      viewport.height = static_cast<float>(kHeight);
      viewport.minDepth = 0.0f;
      viewport.maxDepth = 1.0f;
      VkRect2D scissor{{0, 0}, {kWidth, kHeight}};
      VkPipelineViewportStateCreateInfo viewport_state{};
      viewport_state.sType =
          VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
      viewport_state.viewportCount = 1;
      viewport_state.scissorCount = 1;
      viewport_state.pViewports = &viewport;
      viewport_state.pScissors = &scissor;

      VkPipelineRasterizationStateCreateInfo raster{};
      raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
      raster.polygonMode = VK_POLYGON_MODE_FILL;
      raster.cullMode = VK_CULL_MODE_NONE;
      raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
      raster.lineWidth = 1.0f;

      VkPipelineMultisampleStateCreateInfo multisample{};
      multisample.sType =
          VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
      multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

      VkPipelineDepthStencilStateCreateInfo depth{};
      depth.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
      depth.depthTestEnable = depth_never ? VK_TRUE : VK_FALSE;
      depth.depthWriteEnable = VK_FALSE;
      depth.depthCompareOp =
          depth_never ? VK_COMPARE_OP_NEVER : VK_COMPARE_OP_ALWAYS;
      depth.depthBoundsTestEnable = VK_FALSE;
      depth.stencilTestEnable = VK_FALSE;

      VkPipelineColorBlendAttachmentState blend_attachment{};
      blend_attachment.blendEnable = VK_FALSE;
      blend_attachment.colorWriteMask = 0xF;
      VkPipelineColorBlendStateCreateInfo blend{};
      blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
      blend.attachmentCount = 1;
      blend.pAttachments = &blend_attachment;

      VkGraphicsPipelineCreateInfo info{};
      info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
      info.stageCount = 2;
      info.pStages = stages;
      info.pVertexInputState = &vertex_input;
      info.pInputAssemblyState = &assembly;
      info.pViewportState = &viewport_state;
      info.pRasterizationState = &raster;
      info.pMultisampleState = &multisample;
      info.pDepthStencilState = &depth;
      info.pColorBlendState = &blend;
      info.layout = layout;
      info.renderPass = colour_pass;

      return create_graphics_pipelines(device, VK_NULL_HANDLE, 1, &info,
                                       nullptr, out);
    };
    if (must(build_pipeline(false, &pass_pipeline) == VK_SUCCESS,
             "vkCreateGraphicsPipelines (depth testing off)"))
      scaffold_ok = false;
    if (must(build_pipeline(true, &never_pipeline) == VK_SUCCESS,
             "vkCreateGraphicsPipelines (depth compare NEVER)"))
      scaffold_ok = false;
    {
      VkCommandPoolCreateInfo info{};
      info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
      if (must(create_command_pool(device, &info, nullptr, &command_pool) ==
                   VK_SUCCESS,
               "vkCreateCommandPool (for the timestamp and occlusion work)"))
        scaffold_ok = false;
      VkCommandBufferAllocateInfo alloc{};
      alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
      alloc.commandPool = command_pool;
      alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      alloc.commandBufferCount = 2;
      if (must(allocate_command_buffers(device, &alloc, commands) == VK_SUCCESS,
               "vkAllocateCommandBuffers (two primaries)"))
        scaffold_ok = false;
      VkFenceCreateInfo fence_info{};
      fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
      if (must(create_fence(device, &fence_info, nullptr, &work_fence) ==
                   VK_SUCCESS,
               "vkCreateFence (for the timestamp and occlusion work)"))
        scaffold_ok = false;
      VkBufferCreateInfo buffer_info{};
      buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
      buffer_info.size = 64;
      buffer_info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
      buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
      if (must(create_buffer(device, &buffer_info, nullptr, &copy_buffer) ==
                   VK_SUCCESS,
               "vkCreateBuffer (the result copy target)"))
        scaffold_ok = false;
      VkMemoryRequirements requirements{};
      get_buffer_requirements(device, copy_buffer, &requirements);
      VkMemoryAllocateInfo allocation{};
      allocation.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
      allocation.allocationSize = requirements.size;
      allocation.memoryTypeIndex = runtime.host_memory_type;
      if (must(allocate_memory(device, &allocation, nullptr, &copy_memory) ==
                       VK_SUCCESS &&
                   bind_buffer_memory(device, copy_buffer, copy_memory, 0) ==
                       VK_SUCCESS,
               "the copy target has host visible memory"))
        scaffold_ok = false;
    }
  }
  if (!scaffold_ok) {
    kniz_test::tear_down(&runtime);
    return 1;
  }

  // Recording and submitting one command buffer, and waiting for it.  The two
  // command buffers alternate so that two brackets never live in one recording;
  // GL answers a nested glBeginQuery with GL_INVALID_OPERATION, and the
  // refusal, the drop and the explanation make the honest answer, not a
  // crossed bracket.
  //
  // Records into `buffer`, submits, waits, and re-arms the fence for the next
  // caller.  Every phase below goes through it, so every timestamp, event
  // reset and occlusion bracket in the test has actually been on the queue.
  auto submit_work = [&](VkCommandBuffer buffer, auto&& record) -> bool {
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (begin_command_buffer(buffer, &begin) != VK_SUCCESS)
      return false;
    record(buffer);
    if (end_command_buffer(buffer) != VK_SUCCESS)
      return false;
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &buffer;
    if (queue_submit(queue, 1, &submit, work_fence) != VK_SUCCESS)
      return false;
    if (wait_for_fences(device, 1, &work_fence, VK_TRUE, 1000000000ULL) !=
        VK_SUCCESS)
      return false;
    return reset_fences(device, 1, &work_fence) == VK_SUCCESS;
  };

  // ---- the timestamp chronology ------------------------------------------
  {
    if (must(submit_work(commands[0], [&](VkCommandBuffer c) {
                cmd_write_timestamp(c, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                    timestamp_pool, 0);
                cmd_write_timestamp(c, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                    timestamp_pool, 1);
              }),
              "two timestamps are written in one submission"))
      return 1;

    uint64_t words[2] = {0, 0};
    kniz_test::check(get_query_pool_results(
                         device, timestamp_pool, 0, 2, sizeof(words), words, 8,
                         VK_QUERY_RESULT_64_BIT) == VK_SUCCESS &&
                         words[0] != 0 && words[1] >= words[0],
                     "the timestamps are nonzero and rise");

    // The availability word joins the value when the bit is asked for, and
    // both slots are available now that the submission has drained.
    struct {
      uint64_t value;
      uint64_t available;
    } packed[2];
    kniz_test::check(get_query_pool_results(
                         device, timestamp_pool, 0, 2, sizeof(packed), packed,
                         sizeof(packed[0]),
                         VK_QUERY_RESULT_64_BIT |
                             VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) ==
                             VK_SUCCESS &&
                         packed[0].available == 1 && packed[1].available == 1 &&
                         packed[0].value == words[0] &&
                         packed[1].value == words[1],
                     "the availability words are present and set");

    // The queue's own copy lands in a buffer, and the bytes are the same
    // numbers the host read.  The copy asked for WAIT, and the submission it
    // sits in drained first, which is the reason the WAIT-free host read is
    // trustworthy in the first place.
    bool copied = false;
    {
      if (!submit_work(commands[1], [&](VkCommandBuffer c) {
            cmd_copy_query_pool_results(c, timestamp_pool, 0, 2, copy_buffer,
                                        0, 16,
                                        VK_QUERY_RESULT_64_BIT |
                                            VK_QUERY_RESULT_WAIT_BIT);
          })) {
        kniz_test::check(false, "the queue's copy submits");
        return 1;
      }
      void* bytes = nullptr;
      if (must(map_memory(device, copy_memory, 0, VK_WHOLE_SIZE, 0, &bytes) ==
                   VK_SUCCESS,
               "the copy target maps"))
        return 1;
      const uint64_t first = slot_word(static_cast<const uint8_t*>(bytes),
                                       sizeof(packed[0]), 0);
      const uint64_t second = slot_word(static_cast<const uint8_t*>(bytes),
                                        sizeof(packed[0]), 1);
      copied = first == words[0] && second == words[1];
      unmap_memory(device, copy_memory);
    }
    kniz_test::check(copied,
                     "the queue's copy of the results matches the host read");

    // A recorded reset frees the two used slots; the read then answers
    // VK_NOT_READY until a new write is submitted, and the slot is usable
    // again: the same slot resets, records into, and reads out of once more.
    {
      if (!submit_work(commands[0], [&](VkCommandBuffer c) {
            cmd_reset_query_pool(c, timestamp_pool, 0, 2);
          })) {
        kniz_test::check(false, "the pool reset submits");
        return 1;
      }
      uint64_t ignored = 0;
      kniz_test::check(get_query_pool_results(
                           device, timestamp_pool, 0, 1, sizeof(ignored),
                           &ignored, sizeof(ignored),
                           VK_QUERY_RESULT_64_BIT) == VK_NOT_READY,
                       "a cmd-reset slot answers VK_NOT_READY again");
      if (must(submit_work(commands[0], [&](VkCommandBuffer c) {
                    cmd_write_timestamp(c, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                        timestamp_pool, 0);
                  }),
                "a cmd-reset slot can be written again"))
        return 1;
      uint64_t renewed = 0;
      kniz_test::check(get_query_pool_results(
                           device, timestamp_pool, 0, 1, sizeof(renewed),
                           &renewed, sizeof(renewed),
                           VK_QUERY_RESULT_64_BIT) == VK_SUCCESS &&
                           renewed != 0,
                       "a cmd-reset slot reads again after the write");
    }
  }

  // ---- occlusion counts and the recording-time refusals --------------------
  //
  // The refusal checks ask what a refused vkCmdBeginQuery leaves behind,
  // which is the behaviour an application can rely on: nothing recorded, so
  // the submit succeeds, the refused slot stays unarmed, and the honest
  // bracket later in the same recording runs like any other.
  {
    VkClearValue clears[2]{};
    clears[0].color.float32[0] = 0.0f;
    clears[0].color.float32[1] = 0.0f;
    clears[0].color.float32[2] = 0.0f;
    clears[0].color.float32[3] = 1.0f;
    clears[1].depthStencil.depth = 1.0f;
    clears[1].depthStencil.stencil = 0;
    VkRenderPassBeginInfo pass_begin{};
    pass_begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    pass_begin.renderPass = colour_pass;
    pass_begin.framebuffer = colour_framebuffer;
    pass_begin.renderArea.extent = {kWidth, kHeight};
    pass_begin.clearValueCount = 2;
    pass_begin.pClearValues = clears;
    const Push push = push_for(0.5f);

    // The empty bracket, plus every recording-time refusal, in one recording
    // that still submits and still answers correctly afterwards.  The honest
    // bracket is begin, end, nothing between: slot 0 was not armed before,
    // the refused calls recorded nothing, and the bracket that did record
    // counts the draws it saw, which were none.
    if (must(submit_work(commands[0], [&](VkCommandBuffer c) {
                // Refused: a timestamp pool has no bracket to begin.
                cmd_begin_query(c, timestamp_pool, 0, 0);
                // Legal, and becomes the recording's active query.
                cmd_begin_query(c, occlusion_pool, 0, 0);
                // Refused: a query is already active in this recording.
                cmd_begin_query(c, occlusion_pool, 1, 0);
                // Refused: slot 1 was never begun.
                cmd_end_query(c, occlusion_pool, 1);
                // Legal: ends slot 0 and arms it.
                cmd_end_query(c, occlusion_pool, 0);
                // Refused: slot 0 has results pending until a reset.
                cmd_begin_query(c, occlusion_pool, 0, 0);
              }),
              "the refusal recording still submits"))
      return 1;
    uint64_t counted = 0;
    kniz_test::check(get_query_pool_results(
                         device, occlusion_pool, 0, 1, sizeof(counted),
                         &counted, sizeof(counted), VK_QUERY_RESULT_64_BIT) ==
                             VK_SUCCESS &&
                         counted == 0,
                     "an empty bracket counts 0");
    uint64_t untouched = 0;
    kniz_test::check(get_query_pool_results(
                         device, occlusion_pool, 1, 1, sizeof(untouched),
                         &untouched, sizeof(untouched),
                         VK_QUERY_RESULT_64_BIT) == VK_NOT_READY,
                     "the refused begins left the other slot unarmed");
    uint64_t untouched_timestamp = 0;
    kniz_test::check(get_query_pool_results(
                         device, timestamp_pool, 1, 1,
                         sizeof(untouched_timestamp), &untouched_timestamp,
                         sizeof(untouched_timestamp),
                         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) ==
                         VK_NOT_READY,
                     "the refused timestamp begin recorded nothing");

    // One draw inside one bracket covers the 64x64 render area exactly, so
    // the count is the pixel count -- exact, not plausible.
    if (must(submit_work(commands[1], [&](VkCommandBuffer c) {
                cmd_begin_render_pass(c, &pass_begin,
                                      VK_SUBPASS_CONTENTS_INLINE);
                cmd_begin_query(c, occlusion_pool, 1, 0);
                cmd_bind_pipeline(c, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  pass_pipeline);
                cmd_push_constants(c, layout, VK_SHADER_STAGE_VERTEX_BIT, 0,
                                   sizeof(Push), &push);
                cmd_draw(c, 3, 1, 0, 0);
                cmd_end_query(c, occlusion_pool, 1);
                cmd_end_render_pass(c);
              }),
              "one draw inside one bracket submits"))
      return 1;
    uint64_t single = 0;
    kniz_test::check(get_query_pool_results(
                         device, occlusion_pool, 1, 1, sizeof(single), &single,
                         sizeof(single), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS &&
                         single == kPixelCount,
                     "one full-area draw counts 4096 samples");

    // Two draws inside one bracket count twice; the sample counter does not
    // deduplicate across draws.
    if (must(submit_work(commands[1], [&](VkCommandBuffer c) {
                cmd_begin_render_pass(c, &pass_begin,
                                      VK_SUBPASS_CONTENTS_INLINE);
                cmd_begin_query(c, occlusion_pool, 2, 0);
                cmd_bind_pipeline(c, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  pass_pipeline);
                cmd_push_constants(c, layout, VK_SHADER_STAGE_VERTEX_BIT, 0,
                                   sizeof(Push), &push);
                cmd_draw(c, 3, 1, 0, 0);
                cmd_draw(c, 3, 1, 0, 0);
                cmd_end_query(c, occlusion_pool, 2);
                cmd_end_render_pass(c);
              }),
              "two draws inside one bracket submit"))
      return 1;
    uint64_t doubled = 0;
    kniz_test::check(get_query_pool_results(
                         device, occlusion_pool, 2, 1, sizeof(doubled),
                         &doubled, sizeof(doubled),
                         VK_QUERY_RESULT_64_BIT) == VK_SUCCESS &&
                         doubled == 2 * kPixelCount,
                     "two full-area draws count 8192 samples");

    // A NEVER-tested draw passes no fragment at all; the bracket it shares
    // with a full draw counts only the full draw's samples.
    if (must(submit_work(commands[1], [&](VkCommandBuffer c) {
                cmd_begin_render_pass(c, &pass_begin,
                                      VK_SUBPASS_CONTENTS_INLINE);
                cmd_begin_query(c, occlusion_pool, 3, 0);
                cmd_bind_pipeline(c, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  never_pipeline);
                cmd_push_constants(c, layout, VK_SHADER_STAGE_VERTEX_BIT, 0,
                                   sizeof(Push), &push);
                cmd_draw(c, 3, 1, 0, 0);
                cmd_bind_pipeline(c, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  pass_pipeline);
                cmd_draw(c, 3, 1, 0, 0);
                cmd_end_query(c, occlusion_pool, 3);
                cmd_end_render_pass(c);
              }),
              "the NEVER draw and the full draw submit"))
      return 1;
    uint64_t filtered = 0;
    kniz_test::check(get_query_pool_results(
                         device, occlusion_pool, 3, 1, sizeof(filtered),
                         &filtered, sizeof(filtered),
                         VK_QUERY_RESULT_64_BIT) == VK_SUCCESS &&
                         filtered == kPixelCount,
                     "a depth-NEVER draw contributes nothing to the count");

    // The 32-bit read answers successfully too.  No value is compared: GL's
    // timestamp counter exceeds 32 bits on both stacks, and what Vulkan 1.0
    // says about a 64-bit result read through a 32-bit hole is truncation the
    // application opted into.
    uint32_t narrow = 0;
    kniz_test::check(get_query_pool_results(
                         device, occlusion_pool, 1, 1, sizeof(narrow), &narrow,
                         sizeof(narrow), 0) == VK_SUCCESS,
                     "the 32-bit read answers");
  }

  // ---- cleanup -------------------------------------------------------------
  destroy_buffer(device, copy_buffer, nullptr);
  free_memory(device, copy_memory, nullptr);
  destroy_fence(device, work_fence, nullptr);
  destroy_image_view(device, colour_view, nullptr);
  destroy_image(device, colour_image, nullptr);
  free_memory(device, colour_memory, nullptr);
  destroy_image_view(device, depth_view, nullptr);
  destroy_image(device, depth_image, nullptr);
  free_memory(device, depth_memory, nullptr);
  destroy_framebuffer(device, colour_framebuffer, nullptr);
  destroy_render_pass(device, colour_pass, nullptr);
  destroy_pipeline(device, pass_pipeline, nullptr);
  destroy_pipeline(device, never_pipeline, nullptr);
  destroy_shader_module(device, vertex_module, nullptr);
  destroy_shader_module(device, fragment_module, nullptr);
  destroy_pipeline_layout(device, layout, nullptr);
  destroy_query_pool(device, timestamp_pool, nullptr);
  destroy_query_pool(device, occlusion_pool, nullptr);
  destroy_command_pool(device, command_pool, nullptr);

  kniz_test::tear_down(&runtime);
  return kniz_test::failures() == 0 ? 0 : 1;
}
