cmake_minimum_required(VERSION 3.24)
project(bg3pt VERSION 0.1.0 LANGUAGES CXX)
if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
  message(FATAL_ERROR "Only 64-bit builds are supported")
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
find_path(VULKAN_HEADERS vulkan/vk_layer.h HINTS "$ENV{VULKAN_SDK}/include" REQUIRED)
set(NGX_INCLUDE_DIR "${CMAKE_BINARY_DIR}/ngx" CACHE PATH "NVIDIA DLSS SDK include directory")
if(NOT EXISTS "${NGX_INCLUDE_DIR}/nvsdk_ngx_vk.h")
  message(FATAL_ERROR "Point NGX_INCLUDE_DIR at the DLSS SDK headers or run tools/fetch_headers.py")
endif()
add_library(bg3pt SHARED
  src/layer.cpp
  src/gpu.cpp
  src/guides.cpp
  src/geometry.cpp
  src/mesh.cpp
  src/instances.cpp
  src/textures.cpp
  src/ground.cpp
  src/forward.cpp
  src/render.cpp
  src/restir.cpp
  src/spirv.cpp
  src/tracker.cpp
  src/trace.cpp
  src/ngx.cpp
)
target_include_directories(bg3pt SYSTEM PRIVATE "${VULKAN_HEADERS}" "${NGX_INCLUDE_DIR}")
target_compile_definitions(bg3pt PRIVATE VK_NO_PROTOTYPES NOMINMAX WIN32_LEAN_AND_MEAN)
if(MSVC)
  target_compile_options(bg3pt PRIVATE /W4 /permissive- /EHsc)
else()
  target_compile_options(bg3pt PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers)
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_sources(bg3pt PRIVATE src/affinity.cpp)
endif()
include(CTest)
option(BG3PT_NGX_TEST_HELPER "Export the synthetic frame source in a test layer" OFF)
if(NOT WIN32)
  target_link_libraries(bg3pt PRIVATE ${CMAKE_DL_LIBS})
  set(EXPORTS "${CMAKE_CURRENT_BINARY_DIR}/linux.map")
  set(TEST_EXPORT "")
  if(BUILD_TESTING AND BG3PT_NGX_TEST_HELPER)
    set(TEST_EXPORT "bg3ptNgxTestFrame;")
  endif()
  configure_file(cmake/linux.map.in "${EXPORTS}" @ONLY)
  target_link_options(bg3pt PRIVATE -Wl,-z,defs "-Wl,--version-script=${EXPORTS}")
  set_property(TARGET bg3pt APPEND PROPERTY LINK_DEPENDS "${EXPORTS}")
  option(BG3PT_ZIG "Build the portable Linux layer with Zig 0.15" OFF)
  if(BG3PT_ZIG)
    target_sources(bg3pt PRIVATE src/linux_fini.cpp)
  endif()
endif()
set_target_properties(bg3pt PROPERTIES PREFIX "")
file(GENERATE OUTPUT "$<TARGET_FILE_DIR:bg3pt>/bg3pt.json" CONTENT [=[
{
  "file_format_version": "1.2.0",
  "layer": {
    "name": "VK_LAYER_BG3PT_lighting",
    "type": "GLOBAL",
    "library_path": "./$<TARGET_FILE_NAME:bg3pt>",
    "api_version": "1.3.0",
    "implementation_version": "1",
    "description": "BG3PT Vulkan lighting"
  }
}
]=])
include(cmake/Platforms.cmake)
include(cmake/Spirv.cmake)
if(BUILD_TESTING AND BG3PT_NGX_TEST_HELPER)
  target_sources(bg3pt PRIVATE tests/ngx_guides.cpp)
  target_include_directories(bg3pt PRIVATE src)
endif()
if(BUILD_TESTING)
  add_executable(test_material tests/material.cpp $<TARGET_OBJECTS:material>)
  target_link_libraries(test_material PRIVATE ${BG3PT_SPIRV})
  target_include_directories(test_material PRIVATE src)
  target_include_directories(test_material SYSTEM PRIVATE "${SPIRV_HEADERS}")
  if(MINGW)
    target_link_options(test_material PRIVATE -static)
  endif()
  add_executable(test_spirv tests/spirv.cpp src/spirv.cpp)
  target_include_directories(test_spirv PRIVATE src)
  if(MINGW)
    target_link_options(test_spirv PRIVATE -static)
  endif()
  add_test(NAME spirv COMMAND test_spirv)
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    add_test(NAME frame_audit COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/audit.py")
    add_test(NAME area_inventory COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/areas.py")
    add_test(NAME benchmark_report COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/benchmark.py")
  endif()
endif()
include(cmake/Shaders.cmake)

if(BUILD_TESTING)
  add_dependencies(test_material shaders)
  if(WIN32 AND Python3_Interpreter_FOUND)
    add_test(NAME windows_launcher COMMAND "${Python3_EXECUTABLE}" -B
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/windows_launcher.py" "$<TARGET_FILE_DIR:run-windows>")
  endif()
  if(MINGW)
    find_program(DLLTOOL x86_64-w64-mingw32-dlltool REQUIRED)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS tests/vulkan.def)
    set(IMPLIB "${CMAKE_BINARY_DIR}/libvulkan.a")
    execute_process(COMMAND "${DLLTOOL}" -d "${CMAKE_CURRENT_SOURCE_DIR}/tests/vulkan.def" -l "${IMPLIB}"
      COMMAND_ERROR_IS_FATAL ANY)
    add_library(Vulkan::Vulkan UNKNOWN IMPORTED)
    set_target_properties(Vulkan::Vulkan PROPERTIES IMPORTED_LOCATION "${IMPLIB}"
      INTERFACE_INCLUDE_DIRECTORIES "${VULKAN_HEADERS}")
  else()
    find_package(Vulkan QUIET)
  endif()
  if(TARGET Vulkan::Vulkan)
    add_executable(test_renderer tests/vulkan.cpp $<TARGET_OBJECTS:bg3pt> $<TARGET_OBJECTS:material>)
    add_dependencies(test_renderer shaders bg3pt)
    if(WIN32)
      target_link_libraries(test_renderer PRIVATE minhook)
      target_compile_definitions(test_renderer PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    endif()
    if(MINGW)
      target_link_options(test_renderer PRIVATE -static)
      target_sources(test_renderer PRIVATE "${BRIDGE}")
    endif()
    target_include_directories(test_renderer PRIVATE src "${CMAKE_CURRENT_BINARY_DIR}")
    target_include_directories(test_renderer SYSTEM PRIVATE "${NGX_INCLUDE_DIR}")
    target_link_libraries(test_renderer PRIVATE Vulkan::Vulkan ${BG3PT_SPIRV} ${CMAKE_DL_LIBS})
    add_test(NAME renderer COMMAND test_renderer)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND BG3PT_NGX_TEST_HELPER)
      find_library(BG3PT_NGX_CLIENT NAMES nvsdk_ngx HINTS "$ENV{BG3_DIR}/bin" REQUIRED)
      add_executable(test_ngx tests/ngx_host.cpp)
      target_include_directories(test_ngx PRIVATE src)
      target_include_directories(test_ngx SYSTEM PRIVATE "${NGX_INCLUDE_DIR}")
      # Link in process order so the same interposition path is used as
      # in run-linux, without preloading the layer into CTest itself.
      target_link_libraries(test_ngx PRIVATE bg3pt "${BG3PT_NGX_CLIENT}" Vulkan::Vulkan ${CMAKE_DL_LIBS})
      # The game's client also contains CUDA entry points with lazy
      # cudart references. This host only uses the Vulkan interface.
      target_link_options(test_ngx PRIVATE "LINKER:--allow-shlib-undefined")
      file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/testngx")
      get_filename_component(NGX_TEST_DIR "${BG3PT_NGX_CLIENT}" DIRECTORY)
      add_test(NAME ngx COMMAND test_ngx)
      set_tests_properties(ngx PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/testngx"
        ENVIRONMENT "BG3PT_BIN=$<TARGET_FILE_DIR:bg3pt>;BG3PT_DATA=${CMAKE_CURRENT_BINARY_DIR}/testngx;BG3PT_TEST_LAYER=1;BG3PT_SELFTEST=1;BG3PT_RT=1;BG3PT_RR=1;BG3PT_TEST_RR=1;BG3PT_TEST_4K_QUALITY=1;BG3PT_NGX_TEST_LIBS=${NGX_TEST_DIR}"
        TIMEOUT 120)
    endif()
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
      add_executable(test_affinity tests/affinity.cpp)
      target_include_directories(test_affinity PRIVATE src)
      add_test(NAME affinity COMMAND test_affinity)
    endif()
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND Python3_Interpreter_FOUND)
      add_library(test_ngx_paths MODULE tests/ngx_paths.cpp)
      set_target_properties(test_ngx_paths PROPERTIES CXX_VISIBILITY_PRESET default)
      target_include_directories(test_ngx_paths SYSTEM PRIVATE "${VULKAN_HEADERS}" "${NGX_INCLUDE_DIR}")
      add_test(NAME linux_launcher COMMAND "${Python3_EXECUTABLE}" -B
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/launcher.py" "$<TARGET_FILE_DIR:bg3pt>" "$<TARGET_FILE:test_ngx_paths>")
      set_tests_properties(linux_launcher PROPERTIES TIMEOUT 20)
    endif()
    # The layer and both address modes run the entire renderer suite,
    # including pipeline creation on a cold driver cache.
    add_test(NAME layer COMMAND test_renderer)
    set_tests_properties(layer PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300
      ENVIRONMENT "BG3PT_BIN=$<TARGET_FILE_DIR:bg3pt>;BG3PT_DATA=${CMAKE_CURRENT_BINARY_DIR}/testlayer;BG3PT_RT=1;BG3PT_SELFTEST=1;BG3PT_TEST_LAYER=1;BG3PT_PROBE=1")
    foreach(kind 1 2)
      add_test(NAME layer_bda_${kind} COMMAND test_renderer)
      set_tests_properties(layer_bda_${kind} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300
        ENVIRONMENT "BG3PT_BIN=$<TARGET_FILE_DIR:bg3pt>;BG3PT_DATA=${CMAKE_CURRENT_BINARY_DIR}/testbda${kind};BG3PT_RT=1;BG3PT_SELFTEST=1;BG3PT_TEST_LAYER=1;BG3PT_TEST_ADDRESSES=${kind};BG3PT_PROBE=1")
    endforeach()
    # Replay the 4K Quality pilot layout on a 96 x 64 fixture with
    # a partial bottom row. The other layer runs use the native layout.
    set_property(TEST layer_bda_2 APPEND PROPERTY ENVIRONMENT
      "BG3PT_GI_STRIDE_X=3" "BG3PT_GI_STRIDE_Y=3")
    set_tests_properties(renderer PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300
      ENVIRONMENT "BG3PT_BIN=${CMAKE_CURRENT_BINARY_DIR};BG3PT_DATA=${CMAKE_CURRENT_BINARY_DIR}/testdata;BG3PT_PROBE=1")
  endif()
  add_test(NAME albedo_link COMMAND test_material --albedo
    "${CMAKE_CURRENT_BINARY_DIR}/shaders/albedo_map.spv"
    "${CMAKE_CURRENT_BINARY_DIR}/shaders/albedo_test.spv")
  add_test(NAME forward_library COMMAND test_material "${CMAKE_CURRENT_BINARY_DIR}/shaders/forward.spv")
  add_test(NAME coverage_link COMMAND test_material --coverage
    "${CMAKE_CURRENT_BINARY_DIR}/shaders/coverage_map.spv"
    "${CMAKE_CURRENT_BINARY_DIR}/shaders/coverage_test.spv")
endif()
