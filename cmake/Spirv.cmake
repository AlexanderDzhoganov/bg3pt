# Only the forward material adapter needs the linker. Package a static
# build so it also works inside Steam Runtime without host SPIRV-Tools.
option(BG3PT_SYSTEM_SPIRV "Use installed SPIRV-Tools for local development" OFF)
if(BG3PT_SYSTEM_SPIRV)
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(SPIRV REQUIRED IMPORTED_TARGET SPIRV-Tools)
  find_path(SPIRV_HEADERS spirv/unified1/spirv.hpp REQUIRED)
  set(BG3PT_SPIRV PkgConfig::SPIRV)
else()
  include(FetchContent)
  set(SPIRV_SKIP_EXECUTABLES ON CACHE BOOL "" FORCE)
  set(SPIRV_SKIP_TESTS ON CACHE BOOL "" FORCE)
  set(SPIRV_WERROR OFF CACHE BOOL "" FORCE)
  set(SKIP_SPIRV_TOOLS_INSTALL ON CACHE BOOL "" FORCE)
  set(SPIRV_TOOLS_BUILD_STATIC ON CACHE BOOL "" FORCE)
  FetchContent_Declare(spirv_headers
    URL https://codeload.github.com/KhronosGroup/SPIRV-Headers/tar.gz/fb1379425b16e58dcbdda7be0f8604a7f5cdce78
    URL_HASH SHA256=392a1bdee677e72186fa1bebca50231bc66a3c266ea3288a8aec5f2ff61e0074
    SOURCE_SUBDIR bg3pt-header-only DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_Declare(spirv_tools
    URL https://codeload.github.com/KhronosGroup/SPIRV-Tools/tar.gz/refs/tags/v2026.5
    URL_HASH SHA256=ae39751afefb074ada047871beae5dce488d5f0c1c8144e778e0518db5fc8fca
    SOURCE_SUBDIR bg3pt-manual DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_MakeAvailable(spirv_headers spirv_tools)
  set(SPIRV-Headers_SOURCE_DIR "${spirv_headers_SOURCE_DIR}")
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
  add_subdirectory("${spirv_tools_SOURCE_DIR}" "${spirv_tools_BINARY_DIR}" EXCLUDE_FROM_ALL)
  set(SPIRV_HEADERS "${spirv_headers_SOURCE_DIR}/include")
  set(BG3PT_SPIRV SPIRV-Tools-link SPIRV-Tools-opt SPIRV-Tools-static)
  configure_file("${spirv_headers_SOURCE_DIR}/LICENSE" "${CMAKE_BINARY_DIR}/SPIRV-Headers-LICENSE.txt" COPYONLY)
  configure_file("${spirv_tools_SOURCE_DIR}/LICENSE" "${CMAKE_BINARY_DIR}/SPIRV-Tools-LICENSE.txt" COPYONLY)
endif()
target_link_libraries(bg3pt PRIVATE ${BG3PT_SPIRV})
target_include_directories(bg3pt SYSTEM PRIVATE "${SPIRV_HEADERS}")
add_library(material OBJECT src/material.cpp)
target_include_directories(material SYSTEM PRIVATE "${SPIRV_HEADERS}")
target_link_libraries(material PRIVATE ${BG3PT_SPIRV})
set_target_properties(material PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_sources(bg3pt PRIVATE $<TARGET_OBJECTS:material>)
