if(WIN32)
  enable_language(C)
  include(FetchContent)
  FetchContent_Declare(minhook
    URL https://codeload.github.com/TsudaKageyu/minhook/tar.gz/refs/tags/v1.3.4
    URL_HASH SHA256=1aebeae4ca898330c507860acc2fca2eb335fe446a3a2b8444c3bf8b2660a14e
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_MakeAvailable(minhook)
  target_sources(bg3pt PRIVATE src/ngx_windows.cpp)
  target_link_libraries(bg3pt PRIVATE minhook)
  configure_file("${minhook_SOURCE_DIR}/LICENSE.txt" "${CMAKE_BINARY_DIR}/MinHook-LICENSE.txt" COPYONLY)
  if(MINGW)
    # Strip normalizes the PE header, but leaves the DLL export timestamp intact.
    target_link_options(bg3pt PRIVATE -static -Wl,--no-insert-timestamp)
    find_program(CLANG_ABI NAMES clang++ REQUIRED)
    set(BRIDGE "${CMAKE_BINARY_DIR}/ngx_params.obj")
    add_custom_command(OUTPUT "${BRIDGE}"
      COMMAND "${CLANG_ABI}" --target=x86_64-pc-windows-msvc -ffreestanding -O2 -fno-exceptions -fno-rtti
        "-I${NGX_INCLUDE_DIR}" -c "${CMAKE_CURRENT_SOURCE_DIR}/src/ngx_params.cpp" -o "${BRIDGE}"
      DEPENDS src/ngx_params.cpp "${NGX_INCLUDE_DIR}/nvsdk_ngx_params.h" VERBATIM)
    set_source_files_properties("${BRIDGE}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
    target_sources(bg3pt PRIVATE "${BRIDGE}")
  endif()
endif()
if(NOT MINGW)
  target_sources(bg3pt PRIVATE src/ngx_params.cpp)
endif()
