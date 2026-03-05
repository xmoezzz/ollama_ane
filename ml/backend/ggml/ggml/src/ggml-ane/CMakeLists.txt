cmake_minimum_required(VERSION 3.16)

if(APPLE)
  enable_language(OBJC)
  enable_language(OBJCXX)
endif()

file(GLOB GGML_ANE_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/*.c"
  "${CMAKE_CURRENT_SOURCE_DIR}/*.cc"
  "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/*.mm"
)

add_library(ggml-ane SHARED ${GGML_ANE_SOURCES})

target_include_directories(ggml-ane PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/..
  ${CMAKE_CURRENT_SOURCE_DIR}/../include
)

if(TARGET ggml)
  target_link_libraries(ggml-ane PRIVATE ggml)
elseif(TARGET ggml-base)
  target_link_libraries(ggml-ane PRIVATE ggml-base)
elseif(TARGET ggml_shared)
  target_link_libraries(ggml-ane PRIVATE ggml_shared)
endif()

target_compile_options(ggml-ane PRIVATE "-fobjc-arc")

if(APPLE)
  target_link_libraries(ggml-ane PRIVATE
    "-framework Foundation"
    "-framework IOSurface"
    "-framework CoreML"
  )
endif()

set_target_properties(ggml-ane PROPERTIES
  OUTPUT_NAME "ggml-ane"
)