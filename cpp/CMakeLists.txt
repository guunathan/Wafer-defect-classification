cmake_minimum_required(VERSION 3.16)
project(random_image_web CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

# วางไฟล์โปรแกรมไว้ที่ cpp/build เสมอ ไม่ว่าใช้ compiler ตัวไหน
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/$<0:>")

find_package(Threads REQUIRED)
add_executable(server server.cpp)
target_link_libraries(server PRIVATE Threads::Threads)
if(MSVC)
  target_compile_options(server PRIVATE /utf-8)  # ให้อ่านคอมเมนต์ภาษาไทยได้
endif()
if(WIN32)
  target_link_libraries(server PRIVATE ws2_32)
endif()
if(MINGW)
  target_link_options(server PRIVATE -static)  # ไม่ต้องพึ่งไฟล์ .dll ของ MinGW ตอนรัน
endif()
