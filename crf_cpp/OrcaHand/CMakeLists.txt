cmake_minimum_required(VERSION 3.10)
project(OrcaHand LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(OrcaHand SHARED
    ./src/OrcaHand.cpp
)

target_include_directories(OrcaHand PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_compile_options(OrcaHand PRIVATE -Wall -Wextra)

install(TARGETS OrcaHand DESTINATION lib)
install(DIRECTORY ./include/OrcaHand DESTINATION include)
install(FILES ./config/ORCAHandV2.json DESTINATION share/OrcaHand/config)

option(BUILD_TESTS "Build OrcaHand unit tests" ON)
if(BUILD_TESTS)
    enable_testing()
    add_executable(test_orca_hand ./tests/test_orca_hand.cpp)
    target_link_libraries(test_orca_hand OrcaHand)
    target_compile_options(test_orca_hand PRIVATE -Wall -Wextra)
    add_test(NAME test_orca_hand COMMAND test_orca_hand)
endif()
