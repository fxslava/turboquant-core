# Sealed packet reader and dequantizer. No device encoder is included.
tq_add_ascend_kernel(TARGET tq_e8_reader RUN_MODE ${RUN_MODE}
    SOURCES "${PROJECT_SOURCE_DIR}/src/host/asc_e8_reader.cpp"
    DEFS ENABLE_CV_COMM_VIA_SSBUF=1
    DEVICE_OPTIONS -fno-fast-math -ffp-contract=off
    HOST_OPTIONS -fno-fast-math -ffp-contract=off)
tq_add_ascend_kernel(TARGET tq_e8_dequant RUN_MODE ${RUN_MODE}
    SOURCES "${PROJECT_SOURCE_DIR}/src/host/asc_e8_component.cpp"
    DEFS ENABLE_CV_COMM_VIA_SSBUF=1
    DEVICE_OPTIONS -fno-fast-math -ffp-contract=off
    HOST_OPTIONS -fno-fast-math -ffp-contract=off)
tq_add_ascend_kernel(TARGET tq_e8_serving RUN_MODE ${RUN_MODE}
    SOURCES "${PROJECT_SOURCE_DIR}/src/host/asc_e8_serving.cpp"
    DEVICE_OPTIONS -fno-fast-math -ffp-contract=off
    HOST_OPTIONS -fno-fast-math -ffp-contract=off)
target_link_libraries(tq_e8_serving PRIVATE tq_e8_reader)
add_custom_target(tq_e8_kernels DEPENDS tq_e8_reader tq_e8_dequant tq_e8_serving)
tq_add_device_runner(test_e8_serving_${RUN_MODE} tests/npu/test_e8_serving.cpp tq_e8_serving tq_e8_reader)
target_compile_options(test_e8_serving_${RUN_MODE} PRIVATE -fno-fast-math -ffp-contract=off)

target_include_directories(test_e8_serving_${RUN_MODE} SYSTEM PRIVATE "${PROJECT_SOURCE_DIR}/tests/cpu/e8/frozen")
