include_directories(BEFORE ${CMAKE_CURRENT_SOURCE_DIR})

add_custom_command(
  OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/analytic_integrals_gpu_code.cpp
  COMMAND ${CMAKE_COMMAND}
          -DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/analytic_integrals_gpu_kernel.h
          -DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/analytic_integrals_gpu_code.cpp
          -DSYMBOL=ngsbem::code_analytic_integrals_gpu
          -P ${CMAKE_CURRENT_SOURCE_DIR}/../ngstd/embed_source.cmake
  DEPENDS analytic_integrals_gpu_kernel.h ../ngstd/embed_source.cmake
  )

add_library( ngsbem ${NGS_LIB_TYPE}
        ${ngsbem_object_libs}
        potentialtools.cpp python_bem.cpp ngbem.cpp potentialcf.cpp
        integralkernel.cpp mp_coefficient.cpp intrules_SauterSchwab.cpp
        analytic_integrals.cpp analytic_integrals_device.cpp launch_analytic_integrals.cpp
        ${CMAKE_CURRENT_BINARY_DIR}/analytic_integrals_gpu_code.cpp
        )

target_include_directories(ngsbem PRIVATE ${NETGEN_PYTHON_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}/../ngstd ${CMAKE_CURRENT_SOURCE_DIR}/../linalg)

target_link_libraries (ngsbem PUBLIC ngsfmm ngcomp ngfem ngla ngbla ngstd ${MPI_CXX_LIBRARIES} PRIVATE "$<BUILD_INTERFACE:netgen_python>" ${HYPRE_LIBRARIES})
target_link_libraries(ngsbem ${LAPACK_CMAKE_LINK_INTERFACE} "$<BUILD_INTERFACE:ngs_lapack>")
install( TARGETS ngsbem ${ngs_install_dir} )

install( FILES
        potentialtools.hpp mp_coefficient.hpp
        kernels.hpp integralkernel.hpp bem_diffops.hpp diffopwithfactor.hpp
        intrules_SauterSchwab.hpp analytic_integrals.hpp analytic_integrals_device.hpp
        DESTINATION ${NGSOLVE_INSTALL_DIR_INCLUDE}
        COMPONENT ngsolve_devel
       )
