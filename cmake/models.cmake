# The models a build contains. Adding a model is one word in BASALT_BUILTIN_MODELS plus its own library under
# src/models/<arch> (named model_<arch>, in the namespace basalt::models::<arch>, with make_adapter()), gated by
# `if(BASALT_MODEL_<ARCH>)`. A model left out is not compiled, not linked and not registered.

# Every model that ships: the architecture ids, as `general.architecture` names them.
set(BASALT_BUILTIN_MODELS qwen4exp deepseek41 qwen35 qwen35moe hy4flash inkling2 ernie55 gemma4 glm5next mistral5 museglimmer)

# BASALT_MODELS defaults to "all", which follows BASALT_BUILTIN_MODELS, so a build folder picks up a model added later. The
# cache keeps the word, not the list: a list would stay in the folder and leave every newer model out. A folder that
# already holds a value keeps it.
set(BASALT_MODELS all CACHE STRING
    "Models to build: all (the default), or a semicolon list from: ${BASALT_BUILTIN_MODELS}")
string(REPLACE ";" ", " _basalt_valid "${BASALT_BUILTIN_MODELS}")
if(NOT BASALT_MODELS)
  message(FATAL_ERROR "BASALT_MODELS is empty: leave it out to build every model, or give a semicolon list from: "
                      "${_basalt_valid} (quote the list, as in \"-DBASALT_MODELS=qwen4exp;deepseek41\")")
endif()
# The resolved list, as a normal variable over the cache entry for the rest of the configure.
if(BASALT_MODELS STREQUAL "all")
  set(BASALT_MODELS ${BASALT_BUILTIN_MODELS})
  # (Lapilli) For a V100, `all` is the models Lapilli runs there. Left out: ernie55, which does not compile for one (a kernel of
  # mla_dsa_indexer.cuh that the host compiler never sees, issue 47); glm5next, never tried on one; mistral5 and museglimmer,
  # whose kernels are Blackwell's (mistral5: sdsa.cu, ops.cu, streams.cu; museglimmer: attn_mma.cu, attn_prompt.cu,
  # vision/kernels.cu: instructions a V100 does not have, not ported yet). Naming one in the list still builds it.
  if(BASALT_CUDA_CC EQUAL 70)
    list(REMOVE_ITEM BASALT_MODELS ernie55 glm5next mistral5 museglimmer)
  endif()
endif()

list(REMOVE_DUPLICATES BASALT_MODELS)
foreach(_m IN LISTS BASALT_MODELS)
  if(NOT _m IN_LIST BASALT_BUILTIN_MODELS)
    message(FATAL_ERROR "BASALT_MODELS names '${_m}', which is not a Basalt model. Valid: all, ${_basalt_valid}")
  endif()
endforeach()

foreach(_m IN LISTS BASALT_BUILTIN_MODELS)
  string(TOUPPER ${_m} _up)
  if(_m IN_LIST BASALT_MODELS)
    set(BASALT_MODEL_${_up} ON)
  else()
    set(BASALT_MODEL_${_up} OFF)
  endif()
endforeach()
message(STATUS "basalt: models ${BASALT_MODELS}")

# The registration list the composition root (src/models/builtin.cpp) expands, one entry per built model.
set(_basalt_registrations "")
foreach(_m IN LISTS BASALT_MODELS)
  string(APPEND _basalt_registrations "BASALT_BUILT_MODEL(${_m})\n")
endforeach()
file(CONFIGURE OUTPUT ${CMAKE_BINARY_DIR}/generated/builtin_models.inc CONTENT "${_basalt_registrations}" @ONLY)

# The registry names the models in its error for a pack whose model this build left out.
string(REPLACE ";" "," _basalt_known "${BASALT_BUILTIN_MODELS}")
string(REPLACE ";" "," _basalt_built "${BASALT_MODELS}")
