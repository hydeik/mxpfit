# Runs the fixture generator, recording the commit the fixtures are generated
# from. Invoked by the `oracle_fixtures` target.
#
#   cmake -DGENERATOR=<path> -DSOURCE_DIR=<repository root> -P run_generator.cmake

execute_process(
  COMMAND git describe --always --dirty --abbrev=40 --exclude=*
  WORKING_DIRECTORY ${SOURCE_DIR}
  OUTPUT_VARIABLE _commit
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE _status
  )
if(NOT _status EQUAL 0)
  set(_commit "unknown")
endif()

execute_process(
  COMMAND ${GENERATOR} ${SOURCE_DIR}/tests/fixtures ${_commit}
  RESULT_VARIABLE _status
  )
if(NOT _status EQUAL 0)
  message(FATAL_ERROR "The fixture generator failed (status ${_status}).")
endif()
