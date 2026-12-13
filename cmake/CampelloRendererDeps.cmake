# Helpers for dependencies/*.cmake: each dependency comes from, in order,
#   1. a target the parent project already defines,
#   2. an installed package (find_package CONFIG) of the pinned minor version,
#      when CAMPELLO_RENDERER_USE_INSTALLED_DEPS is ON, or
#   3. FetchContent at the pinned tag (built from source, as before).
# Whichever it is, the namespaced target name (e.g. campello_gpu::campello_gpu)
# exists afterwards, and campello_renderer links that name.

# campello_renderer_alias(<namespaced> <plain>): the namespaced name for a
# target built in this tree, when the dependency doesn't declare it itself.
function(campello_renderer_alias namespaced plain)
    if(NOT TARGET ${namespaced} AND TARGET ${plain})
        get_target_property(_aliased ${plain} ALIASED_TARGET)
        if(_aliased)
            set(plain ${_aliased})
        endif()
        add_library(${namespaced} ALIAS ${plain})
    endif()
endfunction()

# campello_renderer_find_installed(<package> <version>): find_package for
# <version> up to the next minor release, excluded (0.x minors may break the
# API). Sets <package>_FOUND. CMAKE_DISABLE_FIND_PACKAGE_<package>=ON skips
# one package.
macro(campello_renderer_find_installed _cw_package _cw_version)
    if(CAMPELLO_RENDERER_USE_INSTALLED_DEPS)
        string(REGEX MATCH "^([0-9]+)\\.([0-9]+)" _cw_match "${_cw_version}")
        math(EXPR _cw_next_minor "${CMAKE_MATCH_2} + 1")
        find_package(${_cw_package} ${_cw_version}...<${CMAKE_MATCH_1}.${_cw_next_minor} CONFIG QUIET)
        if(${_cw_package}_FOUND)
            message(STATUS "${_cw_package} ${${_cw_package}_VERSION}: installed package (${${_cw_package}_DIR})")
        endif()
    endif()
endmacro()
