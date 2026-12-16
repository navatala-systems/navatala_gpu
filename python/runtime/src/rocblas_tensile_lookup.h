// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Navatala Systems (OPC) Pvt Ltd

#pragma once

// Decides, before any rocBLAS GEMM call, whether rocBLAS can find Tensile
// kernel data for a GPU architecture.
//
// rocBLAS loads its Tensile library on the first GEMM issued on a device. If no
// library exists for that device's architecture it prints "Cannot read
// .../TensileLibrary.dat ... for GPU arch" and calls abort(): the process ends
// and no rocblas_status is ever returned. Handle creation succeeds either way,
// so it is not evidence of support.
//
// The lookup follows the search rocBLAS performs (rocBLAS
// library/src/tensile_host.cpp, ROCm 7.2.4, MIT licence). rocBLAS picks each
// directory and file by readability alone; this lookup picks the same ones and
// then also requires the chosen library to be a non-empty regular file. It
// never falls through to a candidate rocBLAS would not choose.
//
//   base, shared rocBLAS: ROCBLAS_TENSILE_LIBPATH if set (even empty); else the
//         directory of the loaded rocBLAS shared library, extended by the first
//         readable of ../../Tensile/library, library, ../rocblas/library and
//         ../Tensile/library, else rocblas/library.
//   base, static rocBLAS: ROCBLAS_TENSILE_LIBPATH if set; else
//         <lib>/rocblas/library if readable, where <lib> is rocBLAS's install
//         library directory (assumed /opt/rocm/lib); else
//         <exe dir>/rocblas/library, else <exe dir>/../../Tensile/library if
//         readable; else <lib>/rocblas/library.
//   path = base/<arch> if readable, else base;
//   then the first readable of TensileLibrary_lazy_<arch>.dat,
//   TensileLibrary_<arch>.dat and the combined TensileLibrary.dat.
//   Accept only a nonempty index with at least one usable code object for
//   the exact processor in the same directory. This checks installation,
//   not the contents of individual kernels.
// <arch> is the device's gcnArchName up to the first ':' (gfx1032 from
// "gfx1032", gfx90a from "gfx90a:sramecc+:xnack-").
//
// Every uncertain case answers "unavailable": callers then use their portable
// implementation, or refuse when vendor execution was explicitly requested. Only
// the MessagePack (.dat) library form is accepted; rocBLAS builds that use YAML
// libraries are treated as unavailable. Not implemented on Windows.

#include <string>

#if !defined(_WIN32)
#include <dirent.h>
#include <memory>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace GpuRuntime {
namespace rocblas_tensile {

struct Inputs {
    const char* envLibPath = nullptr;              // ROCBLAS_TENSILE_LIBPATH, or null if unset
    std::string sharedObject;                      // loaded rocBLAS shared library; empty if static
    std::string staticLibDir = "/opt/rocm/lib";    // static rocBLAS install library directory
    std::string executableDir;                     // directory of the executable, with trailing '/'
};

struct Lookup {
    bool available = false;
    std::string processor;  // e.g. "gfx1032"
    std::string library;    // the Tensile library file rocBLAS would load
    std::string reason;     // why the lookup answered "unavailable"
};

// "gfx1032" from "gfx1032" or "gfx1032:xnack-"; empty unless gfx[0-9a-f]+.
inline std::string processorName(const std::string& gcnArchName)
{
    const std::string base = gcnArchName.substr(0, gcnArchName.find(':'));
    if (base.size() < 4 || base.compare(0, 3, "gfx") != 0) {
        return {};
    }
    for (std::size_t i = 3; i < base.size(); ++i) {
        const char c = base[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
            return {};
        }
    }
    return base;
}

#if !defined(_WIN32)

inline bool readable(const std::string& path)
{
    return ::access(path.c_str(), R_OK) == 0;
}

inline bool nonEmptyRegularFile(const std::string& path)
{
    struct stat st {};
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0 && readable(path);
}

// POSIX dirname() semantics for the paths used here.
inline std::string directoryOf(const std::string& file)
{
    const std::size_t slash = file.rfind('/');
    if (slash == std::string::npos) {
        return ".";
    }
    if (slash == 0) {
        return "/";
    }
    return file.substr(0, slash);
}

inline std::string baseDirectory(const Inputs& in)
{
    if (in.envLibPath) {
        return in.envLibPath;
    }
    if (in.sharedObject.empty()) {
        const std::string installed = in.staticLibDir + "/rocblas/library";
        if (readable(installed)) {
            return installed;
        }
        // Like rocBLAS, an unknown executable directory leaves these relative.
        if (readable(in.executableDir + "rocblas/library")) {
            return in.executableDir + "rocblas/library";
        }
        if (readable(in.executableDir + "../../Tensile/library")) {
            return in.executableDir + "../../Tensile/library";
        }
        return installed;
    }
    const std::string base = directoryOf(in.sharedObject);
    for (const char* suffix : {"/../../Tensile/library", "/library", "/../rocblas/library",
                               "/../Tensile/library"}) {
        if (readable(base + suffix)) {
            return base + suffix;
        }
    }
    return base + "/rocblas/library";
}

inline bool matchingObject(const std::string& name, const std::string& processor,
                           const std::string& arch)
{
    const auto pos = name.rfind(processor);
    if (pos == std::string::npos || (pos && name[pos - 1] != '-' && name[pos - 1] != '_')) {
        return false;
    }
    const auto suffix = name.substr(pos + processor.size());
    if (suffix == ".co" || suffix == ".hsaco") return true;
    if (suffix == "-xnack+.hsaco") return arch.find(":xnack-") == std::string::npos;
    if (suffix == "-xnack-.hsaco") return arch.find(":xnack+") == std::string::npos;
    return false;
}

inline bool hasCodeObject(const std::string& path, const std::string& processor,
                          const std::string& arch)
{
    const auto closeDir = [](DIR* d) { ::closedir(d); };
    std::unique_ptr<DIR, decltype(closeDir)> directory(::opendir(path.c_str()), closeDir);
    if (!directory) return false;
    while (const auto* entry = ::readdir(directory.get())) {
        if (matchingObject(entry->d_name, processor, arch)) {
            const std::string file = path + "/" + entry->d_name;
            if (file.find("Experimental") == std::string::npos && nonEmptyRegularFile(file)) {
                return true;
            }
        }
    }
    return false;
}

inline Lookup findIn(const std::string& base, const std::string& gcnArchName)
{
    Lookup result;
    result.processor = processorName(gcnArchName);
    if (result.processor.empty()) {
        result.reason = "unrecognised GPU architecture name '" + gcnArchName + "'";
        return result;
    }
    const std::string& processor = result.processor;
    std::string path = base;
    if (path.empty()) {
        result.reason = "empty Tensile library directory";
        return result;
    }
    if (readable(path + "/" + processor)) {
        path += "/" + processor;
    }
    const std::string candidates[] = {
        path + "/TensileLibrary_lazy_" + processor + ".dat",
        path + "/TensileLibrary_" + processor + ".dat",
        path + "/TensileLibrary.dat",
    };
    for (std::size_t i = 0; i < 3; ++i) {
        const std::string& candidate = candidates[i];
        if (!readable(candidate)) {
            continue;
        }
        // rocBLAS commits to the first readable candidate.
        result.library = candidate;
        if (!nonEmptyRegularFile(candidate)) {
            result.reason = "Tensile library " + candidate + " is not a non-empty regular file";
            return result;
        }
        if (!hasCodeObject(path, processor, gcnArchName)) {
            result.reason = "Tensile library has no usable code objects for " + processor +
                            " in " + path;
            return result;
        }
        result.available = true;
        return result;
    }
    result.reason = "no Tensile library for " + processor + " in " + path;
    return result;
}

#else  // _WIN32

inline std::string baseDirectory(const Inputs&) { return {}; }

inline Lookup findIn(const std::string&, const std::string& gcnArchName)
{
    Lookup result;
    result.processor = processorName(gcnArchName);
    result.reason = "Tensile library lookup is not implemented on Windows";
    return result;
}

#endif

inline Lookup find(const Inputs& in, const std::string& arch)
{
    return findIn(baseDirectory(in), arch);
}

} // namespace rocblas_tensile
} // namespace GpuRuntime
