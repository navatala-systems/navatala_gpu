// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Navatala Systems (OPC) Pvt Ltd

// Exercise the lookup before GEMM without loading ROCm or opening a GPU.
// Synthetic nonempty files prove discovery only, not executable kernel validity.

#include "rocblas_tensile_lookup.h"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

#if defined(_WIN32)
int main()
{
    std::cout << "Tensile library lookup is not implemented on Windows; skipping\n";
    return 77;
}
#else

#include <cerrno>
#include <ftw.h>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace {

namespace rt = GpuRuntime::rocblas_tensile;

int checks = 0;
int failures = 0;

void check(bool ok, const std::string& what)
{
    ++checks;
    if (!ok) {
        ++failures;
        std::cerr << "FAIL " << what << '\n';
    }
}

void makeDirs(const std::string& path)
{
    for (std::size_t n = 1; n <= path.size(); ++n) {
        if (n != path.size() && path[n] != '/') continue;
        if (::mkdir(path.substr(0, n).c_str(), 0700) && errno != EEXIST)
            throw std::runtime_error("cannot create test directory");
    }
}

void touch(const std::string& file, bool populated = true)
{
    makeDirs(file.substr(0, file.rfind('/')));
    std::FILE* f = std::fopen(file.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot create fixture");
    const bool ok = !populated || std::fputc(1, f) != EOF;
    if (std::fclose(f) || !ok) throw std::runtime_error("cannot write fixture");
}

std::string prefix(const std::string& root, const std::string& name)
{
    const std::string lib = root + "/" + name + "/lib";
    makeDirs(lib);
    return lib;
}

void absent(const rt::Lookup& result, const std::string& label)
{
    check(!result.available && !result.reason.empty(), label);
}

void present(const rt::Lookup& result, const std::string& arch,
             const std::string& wanted, const std::string& label)
{
    check(result.available && result.processor == arch && result.library == wanted, label);
}

rt::Lookup lookupFor(const char* overridePath, const std::string& sharedObject,
                     const std::string& arch)
{
    rt::Inputs inputs;
    inputs.envLibPath = overridePath;
    inputs.sharedObject = sharedObject;
    return rt::find(inputs, arch);
}

void testProcessorName()
{
    check(rt::processorName("gfx1032") == "gfx1032", "plain processor");
    check(rt::processorName("gfx90a:sramecc+:xnack-") == "gfx90a", "feature suffix");
    check(rt::processorName("gfx942:xnack+") == "gfx942", "xnack suffix");
    for (const char* name : {"", "gfx", "GFX1030", "gfx10/30", "../gfx1030",
                              "gfx1030*", "gfx1030 ", "gfx103z", "sm_86"})
        check(rt::processorName(name).empty(), "invalid processor: " + std::string(name));
}

void testLookups(const std::string& root)
{
    const std::string lazy = "/TensileLibrary_lazy_gfx1030.dat";
    const std::string regular = "/TensileLibrary_gfx1030.dat";
    const std::string combined = "/TensileLibrary.dat";
    const std::string co = "/TensileLibrary_Type_HH_Contraction_l_Ailk_Bjlk_Cijk_Dijk_gfx1030.co";
    const std::string hsaco = "/Kernels.so-000-gfx1030.hsaco";
    {
        const auto lib = prefix(root, "rocm724");
        const auto so = lib + "/librocblas.so.5";
        const auto base = lib + "/rocblas/library";
        absent(lookupFor(nullptr, so, "gfx1030"), "missing directory");
        touch(base + co);
        touch(base + "/TensileLibrary_Type_HH_Contraction_l_Ailk_Bjlk_Cijk_Dijk_gfx1030.dat");
        touch(base + "/TensileLibrary_lazy_gfx1030.yaml");
        touch(base + "/TensileLibrary_lazy_gfx10300.dat");
        touch(base + "/TensileLibrary_gfx1032.dat");
        absent(lookupFor(nullptr, so, "gfx1030"), "no top-level .dat index");
        touch(base + regular);
        present(lookupFor(nullptr, so, "gfx1030"), "gfx1030", base + regular, "regular index and .co");
        touch(base + lazy);
        present(lookupFor(nullptr, so, "gfx1030"), "gfx1030", base + lazy, "lazy takes precedence");
        const auto unsupported = lookupFor(nullptr, so, "gfx1032");
        check(!unsupported.available && unsupported.reason.find("gfx1032") != std::string::npos,
              "unavailable architecture named in diagnostic");
        absent(lookupFor(nullptr, so, "gfx1030 "), "malformed target with available assets");
        absent(lookupFor(nullptr, so, "gfx103"), "short target is not gfx1030");
    }
    {
        const auto lib = prefix(root, "arch");
        const auto so = lib + "/librocblas.so";
        const auto base = lib + "/rocblas/library";
        const auto data = base + "/gfx942/TensileLibrary_lazy_gfx942.dat";
        touch(data);
        touch(base + "/Kernels.so-000-gfx942-xnack+.hsaco");
        absent(lookupFor(nullptr, so, "gfx942"), "do not combine different directories");
        touch(base + "/gfx942/Kernels.so-000-gfx942-xnack-.hsaco");
        present(lookupFor(nullptr, so, "gfx942:sramecc+:xnack-"), "gfx942", data,
                "arch subdirectory and -xnack-.hsaco");
        absent(lookupFor(nullptr, so, "gfx942:xnack+"), "incompatible XNACK code object");
        touch(base + "/TensileLibrary_gfx90a.dat");
        touch(base + "/TensileLibrary_Type_4xi8I_HPA_Contraction_l_Ailk_Bjlk_Cijk_Dijk_CU104_gfx90a-xnack+.hsaco");
        present(lookupFor(nullptr, so, "gfx90a:xnack+"), "gfx90a", base + "/TensileLibrary_gfx90a.dat",
                "hex processor and -xnack+.hsaco");
    }

    {
        rt::Inputs in;
        in.executableDir = root + "/static/bin/";
        in.staticLibDir = root + "/static/lib";
        touch(in.executableDir + "rocblas/library" + co);
        touch(in.executableDir + "rocblas/library" + lazy);
        check(rt::find(in, "gfx1030").available, "static executable lookup");
        const auto base = in.staticLibDir + "/rocblas/library";
        touch(base + co);
        absent(rt::find(in, "gfx1030"), "static install precedence");
        touch(base + regular);
        check(rt::find(in, "gfx1030").available, "static install lookup");
        touch(base + lazy, false);
        absent(rt::find(in, "gfx1030"), "no fallback past broken lazy index");
    }

    // Exercise every index form independently, including per-architecture
    // indexes where a missing object must not result in a false positive.
    for (const auto& data : {regular, lazy, combined}) {
        const auto base = prefix(root, "assets" + data);
        const auto lookup = [&] { return lookupFor(base.c_str(), "", "gfx1030"); };
        touch(base + data);
        absent(lookup(), data + " without code");
        for (const char* wrong : {"/Kernels.so-000-gfx1032.hsaco", "/TensileLibrary_gfx10300.co",
                                   "/TensileLibrary_gfx1030a.co", "/badgfx1030.co", "/x_gfx1030other.hsaco",
                                   "/x_gfx1030.hsaco.bak", "/x_gfx1030.notco", "/Experimental_gfx1030.co"}) {
            touch(base + wrong);
            absent(lookup(), data + " wrong token or suffix " + wrong);
        }
        makeDirs(base + co);
        absent(lookup(), data + " directory is not an object");
        touch(base + hsaco, false);
        absent(lookup(), data + " empty object");
        touch(base + hsaco);
        present(lookup(), "gfx1030", base + data, data + " valid .hsaco among invalid objects");

        const auto other = prefix(root, "indexes" + data);
        const auto otherLookup = [&] { return lookupFor(other.c_str(), "", "gfx1030"); };
        touch(other + co);
        makeDirs(other + data);
        absent(otherLookup(), data + " directory is not an index");
        if (::rmdir((other + data).c_str())) throw std::runtime_error("fixture rmdir failed");
        touch(other + data, false);
        absent(otherLookup(), data + " empty index");
        touch(other + data);
        present(otherLookup(), "gfx1030", other + data, data + " valid .co");
        if (::geteuid() != 0) {
            for (const auto& file : {other + data, other + co}) {
                if (::chmod(file.c_str(), 0)) throw std::runtime_error("chmod failed");
                absent(otherLookup(), "unreadable " + file);
                if (::chmod(file.c_str(), 0600)) throw std::runtime_error("restore failed");
            }
        }
    }
    {
        const auto lib = prefix(root, "override");
        const auto so = lib + "/librocblas.so.5";
        const auto base = lib + "/rocblas/library";
        touch(base + lazy);
        touch(base + co);
        const auto env = root + "/env";
        absent(lookupFor("", so, "gfx1030"), "empty explicit override cannot use defaults");
        absent(lookupFor(env.c_str(), so, "gfx1030"), "missing override shadows defaults");
        touch(env + combined);
        absent(lookupFor(env.c_str(), so, "gfx1030"), "override cannot borrow installed objects");
        touch(env + hsaco);
        present(lookupFor(env.c_str(), so, "gfx1030"), "gfx1030", env + combined, "override wins");
        makeDirs(lib + "/library");
        absent(lookupFor(nullptr, so, "gfx1030"), "lib/library shadows lib/rocblas/library");
        touch(lib + "/library" + regular);
        touch(lib + "/library" + co);
        present(lookupFor(nullptr, so, "gfx1030"), "gfx1030", lib + "/library" + regular,
                "first readable base wins");
    }
}

// Optional offline probe for the ROCm 7.2.4 rocBLAS package. No library is loaded.
void testPackage(const std::string& base)
{
    for (const char* name : {"gfx908", "gfx90a", "gfx942", "gfx950", "gfx1030",
                             "gfx1100", "gfx1101", "gfx1102", "gfx1150", "gfx1151",
                             "gfx1200", "gfx1201"}) {
        const std::string arch = name;
        present(lookupFor(base.c_str(), "", arch), arch,
                base + "/TensileLibrary_lazy_" + arch + ".dat", "packaged " + arch);
    }
    for (const char* name : {"gfx103", "gfx1032", "gfx940", "gfx120"})
        absent(lookupFor(base.c_str(), "", name), "absent packaged " + std::string(name));
}

} // namespace

int main(int argc, char** argv)
{
    if (argc > 2) return 2;
    const char* tmp = std::getenv("TMPDIR");
    std::string path = std::string(tmp && *tmp ? tmp : "/tmp") + "/navatala-tensile-XXXXXX";
    if (!::mkdtemp(&path[0])) return 2;
    try {
        testProcessorName();
        testLookups(path);
        if (argc == 2) testPackage(argv[1]);
    } catch (const std::exception& e) {
        std::cerr << "Fixture failure: " << e.what() << '\n';
        ++failures;
    }
    const auto removeEntry = [](const char* file, const struct stat*, int, struct FTW*) -> int {
        return std::remove(file);
    };
    if (::nftw(path.c_str(), removeEntry, 16, FTW_DEPTH | FTW_PHYS)) return 2;
    std::cout << "Tensile lookup: " << checks << " checks, " << failures << " failures"
              << (::geteuid() == 0 ? " (root skipped permission cases)" : "") << '\n';
    return failures == 0 ? 0 : 1;
}
#endif
