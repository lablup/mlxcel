# Copyright 2026 Lablup Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for scripts/package_linux_rocm_runtime.py (issue #3594).

Each case builds a synthetic ROCm SDK in a temporary directory, laid out
like TheRock's ``/opt/rocm/core-<version>``, so the suite needs no SDK or GPU.

Run with:
    python3 -m unittest tests/test_package_linux_rocm_runtime.py
"""

import contextlib
import importlib.util
import io
import os
import pathlib
import tarfile
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "package_linux_rocm_runtime.py"

_spec = importlib.util.spec_from_file_location("package_linux_rocm_runtime", SCRIPT)
pkg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pkg)


def touch(path: pathlib.Path, text: str = "x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def shared_object(lib_dir: pathlib.Path, pattern: str) -> None:
    """``<name>.so -> <name>.so.1 -> <name>.so.1.2`` for a ``<name>.so*`` pattern."""
    rel = pathlib.Path(pattern[: -len(".so*")] + ".so")
    directory = lib_dir / rel.parent
    name = rel.name
    touch(directory / f"{name}.1.2")
    os.symlink(f"{name}.1.2", directory / f"{name}.1")
    os.symlink(f"{name}.1", directory / name)


def make_sdk(root: pathlib.Path, arches=("gfx1151", "gfx1201")) -> pathlib.Path:
    touch(root / ".info" / "version", "10.1.0\n")
    lib = root / "lib"
    for pattern in pkg.RUNTIME_LIBRARIES:
        shared_object(lib, pattern)
    shared_object(lib, "libMIOpen.so*")  # not part of the closure
    touch(lib / "llvm" / "amdgcn" / "bitcode" / "ockl.bc")
    touch(lib / "llvm" / "lib" / "libLLVMCore.a")  # not shipped
    for arch in arches:
        for family in pkg.KPACK_FAMILIES:
            touch(root / ".kpack" / f"{family}_{arch}.kpack")
        touch(root / ".kpack" / f"miopen_lib_{arch}.kpack")
        touch(lib / "rocblas" / "library" / f"Kernels.so-000-{arch}.hsaco")
        touch(lib / "rocblas" / "library" / arch / f"TensileLibrary_{arch}.co")
        touch(lib / "hipblaslt" / "library" / arch / f"extop_{arch}.co")
    touch(lib / "rocblas" / "library" / "TensileManifest.txt")
    touch(root / "include" / "hip" / "hip_runtime.h")
    touch(root / "include" / "hip" / "amd_detail" / "amd_hip_runtime.h")
    touch(root / "include" / "rocblas" / "rocblas.h")  # not shipped
    for component in pkg.LICENSE_COMPONENTS:
        touch(root / "share" / "doc" / component / "LICENSE.md")
        touch(root / "share" / "doc" / component / "README.md")
    return root


def run_main(argv):
    err = io.StringIO()
    out = io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(out):
        code = pkg.main(argv)
    return code, out.getvalue(), err.getvalue()


class BuildPlanTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = pathlib.Path(self._tmp.name)
        self.sdk = make_sdk(self.tmp / "rocm")

    def tearDown(self):
        self._tmp.cleanup()

    def test_contents_keep_the_sdk_layout(self):
        got = pkg.build_plan(self.sdk, ["gfx1151"], []).dests()
        for name in ("libamdhip64.so", "libamdhip64.so.1", "libamdhip64.so.1.2"):
            self.assertIn(f"lib/{name}", got)
        self.assertIn("lib/libhiprtc-builtins.so.1.2", got)
        self.assertIn("lib/llvm/lib/libLLVM.so.1.2", got)
        self.assertIn("lib/rocm_sysdeps/lib/librocm_sysdeps_drm.so.1", got)
        self.assertIn("lib/llvm/amdgcn/bitcode/ockl.bc", got)
        self.assertNotIn("lib/llvm/lib/libLLVMCore.a", got)
        self.assertNotIn("lib/libMIOpen.so.1", got)
        self.assertIn(".kpack/blas_lib_gfx1151.kpack", got)
        self.assertIn(".kpack/fft_lib_gfx1151.kpack", got)
        self.assertNotIn(".kpack/miopen_lib_gfx1151.kpack", got)
        self.assertIn("include/hip/hip_runtime.h", got)
        self.assertIn("include/hip/amd_detail/amd_hip_runtime.h", got)
        self.assertNotIn("include/rocblas/rocblas.h", got)
        self.assertIn("licenses/rocblas/LICENSE.md", got)
        self.assertNotIn("licenses/rocblas/README.md", got)

    def add_rccl(self):
        for pattern in pkg.RCCL_LIBRARIES:
            shared_object(self.sdk / "lib", pattern)
        for component in ("rccl", "amd-smi-lib"):
            touch(self.sdk / "share/doc" / component / "LICENSE.txt")
        for arch in ("gfx1151", "gfx1201"):
            touch(self.sdk / ".kpack" / f"rccl_lib_{arch}.kpack")

    def test_iree_requires_unversioned_hip_library(self):
        self.add_rccl()
        hip = self.sdk / "lib/libamdhip64.so"
        hip.unlink()
        default = pkg.build_plan(self.sdk, ["gfx1151"], []).dests()
        self.assertIn("lib/libamdhip64.so.1", default)
        self.assertNotIn("lib/libamdhip64.so", default)
        with self.assertRaises(pkg.PackagingError) as caught:
            pkg.build_plan(self.sdk, ["gfx1151"], [], with_rccl=True)
        self.assertIn(str(hip), str(caught.exception))

    def test_rccl_is_opt_in_and_arch_filtered(self):
        self.add_rccl()
        self.assertNotIn("lib/librccl.so", pkg.build_plan(self.sdk, ["gfx1151"], []).dests())

        dest = self.tmp / "stage"
        code, _, err = run_main(["--rocm-path", str(self.sdk), "--arch", "gfx1151",
                                 "--with-rccl", "--stage-dir", str(dest)])
        self.assertEqual(code, 0, err)
        for name in ("librccl", "libamd_smi", "librocm-core"):
            self.assertEqual(os.readlink(dest / "lib" / f"{name}.so"), f"{name}.so.1")
            self.assertTrue((dest / "lib" / f"{name}.so.1").is_file())
        for dep in ("nl_3", "nl_genl_3", "mnl"):
            private_lib = dest / "lib/rocm_sysdeps/lib" / f"librocm_sysdeps_{dep}.so.1"
            self.assertTrue(private_lib.is_file())
        self.assertTrue((dest / ".kpack/rccl_lib_gfx1151.kpack").is_file())
        self.assertFalse((dest / ".kpack/rccl_lib_gfx1201.kpack").exists())
        (self.sdk / "lib/librccl.so").unlink()
        with self.assertRaises(pkg.PackagingError) as caught:
            pkg.build_plan(self.sdk, ["gfx1151"], [], with_rccl=True)
        self.assertIn(str(self.sdk / "lib" / "librccl.so"), str(caught.exception))
        (self.sdk / ".kpack/rccl_lib_gfx1151.kpack").unlink()
        with self.assertRaisesRegex(pkg.PackagingError, "rccl_lib_gfx1151"):
            pkg.build_plan(self.sdk, ["gfx1151"], [], with_rccl=True)

    def test_links_stay_links(self):
        plan = pkg.build_plan(self.sdk, ["gfx1151"], [])
        links = {dest: link for _, dest, link in plan.entries if link}
        self.assertEqual(links["lib/libamdhip64.so"], "libamdhip64.so.1")
        self.assertEqual(links["lib/libamdhip64.so.1"], "libamdhip64.so.1.2")
        self.assertNotIn("lib/libamdhip64.so.1.2", links)
        # Each destination appears once although two patterns reach it.
        dests = [dest for _, dest, _ in plan.entries]
        self.assertEqual(len(dests), len(set(dests)))

    def test_kernel_libraries_are_filtered_by_arch(self):
        got = pkg.build_plan(self.sdk, ["gfx1151"], []).dests()
        self.assertIn("lib/rocblas/library/Kernels.so-000-gfx1151.hsaco", got)
        self.assertIn("lib/rocblas/library/gfx1151/TensileLibrary_gfx1151.co", got)
        self.assertIn("lib/hipblaslt/library/gfx1151/extop_gfx1151.co", got)
        self.assertIn("lib/rocblas/library/TensileManifest.txt", got)
        self.assertFalse(any("gfx1201" in d for d in got), got)

    def test_several_arches(self):
        got = pkg.build_plan(self.sdk, ["gfx1151", "GFX1201"], []).dests()
        self.assertIn(".kpack/blas_lib_gfx1201.kpack", got)
        self.assertIn("lib/hipblaslt/library/gfx1201/extop_gfx1201.co", got)

    def test_missing_library_fails_and_names_it(self):
        for name in ("libhiprtc-builtins.so", "libhiprtc-builtins.so.1",
                     "libhiprtc-builtins.so.1.2"):
            (self.sdk / "lib" / name).unlink()
        with self.assertRaises(pkg.PackagingError) as cm:
            pkg.build_plan(self.sdk, ["gfx1151"], [])
        self.assertIn("libhiprtc-builtins.so*", str(cm.exception))

    def test_missing_headers_and_license_fail(self):
        (self.sdk / "include" / "hip" / "hip_runtime.h").unlink()
        (self.sdk / "share" / "doc" / "rocr" / "LICENSE.md").unlink()
        with self.assertRaises(pkg.PackagingError) as cm:
            pkg.build_plan(self.sdk, ["gfx1151"], [])
        self.assertIn("hip_runtime.h", str(cm.exception))
        self.assertIn("rocr", str(cm.exception))

    def test_dangling_link_fails(self):
        (self.sdk / "lib" / "libroctx64.so.1.2").unlink()
        with self.assertRaises(pkg.PackagingError) as cm:
            pkg.build_plan(self.sdk, ["gfx1151"], [])
        self.assertIn("dangling", str(cm.exception))

    def test_unknown_arch_fails(self):
        with self.assertRaises(pkg.PackagingError) as cm:
            pkg.build_plan(self.sdk, ["gfx1151", "gfx942"], [])
        msg = str(cm.exception)
        self.assertIn("gfx942", msg)
        self.assertIn(".kpack/blas_lib_gfx942.kpack", msg)
        self.assertIn("lib/rocblas/library/*gfx942*", msg)
        self.assertNotIn("gfx1151:", msg)

    def test_arch_with_partial_kernel_data_fails(self):
        (self.sdk / ".kpack" / "fft_lib_gfx1201.kpack").unlink()
        with self.assertRaises(pkg.PackagingError) as cm:
            pkg.build_plan(self.sdk, ["gfx1201"], [])
        self.assertIn(".kpack/fft_lib_gfx1201.kpack", str(cm.exception))

    def test_not_an_arch_fails(self):
        with self.assertRaises(pkg.PackagingError):
            pkg.build_plan(self.sdk, ["sm_90"], [])
        with self.assertRaises(pkg.PackagingError):
            pkg.build_plan(self.sdk, [], [])

    def test_add_binary(self):
        mlxcel = self.tmp / "target" / "mlxcel"
        server = self.tmp / "target" / "mlxcel-server"
        touch(mlxcel)
        touch(server)
        got = pkg.build_plan(self.sdk, ["gfx1151"], [mlxcel, server]).dests()
        self.assertIn("bin/mlxcel", got)
        self.assertIn("bin/mlxcel-server", got)
        with self.assertRaises(pkg.PackagingError):
            pkg.build_plan(self.sdk, ["gfx1151"], [self.tmp / "nope"])
        other = self.tmp / "other" / "mlxcel"
        touch(other)
        with self.assertRaises(pkg.PackagingError) as cm:
            pkg.build_plan(self.sdk, ["gfx1151"], [mlxcel, other])
        self.assertIn("bin/mlxcel", str(cm.exception))


class RootTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = pathlib.Path(self._tmp.name)
        self.sdk = make_sdk(self.tmp / "core-10.1")

    def tearDown(self):
        self._tmp.cleanup()

    def test_symlinked_rocm_resolves_to_the_real_root(self):
        # /opt/rocm on TheRock: links into core-<version>, no .kpack of its own.
        opt = self.tmp / "opt-rocm"
        opt.mkdir()
        for name in ("lib", "include", "share"):
            os.symlink(self.sdk / name, opt / name)
        self.assertEqual(pkg.sdk_root(opt), self.sdk.resolve())

    def test_not_an_sdk(self):
        with self.assertRaises(pkg.PackagingError):
            pkg.sdk_root(self.tmp / "empty")

    def test_version(self):
        self.assertEqual(pkg.rocm_version(self.sdk), "10.1.0")
        with self.assertRaises(pkg.PackagingError):
            pkg.checked_version("10.1/../x")


class MainTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = pathlib.Path(self._tmp.name)
        self.sdk = make_sdk(self.tmp / "rocm")

    def tearDown(self):
        self._tmp.cleanup()

    def test_archive_name_and_layout(self):
        mlxcel = self.tmp / "mlxcel"
        touch(mlxcel)
        out = self.tmp / "dist"
        code, stdout, _ = run_main(
            ["--rocm-path", str(self.sdk), "--arch", "gfx1151", "--out", str(out),
             "--add-binary", str(mlxcel)]
        )
        self.assertEqual(code, 0)
        archive = out / "mlxcel-rocm-runtime-10.1.0-linux-x86_64.tar.gz"
        self.assertTrue(archive.is_file())
        self.assertIn(str(archive), stdout)
        top = "mlxcel-rocm-runtime-10.1.0-linux-x86_64"
        with tarfile.open(archive) as tf:
            members = {m.name: m for m in tf.getmembers()}
        self.assertTrue(all(name.startswith(top + "/") for name in members))
        self.assertIn(f"{top}/bin/mlxcel", members)
        self.assertIn(f"{top}/.kpack/blas_lib_gfx1151.kpack", members)
        link = members[f"{top}/lib/libamdhip64.so.1"]
        self.assertTrue(link.issym())
        self.assertEqual(link.linkname, "libamdhip64.so.1.2")
        # The archive is not overwritten.
        code, _, err = run_main(
            ["--rocm-path", str(self.sdk), "--arch", "gfx1151", "--out", str(out)]
        )
        self.assertEqual(code, 1)
        self.assertIn("already exists", err)

    def test_rocm_version_override_names_the_archive(self):
        out = self.tmp / "dist"
        code, _, _ = run_main(
            ["--rocm-path", str(self.sdk), "--arch", "gfx1151", "--out", str(out),
             "--rocm-version", "10.1.0-rc1"]
        )
        self.assertEqual(code, 0)
        self.assertTrue(
            (out / "mlxcel-rocm-runtime-10.1.0-rc1-linux-x86_64.tar.gz").is_file()
        )

    def test_stage_dir_recreates_links(self):
        dest = self.tmp / "stage"
        code, _, _ = run_main(
            ["--rocm-path", str(self.sdk), "--arch", "gfx1151", "--stage-dir", str(dest)]
        )
        self.assertEqual(code, 0)
        self.assertTrue((dest / "lib" / "libamdhip64.so").is_symlink())
        self.assertEqual((dest / "lib" / "libamdhip64.so").read_text(), "x")
        self.assertTrue((dest / "lib" / "llvm" / "lib" / "libLLVM.so.1.2").is_file())
        code, _, err = run_main(
            ["--rocm-path", str(self.sdk), "--arch", "gfx1151", "--stage-dir", str(dest)]
        )
        self.assertEqual(code, 1)
        self.assertIn("not empty", err)

    def test_errors_exit_nonzero(self):
        code, _, err = run_main(
            ["--rocm-path", str(self.sdk), "--arch", "gfx9999", "--out", str(self.tmp)]
        )
        self.assertEqual(code, 1)
        self.assertIn("gfx9999", err)


if __name__ == "__main__":
    unittest.main()
