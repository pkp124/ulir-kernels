"""Lit configuration for KernelSmith tests."""

import os

import lit.formats
import lit.util

config.name = "KernelSmith"
# Use lit's own shell. Lit 23 refuses the external one.
config.test_format = lit.formats.ShTest(execute_external=False)
config.suffixes = [".mlir"]
config.test_source_root = os.path.dirname(__file__)

# Get paths from site config or environment
tools_dir = getattr(config, "ks_tools_dir", None)
if not tools_dir:
    build_dir = os.environ.get(
        "KS_BUILD_DIR", os.path.join(os.path.dirname(__file__), "..", "..", "build")
    )
    tools_dir = os.path.join(build_dir, "bin")

config.test_exec_root = os.path.join(tools_dir, "..", "test")

# Tool substitutions
config.substitutions.append(("%ks-opt", os.path.join(tools_dir, "ks-opt")))

# Find FileCheck
llvm_tools = getattr(config, "llvm_tools_dir", "/usr/lib/llvm-21/bin")
filecheck = lit.util.which("FileCheck")
if not filecheck:
    filecheck = os.path.join(llvm_tools, "FileCheck")
config.substitutions.append(("%FileCheck", filecheck))
config.substitutions.append(("%mlir-translate", os.path.join(llvm_tools, "mlir-translate")))

# Add tools to PATH
path = config.environment.get("PATH", "")
config.environment["PATH"] = os.pathsep.join([tools_dir, path])
