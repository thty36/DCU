"""Reapply the native-Windows patches needed by hf-libero/robosuite.

Idempotent: safe to run any number of times. Patches:
  1. robosuite/utils/binding_utils.py -- tolerate missing bundled mujoco.dll
     (the pip `mujoco` package already loads the native library via `import mujoco`).
  2. robosuite/macros.py -- MUJOCO_GPU_RENDERING=False so MUJOCO_GL=glfw is not
     force-overridden to 'egl' (EGL does not exist on Windows).
  3. ~/.libero/config.yaml -- pre-created so `import libero` does not hit an
     interactive prompt.
  4. robosuite/utils/log_utils.py -- use the platform temporary directory for
     logging instead of the Linux-only /tmp path.
"""
import importlib.util
import os
import pathlib

spec = importlib.util.find_spec("robosuite")
robosuite_dir = os.path.dirname(spec.origin)


def patch_file(path: str, old: str, new: str, name: str) -> None:
    with open(path, encoding="utf-8") as f:
        src = f.read()
    if new in src:
        print(f"[ok] {name}: already patched")
        return
    if old not in src:
        raise RuntimeError(f"[fail] {name}: pattern not found in {path}")
    with open(path, "w", encoding="utf-8") as f:
        f.write(src.replace(old, new))
    print(f"[patched] {name}")


# 1. binding_utils: wrap the unconditional WinDLL load in try/except
patch_file(
    os.path.join(robosuite_dir, "utils", "binding_utils.py"),
    old=(
        "_SYSTEM = platform.system()\n"
        "if _SYSTEM == \"Windows\":\n"
        "    ctypes.WinDLL(os.path.join(os.path.dirname(__file__), \"mujoco.dll\"))"
    ),
    new=(
        "_SYSTEM = platform.system()\n"
        "if _SYSTEM == \"Windows\":\n"
        "    try:\n"
        "        ctypes.WinDLL(os.path.join(os.path.dirname(__file__), \"mujoco.dll\"))\n"
        "    except OSError:\n"
        "        # mujoco.dll already loaded into the process by `import mujoco` above\n"
        "        pass"
    ),
    name="robosuite binding_utils mujoco.dll",
)

# 2. macros: GPU rendering off -> keep MUJOCO_GL=glfw on Windows
patch_file(
    os.path.join(robosuite_dir, "macros.py"),
    old="MUJOCO_GPU_RENDERING = True",
    new="MUJOCO_GPU_RENDERING = False",
    name="robosuite macros MUJOCO_GPU_RENDERING",
)

# Keep debug logs in a writable, platform-appropriate temporary directory.
patch_file(
    os.path.join(robosuite_dir, "utils", "log_utils.py"),
    old="import logging\n",
    new="import logging\nimport os\nimport tempfile\n",
    name="robosuite logging imports",
)
patch_file(
    os.path.join(robosuite_dir, "utils", "log_utils.py"),
    old='logging.FileHandler("/tmp/robosuite.log")',
    new='logging.FileHandler(os.path.join(tempfile.gettempdir(), "robosuite.log"))',
    name="robosuite portable log path",
)

# 3. libero config to skip the interactive first-import prompt
spec = importlib.util.find_spec("libero")
pkg_root = os.path.dirname(spec.origin)
inner = os.path.join(pkg_root, "libero")
cfg_file = pathlib.Path.home() / ".libero" / "config.yaml"
if not cfg_file.exists():
    import yaml

    cfg_file.parent.mkdir(exist_ok=True)
    with open(cfg_file, "w") as f:
        yaml.dump(
            {
                "benchmark_root": inner,
                "bddl_files": os.path.join(inner, "bddl_files"),
                "init_states": os.path.join(inner, "init_files"),
                "datasets": os.path.join(pkg_root, "datasets"),
                "assets": os.path.join(inner, "assets"),
            },
            f,
        )
    print(f"[created] {cfg_file}")
else:
    print(f"[ok] {cfg_file} exists")

print("all patches applied")
