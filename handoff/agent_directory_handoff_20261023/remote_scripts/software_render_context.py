"""Use MuJoCo's working Mesa EGL context with robosuite's rendering interface.

Only rendering context creation changes. Physics, observations and assets remain
in their original libraries. The caller must set EGL_PLATFORM=surfaceless and
LIBGL_ALWAYS_SOFTWARE=1 before importing any OpenGL module.
"""
import os


def install_software_egl_context():
    if os.environ.get('MUJOCO_GL')!='egl' or os.environ.get('LIBGL_ALWAYS_SOFTWARE')!='1':
        raise ValueError('This bridge is only for explicitly selected software EGL')
    import mujoco
    import robosuite.utils.binding_utils as bindings

    class SoftwareEGLContext:
        def __init__(self,max_width,max_height,device_id=-1):
            self.context=mujoco.GLContext(max_width,max_height)

        def make_current(self):
            self.context.make_current()

        def free(self):
            if self.context is not None:
                self.context.free()
                self.context=None

    bindings.GLContext=SoftwareEGLContext
    return {'context':'mujoco.GLContext via robosuite interface','software_rendering':True,'physics_modified':False}
