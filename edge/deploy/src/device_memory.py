#!/usr/bin/env python3
"""Device memory for the TensorRT runner, without a hard torch dependency.

Why this exists
---------------
The TensorRT engine writes to its output buffers from device code, so
those buffers have to live in DEVICE memory.  Pointing TensorRT at a
host numpy array is an illegal memory access on the GPU, and the
failure surfaces as a raw CUDA error rather than as a clear message.

The obvious fix is to allocate with PyTorch, and that is what the first
version did.  But **torch is not always available** on a deployment
target: the pack ships the ONNX models precisely so the device never
needs to run PyTorch, and the setup script for the device says so
explicitly.  Making torch a hard requirement would have broken the
deployment run - the very run the whole deployment exists for.

So the allocator is pluggable, and the backends are tried in this
order:

    1. **cuda-python** (``cuda.bindings.runtime``) - a pure-Python wheel
       that ships for aarch64, so it installs from PyPI with no
       compiler and no CUDA toolkit.
    2. **PyTorch** - used when it is already there (it is on the
       development box), because its caching allocator is well tested.
    3. **PyCUDA** - the classic option, if it happens to be installed.

Whichever is available provides the same three things:

    * ``alloc(nbytes) -> (device_ptr, host_view)``
    * ``to_device(host_array) -> device_ptr``
    * ``to_host(device_ptr, host_array) -> None``
    * ``synchronize() -> None``

and frees the device memory when the allocator is closed.

Usage::

    from device_memory import DeviceAllocator
    alloc = DeviceAllocator()
    ptr, view = alloc.alloc(1024 * 1024)
    ...
    alloc.close()
"""

from __future__ import annotations

import ctypes
import numpy as np


class AllocatorError(RuntimeError):
    """Raised when no usable device-memory backend is available."""


class _CudaPythonBackend:
    """Device memory through the ``cuda-python`` bindings.

    This is the backend that works everywhere: ``cuda-python`` is a
    pure-Python wheel with aarch64 support, so it needs no compiler and
    no local CUDA toolkit.
    """

    name = "cuda-python"

    def __init__(self):
        from cuda.bindings import runtime as rt

        self._rt = rt
        err, = rt.cudaSetDevice(0)
        if err != 0:
            raise AllocatorError(f"cudaSetDevice failed: {err}")
        self._ptrs = []

    def alloc(self, nbytes: int, shape=None, dtype=None):
        err, ptr = self._rt.cudaMalloc(nbytes)
        if err != 0:
            raise AllocatorError(f"cudaMalloc({nbytes}) failed: {err}")
        self._ptrs.append(ptr)
        return int(ptr), None

    def to_device(self, host: np.ndarray) -> int:
        host = np.ascontiguousarray(host)
        err, ptr = self._rt.cudaMalloc(host.nbytes)
        if err != 0:
            raise AllocatorError(f"cudaMalloc failed: {err}")
        self._ptrs.append(ptr)
        err, = self._rt.cudaMemcpy(ptr, host.ctypes.data, host.nbytes,
                                   self._rt.cudaMemcpyKind.cudaMemcpyHostToDevice)
        if err != 0:
            raise AllocatorError(f"cudaMemcpy H2D failed: {err}")
        return int(ptr)

    def to_host(self, ptr: int, host: np.ndarray) -> None:
        err, = self._rt.cudaMemcpy(host.ctypes.data, ptr, host.nbytes,
                                   self._rt.cudaMemcpyKind.cudaMemcpyDeviceToHost)
        if err != 0:
            raise AllocatorError(f"cudaMemcpy D2H failed: {err}")

    def to_device_into(self, ptr: int, host: np.ndarray, nbytes: int) -> int:
        """Copy into an EXISTING device buffer, allocating nothing.

        This is what keeps a long benchmark from leaking a device buffer
        per inference: the cuda-python binding has a direct
        ``cudaMemcpy`` into a given pointer, so the same buffer can be
        reused for every call.
        """
        host = np.ascontiguousarray(host)
        err, = self._rt.cudaMemcpy(ptr, host.ctypes.data, nbytes,
                                   self._rt.cudaMemcpyKind.cudaMemcpyHostToDevice)
        if err != 0:
            raise AllocatorError(f"cudaMemcpy H2D failed: {err}")
        return int(ptr)

    def synchronize(self) -> None:
        err, = self._rt.cudaDeviceSynchronize()
        if err != 0:
            raise AllocatorError(f"cudaDeviceSynchronize failed: {err}")

    def close(self) -> None:
        for ptr in self._ptrs:
            try:
                self._rt.cudaFree(ptr)
            except Exception:
                pass
        self._ptrs = []


class _TorchBackend:
    """Device memory through PyTorch's caching allocator.

    Used when torch is already available, which is the case on the
    development box.  A device without it does not need it - the
    cuda-python backend covers that case.
    """

    name = "torch"

    def __init__(self):
        import torch

        self._torch = torch
        if not torch.cuda.is_available():
            raise AllocatorError("no CUDA device")
        self._keepalive = []

    @staticmethod
    def _torch_dtype(np_dtype):
        """The torch dtype that matches a numpy dtype.

        Needed because ``torch.view()`` does not accept a numpy dtype:
        it raises ``TypeError: view() received an invalid combination of
        arguments - got (numpy.dtypes.Float32DType)``.

        It is a static method, so ``torch`` is NOT in scope inside it -
        the module is imported inside ``__init__`` and stored on the
        instance.  So the mapping is built from the torch module that
        the caller passes in, rather than from a name looked up here.
        """
        import numpy as _np

        d = _np.dtype(np_dtype)
        table = {
            "float32": "float32",
            "float16": "float16",
            "float64": "float64",
            "int32": "int32",
            "int64": "int64",
            "uint8": "uint8",
            "int8": "int8",
            "bool": "bool",
        }
        name = table.get(d.name)
        if name is None:
            raise AllocatorError(
                f"the torch backend cannot handle the dtype {d}")
        import torch as _torch
        return getattr(_torch, name)

    def alloc(self, nbytes: int, shape=None, dtype=None):
        # A tensor of the right size; the caller views it as the dtype
        # it needs.
        #
        # The tensor is KEPT ALIVE here.  It used to be returned to the
        # caller as the second element of the tuple and dropped by
        # ``DeviceAllocator.alloc`` (``ptr, _ = ...``) - and with no
        # reference left, Python's garbage collector freed the tensor,
        # and with it the device memory TensorRT was about to write
        # into.  The pointer stayed valid as a number, so nothing
        # complained; the engine wrote into freed device memory.  That
        # is a silent use-after-free, and it is worse than a crash
        # because the result looks like a normal (wrong) measurement.
        #
        # The dtype is also taken from the caller when it is given, so
        # that ``to_host`` copies the right bytes: a uint8 view of a
        # float32 buffer would otherwise be read back element-by-element
        # and every value would come out as 0..255 instead of a float.
        if shape is not None and dtype is not None:
            t = self._torch.empty(tuple(shape),
                                  dtype=self._torch_dtype(np.dtype(dtype)),
                                  device="cuda")
        else:
            t = self._torch.empty(nbytes, dtype=self._torch.uint8,
                                  device="cuda")
        self._keepalive.append(t)
        return t.data_ptr(), t

    def to_device(self, host: np.ndarray) -> int:
        host = np.ascontiguousarray(host)
        t = self._torch.from_numpy(host).to("cuda", non_blocking=False)
        # The tensor has to be kept alive until the copy is done, so
        # it is stashed on the object; the caller synchronises before it
        # frees anything.
        self._keepalive = getattr(self, "_keepalive", [])
        self._keepalive.append(t)
        return t.data_ptr()

    def to_host(self, ptr: int, host: np.ndarray) -> None:
        # The tensor that owns `ptr` is found by its data pointer.
        for t in getattr(self, "_keepalive", []):
            if t.data_ptr() == ptr:
                host[...] = t.cpu().numpy()
                return
        raise AllocatorError(f"no live tensor owns the device pointer {ptr}")

    def to_device_into(self, ptr: int, host: np.ndarray, nbytes: int) -> int:
        """Copy into an EXISTING device buffer, allocating nothing.

        The tensor that owns ``ptr`` is found by its data pointer, and
        the host array is copied INTO that tensor.

        The first version of this allocated a NEW tensor and returned
        the OLD pointer - so the copy went into a buffer that nothing
        read, and the reused buffer kept whatever it had before.  That
        is worse than the leak it replaced: it silently measured the
        wrong data.

        So when the pointer is not owned by any live tensor, this
        RAISES instead of quietly allocating something else.  A caller
        that ignores the return value would otherwise keep reading the
        stale buffer, and the measurement would look plausible while
        being wrong.
        """
        host = np.ascontiguousarray(host)
        for t in getattr(self, "_keepalive", []):
            if t.data_ptr() == ptr:
                # The kept tensor was created with the host array's
                # dtype and shape, so it can be copied into directly.
                # (When it was created as a byte tensor, it is viewed
                # as the host array's dtype first.)
                if t.dtype != self._torch_dtype(host.dtype) or \
                        tuple(t.shape) != tuple(host.shape):
                    t = t.view(self._torch_dtype(host.dtype)).reshape(
                        host.shape)
                dst = t
                dst.copy_(self._torch.from_numpy(host))
                return int(ptr)
        raise AllocatorError(
            f"no live tensor owns the device pointer {ptr}, so the copy "
            f"cannot be made into it")

    def synchronize(self) -> None:
        self._torch.cuda.synchronize()

    def close(self) -> None:
        self._keepalive = []


class _PyCudaBackend:
    """Device memory through PyCUDA, if it happens to be installed."""

    name = "pycuda"

    def __init__(self):
        import pycuda.driver as drv

        drv.init()
        self._drv = drv
        self._dev = drv.Device(0)
        self._ctx = self._dev.make_context()
        self._alloc = []

    def alloc(self, nbytes: int, shape=None, dtype=None):
        ptr = self._drv.mem_alloc(nbytes)
        self._alloc.append(ptr)
        return int(ptr), None

    def to_device(self, host: np.ndarray) -> int:
        host = np.ascontiguousarray(host)
        ptr = self._drv.mem_alloc(host.nbytes)
        self._alloc.append(ptr)
        self._drv.memcpy_htod(ptr, host)
        return int(ptr)

    def to_host(self, ptr: int, host: np.ndarray) -> None:
        self._drv.memcpy_dtoh(host, ptr)

    def to_device_into(self, ptr: int, host: np.ndarray, nbytes: int) -> int:
        """Copy into an EXISTING device buffer, allocating nothing."""
        host = np.ascontiguousarray(host)
        self._drv.memcpy_htod(ptr, host)
        return int(ptr)

    def synchronize(self) -> None:
        self._ctx.synchronize()

    def close(self) -> None:
        self._alloc = []
        try:
            self._ctx.pop()
        except Exception:
            pass


def _make_backend():
    """Return the first device-memory backend that works.

    The order is deliberate: cuda-python first, because it is the one
    that installs everywhere (including aarch64) with no
    compiler; torch second, because on the development box it is
    already there; PyCUDA last, because it needs a local CUDA toolkit
    to build.
    """
    errors = []
    for factory in (_CudaPythonBackend, _TorchBackend, _PyCudaBackend):
        try:
            return factory()
        except Exception as exc:
            errors.append(f"{factory.name}: {exc}")
    raise AllocatorError(
        "no device-memory backend is available.  Install one with:\n"
        "    pip install cuda-python\n"
        "Details:\n  " + "\n  ".join(errors))


class DeviceAllocator:
    """A thin wrapper over whichever device-memory backend is present."""

    def __init__(self):
        self._backend = _make_backend()
        # The device buffers, kept alive for the life of the runner.
        self._bufs = []

    @property
    def backend_name(self) -> str:
        return self._backend.name

    def alloc(self, shape, dtype) -> tuple[int, np.ndarray]:
        """Allocate a device buffer and a host view of the same shape.

        The host view is what the caller reads the result into; the
        device pointer is what TensorRT is given.

        The shape and dtype are passed down to the backend, because the
        torch backend needs them to create a tensor of the right dtype:
        a byte tensor viewed as float32 is fine for TensorRT, but it
        cannot be copied back out element by element.
        """
        dtype = np.dtype(dtype)
        shape = tuple(shape)
        nbytes = int(np.prod(shape)) * dtype.itemsize
        try:
            ptr, _ = self._backend.alloc(nbytes, shape=shape, dtype=dtype)
        except TypeError:
            # A backend that only accepts a byte count.
            ptr, _ = self._backend.alloc(nbytes)
        host = np.empty(shape, dtype=dtype)
        self._bufs.append((ptr, host))
        return ptr, host

    def to_device(self, host: np.ndarray) -> int:
        """Copy a host array to the device and return its pointer.

        Every call ALLOCATES a new device buffer.  Prefer
        ``to_device_into`` when the buffer can be reused - see the note
        there.
        """
        return self._backend.to_device(host)

    def to_device_into(self, ptr: int, host: np.ndarray,
                       nbytes: int | None = None) -> int:
        """Copy a host array into an EXISTING device buffer.

        This is the reusable-buffer form of :meth:`to_device`.  The
        backends that allocate on every call (``cuda-python`` and
        ``PyCUDA``) would otherwise leak a device buffer per call, and
        on a device where the GPU memory is shared with the system
        RAM - that exhausts memory during a long benchmark or accuracy
        pass.

        The backends that do not expose a "copy into this pointer"
        primitive fall back to the allocating form, which is correct
        but not leak-free.
        """
        if nbytes is None:
            nbytes = int(host.nbytes)
        copier = getattr(self._backend, "to_device_into", None)
        if copier is None:
            return self._backend.to_device(host)
        return copier(ptr, host, nbytes)

    def to_host(self, ptr: int, host: np.ndarray) -> None:
        """Copy a device buffer back into a host array."""
        self._backend.to_host(ptr, host)

    def synchronize(self) -> None:
        """Wait for the GPU to finish everything queued so far."""
        self._backend.synchronize()

    def close(self) -> None:
        self._backend.close()
        self._bufs = []


if __name__ == "__main__":  # a small self-test
    a = DeviceAllocator()
    print(f"backend: {a.backend_name}")
    x = np.arange(16, dtype=np.float32)
    p = a.to_device(x)
    back = np.empty_like(x)
    a.to_host(p, back)
    a.synchronize()
    assert np.array_equal(x, back), "the round trip changed the data"
    print("round trip OK")
    a.close()
