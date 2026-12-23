# Copyright 2026 The RLinf Authors.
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

"""Same-device CANN IPC storage for collocated synchronous OpenPI workers."""

import ctypes as ct


class AscendIPC:
    """Own a CANN allocation or a PID-authorized mapping, on the current NPU."""

    def __init__(self):
        self.rt = ct.CDLL("libascendcl.so")
        self.address = ct.c_void_p()
        self.key = ct.create_string_buffer(65)
        self.owned = False
        self.size = 0

    def _call(self, name: str, *args) -> None:
        rc = getattr(self.rt, name)(*args)
        if rc:
            raise RuntimeError(f"{name} failed with CANN code {rc}")

    def identity(self) -> tuple[int, int]:
        """Return physical device ID and host process ID, also in containers."""
        logical, physical, pid = ct.c_int(), ct.c_int(), ct.c_int()
        self._call("aclrtGetDevice", ct.byref(logical))
        self._call("aclrtGetPhyDevIdByLogicDevId", logical, ct.byref(physical))
        self._call("aclrtDeviceGetBareTgid", ct.byref(pid))
        return physical.value, pid.value

    def allocate(self, size: int, consumer: int) -> bytes:
        """Share a dedicated allocation with one allowed consumer."""
        self._call("aclrtMalloc", ct.byref(self.address), ct.c_size_t(size), 0)
        self.owned = True
        self.size = size
        try:
            self._call(
                "aclrtIpcMemGetExportKey",
                self.address,
                ct.c_size_t(size),
                self.key,
                ct.c_size_t(len(self.key)),
                ct.c_uint64(0),
            )
            self._call(
                "aclrtIpcMemSetImportPid",
                self.key,
                ct.byref(ct.c_int(consumer)),
                ct.c_size_t(1),
            )
        except Exception:
            self.close()
            raise
        return self.key.value

    def attach(self, key: bytes, size: int) -> None:
        """Import another worker's same-device allocation."""
        self.key.value = key
        self._call(
            "aclrtIpcMemImportByKey", ct.byref(self.address), self.key, ct.c_uint64(0)
        )
        self.size = size

    def copy(self, tensor_ptr: int, offset: int, size: int, stream: int) -> None:
        """Enqueue one bounded device-to-device copy on a caller-managed stream."""
        if offset < 0 or size <= 0 or offset + size > self.size:
            raise ValueError("IPC slice exceeds the allocation")
        local = ct.c_void_p(tensor_ptr)
        shared = ct.c_void_p(self.address.value + offset)
        dst, src = (shared, local) if self.owned else (local, shared)
        self._call(
            "aclrtMemcpyAsync",
            dst,
            ct.c_size_t(size),
            src,
            ct.c_size_t(size),
            3,
            ct.c_void_p(stream),
        )

    def close(self) -> None:
        """Release the consumer mapping before closing the producer allocation."""
        if not self.address.value:
            return
        if self.key.value:
            self._call("aclrtIpcMemClose", self.key)
        if self.owned:
            self._call("aclrtFree", self.address)
        self.address = ct.c_void_p()
        self.size = 0
