# Copyright 2025 The HuggingFace Team. All rights reserved.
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

"""Exact-size pinning for group offloading, tested on the CPU with the CUDA registration mocked."""

import gc
import unittest
from unittest import mock

import torch

from diffusers.hooks import group_offloading
from diffusers.hooks.group_offloading import _EXACT_PIN_ALIGNMENT, ModuleGroup, _pin_group_exactly


def _bytes_of(tensor):
    return tensor.detach().contiguous().reshape(-1).view(torch.uint8)


class _Registration:
    """Stands in for cudaHostRegister/cudaHostUnregister and records the calls."""

    def __init__(self, succeed=True):
        self.succeed = succeed
        self.registered = []
        self.unregistered = []

    def register(self, pointer, size):
        self.registered.append((pointer, size))
        return self.succeed

    def unregister(self, pointer):
        self.unregistered.append(pointer)

    def patch(self):
        return mock.patch.multiple(
            group_offloading, _register_host_memory=self.register, _unregister_host_memory=self.unregister
        )


def _sample_tensors():
    generator = torch.Generator().manual_seed(0)
    return [
        torch.randn(7, 3, generator=generator).to(torch.float16),
        torch.randn(5, generator=generator),
        torch.randn(2, 3, 4, generator=generator).to(torch.bfloat16),
        torch.tensor(3.5),
        torch.randint(0, 1000, (9,), generator=generator),
        torch.rand(6, generator=generator) > 0.5,
        torch.randn(4, 6, generator=generator).t(),  # not contiguous
        torch.empty(0),
    ]


class ExactPinningBufferTests(unittest.TestCase):
    def test_views_are_byte_identical_and_share_one_exact_buffer(self):
        tensors = _sample_tensors()
        registration = _Registration()
        with registration.patch():
            views = _pin_group_exactly(tensors)

            self.assertEqual(len(registration.registered), 1)
            pointer, size = registration.registered[0]
            expected_size = sum(
                -(-t.numel() * t.element_size() // _EXACT_PIN_ALIGNMENT) * _EXACT_PIN_ALIGNMENT for t in tensors
            )
            self.assertEqual(size, expected_size)

            for tensor, view in zip(tensors, views):
                self.assertEqual(view.dtype, tensor.dtype)
                self.assertEqual(view.shape, tensor.shape)
                self.assertEqual(view.device.type, "cpu")
                self.assertTrue(view.is_contiguous())
                self.assertTrue(torch.equal(_bytes_of(view), _bytes_of(tensor)))
                if view.numel():
                    offset = view.data_ptr() - pointer
                    self.assertEqual(offset % _EXACT_PIN_ALIGNMENT, 0)
                    self.assertLessEqual(offset + view.numel() * view.element_size(), size)

            # The registration lasts while any view is alive, and ends once with the last one.
            last = views[1]
            del views, view
            gc.collect()
            self.assertEqual(registration.unregistered, [])
            self.assertTrue(torch.equal(_bytes_of(last), _bytes_of(tensors[1])))
            del last
            gc.collect()
            self.assertEqual(registration.unregistered, [pointer])

    def test_failed_registration_returns_none(self):
        registration = _Registration(succeed=False)
        with registration.patch():
            self.assertIsNone(_pin_group_exactly(_sample_tensors()))
            gc.collect()
        self.assertEqual(len(registration.registered), 1)
        self.assertEqual(registration.unregistered, [])

    def test_only_empty_tensors_registers_nothing(self):
        registration = _Registration()
        with registration.patch():
            self.assertIsNone(_pin_group_exactly([torch.empty(0), torch.empty(0, 3)]))
        self.assertEqual(registration.registered, [])


def _module_group(model, exact_size_pinning, extra_parameter, extra_buffer):
    # ModuleGroup.__init__ needs an accelerator; set up only what the CPU-copy step reads.
    group = ModuleGroup.__new__(ModuleGroup)
    group.modules = [model]
    group.parameters = [extra_parameter]
    group.buffers = [extra_buffer]
    group.stream = object()
    group.low_cpu_mem_usage = False
    group.exact_size_pinning = exact_size_pinning
    group.onload_device = torch.device("cuda")
    return group


class ExactPinningModuleGroupTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = torch.nn.Sequential(
            torch.nn.Linear(13, 7), torch.nn.LayerNorm(7), torch.nn.BatchNorm1d(7), torch.nn.Linear(7, 3)
        ).to(torch.float16)
        self.extra_parameter = torch.nn.Parameter(torch.randn(11))
        self.extra_buffer = torch.arange(5)

    def _all_tensors(self):
        return list(self.model.parameters()) + list(self.model.buffers()) + [self.extra_parameter, self.extra_buffer]

    def test_group_is_pinned_as_one_buffer_with_identical_values(self):
        group = _module_group(self.model, True, self.extra_parameter, self.extra_buffer)
        registration = _Registration()
        with registration.patch(), mock.patch.object(torch.cuda, "is_available", return_value=True):
            with mock.patch.object(ModuleGroup, "_to_cpu", side_effect=AssertionError("per-tensor pinning used")):
                cpu_param_dict = group._init_cpu_param_dict()

            self.assertEqual(len(registration.registered), 1)
            pointer, size = registration.registered[0]
            self.assertEqual(set(cpu_param_dict), set(self._all_tensors()))
            for tensor, copy in cpu_param_dict.items():
                self.assertTrue(torch.equal(_bytes_of(copy), _bytes_of(tensor)))
                self.assertNotEqual(copy.data_ptr(), tensor.data_ptr())
                self.assertTrue(pointer <= copy.data_ptr() < pointer + size)
            del cpu_param_dict, tensor, copy
            gc.collect()
            self.assertEqual(registration.unregistered, [pointer])

    def test_failed_registration_falls_back_to_per_tensor_pinning(self):
        group = _module_group(self.model, True, self.extra_parameter, self.extra_buffer)
        registration = _Registration(succeed=False)
        pinned = []

        def fake_to_cpu(tensor, low_cpu_mem_usage):
            pinned.append(tensor)
            return tensor.data.clone()

        with registration.patch(), mock.patch.object(torch.cuda, "is_available", return_value=True):
            with mock.patch.object(ModuleGroup, "_to_cpu", side_effect=fake_to_cpu):
                cpu_param_dict = group._init_cpu_param_dict()
        self.assertEqual(set(cpu_param_dict), set(self._all_tensors()))
        self.assertEqual(len(pinned), len(self._all_tensors()))

    def test_off_by_default_keeps_per_tensor_pinning(self):
        self.assertFalse(group_offloading.GroupOffloadingConfig.__dataclass_fields__["exact_size_pinning"].default)
        group = _module_group(self.model, False, self.extra_parameter, self.extra_buffer)
        registration = _Registration()
        with registration.patch(), mock.patch.object(torch.cuda, "is_available", return_value=True):
            with mock.patch.object(ModuleGroup, "_to_cpu", side_effect=lambda t, low: t.data.clone()):
                group._init_cpu_param_dict()
        self.assertEqual(registration.registered, [])

    def test_not_used_without_cuda(self):
        group = _module_group(self.model, True, self.extra_parameter, self.extra_buffer)
        registration = _Registration()
        with registration.patch(), mock.patch.object(torch.cuda, "is_available", return_value=False):
            with mock.patch.object(ModuleGroup, "_to_cpu", side_effect=lambda t, low: t.data.clone()):
                group._init_cpu_param_dict()
        self.assertEqual(registration.registered, [])
