"""Tests déterministes sans corpus ni réseau."""
import unittest

import torch


class TestCPU(unittest.TestCase):
    def test_dot_product(self):
        x = torch.tensor([1., 2.], device="cpu", dtype=torch.float32)
        result = x @ x.new_tensor([3., 4.])
        self.assertEqual(result.device.type, "cpu")
        self.assertEqual(result.item(), 11.)

    def test_gradient(self):
        x = torch.tensor([1., 2.], device="cpu", requires_grad=True)
        x.square().sum().backward()
        torch.testing.assert_close(x.grad, x.new_tensor([2., 4.]))
