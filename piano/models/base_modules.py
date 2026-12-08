import torch


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -grad_output, None

def grad_reverse(x):
    return GradReverse.apply(x)


class ModuleDevice:
    """
    Mixin for a torch module: a read-only device property, the device of the module's parameters, so the device is
    read from where the weights live and never stored apart from them. Move the module with module.to(device).
    """
    @property
    def device(self):
        """The device of the module's parameters (all on one device), e.g. torch.device('cuda', 0)."""
        return next(self.parameters()).device

    @device.setter
    def device(self, value):
        raise AttributeError("A model's device is the device of its weights: move it with model.to(device)")
