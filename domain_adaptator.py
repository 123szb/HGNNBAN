import torch.nn as nn
from torch.autograd import Function
import torch


class ReverseLayerF(Function):
    """The gradient reversal layer (GRL)

    This is defined in the DANN paper http://jmlr.org/papers/volume17/15-239/15-239.pdf

    Forward pass: identity transformation.
    Backward propagation: flip the sign of the gradient.

    From https://github.com/criteo-research/pytorch-ada/blob/master/adalib/ada/models/layers.py
    """

    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha

        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.alpha
        return output, None


class Discriminator(nn.Module):
    def __init__(self, input_size=128, n_class=2, bigger_discrim=True):
        super(Discriminator, self).__init__()
        output_size = 512 if bigger_discrim else 256
        self.bigger_discrim = bigger_discrim
        self.n_class = n_class

        # Use spectral normalization in place of batch normalization to stabilize adversarial training.
        self.fc1 = nn.utils.spectral_norm(nn.Linear(input_size, output_size))
        self.relu1 = nn.LeakyReLU(0.2)
        self.dropout1 = nn.Dropout(0.1)

        self.fc2 = nn.utils.spectral_norm(nn.Linear(output_size, output_size // 2))
        self.relu2 = nn.LeakyReLU(0.2)
        self.dropout2 = nn.Dropout(0.1)

        self.fc3 = nn.utils.spectral_norm(nn.Linear(output_size // 2, output_size // 4))
        self.relu3 = nn.LeakyReLU(0.2)
        self.dropout3 = nn.Dropout(0.1)

        self.fc4 = nn.utils.spectral_norm(nn.Linear(output_size // 4, n_class))

    def forward(self, x):
        x = self.dropout1(self.relu1(self.fc1(x)))
        x = self.dropout2(self.relu2(self.fc2(x)))
        x = self.dropout3(self.relu3(self.fc3(x)))
        x = self.fc4(x)
        return x


def calc_gradient_penalty(discriminator, features_src, features_tgt, device):

    batch_size = features_src.size(0)
    alpha = torch.rand(batch_size, 1).to(device)
    alpha = alpha.expand_as(features_src)

    interpolated = alpha * features_src + (1 - alpha) * features_tgt
    interpolated.requires_grad_(True)

    output = discriminator(interpolated)

    grad_outputs = torch.ones(output.size()).to(device)
    gradients = torch.autograd.grad(
        outputs=output,
        inputs=interpolated,
        grad_outputs=grad_outputs,
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]

    gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
    return gradient_penalty
