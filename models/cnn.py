import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F

def weights_init_he(m):
    if isinstance(m, nn.Conv1d):
        init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
        if m.bias is not None:
            init.constant_(m.bias, 0)
    elif isinstance(m, nn.Linear):
        init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
        if m.bias is not None:
            init.constant_(m.bias, 0)

class NIR_CNN(nn.Module):
    def __init__(self):
        super(NIR_CNN, self).__init__()
        self.conv1 = nn.Conv1d(1, 32, 5)
        self.conv2 = nn.Conv1d(32, 64, 5)
        self.conv3 = nn.Conv1d(64, 128, 5)
        self.relu = nn.LeakyReLU()
        self.adaptive_pool = nn.AdaptiveAvgPool1d(250)
        self.fc1 = nn.Linear(128 * 250, 512)
        self.fc2 = nn.Linear(512, 225)
        self.fc3 = nn.Linear(225, 1)

    def forward(self, x, vars=None, bn_training=True):
        if vars is None:
            x = self.relu(self.conv1(x))
            x = self.relu(self.conv2(x))
            x = self.relu(self.conv3(x))
            x = self.adaptive_pool(x)
            x = x.view(-1, 128 * 250)
            x = self.relu(self.fc1(x))
            x = self.relu(self.fc2(x))
            x = self.fc3(x)
        else:
            x = self.forward_weights(x, weights=vars)
        return x

    def forward_weights(self, x, weights):
        x = self.relu(F.conv1d(x, weights[0].view(32, 1, 5), bias=weights[1]))
        x = self.relu(F.conv1d(x, weights[2].view(64, 32, 5), bias=weights[3]))
        x = self.relu(F.conv1d(x, weights[4].view(128, 64, 5), bias=weights[5]))
        x = F.adaptive_avg_pool1d(x, 250)
        x = x.view(-1, 128 * 250)
        x = self.relu(F.linear(x, weights[6].view(512, 128 * 250), bias=weights[7]))
        x = self.relu(F.linear(x, weights[8].view(225, 512), bias=weights[9]))
        x = F.linear(x, weights[10].view(1, 225), bias=weights[11])
        return x



class ResidualBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, downsample=None):
        super(ResidualBlock1D, self).__init__()
        self.downsample = downsample
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding=kernel_size//2)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=kernel_size//2)
        self.bn2 = nn.BatchNorm1d(out_channels)

    def forward(self, x):
        identity = x

        if self.downsample is not None:
            identity = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += identity
        out = self.relu(out)

        return out

class ResNet1D(nn.Module):
    def __init__(self, block, layers, num_classes=1):
        super(ResNet1D, self).__init__()
        self.in_channels = 64
        self.conv1 = nn.Conv1d(1, 64, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.adaptive_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(512, num_classes)

        self.vars = nn.ParameterList()
        self.vars_bn = nn.ParameterList()

        # Initialize weights and batch norm parameters
        self._initialize_weights()

    def _make_layer(self, block, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv1d(self.in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm1d(out_channels),
            )

        layers = []
        layers.append(block(self.in_channels, out_channels, stride=stride, downsample=downsample))
        self.in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(block(out_channels, out_channels))

        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d) or isinstance(m, nn.ConvTranspose1d):
                # nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                # if m.bias is not None:
                #     nn.init.constant_(m.bias, 0)
                self.vars.append(m.weight)
                if m.bias is not None:
                    self.vars.append(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                # nn.init.constant_(m.weight, 1)
                # nn.init.constant_(m.bias, 0)
                self.vars.append(m.weight)
                self.vars.append(m.bias)
                running_mean = nn.Parameter(torch.zeros(m.num_features), requires_grad=False)
                running_var = nn.Parameter(torch.ones(m.num_features), requires_grad=False)
                self.vars_bn.extend([running_mean, running_var])
            elif isinstance(m, nn.Linear):
                # nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                # nn.init.constant_(m.bias, 0)
                self.vars.append(m.weight)
                self.vars.append(m.bias)

    def forward(self, x, vars=None, bn_training=True, embedding=False, embedding_before=False):
        if vars is None:
            vars = self.vars

        idx = 0
        bn_idx = 0

        x = F.conv1d(x, vars[idx], vars[idx+1], stride=2, padding=3)
        x = F.batch_norm(x, self.vars_bn[bn_idx], self.vars_bn[bn_idx+1], weight=vars[idx+2], bias=vars[idx+3], training=bn_training)
        x = self.relu(x)
        x = F.max_pool1d(x, kernel_size=3, stride=2, padding=1)
        idx += 4
        bn_idx += 2

        for layer in [self.layer1, self.layer2, self.layer3, self.layer4]:
            for block in layer:
                identity = x
                if block.downsample is not None:
                    identity = F.conv1d(x, vars[idx], vars[idx+1], stride=block.downsample[0].stride, padding=0)
                    identity = F.batch_norm(identity, self.vars_bn[bn_idx], self.vars_bn[bn_idx+1], weight=vars[idx+2], bias=vars[idx+3], training=bn_training)
                    idx += 4
                    bn_idx += 2

                out = F.conv1d(x, vars[idx], vars[idx+1], stride=block.conv1.stride, padding=1)
                out = F.batch_norm(out, self.vars_bn[bn_idx], self.vars_bn[bn_idx+1], weight=vars[idx+2], bias=vars[idx+3], training=bn_training)
                out = self.relu(out)
                idx += 4
                bn_idx += 2

                out = F.conv1d(out, vars[idx], vars[idx+1], stride=1, padding=1)
                out = F.batch_norm(out, self.vars_bn[bn_idx], self.vars_bn[bn_idx+1], weight=vars[idx+2], bias=vars[idx+3], training=bn_training)
                idx += 4
                bn_idx += 2

                out += identity
                out = self.relu(out)

                x = out

        if embedding_before:
            x = x.view(x.size(0), -1)
            return x
        x = F.adaptive_avg_pool1d(x, 1)
        x = x.view(x.size(0), -1)
        if embedding:
            return x
        x = F.linear(x, vars[idx], vars[idx+1])

        return x

    def zero_grad(self, vars=None):
        with torch.no_grad():
            if vars is None:
                for p in self.vars:
                    if p.grad is not None:
                        p.grad.zero_()
            else:
                for p in vars:
                    if p.grad is not None:
                        p.grad.zero_()

    def parameters(self):
        """
        Override this function since initial parameters will return with a generator.
        :return:
        """
        return self.vars
