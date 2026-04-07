import torch
import torch.nn as nn

class BoneAgeNet(nn.Module):
    def __init__(self):
        super().__init__()

        def conv_block(in_f, out_f):
            return nn.Sequential(
                nn.Conv2d(in_f, out_f, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_f),
                nn.ReLU(),
                nn.MaxPool2d(2,2)
            )

        self.features = nn.Sequential(
            conv_block(1, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 256),
            conv_block(256, 512),
            conv_block(512, 1024)
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc_block = nn.Sequential(
            nn.Linear(1025, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, x, gender):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = torch.cat((x, gender), dim=1)

        x = self.fc_block(x)

        return x