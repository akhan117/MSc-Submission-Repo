###############################################################################################################
# The CNN-MLP BuildingHeightCNN model, as seen in the paper!
###############################################################################################################

import torch
import torch.nn as nn
import torch.nn.functional as F

class BuildingHeightCNN(nn.Module):
    def __init__(self, in_channels=2):
        super().__init__()
        # Convolutional layers
        self.conv1 = nn.Conv2d(in_channels, 16, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5, padding=2)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))

        # FC - +5 for the 5 features, have to change if the number of features changes
        self.fc1 = nn.Linear(1024 + 5, 256)
        # gives mean and variance, if the loss is NLL, otherwise just mean
        self.fc2 = nn.Linear(256, 2)

    def forward(self, mask_input, feat_vec):
        x = F.relu(self.conv1(mask_input))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = self.pool(x)
        x = torch.flatten(x, start_dim=1)

        x = torch.cat([x, feat_vec], dim=1)
        x = F.relu(self.fc1(x))

        mean_var = self.fc2(x)    
        mean = mean_var[:, 0] # mean
        logvar = mean_var[:, 1] # variance
        return mean, logvar
