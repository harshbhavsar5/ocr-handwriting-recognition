import torch
import torch.nn as nn

class OCRModel(nn.Module):
    def __init__(self, num_classes):
        super(OCRModel, self).__init__()
        # CNN backbone
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d((2,1), (2,1))  # keep width
        )

        # BiLSTM
        self.lstm = nn.LSTM(256, 256, bidirectional=True, num_layers=2, batch_first=True)

        # Final linear layer
        self.fc = nn.Linear(512, num_classes+1)  # +1 for CTC blank

    def forward(self, x):
        # x: (B, 1, H, W)
        conv_out = self.cnn(x)  # (B, C, H', W')
        b, c, h, w = conv_out.size()
        assert h == 1, "Height should be 1 after CNN"
        conv_out = conv_out.squeeze(2)  # (B, C, W)

        conv_out = conv_out.permute(0, 2, 1)  # (B, W, C)
        lstm_out, _ = self.lstm(conv_out)     # (B, W, 512)
        out = self.fc(lstm_out)               # (B, W, num_classes+1)
        return out.log_softmax(2)