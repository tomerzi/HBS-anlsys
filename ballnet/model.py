"""TrackNet-lite: a small U-Net that looks at 3 frames and draws a heatmap of the game ball.

Input  (B, 9, H, W): frames t-2, t, t+2 (BGR, 0..1) stacked on the channel axis. Seeing motion lets the network
                     tell the moving game ball from spare balls that stand still at the side of the pitch.
Output (B, 1, H, W): logits; sigmoid = probability that the game ball's centre is at that pixel.

Encoder: 4 levels (32-64-128-256 channels), each = 2 x (3x3 conv + BatchNorm + ReLU), then 2x2 max-pool.
Each level halves the image and doubles the channels, so deeper layers "see" a wider area (receptive field).
Decoder: upsample x2, concatenate the encoder level of the same size (skip connection: keeps fine detail,
the ball is only a few pixels), 2 convs.  H and W must be divisible by 8.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class TrackNetLite(nn.Module):
    def __init__(self, cin=9, ch=(32, 64, 128, 256)):
        super().__init__()
        self.e1, self.e2, self.e3, self.e4 = block(cin, ch[0]), block(ch[0], ch[1]), block(ch[1], ch[2]), block(ch[2], ch[3])
        self.d3, self.d2, self.d1 = block(ch[3] + ch[2], ch[2]), block(ch[2] + ch[1], ch[1]), block(ch[1] + ch[0], ch[0])
        self.head = nn.Conv2d(ch[0], 1, 1)
        nn.init.constant_(self.head.bias, -4.6)          # start near p=0.01: almost every pixel is "no ball"

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        e4 = self.e4(F.max_pool2d(e3, 2))
        up = lambda a, b: torch.cat([F.interpolate(a, size=b.shape[-2:], mode='bilinear', align_corners=False), b], 1)
        d3 = self.d3(up(e4, e3))
        d2 = self.d2(up(d3, e2))
        d1 = self.d1(up(d2, e1))
        return self.head(d1)


def focal_loss(logits, gt, alpha=2, beta=4):
    """CenterNet focal loss.  gt = Gaussian heatmap (1 at the ball centre, 0 far away, all 0 when there is no ball).
    Easy pixels (the grass, confidently 0) count almost nothing; the few pixels near the ball and the hard
    look-alikes (spare balls, heads, socks) carry the learning.  Normalised by the number of balls."""
    p = torch.sigmoid(logits.float()).clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    pos_l = -((1 - p) ** alpha) * torch.log(p) * pos
    neg_l = -((1 - gt) ** beta) * (p ** alpha) * torch.log(1 - p) * (1 - pos)
    return (pos_l.sum() + neg_l.sum()) / pos.sum().clamp(min=1)


def peak(logits):
    """Per image: (x, y, score) of the strongest heatmap pixel."""
    p = torch.sigmoid(logits[:, 0].float())
    b, h, w = p.shape
    s, i = p.view(b, -1).max(1)
    return torch.stack([(i % w).float(), (i // w).float(), s], 1)


if __name__ == '__main__':                               # quick check with random tensors (no video)
    m = TrackNetLite()
    print('parameters: %.2f M' % (sum(p.numel() for p in m.parameters()) / 1e6))
    x = torch.rand(2, 9, 96, 160); gt = torch.zeros(2, 1, 96, 160); gt[0, 0, 40, 70] = 1
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    for it in range(30):
        loss = focal_loss(m(x), gt); opt.zero_grad(); loss.backward(); opt.step()
        if it % 10 == 0 or it == 29:
            print(it, round(loss.item(), 4))
    print('peak of image 0:', peak(m(x))[0].tolist(), '(label at x=70, y=40)')
