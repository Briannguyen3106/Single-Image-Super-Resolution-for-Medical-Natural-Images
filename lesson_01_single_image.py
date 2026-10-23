"""Learn one synthetic LR-HR pair. Requires only PyTorch."""
from pathlib import Path
import csv
import struct
import zlib

import torch
from torch import nn
from torch.nn import functional as F


def save_png(image, path):
    """Save a CHW RGB tensor without additional image libraries."""
    pixels = (image.detach().cpu().clamp(0, 1) * 255).round().to(torch.uint8)
    height, width = pixels.shape[1:]
    raw = pixels.permute(1, 2, 0).contiguous().numpy().tobytes()
    scanlines = b''.join(b'\x00' + raw[r * width * 3:(r + 1) * width * 3]
                         for r in range(height))

    def chunk(name, data):
        return (struct.pack('!I', len(data)) + name + data
                + struct.pack('!I', zlib.crc32(name + data) & 0xffffffff))

    path.write_bytes(b'\x89PNG\r\n\x1a\n'
                     + chunk(b'IHDR', struct.pack('!2I5B', width, height, 8, 2, 0, 0, 0))
                     + chunk(b'IDAT', zlib.compress(scanlines)) + chunk(b'IEND', b''))


def make_hr():
    # A controlled example: gradients, edges, a circle and stripes.
    axis = torch.linspace(0, 1, 128)
    yy, xx = torch.meshgrid(axis, axis, indexing='ij')
    image = torch.stack([0.15 + 0.6 * xx, 0.15 + 0.6 * yy,
                         torch.full_like(xx, 0.25)])
    image[:, 15:55, 12:60] = torch.tensor([0.9, 0.2, 0.1])[:, None, None]
    circle = (xx - 0.73).square() + (yy - 0.30).square() < 0.16 ** 2
    image[:, circle] = torch.tensor([0.1, 0.8, 0.95])[:, None]
    for col in range(15, 115, 8):
        image[:, 85:112, col:col + 3] = 0.95
    return image.unsqueeze(0)


def main():
    torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    output = Path(__file__).resolve().parent / 'outputs' / 'lesson_01'
    output.mkdir(parents=True, exist_ok=True)

    hr = make_hr().to(device)
    # The same full scene, reduced by 4 in each spatial dimension.
    lr = F.interpolate(hr, size=(32, 32), mode='bicubic',
                       align_corners=False, antialias=True).clamp(0, 1)
    bicubic = F.interpolate(lr, size=(128, 128), mode='bicubic',
                            align_corners=False).clamp(0, 1)

    model = nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(32, 32, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(32, 3 * 4 ** 2, 3, padding=1),
        nn.PixelShuffle(4),
    ).to(device)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    with torch.no_grad():
        before = model(lr).detach().clone()
        initial_loss = loss_fn(before, hr).item()
        baseline_loss = loss_fn(bicubic, hr).item()

    print('Device:', device)
    print('LR:', tuple(lr.shape), '| HR:', tuple(hr.shape))
    print(f'Before training MSE: {initial_loss:.8f}')
    print(f'Bicubic MSE: {baseline_loss:.8f}')
    history = []
    model.train()
    for step in range(1, 601):
        optimizer.zero_grad()
        sr = model(lr)
        loss = loss_fn(sr, hr)
        loss.backward()
        optimizer.step()
        history.append((step, loss.item()))
        if step == 1 or step % 100 == 0:
            print(f'Step {step:3d} | Training MSE: {loss.item():.8f}', flush=True)

    model.eval()
    with torch.no_grad():
        after = model(lr)
        final_loss = loss_fn(after, hr).item()
    print(f'After final update MSE: {final_loss:.8f}')
    print('This is training on ONE image, not an evaluation on unseen images.')

    panels = [('01_hr.png', hr), ('02_lr.png', lr),
              ('03_bicubic.png', bicubic), ('04_before.png', before),
              ('05_after.png', after)]
    for name, tensor in panels:
        save_png(tensor[0], output / name)
    # Left to right: HR, Bicubic, before training, after training.
    comparison = torch.cat([hr[0], bicubic[0], before[0], after[0]], dim=2)
    save_png(comparison, output / '06_comparison.png')
    with (output / 'loss.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['step', 'training_mse_before_update'])
        writer.writerows(history)
    print('Images and loss history saved to:', output)
    print('Comparison order: HR | Bicubic | Before | After')
    print('Image previews are clamped to [0,1]; model MSE uses unclamped predictions.')


if __name__ == '__main__':
    main()
