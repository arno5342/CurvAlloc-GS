"""Visualize a PCA NPZ alongside sibling renders/depth; requires numpy/Pillow."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def heatmap(values, valid):
    high = float(np.percentile(values[valid], 98)) if valid.any() else 1.
    high = max(high, 1e-12)
    t = np.clip(values / high, 0, 1)
    anchors = np.array([[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]])
    rgb = np.stack([np.interp(t, np.linspace(0,1,5), anchors[:,i]) for i in range(3)], -1).astype(np.uint8)
    rgb[~valid] = 0
    return Image.fromarray(rgb), high


def visualize(path, output):
    path, output = Path(path), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    data = np.load(path)
    n, valid = data['normals'], data['valid_mask']
    h, w = valid.shape
    base, stem = path.parent.parent, path.stem
    normal = ((n + 1) * 127.5).clip(0,255).astype(np.uint8)
    normal[~valid] = 0
    panels = []
    rgb_path = base / 'renders' / (stem + '.png')
    if rgb_path.exists():
        panels.append(('RGB render', Image.open(rgb_path).convert('RGB')))
    panels.append(('Camera normals | RGB = (n + 1) / 2', Image.fromarray(normal)))
    rms, rms_hi = heatmap(data['rms'], valid)
    curvature, curve_hi = heatmap(data['curvature'], valid)
    offsets, offset_hi = heatmap(np.abs(data['offsets']), valid)
    panels.extend([(f'RMS | 0 -> {rms_hi:.4g} scene units', rms),
                   (f'Non-planarity | 0 -> {curve_hi:.4g}', curvature),
                   (f'|Plane offset| | 0 -> {offset_hi:.4g} scene units', offsets),
                   (f'Valid pixels | {100*valid.mean():.2f}%', Image.fromarray((valid*255).astype(np.uint8)).convert('RGB'))])
    tw = 600
    th = round(tw*h/w)
    canvas = Image.new('RGB', (tw*2, (th+54)*3+72), '#f4f5f7')
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 18)
    except OSError:
        font = ImageFont.load_default()
    draw.text((16,12), f'Local PCA planes | {stem} | camera coordinates', font=font, fill='#20252e')
    draw.text((16,40), 'Scalar maps: dark purple = low, yellow = high (98th percentile cap); black = invalid', font=font, fill='#20252e')
    for index, (label, img) in enumerate(panels):
        x, y = (index%2)*tw, 72+(index//2)*(th+54)
        draw.text((x+12,y+12), label, font=font, fill='#20252e')
        canvas.paste(img.resize((tw,th), Image.Resampling.NEAREST), (x,y+54))
    canvas.save(output / (stem + '_overview.png'))
    Image.fromarray(normal).save(output / (stem + '_normals.png'))
    depth = np.load(base / 'depth' / (stem + '.npy'))
    fx, fy, cx, cy = data['intrinsics']
    step = max(1, int(np.ceil(np.sqrt(h*w/2200))))
    y, x = np.mgrid[0:h:step, 0:w:step]
    y, x = y.ravel(), x.ravel()
    keep = valid[y,x] & np.isfinite(depth[y,x]) & (depth[y,x] > 0)
    y, x = y[keep], x[keep]
    z = depth[y,x]
    p = np.stack(((x-cx)*z/fx, (y-cy)*z/fy, z), -1)
    normals = n[y,x]
    # Put the displayed patch center exactly on its fitted plane.
    residual = (p*normals).sum(axis=1) + data['offsets'][y,x]
    p -= residual[:,None]*normals
    radius = z/min(fx,fy)*2  # radius of the default 5x5 neighborhood
    patches = np.column_stack((p,normals,radius,data['rms'][y,x]))
    payload = dict(patches=np.round(patches,6).tolist(), scene=path.parts[-6] if len(path.parts)>6 else '',
                   frame=stem, valid_fraction=float(valid.mean()), rms98=rms_hi,
                   extent=np.percentile(p,[2,98],axis=0).tolist() if len(p) else [[0,0,0],[1,1,1]])
    (output / (stem + '_patches.json')).write_text(json.dumps(payload), encoding='utf-8')
    print(json.dumps(dict(frame=stem, shape=[h,w], valid_pixels=int(valid.sum()),
                         total_pixels=int(valid.size), displayed_patches=len(p), rms98=rms_hi)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('planes', help='Path to planes/00000.npz')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    visualize(args.planes, args.output)
