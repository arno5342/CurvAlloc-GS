"""Train the standard, adjacent, or combined ray-depth experiment."""
import argparse
import inspect
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('distortion','convergence','combined'), default='combined')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--compact-decoder', action='store_true')
    parser.add_argument('--distortion-weight', type=float, default=1000.)
    parser.add_argument('--convergence-weight', type=float, default=7.)
    parser.add_argument('--distortion-start', type=int, default=3000)
    parser.add_argument('--convergence-start', type=int, default=10000)
    parser.add_argument('--recovery', choices=('rgb','error'), default='rgb')
    parser.add_argument('--check-entry', action='store_true', help='Validate generated trainer without loading data or CUDA')
    parser.add_argument('train_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error('seed must lie in [0, 2**32)')
    if min(args.distortion_start,args.convergence_start) < 0:
        parser.error('start steps must be nonnegative')
    import math
    if any(not math.isfinite(x) or x < 0 for x in (args.distortion_weight,args.convergence_weight)):
        parser.error('weights must be finite and nonnegative')
    if not args.check_entry and (not args.train_args or args.train_args[0] != '--'):
        parser.error('pass original training arguments after --')
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from depth.runtime import patch_trainer, expose_ray_channel, record_recovery
    source = root/'train.py'
    code = patch_trainer(source.read_text())
    compile(code,str(source),'exec')
    if args.check_entry:
        print('Trainer transformations verified:',args.mode)
        return
    extension=root/'depth/rasterizer'
    fused=root/'speedup/build/fused-ssim'
    if not any((extension/'diff_surfel_rasterization').glob('_C*.so')):
        parser.error('build the depth rasterizer with bash depth/build.sh')
    if not any(fused.glob('fused_ssim_cuda*.so')):
        parser.error('build fused SSIM first with bash speedup/build.sh')
    os.environ.update(DTU_RGB_BACKWARD='1', OCTREE2DGS_FUSED_SSIM='1',
                      DTU_ALPHA_FORWARD='1', DTU_ALPHA_BACKWARD='1',
                      DTU_PARTIAL_GRAD='4', DTU_ALPHA_FORWARD_COUNT='0',
                      DTU_RADIUS_OPACITY_BACKWARD='0', DTU_COLOR_ONLY_BACKWARD='0',
                      DTU_FORWARD_PROFILE_EVERY='0')
    os.environ.pop('DTU_CONVERGENCE_THRESHOLD',None)
    sys.path[:0]=[str(extension),str(fused)]
    import diff_surfel_rasterization as raster
    if not Path(raster._C.__file__).resolve().is_relative_to(extension):
        raise RuntimeError('Unexpected depth extension was imported')
    import gaussian_renderer
    from speedup.decoder import generate_compact_gaussians, generate_indexed_gaussians
    gaussian_renderer.generate_neural_gaussians = (generate_compact_gaussians if args.compact_decoder
                                                   else generate_indexed_gaussians)
    renderer=expose_ray_channel(inspect.getsource(gaussian_renderer.render))
    exec(compile(renderer,gaussian_renderer.__file__,'exec'),vars(gaussian_renderer))
    from speedup.train import configure_seed
    configure_seed(args.seed)
    sys.argv=[str(source),*args.train_args[1:]]
    namespace=dict(__name__='__main__', __file__=str(source), depth_mode=args.mode,
                   distortion_weight=args.distortion_weight, convergence_weight=args.convergence_weight,
                   distortion_start=args.distortion_start, convergence_start=args.convergence_start,
                   depth_recovery=args.recovery, record_depth_recovery=record_recovery)
    # Persist loss switches separately from the original argparse configuration.
    model_args=sys.argv
    for option in ('-m','--model_path'):
        if option in model_args:
            output=Path(model_args[model_args.index(option)+1]);output.mkdir(parents=True,exist_ok=True)
            (output/'depth_config.json').write_text(json.dumps(vars(args),indent=2))
            break
    exec(compile(code,str(source),'exec'),namespace)


if __name__ == '__main__':
    main()
