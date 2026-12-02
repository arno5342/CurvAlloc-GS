"""Four full fresh Playroom runs using the project's geometry launch settings."""
import argparse
import csv
from datetime import datetime
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import runpy
import shutil
import socket
import subprocess
import sys
import tarfile
import time
import traceback

PROJECT = Path(__file__).resolve().parents[1]
HOME = PROJECT.parent
ROOT = PROJECT / "output/playroom_geometry4_20261030"
CODE = ROOT / "code_snapshot"
PYTHON = HOME / "miniconda3/envs/CurvAlloc_GS/bin/python"
SOURCE = HOME / "dataset/deepblender/Playroom"
GPUS = [0, 3, 4, 5]
CAP = False
CAP_STOP = 0
BACKEND = 'native'
QUALITY = False
CLCA = False
DNGC = False
SOURCE_REF = None
TRAIN_ARGS = []


def now():
    return datetime.now().astimezone().isoformat()


def save(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def hashes():
    return {str(p.relative_to(CODE)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in CODE.rglob("*.py") if "__pycache__" not in p.parts}


def git(*args):
    return subprocess.check_output(['git', *args], cwd=PROJECT)


def source_records(directory):
    records = {}
    for path in directory.rglob('*'):
        if path.is_symlink():
            raise RuntimeError('Unexpected symlink in experiment source: ' + str(path))
        if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc':
            content = path.read_bytes()
            records[str(path.relative_to(directory))] = dict(
                sha256=hashlib.sha256(content).hexdigest(), bytes=len(content),
                mode='100755' if path.stat().st_mode & 0o100 else '100644')
    return records


def source_archive(commit, paths):
    stream = io.BytesIO(git('archive', '--format=tar', commit, '--', *paths))
    archive = tarfile.open(fileobj=stream)
    for member in archive.getmembers():
        if (Path(member.name).is_absolute() or '..' in Path(member.name).parts
                or not (member.isfile() or member.isdir())):
            archive.close()
            raise RuntimeError('Unsupported entry in Git source archive')
    return archive


def prepare_code():
    if SOURCE_REF is None and git('status', '--porcelain', '--untracked-files=all').strip():
        raise RuntimeError('Commit source changes before starting an experiment')
    commit = git('rev-parse', (SOURCE_REF or 'HEAD') + '^{commit}').decode().strip()
    paths = ['train.py', 'render.py', 'metrics.py', '.gitignore', 'LICENSE.md',
             'environment.yml', 'GEOMETRY_ADAPTIVE.md', 'arguments', 'scene',
             'utils', 'gaussian_renderer', 'lpipsPyTorch', 'tests', 'scripts']
    if CAP or BACKEND == 'urban':
        paths += ['CAP_INTEGRATION.txt', 'submodules/gsplat-urbangs']
    if CLCA or DNGC:
        paths += ['HICO_INTEGRATION.txt']
    if DNGC:
        paths += ['submodules/hico-rasterization']
    ref = 'refs/tags/experiments/' + ROOT.name
    git('check-ref-format', ref)
    existing = git('for-each-ref', '--format=%(objectname)', ref).decode().strip()
    if existing:
        if git('rev-parse', ref + '^{commit}').decode().strip() != commit:
            raise RuntimeError('Experiment tag already points to different code')
    else:
        git('update-ref', ref, commit, '0' * len(commit))
    metadata = ROOT / 'code_git.json'
    if metadata.exists() and json.loads(metadata.read_text())['commit'] != commit:
        raise RuntimeError('Output directory belongs to a different source version')
    if CODE.is_symlink():
        raise RuntimeError('Experiment code directory must not be a symlink')
    with source_archive(commit, paths) as archive:
        records = {m.name: dict(sha256=hashlib.sha256(archive.extractfile(m).read()).hexdigest(),
                               bytes=m.size, mode='100755' if m.mode & 0o100 else '100644')
                   for m in archive.getmembers() if m.isfile()}
        if CODE.exists():
            if source_records(CODE) != records:
                raise RuntimeError('Existing experiment source does not match Git')
        else:
            CODE.mkdir()
            archive.extractall(CODE)
    save(metadata, dict(format=1, repository=str(PROJECT), commit=commit, ref=ref,
                        snapshot_paths=paths, files=records, snapshot_directory='code_snapshot',
                        verified=True, snapshot_removed=False))


def release_code():
    record = json.loads((ROOT / 'code_git.json').read_text())
    if CODE.is_symlink() or CODE.resolve() != (ROOT / 'code_snapshot').resolve():
        raise RuntimeError('Refusing to remove an unexpected source directory')
    if git('rev-parse', record['ref'] + '^{commit}').decode().strip() != record['commit']:
        raise RuntimeError('Git version tag changed; keeping source copy')
    expected = {name: {k: value[k] for k in ('sha256', 'bytes', 'mode')}
                for name, value in record['files'].items()}
    if source_records(CODE) != expected:
        raise RuntimeError('Experiment source changed; keeping source copy')
    with source_archive(record['commit'], record['snapshot_paths']) as archive:
        recovered = {m.name: dict(sha256=hashlib.sha256(archive.extractfile(m).read()).hexdigest(),
                                 bytes=m.size, mode='100755' if m.mode & 0o100 else '100644')
                     for m in archive.getmembers() if m.isfile()}
    if recovered != expected:
        raise RuntimeError('Git recovery verification failed; keeping source copy')
    shutil.rmtree(CODE)
    record.update(snapshot_removed=True, verified=True)
    save(ROOT / 'code_git.json', record)


def environment(gpu):
    return dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", WANDB_MODE="disabled",
        PYTHONUNBUFFERED="1", PYTHONPATH=str(CODE), CUDA_HOME="/usr/local/cuda-12.8")


def command(label, iterations=40000):
    port = 43000 + sum(map(ord, label)) + (os.getpid() % 10000)
    return [str(PYTHON), "train.py", "--eval", "-s", str(SOURCE), "-m", str(ROOT / label),
        "--gpu", "-1", "--port", str(port), "--iterations", str(iterations),
        "-r", "-1", "--ratio", "1", "--appearance_dim", "0", "--fork", "2",
        "--base_layer", "12", "--visible_threshold", "0.9", "--dist2level", "round",
        "--update_ratio", "0.2", "--progressive", "--levels", "-1", "--init_level", "-1",
        "--dist_ratio", "0.999", "--extra_ratio", "0.25", "--extra_up", "0.01",
        "--geometry_adaptive", "--geometry_warmup", "1000", "--geometry_interval", "500",
        "--geometry_views", "4", "--geometry_max_anchors", "16384", "--geometry_chunk", "256",
        "--raster_backend", BACKEND] + (["--cap"] if CAP else []) + (["--cap_stop", str(CAP_STOP)] if CAP_STOP else []) + (['--cap_quality'] if QUALITY else []) + (['--clca'] if CLCA else []) + (['--dngc'] if DNGC else []) + TRAIN_ARGS


def prepare():
    if (ROOT / 'FINISHED.json').exists():
        raise RuntimeError('Completed experiment exists; choose a new --output-root')
    ROOT.mkdir(parents=True, exist_ok=True)
    prepare_code()
    if SOURCE_REF is None:
        for relative, digest in hashes().items():
            assert hashlib.sha256((PROJECT / relative).read_bytes()).hexdigest() == digest, relative
    assert (SOURCE / "images").is_dir() and (SOURCE / "sparse/0").is_dir()
    path = ROOT / "provenance.json"
    if not path.exists():
        save(path, dict(prepared=now(), project=str(PROJECT), code=str(CODE), source=str(SOURCE),
            source_hashes=hashes(), source_commit=json.loads((ROOT/'code_git.json').read_text())['commit'],
            source_worktree_diff=subprocess.check_output(["git", "diff"], cwd=PROJECT, text=True),
            GPUs=GPUS, runs=4, iterations=40000, seed=0, lambda_dssim=.20,
            progressive=True, geometry_adaptive=True, growth_cap=None, final_capacity_target=None,
            cap=CAP, cap_stop=CAP_STOP, cap_quality=QUALITY, raster_backend=BACKEND, clca=CLCA,
            dngc=DNGC, dngc_source='a9f30393e977e14a5d9ceda13cea0687ce862271' if DNGC else None,
            extra_training_args=TRAIN_ARGS,
            settings="single_train_geo.sh geometry arguments, plus requested CAP/cap_stop; paths, port and GPU scheduling recorded per run",
            scope="New geometry-adaptive Octree code, not old ACDGS+Octree capped v1",
            caveat="Seed0 repeats retain CUDA nondeterminism; source kernels newly compiled for torch2.10 CUDA12.8"))
    else:
        assert json.loads(path.read_text())["source_hashes"] == hashes()
        assert json.loads(path.read_text()).get("cap", False) == CAP
        assert json.loads(path.read_text()).get("cap_stop", 0) == CAP_STOP
        assert json.loads(path.read_text())["raster_backend"] == BACKEND
        assert json.loads(path.read_text()).get('cap_quality', False) == QUALITY
        assert json.loads(path.read_text()).get('clca', False) == CLCA
        assert json.loads(path.read_text()).get('dngc', False) == DNGC
        assert json.loads(path.read_text()).get('extra_training_args', []) == TRAIN_ARGS
        assert json.loads(path.read_text())["GPUs"] == GPUS
    environment_record = ROOT / "environment.json"
    if not environment_record.exists():
        save(environment_record, dict(python=sys.version, executable=str(PYTHON),
            packages={name: importlib.metadata.version(name) for name in
                ["torch", "torchvision", "torch-scatter", "numpy", "lpips", "tensorboard", "diff-gaussian-rasterization", "simple-knn"] + (["gsplat"] if BACKEND == 'urban' else []) + (['hico-diff-gaussian-rasterization'] if DNGC else [])},
            nvcc=subprocess.check_output(["/usr/local/cuda-12.8/bin/nvcc", "--version"], text=True),
            pip_freeze=subprocess.check_output([str(PYTHON), "-m", "pip", "freeze"], text=True)))
    if BACKEND == 'urban':
        import gsplat
        import inspect
        assert 'gs_masks' in inspect.signature(gsplat.rasterization).parameters
        from gsplat import csrc
        dependency = ROOT / "cap_dependency.json"
        record = dict(source_commit="19a51d7875e22653043472ab5adf36c1910f1bf5",
            binary=str(csrc.__file__), binary_sha256=hashlib.sha256(Path(csrc.__file__).read_bytes()).hexdigest(),
            files={str(p.relative_to(CODE)): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in (CODE / "submodules/gsplat-urbangs").rglob("*") if p.is_file()})
        if dependency.exists():
            assert json.loads(dependency.read_text()) == record
        else:
            save(dependency, record)
    if DNGC:
        from hico_diff_gaussian_rasterization import _C
        dependency = ROOT / 'hico_dependency.json'
        record = dict(source_commit='a9f30393e977e14a5d9ceda13cea0687ce862271',
            binary=str(_C.__file__), binary_sha256=hashlib.sha256(Path(_C.__file__).read_bytes()).hexdigest(),
            files={str(p.relative_to(CODE)): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in (CODE/'submodules/hico-rasterization').rglob('*') if p.is_file()})
        if dependency.exists():
            assert json.loads(dependency.read_text()) == record
        else:
            save(dependency, record)
    if '--geometry_flat' in TRAIN_ARGS:
        from diff_gaussian_rasterization_structgs import _C
        record = dict(source_commit='029814fb5ed773e4a794cec5115951a64f610ab8',
            binary=str(_C.__file__), binary_sha256=hashlib.sha256(Path(_C.__file__).read_bytes()).hexdigest(),
            purpose='Training-only exact SADGS raster statistics; Urban RGB unchanged')
        dependency = ROOT / 'sad_dependency.json'
        if dependency.exists():
            assert json.loads(dependency.read_text()) == record
        else:
            save(dependency, record)


def audit(label, iteration):
    import numpy as np
    import torch
    from plyfile import PlyData
    out = ROOT / label
    metrics = json.loads((out / "results.json").read_text())[f"ours_{iteration}"]
    for k in ["PSNR", "SSIM", "LPIPS"]:
        assert math.isfinite(metrics[k]), (label, k)
    p = out / f"point_cloud/iteration_{iteration}/point_cloud.ply"
    v = PlyData.read(p)["vertex"].data
    assert len(v) > 0 and not any("dog" in name.lower() or "mask" in name.lower() for name in v.dtype.names)
    for name in v.dtype.names:
        assert np.isfinite(v[name]).all(), name
    directory = p.parent
    networks = ["opacity_mlp.pt", "cov_mlp.pt", "color_mlp.pt"] + (['context_mlp.pt'] if CLCA else [])
    for name in ["point_cloud.geometry.pt", *networks]:
        assert (directory / name).stat().st_size > 0, name
    payload = torch.load(directory / "point_cloud.geometry.pt", map_location="cpu", weights_only=True)
    assert payload["cfg"]["enabled"] if "cfg" in payload else payload["config"]["enabled"]
    assert all(len(value) == len(v) for value in payload['data'].values())
    per_view = json.loads((out / "per_view.json").read_text())[f"ours_{iteration}"]
    for k in ["PSNR", "SSIM", "LPIPS"]:
        values = list(per_view[k].values())
        assert len(values) == 29
        assert abs(sum(values) / 29 - metrics[k]) < 2e-5, k
    if CAP_STOP:
        import re
        phase = json.loads((out / 'cap_refinement.json').read_text())
        assert phase['cap_stop'] == CAP_STOP and phase['start_iteration'] == CAP_STOP + 1
        assert phase['anchor_count'] == len(v)
        assert not any(phase[k] for k in ('mask_sampling', 'cap_loss', 'cap_pruning'))
        log = (out / 'outputs.log').read_text()
        assert all(int(i) <= CAP_STOP for i in re.findall(r'\[ITER (\d+)\] CAP prune', log))
        assert f'[ITER {iteration}] CAP refinement: anchors={len(v)}' in log
    if QUALITY:
        quality = json.loads((out/'cap_quality_audit.json').read_text())
        assert quality['iterations'] == iteration
        counters = quality['counters']
        assert counters.get('forced_keep_anchor_samples', 0) > 0, 'Quality sampling never activated'
        assert sum(counters.get(reason + '_blocked', 0) for reason in ('mask', 'near_zero', 'native_opacity')) > 0, 'Quality protection never blocked deletion'
        for reason in ('mask', 'near_zero', 'native_opacity'):
            assert counters.get(reason+'_candidates', 0) == counters.get(reason+'_blocked', 0) + counters.get(reason+'_removed', 0)
    if CLCA:
        clca = json.loads((out/'clca_audit.json').read_text())
        assert clca['iterations'] == iteration
        assert clca['counters']['nonzero_gradient_checks'] > 0, 'CLCA did not receive gradients'
        assert clca['counters']['prune_events'] > 0, 'CLCA context pruning was not audited'
    if DNGC:
        dngc = json.loads((out/'dngc_audit.json').read_text())
        assert dngc['iterations'] == iteration
        assert dngc['counters']['nonzero_gradient_checks'] > 0, 'DNGC did not receive gradients'
        for name in ('loss_normal_consistency_sum','loss_normal_smooth_sum','loss_dist_smooth_sum'):
            assert dngc['counters'][name] > 0 and math.isfinite(dngc['counters'][name]), name
    if '--geometry_boundary' in TRAIN_ARGS or '--geometry_flat' in TRAIN_ARGS:
        shape = json.loads((out/'shape_audit.json').read_text())
        assert shape['iterations'] == iteration and shape['counters']['checks'] > 0
        if '--geometry_boundary' in TRAIN_ARGS:
            assert shape['counters']['contracted_sum'] > 0, 'Boundary control never activated'
        if '--geometry_flat' in TRAIN_ARGS:
            assert shape['counters']['flat_candidates_sum'] > 0, 'Flat targets never activated'
            assert shape['counters']['flat_loss_sum'] > 0, 'Flat training loss never activated'
    return dict(**{k: metrics[k] for k in ["PSNR", "SSIM", "LPIPS"]},
        anchors=len(v), ply_MB=p.stat().st_size / 1e6,
        geometry_MB=(directory / "point_cloud.geometry.pt").stat().st_size / 1e6,
        MLP_MB=sum((directory / n).stat().st_size for n in networks) / 1e6)


def worker(label, gpu, iterations):
    out = ROOT / label
    out.mkdir(exist_ok=True)
    cmd = command(label, iterations)
    save(out / "commands.json", dict(command=cmd, cwd=str(CODE), CUDA_VISIBLE_DEVICES=str(gpu),
        allocator_fraction=.85, iterations=iterations))
    state = dict(label=label, gpu=gpu, pid=os.getpid(), stage="train_eval", started=now())
    save(out / "status.json", state)
    try:
        start = time.monotonic()
        with (out / "console.log").open("w") as log:
            child = subprocess.Popen([str(PYTHON), str(Path(__file__).resolve()), "--launch", *cmd[1:]],
                cwd=CODE, env=environment(gpu), stdout=log, stderr=subprocess.STDOUT)
            state["child_pid"] = child.pid
            save(out / "status.json", state)
            rc = child.wait()
        state.update(returncode=rc, pipeline_seconds=time.monotonic() - start)
        assert rc == 0, f"Training/render/eval exited {rc}; inspect console.log"
        state["result"] = audit(label, iterations)
        state['stage'] = 'deployment_audit'
        save(out / 'status.json', state)
        with (out / 'deployment.log').open('w') as log:
            subprocess.run([str(PYTHON), str(CODE/'scripts/export_deployment.py'),
                            '--model_path', str(out), '--iteration', str(iterations)],
                           cwd=CODE, env=environment(gpu), stdout=log, stderr=subprocess.STDOUT, check=True)
        deployment = json.loads((out/'deployment/export_audit.json').read_text())
        assert deployment['views'] == 29 and deployment['raw_float_max_difference'] == 0
        assert deployment['recorded_pngs_identical']
        state['result'].update({key: deployment[key] for key in ('compact_geometry_MB', 'deployment_MB')})
        state['pipeline_seconds'] = time.monotonic() - start
        state["stage"] = "complete"
    except Exception:
        state.update(stage="failed", error=traceback.format_exc())
    state["finished"] = now()
    save(out / "status.json", state)
    if state["stage"] == "failed":
        raise RuntimeError(state["error"])


def summarize(states):
    rows = [dict(run=s["label"], gpu=s["gpu"], **s["result"]) for s in states if s["stage"] == "complete"]
    if not rows:
        return
    keys = ["PSNR", "SSIM", "LPIPS", "anchors", "ply_MB", "geometry_MB", "MLP_MB", "compact_geometry_MB", "deployment_MB"]
    mean = dict(run="MEAN", **{k: sum(r[k] for r in rows) / len(rows) for k in keys})
    save(ROOT / "results.json", dict(completed=len(rows), planned=4, runs=rows, mean=mean))
    with (ROOT / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), extrasaction="ignore")
        w.writeheader(); w.writerows(rows + [mean])


def supervise():
    expected = hashes()
    active = {}
    assignments = {}
    labels = [f'Playroom_r{i}' for i in range(1, 5)]
    pending = labels.copy()
    for label in labels:
        out = ROOT / label
        assert not (out / "status.json").exists(), "Do not duplicate an existing run"
        out.mkdir(exist_ok=True)
        save(out / 'status.json', dict(label=label, stage='queued', queued=now()))
    while True:
        busy = {assignments[label] for label, process in active.items() if process.poll() is None}
        for gpu in GPUS:
            if not pending or gpu in busy:
                continue
            apps = subprocess.check_output(["nvidia-smi", f"--id={gpu}", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
            memory = int(subprocess.check_output(["nvidia-smi", f"--id={gpu}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).strip())
            if apps or memory > 512:
                continue
            label = pending.pop(0)
            with (ROOT / label / "worker.log").open("w") as log:
                active[label] = subprocess.Popen([str(PYTHON), str(Path(__file__).resolve()), "--worker", label, "--gpu", str(gpu),
                    "--output-root", str(ROOT), "--cap-stop", str(CAP_STOP), '--raster-backend', BACKEND,
                    '--train-args-json', json.dumps(TRAIN_ARGS)] + (["--cap"] if CAP else []) + (['--cap-quality'] if QUALITY else []) + (['--clca'] if CLCA else []) + (['--dngc'] if DNGC else []),
                    stdout=log, stderr=subprocess.STDOUT)
            assignments[label] = gpu
            print(now(), "START", label, "GPU", gpu, "worker", active[label].pid, flush=True)
        states = []
        for label in labels:
            p = ROOT / label / "status.json"
            if p.exists():
                state = json.loads(p.read_text())
                process = active.get(label)
                if process is not None and process.poll() is not None and state["stage"] not in ["complete", "failed"]:
                    state.update(stage="failed", error="Worker exited unexpectedly")
                    save(p, state)
                states.append(state)
        assert hashes() == expected, "Frozen training source changed"
        summarize(states)
        cards = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True)
        save(ROOT / "PROGRESS.json", dict(updated=now(), states=states, pending=pending, gpu_snapshot=cards))
        if not pending and all(p.poll() is not None for p in active.values()):
            failures = [s["label"] for s in states if s["stage"] != "complete"]
            assert len(states) == 4
            save(ROOT / "FINISHED.json", dict(finished=now(), completed=sum(s["stage"] == "complete" for s in states), failed=failures))
            assert not failures, failures
            for path in (ROOT/'cap_dependency.json', ROOT/'hico_dependency.json', ROOT/'sad_dependency.json'):
                if path.exists():
                    dependency = json.loads(path.read_text())
                    assert hashlib.sha256(Path(dependency['binary']).read_bytes()).hexdigest() == dependency['binary_sha256']
            print((ROOT / "results.csv").read_text(), flush=True)
            return
        time.sleep(10)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--launch":
        import torch
        torch.cuda.set_per_process_memory_fraction(.85)
        sys.argv = sys.argv[2:]
        sys.path.insert(0, str(Path.cwd()))
        runpy.run_path(str(Path.cwd() / sys.argv[0]), run_name="__main__")
    else:
        p = argparse.ArgumentParser()
        p.add_argument("--check", action="store_true")
        p.add_argument("--smoke", action="store_true")
        p.add_argument("--worker")
        p.add_argument("--gpu", type=int, default=0)
        p.add_argument("--cap", action="store_true")
        p.add_argument('--raster-backend', choices=['native', 'urban'])
        p.add_argument('--cap-quality', action='store_true')
        p.add_argument('--clca', action='store_true')
        p.add_argument('--dngc', action='store_true')
        p.add_argument('--source-ref', help='Run an immutable Git commit even while another version is being edited')
        p.add_argument('--train-args-json', default='[]', help='Explicit extra train.py arguments, recorded verbatim')
        p.add_argument("--cap-stop", type=int, default=0)
        p.add_argument("--gpus", type=int, nargs='+', default=GPUS)
        p.add_argument("--output-root", type=Path)
        args = p.parse_args()
        CAP = args.cap
        QUALITY = args.cap_quality
        CLCA = args.clca
        DNGC = args.dngc
        SOURCE_REF = args.source_ref
        TRAIN_ARGS = json.loads(args.train_args_json)
        if not isinstance(TRAIN_ARGS, list) or not all(isinstance(x, str) for x in TRAIN_ARGS):
            p.error('--train-args-json must be a JSON list of strings')
        protected = {'--iterations', '-s', '-m', '--model_path', '--source_path', '--gpu', '--port', '--eval'}
        if any(x.split('=')[0] in protected for x in TRAIN_ARGS):
            p.error('Extra args cannot override the dataset, evaluation, GPU, output or full training length')
        if QUALITY and not CAP:
            p.error('--cap-quality requires --cap')
        BACKEND = 'urban' if CAP else (args.raster_backend or 'native')
        if DNGC and BACKEND != 'urban':
            p.error('DNGC requires --raster-backend urban')
        if CAP and args.raster_backend == 'native':
            p.error('CAP requires the Urban backend')
        CAP_STOP = args.cap_stop
        GPUS = args.gpus
        if len(set(GPUS)) != len(GPUS) or any(g < 0 for g in GPUS):
            p.error("--gpus must contain distinct nonnegative GPU indices")
        if CAP_STOP and (not CAP or not 25000 <= CAP_STOP < 40000):
            p.error("--cap-stop requires --cap and a value in [25000,40000)")
        if CAP and args.output_root is None:
            p.error("--cap requires a separate --output-root to preserve the original batch")
        if CAP and args.smoke:
            p.error("The legacy 1600-step smoke is shorter than CAP warmup; use the validated CAP smoke configuration")
        if args.output_root is not None:
            ROOT = args.output_root.resolve()
            CODE = ROOT / "code_snapshot"
        if args.worker:
            worker(args.worker, args.gpu, 40000)
        else:
            prepare()
            if args.check:
                print("Git version pinned, Playroom data and four 40k geometry-enabled commands checked")
            elif args.smoke:
                worker("smoke1600", args.gpu, 1600)
            else:
                supervise()
            release_code()
