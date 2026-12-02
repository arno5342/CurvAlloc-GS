import ast
import copy
import math
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
import unittest

import torch

from utils.hico_dngc import geometric_regularization, compute_batched_geo_loss, normal_from_depth_image, quaternion_to_matrix
from gaussian_renderer.hico import rasterize_geometry, merge_screen_statistics


UPSTREAM = Path(os.environ.get('HICO_SOURCE', Path(__file__).resolve().parents[2] / 'github_repository/HiCo-GS'))


def original_functions(path, names, namespace):
    tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


class LossTests(unittest.TestCase):
    def test_geometry_and_loss_functions_are_original(self):
        def signature(node):
            node = copy.deepcopy(node)
            if ast.get_docstring(node) is not None:
                node.body = node.body[1:]
            return ast.dump(node, include_attributes=False)

        local = ast.parse((Path(__file__).resolve().parents[1]/'utils/hico_dngc.py').read_text())
        functions = {n.name: signature(n) for n in local.body
                     if isinstance(n, ast.FunctionDef)}
        sources = {
            'utils/graphics_utils.py': ['ndc_2_cam', 'depth2point_cam', 'depth2point_world',
                                       'depth_pcd2normal', 'normal_from_depth_image'],
            'utils/geo_regularization.py': ['compute_normal_consistency_loss',
                'compute_edge_aware_smooth_loss', 'geometric_regularization', 'compute_batched_geo_loss'],
        }
        for path, names in sources.items():
            nodes = {n.name: n for n in ast.parse((UPSTREAM/path).read_text()).body
                     if isinstance(n, ast.FunctionDef)}
            for name in names:
                self.assertEqual(functions[name], signature(nodes[name]), name)

    def test_ndc_to_pixel_statistics_conversion(self):
        main=torch.zeros(1,3,2,requires_grad=True)
        extra=torch.zeros(3,2,requires_grad=True)
        main.grad=torch.ones_like(main)
        extra.grad=torch.full_like(extra,4.)
        package=dict(viewspace_points=main,gradient_scale=torch.tensor([2.,4.]),
                     dngc={'viewspace_points':extra})
        merge_screen_statistics(package)
        torch.testing.assert_close(main.grad,torch.tensor([[[3.,2.]]]).expand_as(main))

    def test_kernel_sources_unchanged(self):
        root=Path(__file__).resolve().parents[1]
        local=root/'submodules/hico-rasterization'
        tracked=set(subprocess.check_output(['git','ls-files','--','submodules/hico-rasterization'],
                                           cwd=root,text=True).splitlines())
        upstream=UPSTREAM/'submodules/diff-gaussian-rasterization'
        for path in upstream.rglob('*'):
            if not path.is_file() or path.name == 'setup.py':
                continue
            relative=str(path.relative_to(upstream)).replace('diff_gaussian_rasterization/', 'hico_diff_gaussian_rasterization/')
            self.assertIn(str((local/relative).relative_to(root)),tracked)
            self.assertEqual(path.read_bytes(),(local/relative).read_bytes(),relative)

    def test_official_losses_and_gradients(self):
        import torch.nn.functional as F
        source = original_functions(UPSTREAM/'utils/geo_regularization.py',
            ['geometric_regularization','compute_batched_geo_loss','compute_edge_aware_smooth_loss',
             'compute_normal_consistency_loss'], {'torch':torch,'F':F})
        original = source['compute_batched_geo_loss']
        for iteration in [0, 10000, 15000, 20000, 40000]:
            args = [torch.randn(3,7,9), torch.randn(3,7,9), torch.rand(1,7,9), torch.rand(3,7,9), torch.rand(1,7,9)]
            args = [x.requires_grad_() for x in args]
            reference = [x.detach().clone().requires_grad_() for x in args]
            def run(fn, tensors):
                rn, dn, distance, image, alpha = tensors
                return fn([image],[dict(rendered_normal=rn, depth_normal=dn, rendered_distance=distance,
                                       rendered_alpha=alpha)],None,iteration,10000,10000)
            a,b=run(compute_batched_geo_loss,args),run(original,reference)
            if a is None:
                self.assertIsNone(b); continue
            torch.testing.assert_close(a,b,rtol=0,atol=0)
            a.backward(); b.backward()
            for x,y in zip(args,reference):
                if x.grad is None:
                    self.assertIsNone(y.grad)
                else:
                    torch.testing.assert_close(x.grad,y.grad,rtol=0,atol=0)

    def test_plane_normals_are_camera_frame_and_differentiable(self):
        depth=torch.full((9,11),2.,requires_grad=True)
        K=torch.tensor([[9.,0,5.5],[0,9.,4.5],[0,0,1.]])
        normal=normal_from_depth_image(depth,K,torch.eye(4))
        torch.testing.assert_close(normal[1:-1,1:-1],torch.tensor([0.,0.,-1.]).expand(7,9,3))
        normal[...,0].square().sum().backward()
        self.assertTrue(torch.isfinite(depth.grad).all())


@unittest.skipUnless(torch.cuda.is_available(), 'Original HiCo CUDA renderer required')
class RasterTests(unittest.TestCase):
    def camera(self):
        from test_geometry_adaptive import GeometryCudaTests
        camera = GeometryCudaTests().make_cameras()[0]
        def calibration(scale=1.):
            w,h=camera.image_width,camera.image_height
            K=torch.tensor([[w/(2*math.tan(camera.FoVx/2))/scale,0,w/2/scale],
                            [0,h/(2*math.tan(camera.FoVy/2))/scale,h/2/scale],[0,0,1.]]).float()
            return K,camera.world_view_transform.T.contiguous()
        camera.get_calib_matrix_nerf=calibration
        return camera

    def inputs(self):
        grid=torch.linspace(-.3,.3,7,device='cuda')
        x,y=torch.meshgrid(grid,grid,indexing='ij')
        xyz=torch.stack([x.flatten(),y.flatten(),2.+.05*x.flatten()],-1)
        color=torch.rand(49,3,device='cuda')
        opacity=torch.full((49,1),.7,device='cuda')
        scaling=torch.tensor([.12,.11,.025],device='cuda').repeat(49,1)
        rotation=torch.tensor([1.,.03,.02,.01],device='cuda').repeat(49,1)
        return [v.requires_grad_() for v in (xyz,color,opacity,scaling,rotation)]

    def original(self,camera,values):
        from hico_diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
        utils=SimpleNamespace(GLOBAL_RANK=0,get_timers=lambda:None,check_initial_gpu_memory_usage=lambda _:None)
        source=original_functions(UPSTREAM/'gaussian_renderer/__init__.py',['render_normal','render_final'],
            {'torch':torch,'utils':utils,'normal_from_depth_image':normal_from_depth_image,
             'quaternion_to_matrix':quaternion_to_matrix})
        xyz,color,opacity,scaling,rotation=values
        settings=GaussianRasterizationSettings(image_height=48,image_width=48,tanfovx=math.tan(.3),
            tanfovy=math.tan(.3),bg=torch.zeros(3,device='cuda'),scale_modifier=1.,
            viewmatrix=camera.world_view_transform,projmatrix=camera.full_proj_transform,sh_degree=0,
            campos=camera.camera_center,prefiltered=False,render_geo=True,debug=False)
        rasterizer=GaussianRasterizer(settings)
        args=dict(mode='train',global_rank='0',world_size='1',iteration='0',log_interval='1000',
                  log_folder='',zhx_debug='False',zhx_time='False',avoid_pixel_all2all=False,stats_collector={})
        means,rgb,conic,radii,depths=rasterizer.preprocess_gaussians(xyz,scaling,rotation,color,opacity,args)
        means.retain_grad()
        pkg={'batched_rasterizers':[rasterizer],'batched_cuda_args':[args],
             'batched_means2D_redistributed':[means],'batched_rgb_redistributed':[color],
             'batched_conic_opacity_redistributed':[conic],'batched_radii_redistributed':[radii],
             'batched_depths_redistributed':[depths],'batched_means3D_redistributed':[xyz],
             'batched_scales_redistributed':[scaling],'batched_rotations_redistributed':[rotation],
             'batched_means2D_redistributed_nearest':None}
        tiles=torch.ones(3,3,dtype=torch.bool,device='cuda')
        strategy=SimpleNamespace(gpu_ids=[0],get_compute_locally=lambda:tiles,get_extended_compute_locally=lambda:tiles)
        result=source['render_final']([camera],pkg,[strategy])
        return dict(render=result[0][0],**result[5][0])

    def test_original_forward_and_backward(self):
        camera=self.camera()
        values=self.inputs(); reference=[v.detach().clone().requires_grad_() for v in values]
        a=rasterize_geometry(camera,*values,torch.ones(49,device='cuda'),torch.zeros(3,device='cuda'),True)
        b=self.original(camera,reference)
        for key in ('render','rendered_normal','rendered_alpha','rendered_distance','plane_depth','depth_normal'):
            torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
        def loss(pkg):
            return compute_batched_geo_loss([pkg['render']],[pkg],None,20000,10000,10000)+pkg['render'].mean()*.01
        loss(a).backward(); loss(b).backward()
        for x,y in zip(values,reference):
            self.assertTrue(torch.isfinite(x.grad).all())
            torch.testing.assert_close(x.grad,y.grad,rtol=2e-4,atol=2e-5)
        torch.testing.assert_close(a['viewspace_points'].grad,b['viewspace_points'].grad,rtol=2e-4,atol=2e-5)
        self.assertGreater(float(values[0].grad.abs().sum()),0)
        self.assertGreater(float(values[4].grad.abs().sum()),0)

    def test_cap_mask_uses_same_active_population(self):
        camera=self.camera(); values=self.inputs()
        masks=torch.ones(49,device='cuda'); masks[:24]=0
        a=rasterize_geometry(camera,*values,masks,torch.zeros(3,device='cuda'))
        b=rasterize_geometry(camera,*[v[24:] for v in values],masks[24:],torch.zeros(3,device='cuda'))
        for key in ('rendered_normal','rendered_alpha','rendered_distance','plane_depth'):
            torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
        compute_batched_geo_loss([a['render']],[a],None,20000,10000,10000).backward()
        self.assertTrue(torch.isfinite(values[0].grad).all())

    def test_curvalloc_rgb_unchanged_and_dngc_gradients_connected(self):
        from argparse import ArgumentParser
        from arguments import OptimizationParams
        from test_geometry_adaptive import GeometryCudaTests
        from gaussian_renderer import render
        for cap,clca in [(False,False),(False,True),(True,False),(True,True)]:
            model=GeometryCudaTests().make_model()
            model.configure_clca(SimpleNamespace(clca=clca))
            model.configure_cap(SimpleNamespace(cap=cap,raster_backend='urban'))
            opt=OptimizationParams(ArgumentParser()); opt.dngc=True
            model.training_setup(opt)
            if cap:
                with torch.no_grad():
                    model._anchor_mask_score_base.fill_(1.)
            camera=self.camera(); pipe=SimpleNamespace(debug=False,compute_cov3D_python=False)
            bg=torch.zeros(3,device='cuda')
            rng=torch.cuda.get_rng_state()
            a=render(camera,model,pipe,bg,retain_grad=True)
            torch.cuda.set_rng_state(rng)
            b=render(camera,model,pipe,bg,retain_grad=True,dngc=True)
            for key in ('render','pixels_num','weights_scaled','slot_ids','gs_view_mask'):
                torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
            pkg=b['dngc']
            loss=compute_batched_geo_loss([pkg['render']],[pkg],None,20000,10000,10000)
            (loss+b['render'].mean()).backward()
            self.assertGreater(float(pkg['viewspace_points'].grad.abs().sum()),0)
            original_grad=model._anchor.grad.clone()
            main_grad=b['viewspace_points'].grad.clone()
            expected=main_grad+(pkg['viewspace_points'].grad/b['gradient_scale']).reshape_as(main_grad)
            merge_screen_statistics(b)
            torch.testing.assert_close(b['viewspace_points'].grad,expected)
            torch.testing.assert_close(model._anchor.grad,original_grad,rtol=0,atol=0)
            model.dngc_audit={'checks':1}
            payload=model.capture()
            restored=GeometryCudaTests().make_model()
            restored.configure_clca(SimpleNamespace(clca=clca))
            restored.configure_cap(SimpleNamespace(cap=cap,raster_backend='urban'))
            restored.restore(payload,opt)
            self.assertEqual(restored.dngc_audit,model.dngc_audit)
            opt.dngc=False
            with self.assertRaisesRegex(ValueError,'DNGC'):
                restored.restore(payload,opt)


if __name__=='__main__':
    unittest.main()
