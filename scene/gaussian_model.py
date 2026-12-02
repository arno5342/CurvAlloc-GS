#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import time
from datetime import timedelta
import torch
from functools import reduce
import numpy as np
from torch_scatter import scatter_max
from utils.general_utils import inverse_sigmoid, get_expon_lr_func
from torch import nn
import os
from utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from simple_knn._C import distCUDA2
from utils.graphics_utils import BasicPointCloud
from utils.general_utils import strip_symmetric, build_scaling_rotation
from scene.embedding import Embedding
from einops import repeat
import math
from pathlib import Path
from utils.geometry_adaptive import GeometryConfig, GeometryState
    
class GaussianModel:

    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm
        
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize


    def __init__(self, 
                 feat_dim: int=32, 
                 n_offsets: int=5, 
                 fork: int=2,
                 use_feat_bank : bool = False,
                 appearance_dim : int = 32,
                 add_opacity_dist : bool = False,
                 add_cov_dist : bool = False,
                 add_color_dist : bool = False,
                 add_level: bool = False,
                 visible_threshold: float = -1,
                 dist2level: str = 'round',
                 base_layer: int = 10,
                 progressive: bool = True,
                 extend: float = 1.1
                 ):

        self.feat_dim = feat_dim
        self.view_dim = 3
        self.n_offsets = n_offsets
        self.fork = fork
        self.use_feat_bank = use_feat_bank

        self.appearance_dim = appearance_dim
        self.embedding_appearance = None
        self.add_opacity_dist = add_opacity_dist
        self.add_cov_dist = add_cov_dist
        self.add_color_dist = add_color_dist
        self.add_level = add_level
        self.progressive = progressive

        # Octree
        self.sub_pos_offsets = torch.tensor([[i % fork, (i // fork) % fork, i // (fork * fork)] for i in range(fork**3)]).float().cuda()
        self.extend = extend
        self.visible_threshold = visible_threshold
        self.dist2level = dist2level
        self.base_layer = base_layer
        
        self.start_step = 0
        self.end_step = 0

        self._anchor = torch.empty(0)
        self.geometry = None
        self.clca_enabled = False
        self.mlp_context = None
        self.clca_audit = {}
        self.dngc_enabled = False
        self.dngc_config = {}
        self.dngc_audit = {}
        self.cap_enabled = False
        self.cap_frozen = False
        self.cap_quality_enabled = False
        self.raster_backend = 'native'
        self._level = torch.empty(0)
        self._offset = torch.empty(0)
        self._anchor_feat = torch.empty(0)
        self.opacity_accum = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        
        self.offset_gradient_accum = torch.empty(0)
        self.offset_denom = torch.empty(0)

        self.anchor_demon = torch.empty(0)
                
        self.optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        self.setup_functions()

        self.opacity_dist_dim = 1 if self.add_opacity_dist else 0
        self.cov_dist_dim = 1 if self.add_cov_dist else 0
        self.color_dist_dim = 1 if self.add_color_dist else 0
        self.level_dim = 1 if self.add_level else 0
    
        if self.use_feat_bank:
            self.mlp_feature_bank = nn.Sequential(
                    nn.Linear(self.view_dim+self.level_dim, self.feat_dim),
                    nn.ReLU(True),
                    nn.Linear(self.feat_dim, 3),
                    nn.Softmax(dim=1)
                ).cuda()
            
        self.mlp_opacity = nn.Sequential(
                nn.Linear(self.feat_dim+self.view_dim+self.opacity_dist_dim+self.level_dim, self.feat_dim),
                nn.ReLU(True),
                nn.Linear(self.feat_dim, self.n_offsets),
                nn.Tanh()
            ).cuda()
        
        self.mlp_cov = nn.Sequential(
                nn.Linear(self.feat_dim+self.view_dim+self.cov_dist_dim+self.level_dim, self.feat_dim),
                nn.ReLU(True),
                nn.Linear(self.feat_dim, 7*self.n_offsets),
            ).cuda()
        
        self.mlp_color = nn.Sequential(
                nn.Linear(self.feat_dim+self.view_dim+self.color_dist_dim+self.level_dim+self.appearance_dim, self.feat_dim),
                nn.ReLU(True),
                nn.Linear(self.feat_dim, 3*self.n_offsets),
                nn.Sigmoid()
            ).cuda()

    def configure_clca(self, args):
        self.clca_enabled = bool(getattr(args, 'clca', False))
        if self.clca_enabled:
            # HiCo-GS source architecture; disabled controls consume no extra RNG.
            self.mlp_context = nn.Sequential(
                nn.Linear(self.feat_dim * 3, self.feat_dim),
                nn.ReLU(True),
                nn.Linear(self.feat_dim, self.feat_dim),
            ).cuda()

    def configure_geometry(self, args, ply_path=None):
        config = GeometryConfig.from_args(args)
        cache = Path(ply_path).with_suffix('.geometry.pt') if ply_path else None
        if cache is not None and cache.exists():
            self.geometry = GeometryState.load(cache, self.get_anchor, self.n_offsets)
        elif config.enabled:
            self.geometry = GeometryState(config, self.get_anchor, self.n_offsets)
            if ply_path:
                raise ValueError('Geometry enabled but checkpoint has no geometry cache: ' + str(cache))
        else:
            self.geometry = None

    def configure_cap(self, args):
        self.cap_enabled = bool(getattr(args, 'cap', False))
        self.cap_frozen = False
        self.raster_backend = 'urban' if self.cap_enabled else getattr(args, 'raster_backend', 'native')
        if self.raster_backend not in ('native', 'urban'):
            raise ValueError('Unknown raster backend: ' + self.raster_backend)
        if self.cap_enabled:
            scores = self._anchor.new_tensor([10., 1.]).repeat(len(self._anchor), 1)
            self._anchor_mask_score_base = nn.Parameter(scores)
            # PLY levels are absolute IDs even if pruning removes every coarse anchor.
            self.levels = max(int(self.levels), int(self._level.max()) + 1)

    def update_cap_phase(self, iteration):
        if not self.cap_enabled or self.cap_frozen:
            return False
        stop = self.cap_config['cap_stop']
        if not stop or iteration <= stop:
            return False
        self.cap_frozen = True
        self.cap_frozen_anchor_count = len(self._anchor)
        self._anchor_mask_score_base.requires_grad_(False)
        self._anchor_mask_score_base.grad = None
        return True

    def eval(self):
        self.mlp_opacity.eval()
        self.mlp_cov.eval()
        self.mlp_color.eval()
        if self.clca_enabled:
            self.mlp_context.eval()
        if self.use_feat_bank:
            self.mlp_feature_bank.eval()
        if self.appearance_dim > 0:
            self.embedding_appearance.eval()

    def train(self):
        self.mlp_opacity.train()
        self.mlp_cov.train()
        self.mlp_color.train()
        if self.clca_enabled:
            self.mlp_context.train()
        if self.use_feat_bank:                   
            self.mlp_feature_bank.train()
        if self.appearance_dim > 0:
            self.embedding_appearance.train()

    def capture(self):
        tensor_names = ('_anchor', '_level', '_extra_level', '_offset', '_anchor_feat',
                        '_scaling', '_rotation', '_opacity', 'opacity_accum',
                        'offset_gradient_accum', 'offset_denom', 'anchor_demon',
                        '_anchor_mask_score_base', 'weights_max_scaled',
                        'weights_max_scaled_pixles', 'anchor_demon_grad')
        module_names = ('mlp_opacity', 'mlp_cov', 'mlp_color', 'mlp_context', 'mlp_feature_bank', 'embedding_appearance')
        metadata = ('voxel_size', 'standard_dist', 'spatial_lr_scale', 'init_pos', 'levels',
                    'init_level', 'cam_infos', 'coarse_intervals')
        return {'format_version': 2,
                'tensors': {name: getattr(self, name).detach() for name in tensor_names if hasattr(self, name)},
                'modules': {name: getattr(self, name).state_dict() for name in module_names if getattr(self, name, None) is not None},
                'metadata': {name: getattr(self, name) for name in metadata if hasattr(self, name)},
                'optimizer': self.optimizer.state_dict(),
                'geometry': self.geometry.payload(self.get_anchor) if self.geometry is not None else None,
                'cap_enabled': self.cap_enabled, 'raster_backend': self.raster_backend,
                'clca_enabled': self.clca_enabled, 'clca_audit': self.clca_audit,
                'shape_audit': getattr(self, 'shape_audit', {}),
                'dngc_config': self.dngc_config, 'dngc_audit': self.dngc_audit,
                'cap_frozen': self.cap_frozen,
                'cap_quality_audit': getattr(self, 'cap_quality_audit', {}),
                'cap_config': getattr(self, 'cap_config', None),
                'cap_rng': {'cpu': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state()}
                           if self.cap_enabled or self.clca_enabled or self.dngc_enabled else None}
    
    def restore(self, model_args, training_args):
        if not isinstance(model_args, dict) or model_args.get('format_version') != 2:
            raise ValueError('Unsupported legacy training checkpoint; load its PLY/MLP export instead.')
        if model_args.get('cap_enabled', False) != self.cap_enabled:
            raise ValueError('Checkpoint CAP setting differs from the training configuration')
        if model_args.get('raster_backend', 'native') != self.raster_backend:
            raise ValueError('Checkpoint raster backend differs from the training configuration')
        if model_args.get('clca_enabled', False) != self.clca_enabled:
            raise ValueError('Checkpoint CLCA setting differs from the training configuration')
        device = self._anchor.device
        parameters = ('_anchor', '_offset', '_anchor_feat', '_scaling', '_rotation', '_opacity',
                      '_anchor_mask_score_base')
        for name, value in model_args['metadata'].items():
            setattr(self, name, value.to(device) if torch.is_tensor(value) else value)
        for name, value in model_args['tensors'].items():
            value = value.to(device)
            setattr(self, name, nn.Parameter(value.requires_grad_(True)) if name in parameters else value)
        for name, state in model_args['modules'].items():
            getattr(self, name).load_state_dict(state)
        self.training_setup(training_args)
        if model_args.get('dngc_config', {}) != self.dngc_config:
            raise ValueError('Checkpoint DNGC configuration differs from the training configuration')
        if self.cap_enabled:
            saved_config = dict(model_args.get('cap_config') or {})
            saved_config.setdefault('cap_stop', 0)
            saved_config.setdefault('cap_quality', False)
            saved_config.setdefault('cap_quality_curvature', 0.5)
            saved_config.setdefault('cap_quality_photo', 0.5)
            if saved_config != self.cap_config:
                raise ValueError('Checkpoint CAP hyperparameters or training schedule differ')
        for name in ('opacity_accum', 'offset_gradient_accum', 'offset_denom', 'anchor_demon',
                     'weights_max_scaled', 'weights_max_scaled_pixles', 'anchor_demon_grad'):
            if name in model_args['tensors']:
                setattr(self, name, model_args['tensors'][name].to(device))
            elif hasattr(self, name):
                delattr(self, name)
        self.optimizer.load_state_dict(model_args['optimizer'])
        self.cap_quality_audit = model_args.get('cap_quality_audit', {})
        self.clca_audit = model_args.get('clca_audit', {})
        self.dngc_audit = model_args.get('dngc_audit', {})
        if model_args.get('shape_audit'):
            self.shape_audit = model_args['shape_audit']
        self._anchor_mask = torch.ones(len(self._anchor), dtype=torch.bool, device=device)
        if model_args['geometry'] is not None:
            restored_geometry = GeometryState.from_payload(model_args['geometry'], self.get_anchor, self.n_offsets)
            if self.geometry is not None:
                keys = ('boundary', 'flat', 'support_safe', 'shape_warmup', 'shape_ramp',
                        'flat_weight', 'flat_gain', 'flat_curvature', 'flat_eta')
                if any(getattr(self.geometry.cfg, k) != getattr(restored_geometry.cfg, k) for k in keys):
                    raise ValueError('Checkpoint shape controls differ from requested configuration')
            self.geometry = restored_geometry
        elif self.geometry is not None:
            self.geometry = GeometryState(self.geometry.cfg, self.get_anchor, self.n_offsets)
        if model_args.get('cap_frozen', False):
            if not self.cap_enabled or not self.cap_config['cap_stop']:
                raise ValueError('Frozen CAP checkpoint requires a nonzero cap_stop')
            self.update_cap_phase(self.cap_config['cap_stop'] + 1)
        if (self.cap_enabled or self.clca_enabled or self.dngc_enabled) and model_args.get('cap_rng') is not None:
            torch.set_rng_state(model_args['cap_rng']['cpu'].cpu())
            torch.cuda.set_rng_state(model_args['cap_rng']['cuda'].cpu())

    @property
    def get_appearance(self):
        return self.embedding_appearance

    @property
    def get_scaling(self):
        return 1.0*self.scaling_activation(self._scaling)
    
    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)

    @property
    def get_anchor(self):
        return self._anchor
    
    @property
    def get_level(self):
        return self._level
    
    @property
    def get_extra_level(self):
        return self._extra_level
        
    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)

    @property
    def get_anchor_feat(self):
        return self._anchor_feat
    
    @property
    def get_opacity_mlp(self):
        return self.mlp_opacity   

    @property
    def get_cov_mlp(self):
        return self.mlp_cov
    
    @property
    def get_color_mlp(self):
        return self.mlp_color
    
    @property
    def get_featurebank_mlp(self):
        return self.mlp_feature_bank
    
    def set_appearance(self, num_cameras):
        if self.appearance_dim > 0:
            self.embedding_appearance = Embedding(num_cameras, self.appearance_dim).cuda()
        
    def get_covariance(self, scaling_modifier = 1):
        return self.covariance_activation(self.get_scaling, scaling_modifier, self._rotation)    

    def set_coarse_interval(self, coarse_iter, coarse_factor):
        self.coarse_intervals = []
        num_level = self.levels - 1 - self.init_level
        if num_level > 0:
            q = 1/coarse_factor
            a1 = coarse_iter*(1-q)/(1-q**num_level)
            temp_interval = 0
            for i in range(num_level):
                interval = a1 * q ** i + temp_interval
                temp_interval = interval
                self.coarse_intervals.append(interval)

    def set_level(self, points, cameras, scales, dist_ratio=0.95, init_level=-1, levels=-1):
        all_dist = torch.tensor([]).cuda()
        self.cam_infos = torch.empty(0, 4).float().cuda()
        for scale in scales:
            for cam in cameras[scale]:
                cam_center = cam.camera_center
                cam_info = torch.tensor([cam_center[0], cam_center[1], cam_center[2], scale]).float().cuda()
                self.cam_infos = torch.cat((self.cam_infos, cam_info.unsqueeze(dim=0)), dim=0)
                dist = torch.sqrt(torch.sum((points - cam_center)**2, dim=1))
                dist_max = torch.quantile(dist, dist_ratio)
                dist_min = torch.quantile(dist, 1 - dist_ratio)
                new_dist = torch.tensor([dist_min, dist_max]).float().cuda()
                new_dist = new_dist * scale
                all_dist = torch.cat((all_dist, new_dist), dim=0)
        dist_max = torch.quantile(all_dist, dist_ratio)
        dist_min = torch.quantile(all_dist, 1 - dist_ratio)
        self.standard_dist = dist_max
        if levels == -1:
            self.levels = torch.round(torch.log2(dist_max/dist_min)/math.log2(self.fork)).int().item() + 1
        else:
            self.levels = levels
        if init_level == -1:
            self.init_level = int(self.levels/2)
        else:
            self.init_level = init_level
            
    def octree_sample(self, data, init_pos):
        torch.cuda.synchronize(); t0 = time.time()
        self.positions = torch.empty(0, 3).float().cuda()
        self._level = torch.empty(0).int().cuda() 
        for cur_level in range(self.levels):
            cur_size = self.voxel_size/(float(self.fork) ** cur_level)
            new_positions = torch.unique(torch.round((data - init_pos) / cur_size), dim=0) * cur_size + init_pos
            new_level = torch.ones(new_positions.shape[0], dtype=torch.int, device="cuda") * cur_level
            self.positions = torch.concat((self.positions, new_positions), dim=0)
            self._level = torch.concat((self._level, new_level), dim=0)
        torch.cuda.synchronize(); t1 = time.time()
        time_diff = t1 - t0
        print(f"Building octree time: {int(time_diff // 60)} min {time_diff % 60} sec")

    def create_from_pcd(self, points, spatial_lr_scale, logger=None):
        self.spatial_lr_scale = spatial_lr_scale
        box_min = torch.min(points)*self.extend
        box_max = torch.max(points)*self.extend
        box_d = box_max - box_min
        if self.base_layer < 0:
            default_voxel_size = 0.02
            self.base_layer = torch.round(torch.log2(box_d/default_voxel_size)).int().item()-(self.levels//2)+1
        self.voxel_size = box_d/(float(self.fork) ** self.base_layer)
        self.init_pos = torch.tensor([box_min, box_min, box_min]).float().cuda()
        self.octree_sample(points, self.init_pos)

        if self.visible_threshold < 0:
            self.visible_threshold = 0.0
            self.positions, self._level, self.visible_threshold, _ = self.weed_out(self.positions, self._level)
        self.positions, self._level, _, _ = self.weed_out(self.positions, self._level)

        print(f'Branches of Tree: {self.fork}')
        print(f'Base Layer of Tree: {self.base_layer}')
        print(f'Visible Threshold: {self.visible_threshold}')
        print(f'Appearance Embedding Dimension: {self.appearance_dim}') 
        print(f'LOD Levels: {self.levels}')
        print(f'Initial Levels: {self.init_level}')
        print(f'Initial Voxel Number: {self.positions.shape[0]}')
        print(f'Min Voxel Size: {self.voxel_size/(2.0 ** (self.levels - 1))}')
        print(f'Max Voxel Size: {self.voxel_size}')
        logger.info(f'Branches of Tree: {self.fork}')
        logger.info(f'Base Layer of Tree: {self.base_layer}')
        logger.info(f'Visible Threshold: {self.visible_threshold}')
        logger.info(f'Appearance Embedding Dimension: {self.appearance_dim}')
        logger.info(f'LOD Levels: {self.levels}')
        logger.info(f'Initial Levels: {self.init_level}')
        logger.info(f'Initial Voxel Number: {self.positions.shape[0]}')
        logger.info(f'Min Voxel Size: {self.voxel_size/(2.0 ** (self.levels - 1))}')
        logger.info(f'Max Voxel Size: {self.voxel_size}')

        offsets = torch.zeros((self.positions.shape[0], self.n_offsets, 3)).float().cuda()
        anchors_feat = torch.zeros((self.positions.shape[0], self.feat_dim)).float().cuda()
        dist2 = torch.clamp_min(distCUDA2(self.positions).float().cuda(), 0.0000001)
        scales = torch.log(torch.sqrt(dist2))[...,None].repeat(1, 6)
        rots = torch.zeros((self.positions.shape[0], 4), device="cuda")
        rots[:, 0] = 1
        opacities = inverse_sigmoid(0.1 * torch.ones((self.positions.shape[0], 1), dtype=torch.float, device="cuda"))

        self._anchor = nn.Parameter(self.positions.requires_grad_(True))
        self._offset = nn.Parameter(offsets.requires_grad_(True))
        self._anchor_feat = nn.Parameter(anchors_feat.requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(False))
        self._opacity = nn.Parameter(opacities.requires_grad_(False))
        self._level = self._level.unsqueeze(dim=1)
        self._extra_level = torch.zeros(self._anchor.shape[0], dtype=torch.float, device="cuda")
        self._anchor_mask = torch.ones(self._anchor.shape[0], dtype=torch.bool, device="cuda")

    def map_to_int_level(self, pred_level, cur_level):
        if self.dist2level=='floor':
            int_level = torch.floor(pred_level).int()
            int_level = torch.clamp(int_level, min=0, max=cur_level)
        elif self.dist2level=='round':
            int_level = torch.round(pred_level).int()
            int_level = torch.clamp(int_level, min=0, max=cur_level)
        elif self.dist2level=='ceil':
            int_level = torch.ceil(pred_level).int()
            int_level = torch.clamp(int_level, min=0, max=cur_level)
        elif self.dist2level=='progressive':
            pred_level = torch.clamp(pred_level+1.0, min=0.9999, max=cur_level + 0.9999)
            int_level = torch.floor(pred_level).int()
            self._prog_ratio = torch.frac(pred_level).unsqueeze(dim=1)
            self.transition_mask = (self._level.squeeze(dim=1) == int_level)
        else:
            raise ValueError(f"Unknown dist2level: {self.dist2level}")
        
        return int_level

    def weed_out(self, anchor_positions, anchor_levels):
        visible_count = torch.zeros(anchor_positions.shape[0], dtype=torch.int, device="cuda")
        for cam in self.cam_infos:
            cam_center, scale = cam[:3], cam[3]
            dist = torch.sqrt(torch.sum((anchor_positions - cam_center)**2, dim=1)) * scale
            pred_level = torch.log2(self.standard_dist/dist)/math.log2(self.fork)   
            int_level = self.map_to_int_level(pred_level, self.levels - 1)
            visible_count += (anchor_levels <= int_level).int()
        visible_count = visible_count/len(self.cam_infos)
        weed_mask = (visible_count > self.visible_threshold)
        mean_visible = torch.mean(visible_count)
        return anchor_positions[weed_mask], anchor_levels[weed_mask], mean_visible, weed_mask

    def set_anchor_mask(self, cam_center, iteration, resolution_scale):
        anchor_pos = self._anchor + (self.voxel_size/2) / (float(self.fork) ** self._level)
        dist = torch.sqrt(torch.sum((anchor_pos - cam_center)**2, dim=1)) * resolution_scale
        pred_level = torch.log2(self.standard_dist/dist)/math.log2(self.fork) + self._extra_level
        
        is_training = self.get_color_mlp.training
        if self.progressive and is_training:
            coarse_index = np.searchsorted(self.coarse_intervals, iteration) + 1 + self.init_level
        else:
            coarse_index = self.levels

        int_level = self.map_to_int_level(pred_level, coarse_index - 1)
        self._anchor_mask = (self._level.squeeze(dim=1) <= int_level)

    def set_anchor_mask_perlevel(self, cam_center, resolution_scale, cur_level):
        anchor_pos = self._anchor + (self.voxel_size/2) / (float(self.fork) ** self._level)
        dist = torch.sqrt(torch.sum((anchor_pos - cam_center)**2, dim=1)) * resolution_scale
        pred_level = torch.log2(self.standard_dist/dist)/math.log2(self.fork) + self._extra_level
        int_level = self.map_to_int_level(pred_level, cur_level)
        self._anchor_mask = (self._level.squeeze(dim=1) <= int_level)

    def training_setup(self, training_args):
        self.dngc_enabled = bool(getattr(training_args, 'dngc', False))
        self.dngc_config = {}
        self.dngc_audit = {}
        if self.dngc_enabled:
            if self.raster_backend != 'urban':
                raise ValueError('DNGC currently requires the controlled Urban RGB backend')
            self.dngc_config = {k: getattr(training_args, k) for k in (
                'dngc_from', 'dngc_warmup', 'dngc_lambda_nc', 'dngc_lambda_ns', 'dngc_lambda_ds')}
            if not 0 <= training_args.dngc_from < training_args.iterations or training_args.dngc_warmup <= 0:
                raise ValueError('Invalid DNGC start or warmup')
            if min(training_args.dngc_lambda_nc, training_args.dngc_lambda_ns, training_args.dngc_lambda_ds) < 0:
                raise ValueError('DNGC loss weights must be nonnegative')
        if training_args.cap_stop and not self.cap_enabled:
            raise ValueError('cap_stop requires CAP to be enabled')
        self.cap_quality_enabled = training_args.cap_quality
        self.cap_quality_audit = {}
        if self.cap_quality_enabled:
            if not self.cap_enabled or self.geometry is None or not self.geometry.active or self.geometry.inference_only:
                raise ValueError('cap_quality requires CAP and full training geometry')
            if not (0 < training_args.cap_quality_curvature <= 1 and 0 < training_args.cap_quality_photo <= 1):
                raise ValueError('CAP quality thresholds must be in (0,1]')
        self.percent_dense = training_args.percent_dense

        self.opacity_accum = torch.zeros((self.get_anchor.shape[0], 1), device="cuda")

        self.offset_gradient_accum = torch.zeros((self.get_anchor.shape[0]*self.n_offsets, 1), device="cuda")
        self.offset_denom = torch.zeros((self.get_anchor.shape[0]*self.n_offsets, 1), device="cuda")
        self.anchor_demon = torch.zeros((self.get_anchor.shape[0], 1), device="cuda")
        
        l = [
            {'params': [self._anchor], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "anchor"},
            {'params': [self._offset], 'lr': training_args.offset_lr_init * self.spatial_lr_scale, "name": "offset"},
            {'params': [self._anchor_feat], 'lr': training_args.feature_lr, "name": "anchor_feat"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"},
            {'params': self.mlp_opacity.parameters(), 'lr': training_args.mlp_opacity_lr_init, "name": "mlp_opacity"},
            {'params': self.mlp_cov.parameters(), 'lr': training_args.mlp_cov_lr_init, "name": "mlp_cov"},
            {'params': self.mlp_color.parameters(), 'lr': training_args.mlp_color_lr_init, "name": "mlp_color"},
        ]
        if self.appearance_dim > 0:
            l.append({'params': self.embedding_appearance.parameters(), 'lr': training_args.appearance_lr_init, "name": "embedding_appearance"})
        if self.clca_enabled:
            l.append({'params': self.mlp_context.parameters(), 'lr': training_args.mlp_color_lr_init,
                      'name': 'mlp_context'})
        if self.use_feat_bank:
            l.append({'params': self.mlp_feature_bank.parameters(), 'lr': training_args.mlp_featurebank_lr_init, "name": "mlp_featurebank"})
        if self.cap_enabled:
            self.cap_frozen = False
            if not 0 <= training_args.cap_start < training_args.iterations:
                raise ValueError('CAP start must be within the training interval')
            if training_args.cap_stop and not (training_args.cap_start < training_args.cap_stop < training_args.iterations
                                              and training_args.cap_stop >= training_args.update_until):
                raise ValueError('cap_stop must be after cap_start, at or after update_until, and before iterations')
            if min(training_args.cap_growing_interval, training_args.cap_prune_interval,
                   training_args.cap_refresh_interval) <= 0:
                raise ValueError('CAP intervals must be positive')
            if min(training_args.lambda_mask, training_args.mask_score_lr, training_args.weights_scale) <= 0:
                raise ValueError('CAP loss weight, learning rate and contribution scale must be positive')
            self.cap_config = {name: getattr(training_args, name) for name in (
                'lambda_mask', 'mask_score_lr', 'weights_scale', 'cap_start', 'cap_stop', 'cap_growing_interval',
                'cap_prune_interval', 'cap_refresh_interval', 'start_stat', 'update_from',
                'update_until', 'update_anchor', 'iterations', 'cap_quality',
                'cap_quality_curvature', 'cap_quality_photo')}
            self.weights_max_scaled = self._anchor.new_zeros((len(self._anchor)*self.n_offsets, 1))
            self.weights_max_scaled_pixles = torch.zeros_like(self.weights_max_scaled)
            self.anchor_demon_grad = self._anchor.new_zeros((len(self._anchor), 1))
            l.append({'params': [self._anchor_mask_score_base], 'lr': training_args.mask_score_lr,
                      'name': 'mask_score'})

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        self.anchor_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)
        self.offset_scheduler_args = get_expon_lr_func(lr_init=training_args.offset_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.offset_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.offset_lr_delay_mult,
                                                    max_steps=training_args.offset_lr_max_steps)
        
        self.mlp_opacity_scheduler_args = get_expon_lr_func(lr_init=training_args.mlp_opacity_lr_init,
                                                    lr_final=training_args.mlp_opacity_lr_final,
                                                    lr_delay_mult=training_args.mlp_opacity_lr_delay_mult,
                                                    max_steps=training_args.mlp_opacity_lr_max_steps)
        
        self.mlp_cov_scheduler_args = get_expon_lr_func(lr_init=training_args.mlp_cov_lr_init,
                                                    lr_final=training_args.mlp_cov_lr_final,
                                                    lr_delay_mult=training_args.mlp_cov_lr_delay_mult,
                                                    max_steps=training_args.mlp_cov_lr_max_steps)
        
        self.mlp_color_scheduler_args = get_expon_lr_func(lr_init=training_args.mlp_color_lr_init,
                                                    lr_final=training_args.mlp_color_lr_final,
                                                    lr_delay_mult=training_args.mlp_color_lr_delay_mult,
                                                    max_steps=training_args.mlp_color_lr_max_steps)
        if self.use_feat_bank:
            self.mlp_featurebank_scheduler_args = get_expon_lr_func(lr_init=training_args.mlp_featurebank_lr_init,
                                                        lr_final=training_args.mlp_featurebank_lr_final,
                                                        lr_delay_mult=training_args.mlp_featurebank_lr_delay_mult,
                                                        max_steps=training_args.mlp_featurebank_lr_max_steps)
        if self.appearance_dim > 0:
            self.appearance_scheduler_args = get_expon_lr_func(lr_init=training_args.appearance_lr_init,
                                                        lr_final=training_args.appearance_lr_final,
                                                        lr_delay_mult=training_args.appearance_lr_delay_mult,
                                                        max_steps=training_args.appearance_lr_max_steps)

    def update_learning_rate(self, iteration):
        ''' Learning rate scheduling per step '''
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "offset":
                lr = self.offset_scheduler_args(iteration)
                param_group['lr'] = lr
            if param_group["name"] == "anchor":
                lr = self.anchor_scheduler_args(iteration)
                param_group['lr'] = lr
            if param_group["name"] == "mlp_opacity":
                lr = self.mlp_opacity_scheduler_args(iteration)
                param_group['lr'] = lr
            if param_group["name"] == "mlp_cov":
                lr = self.mlp_cov_scheduler_args(iteration)
                param_group['lr'] = lr
            if param_group["name"] in ("mlp_color", "mlp_context"):
                lr = self.mlp_color_scheduler_args(iteration)
                param_group['lr'] = lr
            if self.use_feat_bank and param_group["name"] == "mlp_featurebank":
                lr = self.mlp_featurebank_scheduler_args(iteration)
                param_group['lr'] = lr
            if self.appearance_dim > 0 and param_group["name"] == "embedding_appearance":
                lr = self.appearance_scheduler_args(iteration)
                param_group['lr'] = lr
            
    def construct_list_of_attributes(self):
        l = []
        l.append('x')
        l.append('y')
        l.append('z')
        l.append('level')
        l.append('extra_level')
        l.append('info')
        for i in range(self._offset.shape[1]*self._offset.shape[2]):
            l.append('f_offset_{}'.format(i))
        for i in range(self._anchor_feat.shape[1]):
            l.append('f_anchor_feat_{}'.format(i))
        l.append('opacity')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        return l

    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))

        anchor = self._anchor.detach().cpu().numpy()
        levels = self._level.detach().cpu().numpy()
        extra_levels = self._extra_level.unsqueeze(dim=1).detach().cpu().numpy()
        infos = np.zeros_like(levels, dtype=np.float32)
        infos[0, 0] = self.voxel_size
        infos[1, 0] = self.standard_dist

        anchor_feats = self._anchor_feat.detach().cpu().numpy()
        offsets = self._offset.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scales = self._scaling.detach().cpu().numpy()
        rots = self._rotation.detach().cpu().numpy()

        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]

        elements = np.empty(anchor.shape[0], dtype=dtype_full)
        attributes = np.concatenate((anchor, levels, extra_levels, infos, offsets, anchor_feats, opacities, scales, rots), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)
        cache = Path(path).with_suffix('.geometry.pt')
        if self.geometry is not None and self.geometry.cfg.enabled:
            self.geometry.save(cache, self.get_anchor)
        elif cache.exists():
            cache.unlink()

    def plot_levels(self):
        for level in range(self.levels):
            level_mask = (self._level == level).squeeze(dim=1)
            print(f'Level {level}: {torch.sum(level_mask).item()}, Ratio: {torch.sum(level_mask).item()/self._level.shape[0]}')

    def load_ply_sparse_gaussian(self, path):
        plydata = PlyData.read(path)

        anchor = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])),  axis=1).astype(np.float32)
        
        levels = np.asarray(plydata.elements[0]["level"])[... ,np.newaxis].astype(int)
        extra_levels = np.asarray(plydata.elements[0]["extra_level"])[... ,np.newaxis].astype(np.float32)
        self.voxel_size = torch.tensor(plydata.elements[0]["info"][0]).float()
        self.standard_dist = torch.tensor(plydata.elements[0]["info"][1]).float()

        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis].astype(np.float32)

        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key = lambda x: int(x.split('_')[-1]))
        scales = np.zeros((anchor.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name]).astype(np.float32)

        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key = lambda x: int(x.split('_')[-1]))
        rots = np.zeros((anchor.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name]).astype(np.float32)
        
        # anchor_feat
        anchor_feat_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_anchor_feat")]
        anchor_feat_names = sorted(anchor_feat_names, key = lambda x: int(x.split('_')[-1]))
        anchor_feats = np.zeros((anchor.shape[0], len(anchor_feat_names)))
        for idx, attr_name in enumerate(anchor_feat_names):
            anchor_feats[:, idx] = np.asarray(plydata.elements[0][attr_name]).astype(np.float32)

        offset_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_offset")]
        offset_names = sorted(offset_names, key = lambda x: int(x.split('_')[-1]))
        offsets = np.zeros((anchor.shape[0], len(offset_names)))
        for idx, attr_name in enumerate(offset_names):
            offsets[:, idx] = np.asarray(plydata.elements[0][attr_name]).astype(np.float32)
        offsets = offsets.reshape((offsets.shape[0], 3, -1))
        
        self._anchor_feat = nn.Parameter(torch.tensor(anchor_feats, dtype=torch.float, device="cuda").requires_grad_(True))
        self._level = torch.tensor(levels, dtype=torch.int, device="cuda")
        self._extra_level = torch.tensor(extra_levels, dtype=torch.float, device="cuda").squeeze(dim=1)
        self._offset = nn.Parameter(torch.tensor(offsets, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._anchor = nn.Parameter(torch.tensor(anchor, dtype=torch.float, device="cuda").requires_grad_(True))
        self._scaling = nn.Parameter(torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True))
        self._opacity = nn.Parameter(torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(False))
        self._rotation = nn.Parameter(torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(False))
        self._anchor_mask = torch.ones(self._anchor.shape[0], dtype=torch.bool, device="cuda")
        self.levels = torch.max(self._level) - torch.min(self._level) + 1

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors


    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if  'mlp' in group['name'] or \
                'conv' in group['name'] or \
                'feat_base' in group['name'] or \
                'embedding' in group['name']:
                continue
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors


    # CAP equations and sampling follow Urban-GS 19a51d7, whole-anchor path.
    def get_view_mask(self, mask_score):
        return nn.functional.gumbel_softmax(nn.functional.log_softmax(mask_score, dim=-1), hard=True)[:, 0:1]

    @torch.no_grad()
    def cap_quality_mask(self):
        if not self.cap_quality_enabled or self.cap_frozen:
            return torch.zeros(len(self._anchor), dtype=torch.bool, device=self._anchor.device)
        return (self.geometry.quality_mask(self.cap_config['cap_quality_curvature'],
                                          self.cap_config['cap_quality_photo'])
                & (self.anchor_demon_grad.reshape(-1) > 10))

    def protect_cap_samples(self, sampled, visible):
        if not self.cap_quality_enabled:
            return sampled
        protected = self.cap_quality_mask()[visible, None]
        key = 'forced_keep_anchor_samples'
        self.cap_quality_audit[key] = self.cap_quality_audit.get(key, 0) + int(protected.sum())
        return torch.where(protected, torch.ones_like(sampled), sampled)

    @torch.no_grad()
    def filter_cap_prune(self, mask, reason):
        if not self.cap_quality_enabled:
            return mask
        # Never protect a completely noncontributing anchor from physical deletion.
        contributing = self.weights_max_scaled.reshape(-1, self.n_offsets).amax(-1) > 0
        protected = self.cap_quality_mask() & contributing
        blocked = mask & protected
        for suffix, value in [('candidates', int(mask.sum())), ('blocked', int(blocked.sum())),
                              ('removed', int((mask & ~protected).sum()))]:
            key = reason + '_' + suffix
            self.cap_quality_audit[key] = self.cap_quality_audit.get(key, 0) + value
        return mask & ~protected

    def cap_loss(self, opt):
        if self.cap_frozen:
            raise RuntimeError('CAP loss is disabled during fixed-anchor refinement')
        gs_mask = self.get_view_mask(self._anchor_mask_score_base)
        weights = self.weights_max_scaled.view(-1, self.n_offsets).detach()
        pixel_cal = self.weights_max_scaled_pixles.view(-1, self.n_offsets)
        valid_demon = self.anchor_demon_grad > 10
        weights = weights / (pixel_cal + 1e-5) / 1000
        weights = (weights * opt.weights_scale).clamp(0, 1)
        valid_num = (weights > 0).sum(dim=-1) + 1e-5
        weights_mean = 1 - weights.sum(dim=-1) / valid_num
        if self.cap_quality_enabled:
            weights_mean = torch.where(self.cap_quality_mask(), torch.zeros_like(weights_mean), weights_mean)
        return (weights_mean[..., None] * gs_mask * valid_demon).mean()

    @torch.no_grad()
    def reset_weight_max(self):
        self.weights_max_scaled.zero_()
        self.weights_max_scaled_pixles = torch.zeros_like(self.weights_max_scaled, dtype=torch.int32)

    @torch.no_grad()
    def update_cap_statistics(self, render_pkg, with_grad=True):
        visible = render_pkg['visibility_filter']
        ids = render_pkg['slot_ids'][visible]
        pixels = render_pkg['pixels_num'].reshape(-1, 1)
        weights_scaled = render_pkg['weights_scaled'].reshape(-1, 1) / (pixels + 1e-5)
        self.weights_max_scaled[ids] += pixels[visible] * weights_scaled[visible]
        self.weights_max_scaled_pixles[ids] += pixels[visible].to(self.weights_max_scaled_pixles.dtype)
        if with_grad:
            grad = render_pkg['viewspace_points'].grad
            if grad is None:
                raise RuntimeError('CAP requires retained screen-space gradients after densification too')
            grad = grad.reshape(-1, grad.shape[-1])[:, :2] * render_pkg['gradient_scale']
            offset_grads = torch.zeros_like(self.weights_max_scaled)
            offset_grads[ids] = torch.linalg.vector_norm(grad[visible], dim=-1, keepdim=True)
            anchor_grad = offset_grads.reshape(-1, self.n_offsets).sum(dim=-1)
            self.anchor_demon_grad[anchor_grad > 0] += 1

    @torch.no_grad()
    def prune_with_gs_mask(self):
        scores = self._anchor_mask_score_base.unsqueeze(0).expand(10, -1, -1)
        res = nn.functional.gumbel_softmax(nn.functional.log_softmax(scores, dim=-1), hard=True)[:, :, 0].sum(0)
        prune_mask = res == 0.
        prune_mask = self.filter_cap_prune(prune_mask, 'mask')
        count = int(prune_mask.sum())
        self.prune_anchor(prune_mask)
        return count

    # statis grad information to guide liftting.
    def training_statis(self, viewspace_point_tensor, opacity, update_filter, offset_selection_mask, anchor_visible_mask, gradient_scale=None):
        # update opacity stats
        temp_opacity = opacity.clone().view(-1).detach()
        temp_opacity[temp_opacity<0] = 0
        
        temp_opacity = temp_opacity.view([-1, self.n_offsets])
        self.opacity_accum[anchor_visible_mask] += temp_opacity.sum(dim=1, keepdim=True)
        
        # update anchor visiting statis
        self.anchor_demon[anchor_visible_mask] += 1

        # update neural gaussian statis
        anchor_visible_mask = anchor_visible_mask.unsqueeze(dim=1).repeat([1, self.n_offsets]).view(-1)
        combined_mask = torch.zeros_like(self.offset_gradient_accum, dtype=torch.bool).squeeze(dim=1)
        combined_mask[anchor_visible_mask] = offset_selection_mask
        temp_mask = combined_mask.clone()
        combined_mask[temp_mask] = update_filter
        
        grad = viewspace_point_tensor.grad.reshape(-1, viewspace_point_tensor.shape[-1])[:, :2]
        if gradient_scale is not None:
            grad = grad * gradient_scale
        grad_norm = torch.norm(grad[update_filter], dim=-1, keepdim=True)
        self.offset_gradient_accum[combined_mask] += grad_norm
        self.offset_denom[combined_mask] += 1
        
    def _prune_anchor_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if  'mlp' in group['name'] or \
                'conv' in group['name'] or \
                'feat_base' in group['name'] or \
                'embedding' in group['name']:
                continue

            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                self.optimizer.state[group['params'][0]] = stored_state
                if group['name'] == "scaling":
                    scales = group["params"][0]
                    temp = scales[:,3:]
                    temp[temp>0.05] = 0.05
                    group["params"][0][:,3:] = temp
                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                if group['name'] == "scaling":
                    scales = group["params"][0]
                    temp = scales[:,3:]
                    temp[temp>0.05] = 0.05
                    group["params"][0][:,3:] = temp
                optimizable_tensors[group["name"]] = group["params"][0]
            
        return optimizable_tensors

    @torch.no_grad()
    def record_clca_prune(self, mask):
        if not self.clca_enabled or not hasattr(self, '_clca_visible'):
            return
        # Diagnose last training view's context change without affecting decisions.
        visible = torch.zeros_like(mask)
        visible[:len(self._clca_visible)] = self._clca_visible
        audit = self.clca_audit
        if (visible & mask).any():
            audit['prune_events'] = audit.get('prune_events', 0) + 1
            audit['removed_visible'] = audit.get('removed_visible', 0) + int((visible & mask).sum())
            for level in torch.unique(self._level[visible]):
                before = visible & (self._level[:, 0] == level)
                after = before & ~mask
                if not after.any():
                    audit['lost_visible_levels'] = audit.get('lost_visible_levels', 0) + 1
                    continue
                shift = float((self._anchor_feat[before].mean(0) - self._anchor_feat[after].mean(0)).square().mean().sqrt())
                audit['level_comparisons'] = audit.get('level_comparisons', 0) + 1
                audit['level_mean_shift_sum'] = audit.get('level_mean_shift_sum', 0.) + shift
                audit['level_mean_shift_max'] = max(audit.get('level_mean_shift_max', 0.), shift)
        self._clca_visible = visible[~mask]

    def prune_anchor(self,mask):
        if self.cap_frozen:
            raise RuntimeError('Anchor deletion is disabled during CAP refinement')
        valid_points_mask = ~mask
        if self.cap_enabled and int(valid_points_mask.sum()) < 2:
            raise RuntimeError('CAP would leave fewer than two anchors; the current PLY format cannot encode this. No fallback pruning applied.')

        self.record_clca_prune(mask)

        for name in ('offset_denom', 'offset_gradient_accum', 'weights_max_scaled', 'weights_max_scaled_pixles'):
            if hasattr(self, name):
                value = getattr(self, name).reshape(-1, self.n_offsets)[valid_points_mask]
                setattr(self, name, value.reshape(-1, 1))
        for name in ('opacity_accum', 'anchor_demon', 'anchor_demon_grad'):
            if hasattr(self, name):
                setattr(self, name, getattr(self, name)[valid_points_mask])

        if self.geometry is not None:
            self.geometry.prune(valid_points_mask)

        optimizable_tensors = self._prune_anchor_optimizer(valid_points_mask)

        self._anchor = optimizable_tensors["anchor"]
        self._offset = optimizable_tensors["offset"]
        self._anchor_feat = optimizable_tensors["anchor_feat"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        self._level = self._level[valid_points_mask]    
        self._extra_level = self._extra_level[valid_points_mask]
        if self.cap_enabled:
            self._anchor_mask_score_base = optimizable_tensors['mask_score']
        for name in ('_anchor_mask', '_prog_ratio', 'transition_mask'):
            if hasattr(self, name):
                setattr(self, name, getattr(self, name)[valid_points_mask])
    
    def get_remove_duplicates(self, grid_coords, selected_grid_coords_unique, use_chunk = True):
        if use_chunk:
            chunk_size = 4096
            max_iters = grid_coords.shape[0] // chunk_size + (1 if grid_coords.shape[0] % chunk_size != 0 else 0)
            remove_duplicates_list = []
            for i in range(max_iters):
                cur_remove_duplicates = (selected_grid_coords_unique.unsqueeze(1) == grid_coords[i*chunk_size:(i+1)*chunk_size, :]).all(-1).any(-1).view(-1)
                remove_duplicates_list.append(cur_remove_duplicates)
            remove_duplicates = reduce(torch.logical_or, remove_duplicates_list)
        else:
            remove_duplicates = (selected_grid_coords_unique.unsqueeze(1) == grid_coords).all(-1).any(-1).view(-1)
        return remove_duplicates
    
    def anchor_growing(self, iteration, grads, threshold, update_ratio, extra_ratio, extra_up, offset_mask):
        if self.cap_frozen:
            raise RuntimeError('Anchor growth is disabled during CAP refinement')
        init_length = self.get_anchor.shape[0]
        grads[~offset_mask] = 0.0
        anchor_grads = torch.sum(grads.reshape(-1, self.n_offsets), dim=-1) / (torch.sum(offset_mask.reshape(-1, self.n_offsets), dim=-1) + 1e-6)
        for cur_level in range(self.levels):
            update_value = self.fork ** update_ratio
            level_mask = (self.get_level == cur_level).squeeze(dim=1)
            level_ds_mask = (self.get_level == cur_level + 1).squeeze(dim=1)
            if torch.sum(level_mask) == 0:
                continue
            cur_size = self.voxel_size / (float(self.fork) ** cur_level)
            ds_size = cur_size / self.fork
            # update threshold
            cur_threshold = threshold * (update_value ** cur_level)
            ds_threshold = cur_threshold * update_value
            extra_threshold = cur_threshold * extra_ratio
            # mask from grad threshold
            candidate_mask = (grads >= cur_threshold) & (grads < ds_threshold)
            candidate_ds_mask = (grads >= ds_threshold)
            candidate_extra_mask = (anchor_grads >= extra_threshold)

            length_inc = self.get_anchor.shape[0] - init_length
            if length_inc > 0 :
                candidate_mask = torch.cat([candidate_mask, torch.zeros(length_inc * self.n_offsets, dtype=torch.bool, device='cuda')], dim=0)
                candidate_ds_mask = torch.cat([candidate_ds_mask, torch.zeros(length_inc * self.n_offsets, dtype=torch.bool, device='cuda')], dim=0)
                candidate_extra_mask = torch.cat([candidate_extra_mask, torch.zeros(length_inc, dtype=torch.bool, device='cuda')], dim=0)   
            
            repeated_mask = repeat(level_mask, 'n -> (n k)', k=self.n_offsets)
            candidate_mask = torch.logical_and(candidate_mask, repeated_mask)
            candidate_ds_mask = torch.logical_and(candidate_ds_mask, repeated_mask)
            if ~self.progressive or iteration > self.coarse_intervals[-1]:
                self._extra_level += extra_up * candidate_extra_mask.float()    

            growth_offsets = self._offset * self.get_scaling[:,:3].unsqueeze(dim=1)
            if self.geometry is not None and self.geometry.active:
                # Use the same spatial constraints during growth as during rendering.
                # A growth candidate's gradient ranks its offsets for the count budget.
                priorities = torch.zeros((len(self.get_anchor), self.n_offsets), device=growth_offsets.device)
                priorities[:init_length] = grads.reshape(init_length, self.n_offsets) + 1e-12
                all_visible = torch.ones(len(self.get_anchor), dtype=torch.bool, device=growth_offsets.device)
                admitted, growth_offsets = self.geometry.generation(priorities, growth_offsets, all_visible)
                candidate_mask &= admitted.flatten() > 0
                candidate_ds_mask &= admitted.flatten() > 0
            all_xyz = self.get_anchor.unsqueeze(dim=1) + growth_offsets

            grid_coords = torch.round((self.get_anchor[level_mask]-self.init_pos)/cur_size).int()
            selected_xyz = all_xyz.view([-1, 3])[candidate_mask]
            selected_grid_coords = torch.round((selected_xyz-self.init_pos)/cur_size).int()
            selected_grid_coords_unique, inverse_indices = torch.unique(selected_grid_coords, return_inverse=True, dim=0)
            if selected_grid_coords_unique.shape[0] > 0 and grid_coords.shape[0] > 0:
                remove_duplicates = self.get_remove_duplicates(grid_coords, selected_grid_coords_unique)
                remove_duplicates = ~remove_duplicates
                candidate_anchor = selected_grid_coords_unique[remove_duplicates]*cur_size+self.init_pos
                new_level = torch.ones(candidate_anchor.shape[0], dtype=torch.int, device='cuda') * cur_level
                candidate_anchor, new_level, _, weed_mask = self.weed_out(candidate_anchor, new_level)
                remove_duplicates_clone = remove_duplicates.clone()
                remove_duplicates[remove_duplicates_clone] = weed_mask
            else:
                candidate_anchor = torch.zeros([0, 3], dtype=torch.float, device='cuda')
                remove_duplicates = torch.ones([0], dtype=torch.bool, device='cuda')
                new_level = torch.zeros([0], dtype=torch.int, device='cuda')

            if (~self.progressive or iteration > self.coarse_intervals[-1]) and cur_level < self.levels - 1:
                grid_coords_ds = torch.round((self.get_anchor[level_ds_mask]-self.init_pos)/ds_size).int()
                selected_xyz_ds = all_xyz.view([-1, 3])[candidate_ds_mask]
                selected_grid_coords_ds = torch.round((selected_xyz_ds-self.init_pos)/ds_size).int()
                selected_grid_coords_unique_ds, inverse_indices_ds = torch.unique(selected_grid_coords_ds, return_inverse=True, dim=0)
                if selected_grid_coords_unique_ds.shape[0] > 0 and grid_coords_ds.shape[0] > 0:
                    remove_duplicates_ds = self.get_remove_duplicates(grid_coords_ds, selected_grid_coords_unique_ds)
                    remove_duplicates_ds = ~remove_duplicates_ds
                    candidate_anchor_ds = selected_grid_coords_unique_ds[remove_duplicates_ds]*ds_size+self.init_pos
                    new_level_ds = torch.ones(candidate_anchor_ds.shape[0], dtype=torch.int, device='cuda') * (cur_level + 1)
                    candidate_anchor_ds, new_level_ds, _, weed_ds_mask = self.weed_out(candidate_anchor_ds, new_level_ds)
                    remove_duplicates_ds_clone = remove_duplicates_ds.clone()
                    remove_duplicates_ds[remove_duplicates_ds_clone] = weed_ds_mask
                else:
                    candidate_anchor_ds = torch.zeros([0, 3], dtype=torch.float, device='cuda')
                    remove_duplicates_ds = torch.ones([0], dtype=torch.bool, device='cuda')
                    new_level_ds = torch.zeros([0], dtype=torch.int, device='cuda')
            else:
                candidate_anchor_ds = torch.zeros([0, 3], dtype=torch.float, device='cuda')
                remove_duplicates_ds = torch.ones([0], dtype=torch.bool, device='cuda')
                new_level_ds = torch.zeros([0], dtype=torch.int, device='cuda')

            if candidate_anchor.shape[0] + candidate_anchor_ds.shape[0] > 0:
                
                new_anchor = torch.cat([candidate_anchor, candidate_anchor_ds], dim=0)
                new_level = torch.cat([new_level, new_level_ds]).unsqueeze(dim=1).float().cuda()
                
                new_feat = self._anchor_feat.unsqueeze(dim=1).repeat([1, self.n_offsets, 1]).view([-1, self.feat_dim])[candidate_mask]
                feat_result = scatter_max(new_feat, inverse_indices.unsqueeze(1).expand(-1, new_feat.size(1)), dim=0)
                if self.cap_enabled:
                    sources = torch.arange(len(self._anchor), device=self._anchor.device).repeat_interleave(self.n_offsets)
                    # Match Urban-GS's first-feature-channel source selection for both growth routes.
                    parent = sources[candidate_mask][feat_result[1][:, 0]][remove_duplicates]
                    if len(candidate_anchor_ds):
                        ds_sources = sources[candidate_ds_mask]
                        ds_features = self._anchor_feat[ds_sources]
                        ds_result = scatter_max(ds_features, inverse_indices_ds[:, None].expand_as(ds_features), dim=0)
                        parent_ds = ds_sources[ds_result[1][:, 0]][remove_duplicates_ds]
                        parent = torch.cat((parent, parent_ds))
                    new_mask_scores = self._anchor_mask_score_base[parent].detach()
                new_feat = feat_result[0][remove_duplicates]
                new_feat_ds = torch.zeros([candidate_anchor_ds.shape[0], self.feat_dim], dtype=torch.float, device='cuda')
                new_feat = torch.cat([new_feat, new_feat_ds], dim=0)
                
                new_scaling = torch.ones_like(candidate_anchor).repeat([1,2]).float().cuda()*cur_size # *0.05
                new_scaling_ds = torch.ones_like(candidate_anchor_ds).repeat([1,2]).float().cuda()*ds_size # *0.05
                new_scaling = torch.cat([new_scaling, new_scaling_ds], dim=0)
                new_scaling = torch.log(new_scaling)
                
                new_rotation = torch.zeros([candidate_anchor.shape[0], 4], dtype=torch.float, device='cuda')
                new_rotation_ds = torch.zeros([candidate_anchor_ds.shape[0], 4], dtype=torch.float, device='cuda')
                new_rotation = torch.cat([new_rotation, new_rotation_ds], dim=0)
                new_rotation[:,0] = 1.0

                new_opacities = inverse_sigmoid(0.1 * torch.ones((candidate_anchor.shape[0], 1), dtype=torch.float, device="cuda"))
                new_opacities_ds = inverse_sigmoid(0.1 * torch.ones((candidate_anchor_ds.shape[0], 1), dtype=torch.float, device="cuda"))
                new_opacities = torch.cat([new_opacities, new_opacities_ds], dim=0)

                new_offsets = torch.zeros_like(candidate_anchor).unsqueeze(dim=1).repeat([1,self.n_offsets,1]).float().cuda()
                new_offsets_ds = torch.zeros_like(candidate_anchor_ds).unsqueeze(dim=1).repeat([1,self.n_offsets,1]).float().cuda()
                new_offsets = torch.cat([new_offsets, new_offsets_ds], dim=0)

                new_extra_level = torch.zeros(candidate_anchor.shape[0], dtype=torch.float, device='cuda')
                new_extra_level_ds = torch.zeros(candidate_anchor_ds.shape[0], dtype=torch.float, device='cuda')
                new_extra_level = torch.cat([new_extra_level, new_extra_level_ds])
                
                d = {
                    "anchor": new_anchor,
                    "scaling": new_scaling,
                    "rotation": new_rotation,
                    "anchor_feat": new_feat,
                    "offset": new_offsets,
                    "opacity": new_opacities,
                }   
                if self.cap_enabled:
                    d['mask_score'] = new_mask_scores
                    for name in ('weights_max_scaled', 'weights_max_scaled_pixles'):
                        value = getattr(self, name)
                        setattr(self, name, torch.cat((value, value.new_zeros((len(new_anchor)*self.n_offsets, 1)))))
                    self.anchor_demon_grad = torch.cat((self.anchor_demon_grad, new_anchor.new_zeros((len(new_anchor), 1))))

                temp_anchor_demon = torch.cat([self.anchor_demon, torch.zeros([new_opacities.shape[0], 1], device='cuda').float()], dim=0)
                del self.anchor_demon
                self.anchor_demon = temp_anchor_demon

                temp_opacity_accum = torch.cat([self.opacity_accum, torch.zeros([new_opacities.shape[0], 1], device='cuda').float()], dim=0)
                del self.opacity_accum
                self.opacity_accum = temp_opacity_accum

                torch.cuda.empty_cache()
                
                optimizable_tensors = self.cat_tensors_to_optimizer(d)
                self._anchor = optimizable_tensors["anchor"]
                self._scaling = optimizable_tensors["scaling"]
                self._rotation = optimizable_tensors["rotation"]
                self._anchor_feat = optimizable_tensors["anchor_feat"]
                self._offset = optimizable_tensors["offset"]
                self._opacity = optimizable_tensors["opacity"]
                if self.cap_enabled:
                    self._anchor_mask_score_base = optimizable_tensors['mask_score']
                self._level = torch.cat([self._level, new_level], dim=0)
                self._extra_level = torch.cat([self._extra_level, new_extra_level], dim=0)
                for name in ('_anchor_mask', '_prog_ratio', 'transition_mask'):
                    if hasattr(self, name):
                        delattr(self, name)
                if self.geometry is not None:
                    self.geometry.grow(new_anchor.shape[0])

    def adjust_anchor(self, iteration, check_interval=100, success_threshold=0.8, grad_threshold=0.0002, update_ratio=0.5, extra_ratio=4.0, extra_up=0.25, min_opacity=0.005):
        # # adding anchors
        grads = self.offset_gradient_accum / self.offset_denom # [N*k, 1]
        grads[grads.isnan()] = 0.0
        grads_norm = torch.norm(grads, dim=-1)
        offset_mask = (self.offset_denom > check_interval*success_threshold*0.5).squeeze(dim=1)
        
        self.anchor_growing(iteration, grads_norm, grad_threshold, update_ratio, extra_ratio, extra_up, offset_mask)
        
        # update offset_denom
        self.offset_denom[offset_mask] = 0
        padding_offset_demon = torch.zeros([self.get_anchor.shape[0]*self.n_offsets - self.offset_denom.shape[0], 1],
                                           dtype=torch.int32, 
                                           device=self.offset_denom.device)
        self.offset_denom = torch.cat([self.offset_denom, padding_offset_demon], dim=0)

        self.offset_gradient_accum[offset_mask] = 0
        padding_offset_gradient_accum = torch.zeros([self.get_anchor.shape[0]*self.n_offsets - self.offset_gradient_accum.shape[0], 1],
                                           dtype=torch.int32, 
                                           device=self.offset_gradient_accum.device)
        self.offset_gradient_accum = torch.cat([self.offset_gradient_accum, padding_offset_gradient_accum], dim=0)
        
        # # prune anchors
        prune_mask = (self.opacity_accum < min_opacity*self.anchor_demon).squeeze(dim=1)
        anchors_mask = (self.anchor_demon > check_interval*success_threshold).squeeze(dim=1) # [N, 1]
        prune_mask = torch.logical_and(prune_mask, anchors_mask) # [N] 
        prune_mask = self.filter_cap_prune(prune_mask, 'native_opacity')
        
        # update opacity accum 
        if anchors_mask.sum()>0:
            self.opacity_accum[anchors_mask] = torch.zeros([anchors_mask.sum(), 1], device='cuda').float()
            self.anchor_demon[anchors_mask] = torch.zeros([anchors_mask.sum(), 1], device='cuda').float()
        
        if prune_mask.shape[0]>0:
            self.prune_anchor(prune_mask)

    def save_mlp_checkpoints(self, path, mode = 'split'):#split or unite
        mkdir_p(os.path.dirname(path))
        if mode == 'split':
            self.eval()
            opacity_mlp = torch.jit.trace(self.mlp_opacity, (torch.rand(1, self.feat_dim+self.view_dim+self.opacity_dist_dim+self.level_dim).cuda()))
            opacity_mlp.save(os.path.join(path, 'opacity_mlp.pt'))
            cov_mlp = torch.jit.trace(self.mlp_cov, (torch.rand(1, self.feat_dim+self.view_dim+self.cov_dist_dim+self.level_dim).cuda()))
            cov_mlp.save(os.path.join(path, 'cov_mlp.pt'))
            color_mlp = torch.jit.trace(self.mlp_color, (torch.rand(1, self.feat_dim+self.view_dim+self.color_dist_dim+self.appearance_dim+self.level_dim).cuda()))
            color_mlp.save(os.path.join(path, 'color_mlp.pt'))
            if self.clca_enabled:
                context_mlp = torch.jit.trace(self.mlp_context, torch.rand(1, self.feat_dim * 3).cuda())
                context_mlp.save(os.path.join(path, 'context_mlp.pt'))
            if self.use_feat_bank:
                feature_bank_mlp = torch.jit.trace(self.mlp_feature_bank, (torch.rand(1, 3+self.level_dim).cuda()))
                feature_bank_mlp.save(os.path.join(path, 'feature_bank_mlp.pt'))
            if self.appearance_dim > 0:
                emd = torch.jit.trace(self.embedding_appearance, (torch.zeros((1,), dtype=torch.long).cuda()))
                emd.save(os.path.join(path, 'embedding_appearance.pt'))
            self.train()
        elif mode == 'unite':
            param_dict = {}
            param_dict['opacity_mlp'] = self.mlp_opacity.state_dict()
            param_dict['cov_mlp'] = self.mlp_cov.state_dict()
            param_dict['color_mlp'] = self.mlp_color.state_dict()
            if self.clca_enabled:
                param_dict['context_mlp'] = self.mlp_context.state_dict()
            if self.use_feat_bank:
                param_dict['feature_bank_mlp'] = self.mlp_feature_bank.state_dict()
            if self.appearance_dim > 0:
                param_dict['appearance'] = self.embedding_appearance.state_dict()
            torch.save(param_dict, os.path.join(path, 'checkpoints.pth'))
        else:
            raise NotImplementedError


    def load_mlp_checkpoints(self, path, mode = 'split'):#split or unite
        if mode == 'split':
            self.mlp_opacity = torch.jit.load(os.path.join(path, 'opacity_mlp.pt')).cuda()
            self.mlp_cov = torch.jit.load(os.path.join(path, 'cov_mlp.pt')).cuda()
            self.mlp_color = torch.jit.load(os.path.join(path, 'color_mlp.pt')).cuda()
            if self.clca_enabled:
                self.mlp_context = torch.jit.load(os.path.join(path, 'context_mlp.pt')).cuda()
            elif os.path.exists(os.path.join(path, 'context_mlp.pt')):
                raise ValueError('Model contains CLCA weights but its configuration disables CLCA')
            if self.use_feat_bank:
                self.mlp_feature_bank = torch.jit.load(os.path.join(path, 'feature_bank_mlp.pt')).cuda()
            if self.appearance_dim > 0:
                self.embedding_appearance = torch.jit.load(os.path.join(path, 'embedding_appearance.pt')).cuda()
        elif mode == 'unite':
            checkpoint = torch.load(os.path.join(path, 'checkpoints.pth'))
            self.mlp_opacity.load_state_dict(checkpoint['opacity_mlp'])
            self.mlp_cov.load_state_dict(checkpoint['cov_mlp'])
            self.mlp_color.load_state_dict(checkpoint['color_mlp'])
            if self.clca_enabled:
                self.mlp_context.load_state_dict(checkpoint['context_mlp'])
            elif 'context_mlp' in checkpoint:
                raise ValueError('Model contains CLCA weights but its configuration disables CLCA')
            if self.use_feat_bank:
                self.mlp_feature_bank.load_state_dict(checkpoint['feature_bank_mlp'])
            if self.appearance_dim > 0:
                self.embedding_appearance.load_state_dict(checkpoint['appearance'])
        else:
            raise NotImplementedError
