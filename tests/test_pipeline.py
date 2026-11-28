import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
import trimesh
import yaml

from data.dataset import CachedShape
from data.preprocess.contours import pack_contours
from main.inference import export_reconstruction
from main.model import SurfaceField
from main.train import learning_rate
from utils.geometry import query_sdf
from utils.paths import ROOT, TEMP, VMR_MANIFEST, project_output


class OffsetSphere:
    def query(self, xyz, latent):
        center = xyz.new_tensor([0.25, -0.15, 0.35])
        return (xyz - center).norm(dim=-1) - 0.3


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        TEMP.mkdir(exist_ok=True)
        torch.set_num_threads(2)

    def test_exp_configuration(self):
        manifest = json.loads(VMR_MANIFEST.read_text())
        counts = {split: sum(row['split'] == split for row in manifest['models'])
                  for split in ('train', 'val', 'test')}
        self.assertEqual(counts, {'train': 169, 'val': 24, 'test': 48})
        config = yaml.safe_load((ROOT / 'main/config.yaml').read_text())
        self.assertAlmostEqual(learning_rate(1, config['train']), 1e-6)
        self.assertAlmostEqual(learning_rate(2000, config['train']), 1e-4)
        self.assertAlmostEqual(learning_rate(200000, config['train']), 1e-6)

    def test_deterministic_surface_model_and_legacy_keys(self):
        model = SurfaceField()
        original = {f'core.{key}': value for key, value in model.state_dict().items()}
        original['core.cross_attn1.ln_1.bias'] = torch.zeros(768)
        original['core.aug_matrix'] = torch.eye(3)
        model.load_checkpoint({'model_state': original})
        self.assertEqual(tuple(model.output_proj1.weight.shape), (2, 768))
        self.assertEqual(len(model.self_attn.layers), 8)
        self.assertEqual(len(model.decoder.layers), 16)
        self.assertEqual(model.pre_kl.out_features, 32)

        torch.manual_seed(0)
        with torch.no_grad():
            prediction = model(torch.randn(1, 16, 6), torch.randn(1, 8, 3), 4)
        self.assertEqual(prediction.shape, (1, 8))
        self.assertTrue(torch.isfinite(prediction).all())

    def test_vmr_sampling(self):
        settings = json.loads(VMR_MANIFEST.read_text())['settings']
        settings.update(resolution=32, input_points=128, queries=128)
        center = np.zeros(3)
        row = dict(model='sphere', cache='sphere', center=center.tolist(), world_scale=1.0,
                   base_bounds=[[-0.6] * 3, [0.6] * 3])
        truth = trimesh.creation.icosphere(radius=0.6, subdivisions=2)
        cdf = np.cumsum(truth.area_faces)
        cdf /= cdf[-1]
        z = np.linspace(-0.5, 0.5, 12)
        origins = np.column_stack((np.zeros((len(z), 2)), z))
        theta = np.arange(24) * (2 * np.pi / 24)
        loops = [np.column_stack((np.sqrt(0.6**2 - height**2) * np.cos(theta),
                                  np.sqrt(0.6**2 - height**2) * np.sin(theta),
                                  np.full_like(theta, height))) for height in z]
        normals = np.repeat([[0.0, 0.0, 1.0]], len(z), axis=0)
        axis = np.linspace(-1, 1, settings['resolution'], dtype='f4')
        volume = np.sqrt(axis[:, None, None]**2 + axis[None, :, None]**2 + axis[None, None, :]**2) - 0.6
        with TemporaryDirectory(dir=TEMP) as directory:
            root = Path(directory)
            cache = root / row['cache']
            cache.mkdir()
            np.savez(cache / 'geometry.npz', gt_vertices=truth.vertices.astype('f4'),
                     gt_faces=truth.faces.astype('i4'), face_cdf=cdf)
            np.savez(cache / 'contours.npz',
                     **pack_contours(loops, np.arange(len(z)), origins, normals, center, 1.0))
            np.save(cache / 'sdf_512.npy', volume)
            shape = CachedShape(row, root, 'cpu', settings)
            cloud, points, target, distance = shape.sample(2, 7)
            torch.testing.assert_close(cloud, shape.sample(2, 7)[0], rtol=0, atol=0)
            self.assertEqual(tuple(cloud.shape), (128, 6))
            self.assertEqual(tuple(points.shape), (128, 3))
            self.assertTrue((distance[:32] < 0).all())
            self.assertTrue((distance[32:64] > 0).all())
            torch.testing.assert_close(target, distance.clamp(-0.015, 0.015) / 0.015)
            (cache / 'geometry.npz').unlink()
            (cache / 'sdf_512.npy').unlink()
            contour_input = CachedShape(row, root, 'cpu', settings, load_sdf=False)
            sparse, _, _ = contour_input.input_for(0, 0, full=True, sparse=True)
            torch.testing.assert_close(sparse[:, 2], torch.full((128,), float(z[4])))

    def test_chunked_sdf_and_mesh_export(self):
        latent = torch.zeros(1)
        field = query_sdf(OffsetSphere(), latent, 25, 401, 0.015)
        row = dict(center=[10.0, -2.0, 3.0], world_scale=4.0)
        with TemporaryDirectory(dir=TEMP) as directory:
            mesh, report = export_reconstruction(field, row, directory)
            self.assertEqual(report['status'], 'ok')
            self.assertEqual(report['axis_order'], 'XYZ')
            np.testing.assert_allclose(mesh.bounds.mean(axis=0), [0.25, -0.15, 0.35], atol=0.01)
            world_mesh = trimesh.load(Path(directory) / 'mesh_world.ply', process=False)
            np.testing.assert_allclose(world_mesh.vertices, mesh.vertices * 4 + row['center'], atol=1e-6)
            np.testing.assert_array_equal(np.load(Path(directory) / 'sdf_model.npy'), field)
            _, empty = export_reconstruction(np.ones_like(field), row, directory)
            self.assertEqual(empty['status'], 'no_zero_level')
            self.assertFalse((Path(directory) / 'mesh_model.ply').exists())

    def test_output_stays_in_project(self):
        with self.assertRaises(ValueError):
            project_output(ROOT.parent / 'DualBrep')


if __name__ == '__main__':
    unittest.main()
