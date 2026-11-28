"""CUDA mesh distance queries used only by the offline cache preparer."""
import warp as wp


@wp.kernel
def grid_sdf(mesh: wp.uint64, resolution: int, z_start: int, output: wp.array(dtype=wp.float32)):
    i = wp.tid()
    x = i % resolution
    y = (i // resolution) % resolution
    z = i // (resolution * resolution) + z_start
    spacing = 2.0 / float(resolution - 1)
    point = wp.vec3(-1.0 + float(x)*spacing, -1.0 + float(y)*spacing, -1.0 + float(z)*spacing)
    query = wp.mesh_query_point_sign_parity(mesh, point, 10.0, 3)
    if query.result:
        closest = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
        output[i] = wp.length(point-closest)*query.sign
    else:
        output[i] = wp.float32(1.0e20)


class MeshSDF:
    def __init__(self, vertices, faces, cache_dir):
        wp.config.kernel_cache_dir = str(cache_dir)
        wp.init()
        self.device = 'cuda:0'
        self.mesh = wp.Mesh(points=wp.array(vertices, dtype=wp.vec3, device=self.device),
                            indices=wp.array(faces.reshape(-1), dtype=wp.int32, device=self.device))

    def slab(self, resolution, start, depth):
        count = resolution*resolution*depth
        result = wp.empty(count, dtype=wp.float32, device=self.device)
        wp.launch(grid_sdf, dim=count, inputs=[self.mesh.id,resolution,start], outputs=[result], device=self.device)
        return result.numpy().reshape(depth,resolution,resolution)
