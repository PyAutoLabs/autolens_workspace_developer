import autoarray as aa

shape_native = (10, 10)

grid = aa.Grid2D.uniform(shape_native=shape_native, pixel_scales=0.1)

mesh = aa.mesh.RectangularUniform(shape=(5, 5))

interpolator = mesh.interpolator_from(
    source_plane_data_grid=grid,
    source_plane_mesh_grid=None,
)

mapper = aa.Mapper(interpolator=interpolator, regularization=None)

print(mapper.source_plane_mesh_grid)
print(mapper.mesh_geometry.edges_transformed)
