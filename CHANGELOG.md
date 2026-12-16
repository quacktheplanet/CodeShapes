# Changelog

## 0.2.0 (December 2026)

- **glTF export.** `codeshapes build shape.shape -o shape.glb`, or `export.write(mesh, "x.glb")`.
  The file has positions, normals, UVs and a material per part (`colors={"part": (r, g, b)}`),
  in metres with Y up.
- **UVs go through booleans.** `csg.combine_textured(parts)` and `Mesh.textured()` give
  triangles with a UV on every vertex. A vertex made by a cut gets an interpolated UV, and a
  cut face carries the cutter's UVs.
- **Normals for export.** `export.smooth_normals` shades curved surfaces smooth and keeps edges
  sharper than 30° crisp, across UV seams.

## 0.1.0 (December 2026)

Code Shapes becomes its own project. Until now it lived inside
[CodeNodes](https://github.com/quacktheplanet/CodeNodes); the history of its files came with it.

- The Python package is `codeshapes` and needs only numpy and Manifold.
- A command line: `codeshapes build`, `codeshapes page` and `codeshapes check`.
- `export`: a built shape as one mesh, written as OBJ or STL.
- `page`: the live web page, with no dependency on anything outside this package.
- A tenth example, `pot.shape`.

The language itself is unchanged from CodeNodes 0.6: sliders, profiles and paths, `revolve`,
`extrude`, `sweep`, `loft`, `surface`, rounds and chamfers, `displace`, `relax`, `drape`, and
booleans between parts.
