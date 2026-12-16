# Changelog

## 0.3.0 (December 2026)

- **One UV layout for the whole shape.** `Mesh.atlas()` scales every surface to its real
  proportions, all at one scale, and packs them into the UV square without overlap. Nothing is
  unwrapped: the surfaces are the ones the commands made. Long strips are cut into lengths so
  the square is well used. It reports how full the square is and how much stretch is left.
- glTF files use that layout by default. `--uv surface` (or `uv="surface"`) keeps every surface
  filling the whole square, as before.
- **Fixed: UVs at a seam.** The last face of a full turn, or of a closed outline, had UVs that
  ran back across the whole surface to 0. It now runs on to 1. A closed outline's sides also
  share v by their real lengths, the closing side included.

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
