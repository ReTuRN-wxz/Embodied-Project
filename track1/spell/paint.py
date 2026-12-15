"""Procedural painted spelling blocks inspired by the course supplement, Fig. 3."""
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import sapien
from scipy import ndimage

from . import FONT

# Approximate paint swatches (sRGB). Matching rows in the front and back photos.
PAINT = {"wood": (221, 172, 120), "red": (245, 29, 43), "lime": (125, 211, 69),
         "orange": (255, 92, 33), "yellow": (255, 223, 16), "teal": (25, 171, 181),
         "navy": (12, 71, 146)}
COLORS = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", (
    "wood red lime orange yellow teal red wood orange lime teal yellow "
    "orange lime teal teal red navy yellow navy navy yellow orange lime lime orange"
).split(), strict=True))
BACK = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789>=+-01×÷23456789", strict=True))


@lru_cache(None)
def ink(symbol):
    """White ink coverage on a 30 mm face, using Pillow's bundled scalable font."""
    font = ImageFont.load_default(size=180)
    x0, y0, x1, y1 = font.getbbox(symbol, stroke_width=9)
    mask = Image.new("L", (256, 256))
    draw = ImageDraw.Draw(mask)
    # Pillow's bundled font maps both arithmetic signs to the same missing
    # glyph on some versions. Keep the physical marks distinguishable.
    if symbol == "×":
        for start, end in ((74, 182), (182, 74)):
            draw.line((start, 74, end, 182), fill=255, width=26)
        return np.asarray(mask, dtype=float)/255
    if symbol == "÷":
        draw.rounded_rectangle((51, 115, 205, 141), radius=10, fill=255)
        for y in (71, 185):
            draw.ellipse((111, y-17, 145, y+17), fill=255)
        return np.asarray(mask, dtype=float)/255
    draw.text(((256-x0-x1)/2, (256-y0-y1)/2), symbol, font=font, fill=255, stroke_width=9)
    if symbol in ("6", "9"):
        draw.line((94, 218, 162, 218), fill=255, width=5)
    return np.asarray(mask, dtype=float)/255


def material(paint, symbol=None):
    rgb = np.broadcast_to(PAINT[paint], (256, 256, 3)).astype(float).copy()
    if paint == "wood":
        # Same grain on every block, independent of the scene seed.
        rng = np.random.default_rng(317)
        y, x = np.indices((256, 256))
        phase = y + 2*np.sin(x/52 + y/31)
        rgb += (3*np.sin(phase*1.5) + rng.normal(0, 3, y.shape)
                + rng.normal(0, 3, (256, 1)))[..., None]
    if symbol is not None:
        rgb += (255 - rgb) * ink(symbol)[..., None]
    else:
        rgb *= .8
    rgba = np.empty((256, 256, 4), dtype=np.uint8)
    rgba[:, :, :3] = np.clip(rgb, 0, 255)
    rgba[:, :, 3] = 255
    texture = sapien.render.RenderTexture2D(rgba, "R8G8B8A8Unorm", mipmap_levels=5,
                                            address_mode="edge", srgb=True)
    mat = sapien.render.RenderMaterial(roughness=.76, specular=.08)
    mat.base_color_texture = texture
    return mat


def build_painted(builder, scene, letter, pose, materials, *, back=None):
    """Replace only the visual mesh. The original 3 cm collision box is unchanged."""
    paint = COLORS[letter]
    body = sapien.render.RenderBodyComponent()
    for axis in range(3):
        for sign in (-1, 1):
            reverse = BACK[letter] if back is None else back
            symbol = (letter if sign == 1 else reverse) if axis == 2 else None
            if (paint, symbol) not in materials:
                materials[paint, symbol] = material(paint, symbol)
            # Round over 0.8 mm of each edge, with matching normals at seams.
            grid = np.array([-.015, -.0146, -.0142, .0142, .0146, .015])
            u, v = np.meshgrid(grid, grid)
            xyz = np.zeros((u.size, 3))
            xyz[:, axis] = sign*.015
            xyz[:, (axis+1)%3] = v.ravel()
            xyz[:, (axis+2)%3] = sign*u.ravel()
            core = xyz.clip(-.0142, .0142)
            normals = xyz - core
            normals /= np.linalg.norm(normals, axis=1, keepdims=True)
            vertices = core + .0008 * normals
            uv = np.stack((u.ravel(), v.ravel()), axis=1)/.030 + .5
            if axis == 2 and sign == -1 and back is not None:
                # Arithmetic turns the cube end over end about tabletop y.
                uv = 1 - uv
            n = len(grid)
            i = np.arange(u.size).reshape(u.shape)[:-1, :-1].ravel()[:, None]
            faces = np.vstack((i + [0, n, 1], i + [1, n, n+1]))
            body.attach(sapien.render.RenderShapeTriangleMesh(
                vertices, faces, normals, uv, materials[paint, symbol]))
    entity = builder.build_entity()
    entity.add_component(body)
    entity.name = "tile_" + letter
    entity.pose = pose
    scene.add_entity(entity)
    return entity


@lru_cache(None)
def _paint_lut():
    # Quantize sRGB into 64 bins per channel. Reject the darker side faces
    # and the orange slot outlines. Zero denotes background.
    rgb = np.indices((64, 64, 64)).reshape(3, -1).T * 4 + 2
    mask = np.zeros(len(rgb), dtype=np.uint8)
    for index, swatch in enumerate(PAINT.values(), 1):
        mask[np.linalg.norm(rgb - .92*np.array(swatch), axis=1) <= 32] = index
    return mask.reshape(64, 64, 64)


def paint_labels(rgb):
    return _paint_lut()[tuple((rgb >> 2).transpose(2, 0, 1))]


# Compare only the achromatic ink pattern. No color-to-letter lookup in OCR.
GRID = np.linspace(-.012, .012, 25)
SAMPLES = np.indices((len(GRID), len(GRID))).reshape(2, -1)
FACE_GRID = GRID[SAMPLES]


def _normalize(values):
    centered = values - values.mean()
    return centered / max(np.linalg.norm(centered), 1.e-8)


@lru_cache(None)
def _templates():
    coords = (FACE_GRID/.030 + .5) * 256 - .5
    return np.stack([_normalize(ndimage.map_coordinates(ink(k), coords, order=1)) for k in FONT])


def read_ink(rgb, u, v):
    light = rgb[v, u].min(axis=1).astype(float)
    similarity = _templates() @ _normalize(light)
    return dict(zip(FONT, (6 * (1 - similarity)).tolist(), strict=True))
