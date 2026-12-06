"""
Asset path resolution and texture loading for 1:1 BiXEmbodiment migration.

Assets are expected at: project_root/assets/
  - assets/objects/meshes/         (bottle.obj, cap.obj, etc.)
  - assets/objects/objaverse/      (mug_1, cup_2, bowl_7)
  - assets/objects/partnet_mobility/<id>/  (PartNet-Mobility URDF/OBJ trees)
  - assets/textures/               (ceramic.png, dark-wood.png, etc.)
"""

import tempfile
import os
from pathlib import Path

# Project root: cross_eef_sim package is at project_root/src/cross_eef_sim/
# utils/assets.py -> cross_eef_sim -> src -> project_root
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
_ASSETS_DIR = _PROJECT_ROOT / "assets"


def get_assets_dir() -> Path:
    """Return project assets directory."""
    return _ASSETS_DIR


def is_render_disabled() -> bool:
    """Whether SAPIEN render assets should be skipped for headless simulation."""
    return os.environ.get("CROSS_EEF_SIM_NO_RENDER", "0").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def get_object_path(rel_path: str) -> Path:
    """Resolve object path under assets/objects/.

    Examples: ``meshes/cap.obj``, ``objaverse/mug_1/...``,
    ``partnet_mobility/11581/mobility.urdf``.
    """
    return _ASSETS_DIR / "objects" / rel_path


def build_tiled_box_mesh(
    full_x: float,
    full_y: float,
    full_z: float,
    tile_size: float = 0.5,
    cache_key: str = "box",
    double_sided: bool = False,
) -> Path:
    """Generate box obj with tiled UVs from template. Returns path to temp file.

    Uses assets/objects/meshes/box_tiled.obj.template.
    full_x, full_y, full_z = box dimensions. UVs scale with tile_size.
    double_sided: if True, add reversed faces so both sides render (avoids backface culling).
    """
    uv_top_u = max(1, int(round(full_x / tile_size)))
    uv_top_v = max(1, int(round(full_y / tile_size)))
    uv_side_u = max(1, int(round(max(full_x, full_y) / tile_size)))
    uv_side_v = max(1, int(round(full_z / tile_size)))

    template_path = get_object_path("meshes/box_tiled.obj.template")
    content = template_path.read_text().format(
        uv_top_u=uv_top_u,
        uv_top_v=uv_top_v,
        uv_side_u=uv_side_u,
        uv_side_v=uv_side_v,
    )
    if double_sided:
        # Append reversed faces so inner side renders (fixes backface culling)
        content += "\n# Double-sided: reversed faces\n"
        content += "f 8/4 7/3 6/2 5/1\n"
        content += "f 3/8 4/7 1/6 2/5\n"
        content += "f 3/12 4/11 8/10 7/9\n"
        content += "f 2/16 1/15 5/14 6/13\n"
        content += "f 2/20 3/19 7/18 6/17\n"
        content += "f 4/24 1/23 5/22 8/21\n"

    cache_suffix = "_ds" if double_sided else ""
    out_path = (
        Path(tempfile.gettempdir())
        / f"{cache_key}{cache_suffix}_{full_x}_{full_y}_{full_z}_{tile_size}.obj"
    )
    out_path.write_text(content)
    return out_path


def get_texture_path(name: str) -> Path:
    """Get texture path. name: 'ceramic', 'dark-wood', 'light-wood', 'red-wood', etc."""
    path = _ASSETS_DIR / "textures" / f"{name}.png"
    if path.exists():
        return path
    return _ASSETS_DIR / "textures" / name


TEXTURE_MAP = {
    # Wood
    "WoodDark": "dark-wood",
    "WoodLight": "light-wood",
    "WoodRed": "red-wood",
    "WoodGreen": "green-wood",
    "WoodBlue": "blue-wood",
    "WoodTiles": "wood-tiles",
    "WoodVarnishedPanels": "wood-varnished-panels",
    "GrayWoodgrain": "gray-woodgrain",
    # Plaster / walls
    "WhitePlaster": "white-plaster",
    "GrayPlaster": "gray-plaster",
    "LightGrayPlaster": "light-gray-plaster",
    "CreamPlaster": "cream-plaster",
    "PinkPlaster": "pink-plaster",
    "YellowPlaster": "yellow-plaster",
    # Floor / tiles
    "LightGrayFloorTile": "light-gray-floor-tile",
    "WhiteBricks": "white-bricks",
    # Metal / industrial
    "Metal": "metal",
    "SteelBrushed": "steel-brushed",
    "SteelScratched": "steel-scratched",
    "BrassAmbra": "brass-ambra",
    "RangeTop": "RangeTop",
    # Ceramic / kitchen
    "Ceramic": "ceramic",
    "Can": "can",
    "Glass": "glass",
    "Clay": "clay",
    # Food / objects
    "Bread": "bread",
    "Cereal": "cereal",
    "Lemon": "lemon",
    "Soda": "soda",
    # Other
    "Dirt": "dirt",
    "GrayFelt": "gray-felt",
    "White": "white-plaster",
    "LightTableWood": "table-light-wood",
}


def get_texture_for_material(name: str) -> Path | None:
    """Map material name to texture file path."""
    name = name.strip()
    base = TEXTURE_MAP.get(name, name)
    if "/" in base or "\\" in base:
        return None
    path = (_ASSETS_DIR / "textures" / f"{base}.png").resolve()
    return path if path.exists() else None


# Fallback color when texture fails (avoids red/magenta debug color in RT renderer)
_FALLBACK_BASE_COLOR = (0.95, 0.95, 0.95, 1.0)


def create_material_with_texture(
    texture_name: str,
    base_color: tuple[float, float, float, float] | None = None,
):
    """Create SAPIEN RenderMaterial with texture. Returns (material, success)."""
    if is_render_disabled():
        return None, False

    from sapien.render import RenderMaterial, RenderTexture2D

    mat = RenderMaterial()
    path = get_texture_for_material(texture_name)
    if path is None:
        path = (_ASSETS_DIR / "textures" / f"{texture_name}.png").resolve()
    if not path.exists():
        mat.base_color = list(base_color or _FALLBACK_BASE_COLOR)
        return mat, False
    try:
        tex = RenderTexture2D(filename=str(path))
        mat.set_base_color_texture(tex)
        if base_color:
            mat.base_color = list(base_color)
        return mat, True
    except Exception:
        mat.base_color = list(base_color or _FALLBACK_BASE_COLOR)
        return mat, False
