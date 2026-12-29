"""Descarga productos de Amazon Berkeley Objects y los reduce a assets/muebles.

El editor usa los archivos ya reducidos. Este programa solo hace falta para añadir productos.
"""
import csv
import gzip
import json
from pathlib import Path
import struct
from urllib.request import urlopen

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BUCKET = "https://amazon-berkeley-objects.s3.amazonaws.com"
TEXTURE_SIDE = 1024

# clave: (identificador ABO, nombre en el editor, apoyos: todos, solo el superior o ninguno)
SELECTION = {
    "sofa_gris": ("B07J2YWSJN", "Sofá gris claro", None),
    "sofa_mostaza": ("B07P8ST3G9", "Sofá mostaza", None),
    "sofa_cuero": ("B07QBMQJWF", "Sofá de cuero", None),
    "sofa_azul": ("B07HZ6SC9H", "Sofá azul", None),
    "sillon_madera": ("B082QD61D9", "Sillón de madera y cuero", None),
    "sillon_petroleo": ("B07QBMQMN3", "Sillón azul petróleo", None),
    "silla_tapizada": ("B07JKQBXLX", "Silla tapizada", None),
    "silla_clara": ("B0856G6QWP", "Silla de comedor", None),
    "mesa_comedor": ("B075YQXRJM", "Mesa de comedor", "todos"),
    "mesa_centro": ("B084L7RVQB", "Mesa de centro", "todos"),
    "mesa_centro_redonda": ("B075Z8KXDT", "Mesa de centro redonda", "todos"),
    "estanteria_nogal": ("B075Z6YS1Z", "Estantería oscura", "todos"),
    "estanteria_blanca": ("B075ZF4S39", "Estantería blanca y madera", "todos"),
    "aparador_nordico": ("B07QF9ZFQZ", "Aparador nórdico", "superior"),
    "mueble_tv": ("B07QF9Y234", "Mueble de televisión", "superior"),
    "lampara_tripode": ("B07376VCCW", "Lámpara de pie", None),
    "reposapies_azul": ("B07B4FZN7H", "Reposapiés azul", None),
    "sofa_verde": ("B07PBZVP19", "Sofá verde", None),
    "sofa_beige": ("B07HZ7PFW4", "Sofá beige", None),
    "sofa_terciopelo": ("B075X5446R", "Sofá capitoné de terciopelo", None),
    "sofa_clasico": ("B075X65R39", "Sofá clásico de cuero", None),
    "sofa_turquesa": ("B07VQSWPXR", "Sofá turquesa", None),
    "sofa_crema": ("B07B4M38B4", "Sofá crema de dos plazas", None),
    "sillon_granate": ("B082QC7YKR", "Sillón granate", None),
    "sillon_naranja": ("B075X3SHT1", "Sillón naranja", None),
    "sillon_rosa": ("B07VNL91Y8", "Sillón rosa", None),
    "sillon_orejero": ("B082VLZZ3Y", "Sillón orejero de cuero", None),
    "sillon_gris": ("B082QDLG2M", "Sillón gris", None),
    "silla_azul": ("B07QFRSJDM", "Silla azul con brazos", None),
    "silla_oficina": ("B07L3XD93D", "Silla de oficina", None),
    "mesa_centro_roble": ("B07TLDNPXW", "Mesa de centro de roble", "todos"),
    "mesa_centro_industrial": ("B07TP5LKB4", "Mesa de centro industrial", "superior"),
    "mesa_centro_nogal": ("B07QD9BBRW", "Mesa de centro de nogal", "superior"),
    "mesa_auxiliar": ("B07W422B7M", "Mesa auxiliar", "superior"),
    "mesa_auxiliar_dorada": ("B07QJLWJMC", "Mesa auxiliar dorada", "superior"),
    "mesa_industrial": ("B07HSJJF2X", "Mesa de comedor industrial", "superior"),
    "escritorio": ("B07QC84LRJ", "Escritorio", "superior"),
    "consola": ("B075Z99L7R", "Consola", "superior"),
    "aparador_espiga": ("B07QB8DQ45", "Aparador de espiga", "superior"),
    "comoda_azul": ("B07B4VXZZC", "Cómoda azul", "superior"),
    "comoda_geometrica": ("B07HSH4WFB", "Cómoda geométrica", "superior"),
    "mueble_tv_nogal": ("B07QC864VW", "Mueble de televisión de nogal", "superior"),
    "estanteria_cubos": ("B07H8SSBVT", "Estantería de roble y blanco", None),
    "estanteria_zigzag": ("B07QW1L8H6", "Estantería en zigzag", None),
    "lampara_doble": ("B07B4YXR7D", "Lámpara de pie doble", None),
    "lampara_globo": ("B082XLWY2S", "Lámpara de pie de globo", None),
    "lampara_cupula": ("B0825D7RYX", "Lámpara de pie de cúpula", None),
    "lampara_nogal": ("B0742F7GT8", "Lámpara trípode de nogal", None),
    "cama_azul": ("B07B4SCPH1", "Cama azul", None),
    "cama_madera": ("B07B4Y45S1", "Cama de madera", None),
    "puf_crema": ("B07DBDZ3XV", "Puf crema", None),
}
METRES = {"inches": .0254, "centimeters": .01, "feet": .3048, "meters": 1., "millimeters": .001}


def fetch(path, target):
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(f"{BUCKET}/{path}", timeout=120) as response:
            data = response.read()
        partial = target.with_name(target.name + ".part")
        partial.write_bytes(data)
        partial.replace(target)
    return target


def node_matrix(node):
    if node.get("matrix"):
        return np.reshape(node["matrix"], (4, 4)).T
    matrix = np.eye(4)
    x, y, z, w = node.get("rotation") or (0, 0, 0, 1)
    rotation = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                         [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                         [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    matrix[:3, :3] = rotation * (node.get("scale") or (1, 1, 1))
    matrix[:3, 3] = node.get("translation") or (0, 0, 0)
    return matrix


def read_glb(path):
    """Yield (positions, normals, uv, faces, material) in metres, Y up, plus an image reader."""
    data = path.read_bytes()
    if data[:4] != b"glTF":
        raise ValueError(f"{path.name} no es un GLB.")
    length = struct.unpack_from("<I", data, 12)[0]
    document = json.loads(data[20:20 + length])
    binary = memoryview(data)[28 + length:]

    def view(index):
        item = document["bufferViews"][index]
        start = item.get("byteOffset", 0)
        return binary[start:start + item["byteLength"]], item.get("byteStride")

    def accessor(index):
        item = document["accessors"][index]
        dtype = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[item["componentType"]]
        columns = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[item["type"]]
        raw, stride = view(item["bufferView"])
        size = np.dtype(dtype).itemsize * columns
        array = np.ndarray((item["count"], columns), dtype, raw, item.get("byteOffset", 0),
                           (stride or size, np.dtype(dtype).itemsize))
        return array.copy()

    def image(info):
        if info is None:
            return None
        source = document["images"][document["textures"][info["index"]]["source"]]
        pixels = cv.imdecode(np.frombuffer(view(source["bufferView"])[0], np.uint8), cv.IMREAD_COLOR)
        side = min(TEXTURE_SIDE, *pixels.shape[:2])
        return cv.resize(pixels, (side, side), interpolation=cv.INTER_AREA)

    pieces = []

    def visit(index, parent):
        node = document["nodes"][index]
        matrix = parent @ node_matrix(node)
        if "mesh" in node:
            for primitive in document["meshes"][node["mesh"]]["primitives"]:
                attributes = primitive["attributes"]
                points = accessor(attributes["POSITION"]) @ matrix[:3, :3].T + matrix[:3, 3]
                normals = accessor(attributes["NORMAL"]) @ np.linalg.inv(matrix[:3, :3])
                pieces.append((points, normals, accessor(attributes["TEXCOORD_0"]),
                               accessor(primitive["indices"]).reshape(-1, 3).astype(np.int32),
                               document["materials"][primitive["material"]]))
        for child in node.get("children", ()):
            visit(child, matrix)

    for root in document["scenes"][document.get("scene", 0)]["nodes"]:
        visit(root, np.eye(4))
    return pieces, image


def shelf_levels(points, faces, height):
    """Horizontal surfaces wide enough to hold objects: [z, x0, y0, x1, y1, clearance]."""
    corners = points[faces]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    area = np.linalg.norm(cross, axis=1) / 2
    flat = cross[:, 2] > 1.98 * area * .98
    level = corners[:, :, 2].mean(axis=1)
    footprint = np.prod(np.ptp(points[:, :2], axis=0))
    bins = np.round(level[flat] / .01).astype(int)
    totals = np.bincount(np.maximum(bins, 0), area[flat])
    totals = np.convolve(totals, np.ones(3), "same")
    found = []
    for z in np.argsort(-totals):
        if totals[z] < .33 * footprint or z * .01 < .08 * height:
            continue
        if all(abs(z * .01 - other[0]) > .12 for other in found):
            near = flat & (abs(level - z * .01) <= .015)
            low, high = corners[near][:, :, :2].min(axis=(0, 1)), corners[near][:, :, :2].max(axis=(0, 1))
            round_top = totals[z] < .85 * np.prod(high - low) and np.ptp(high - low) < .02
            shrink = .69 if round_top else .94
            middle, half = (low + high) / 2, (high - low) / 2 * shrink
            found.append([float(np.median(level[near])), *(middle - half), *(middle + half)])
    found.sort()
    return [[*item, (found[i + 1][0] - item[0] - .03) if i + 1 < len(found) else None]
            for i, item in enumerate(found)]


def convert(path):
    pieces, image = read_glb(path)
    points, normals, uvs, faces, groups, textures = [], [], [], [], [], {}
    seen = {}
    start = 0
    for vertices, normal, uv, triangles, material in pieces:
        key = json.dumps(material, sort_keys=True)
        if key not in seen:
            seen[key] = index = len(seen)
            surface = material.get("pbrMetallicRoughness", {})
            base = image(surface.get("baseColorTexture"))
            if base is None:
                base = np.full((4, 4, 3), 255, np.uint8)
            factor = np.array(surface.get("baseColorFactor", [1, 1, 1, 1])[2::-1])
            base = np.uint8(np.rint(base * factor ** (1 / 2.2)))
            relief = image(material.get("normalTexture"))
            if relief is None:
                relief = np.full((4, 4, 3), (255, 128, 128), np.uint8)
            rough = image(surface.get("metallicRoughnessTexture"))
            if rough is None:
                rough = np.full((4, 4, 3), 255, np.uint8)
            rough = np.uint8(rough * [surface.get("metallicFactor", 1.),
                                      surface.get("roughnessFactor", 1.), 1.])
            for name, pixels, quality in (("color", base, 90), ("normal", relief, 90),
                                          ("material", cv.resize(rough, None, fx=.5, fy=.5), 85)):
                textures[f"{name}{index}"] = cv.imencode(
                    ".jpg", pixels, [cv.IMWRITE_JPEG_QUALITY, quality])[1].ravel()
        # glTF: Y up, front towards +Z. Project: Z up, front towards -Y.
        turn = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        points.append(vertices @ turn.T)
        normals.append(normal @ turn.T)
        uvs.append(uv)
        faces.append(triangles + start)
        groups.append(np.full(len(triangles), seen[key], np.uint8))
        start += len(vertices)
    points = np.concatenate(points)
    low, high = points.min(axis=0), points.max(axis=0)
    points -= [(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]]
    normals = np.concatenate(normals)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    return dict(points=np.float32(points), normals=np.int8(np.rint(normals * 127)),
                uv=np.float32(np.concatenate(uvs)), faces=np.concatenate(faces),
                groups=np.concatenate(groups), **textures), high - low


def listings(folder, wanted):
    found = {}
    for part in "0123456789abcdef":
        path = fetch(f"listings/metadata/listings_{part}.json.gz", folder / f"listings/listings_{part}.json.gz")
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                if any(key in line for key in wanted):
                    item = json.loads(line)
                    if item.get("3dmodel_id") in wanted and "item_dimensions" in item:
                        found.setdefault(item["3dmodel_id"], item)
    return found


def english(values):
    values = values or []
    return next((v["value"] for v in values if v.get("language_tag", "").startswith("en")),
                values[0]["value"] if values else "")


def main():
    raw = ROOT / "data/raw/abo"
    output = ROOT / "assets/muebles"
    output.mkdir(parents=True, exist_ok=True)
    details = listings(raw, {entry[0] for entry in SELECTION.values()})
    catalog, rows = {}, []
    for key, (product, title, supports) in SELECTION.items():
        path = fetch(f"3dmodels/original/{product[-1]}/{product}.glb", raw / f"glb/{product}.glb")
        arrays, size = convert(path)
        listing = details[product]
        sheet = {axis: value["value"] * METRES[value["unit"]]
                 for axis, value in listing["item_dimensions"].items()}
        # La ficha a veces intercambia ancho y fondo: se comparan las medidas ordenadas.
        error = max(abs(a / b - 1) for a, b in zip(sorted(size), sorted(sheet.values())))
        if error > .03:
            raise ValueError(f"{key}: la malla y la ficha difieren un {error:.1%}.")
        levels = shelf_levels(arrays["points"], arrays["faces"], size[2]) if supports else []
        if supports == "superior":  # El interior queda detrás de las puertas.
            levels = levels[-1:]
        np.savez_compressed(output / f"{key}.npz", **arrays)
        catalog[key] = {
            "titulo": title, "id": product, "marca": english(listing.get("brand")),
            "producto": english(listing.get("item_name")),
            "medidas_m": [round(float(v), 4) for v in size],
            "apoyos": [[None if v is None else round(float(v), 4) for v in level] for level in levels],
        }
        rows.append([key, product, *(round(100 * v, 1) for v in size),
                     *(round(100 * sheet[a], 1) for a in ("width", "length", "height")),
                     round(100 * error, 2), len(arrays["faces"])])
        print(key, [round(100 * v) for v in size], f"{error:.2%}", len(levels), "apoyos",
              f"{(output / f'{key}.npz').stat().st_size / 1e6:.2f} MB", flush=True)
    (output / "catalogo.json").write_text(json.dumps(catalog, ensure_ascii=False, indent=1) + "\n",
                                          encoding="utf-8")
    with (output / "medidas.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mueble", "id_abo", "malla_ancho_cm", "malla_fondo_cm", "malla_alto_cm",
                         "ficha_ancho_cm", "ficha_fondo_cm", "ficha_alto_cm", "diferencia_max_pct",
                         "triangulos"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
