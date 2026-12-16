# need map helpers to warp radar and elevation onto one utm grid with 20 m pixels.
# stack single band files into one image and burn fire outlines in as the mask band. used by
# create_dataset for training pairs and wkt_processing for the gui.
import math

from osgeo import gdal, ogr, osr


def utm_from_lon_lat(lon: float, lat: float) -> int:
    # utm zones are 6 degrees wide, epsg 326xx is north of the equator, 327xx south
    return (32600 if lat >= 0 else 32700) + int(lon // 6 + 30) % 60 + 1


def crop_and_scale_to_20x20(input_tiff_path, output_tiff_path, nw_latlon, ne_latlon,
                            se_latlon, sw_latlon, pixel_size=20, square_size=50):
    """warp to UTM over the (lat, lon) corners at pixel_size m, sized to multiples of square_size."""
    corners = [nw_latlon, ne_latlon, se_latlon, sw_latlon]
    utm = osr.SpatialReference()
    utm.ImportFromEPSG(utm_from_lon_lat(sum(c[1] for c in corners) / 4, sum(c[0] for c in corners) / 4))
    wgs84 = osr.SpatialReference()
    wgs84.ImportFromEPSG(4326)
    wgs84.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)  # lon, lat order, dont use lat, lon! 
    tr = osr.CoordinateTransformation(wgs84, utm)
    xs, ys = zip(*[tr.TransformPoint(lon, lat)[:2] for lat, lon in corners])
    step = pixel_size * square_size  # round the size up to whole squares here 50 px = 1 km
    width = math.ceil((max(xs) - min(xs)) / step) * square_size
    height = math.ceil((max(ys) - min(ys)) / step) * square_size
    gdal.Warp(output_tiff_path, input_tiff_path, format="GTiff", dstSRS=utm,
              outputBounds=(min(xs), min(ys), min(xs) + width * pixel_size, min(ys) + height * pixel_size),
              width=width, height=height, resampleAlg=gdal.GRA_Bilinear)


def haversine_distance(lat1, lon1, lat2, lon2):
    """great circle distance in meters."""
    lat1, lon1, lat2, lon2 = map(math.radians, (lat1, lon1, lat2, lon2))
    a = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 6378137 * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))  # this is our earth radius at the equator 


def draw_wkt_to_geotiff(wkt_strs: list[str], input_file: str, output_file: str,
                        fill_value: int = 65535) -> None:
    """copy input bands to output_file with the WKT (EPSG:4326) polygons burned in as band 1."""
    src = gdal.Open(input_file)
    gt, proj, w, h = src.GetGeoTransform(), src.GetProjection(), src.RasterXSize, src.RasterYSize
    target = osr.SpatialReference(wkt=proj)
    target.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    wgs84 = osr.SpatialReference()
    wgs84.ImportFromEPSG(4326)
    wgs84.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    tr = osr.CoordinateTransformation(wgs84, target)  # RasterizeLayer doesnt reproject

    mask_ds = gdal.GetDriverByName("MEM").Create("", w, h, 1, gdal.GDT_UInt16)
    mask_ds.SetGeoTransform(gt)
    mask_ds.SetProjection(proj)
    # OGRs in memory driver is either "MEM" or "Memory" depending on the GDAL version.
    vec = (ogr.GetDriverByName("MEM") or ogr.GetDriverByName("Memory")).CreateDataSource("")
    layer = vec.CreateLayer("layer", srs=target, geom_type=ogr.wkbPolygon)
    for wkt in wkt_strs:
        geom = ogr.CreateGeometryFromWkt(wkt)
        geom.Transform(tr)
        feature = ogr.Feature(layer.GetLayerDefn())
        feature.SetGeometry(geom)
        layer.CreateFeature(feature)
    gdal.RasterizeLayer(mask_ds, [1], layer, burn_values=[fill_value], options=["ALL_TOUCHED=TRUE"])  # any pixel the outline touches
    mask = mask_ds.ReadAsArray()
    if wkt_strs and mask.max() == 0:
        raise ValueError(f"WKT mask is empty: the fire outlines miss the raster {input_file}.")

    out = gdal.GetDriverByName("GTiff").Create(output_file, w, h, src.RasterCount + 1,
                                               src.GetRasterBand(1).DataType,
                                               options=["COMPRESS=LZW", "TILED=YES"])
    out.SetGeoTransform(gt)
    out.SetProjection(proj)
    out.GetRasterBand(1).WriteArray(mask)
    for b in range(1, src.RasterCount + 1):
        out.GetRasterBand(b + 1).WriteArray(src.GetRasterBand(b).ReadAsArray())
    out = None  # closing a gdal dataset is what writes it to the disk
    print(f"Drew {len(wkt_strs)} outline(s) into {output_file}")


def merge_geotiffs(geotiffs, output_file):
    """stack band 1 of each GeoTIFF (all on the same grid) into one file."""
    first = gdal.Open(geotiffs[0])
    out = gdal.GetDriverByName("GTiff").Create(output_file, first.RasterXSize, first.RasterYSize,
                                               len(geotiffs), first.GetRasterBand(1).DataType)
    out.SetGeoTransform(first.GetGeoTransform())
    out.SetProjection(first.GetProjection())
    for i, path in enumerate(geotiffs, 1):
        ds = gdal.Open(path)
        out.GetRasterBand(i).WriteArray(ds.GetRasterBand(1).ReadAsArray())
    out = None
