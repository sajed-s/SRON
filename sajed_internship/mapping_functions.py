import numpy as np
from scipy.interpolate import NearestNDInterpolator
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

import numpy as np
from scipy.interpolate import CloughTocher2DInterpolator
from matplotlib.path import Path

def create_grid_map(box, res):
    """
    Create a grid map based on resolution and bounding box.

    Args:
        box (list): Bounding box [lon_min, lat_min, lon_max, lat_max].
        res (float): Resolution in degrees (grid spacing).
        true_image (numpy.ndarray): The RGB image or similar data.

    Returns:
        lon_grid, lat_grid: Longitude and Latitude grids.
    """
    lon_min, lat_min, lon_max, lat_max = box

    # Calculate the grid size based on resolution
    lon_steps = int(np.ceil((lon_max - lon_min) / res))
    lat_steps = int(np.ceil((lat_max - lat_min) / res))

    # Create grid points
    lon_grid = np.linspace(lon_min, lon_max, lon_steps)
    lat_grid = np.linspace(lat_min, lat_max, lat_steps)
    lon_grid, lat_grid = np.meshgrid(lon_grid, lat_grid)

    print(f"Grid created with shape: {lon_grid.shape}")


    return lon_grid, lat_grid

########################################################################################


def map_all_to_reference_grid(image_rgb, angle_data, lat, lon, ref_lat, ref_lon):
    """
    Maps a low-resolution RGB image, heading (angle) data, latitude, and longitude
    onto a reference grid using spline-based interpolation.
    """

    # If the image values are in [0, 1], scale them to [0, 255] (8-bit).
    if image_rgb.max() <= 1.0:
        image_rgb = (image_rgb * 255).astype(np.uint8)

    # Prepare the input points from the (lat, lon) arrays.
    points = np.column_stack((lat.ravel(), lon.ravel()))

    # Compute the boundary of the input data assuming a structured grid.
    top = np.column_stack((lat[0, :], lon[0, :]))
    right = np.column_stack((lat[1:, -1], lon[1:, -1]))
    bottom = np.column_stack((lat[-1, ::-1], lon[-1, ::-1]))
    left = np.column_stack((lat[-2::-1, 0], lon[-2::-1, 0]))
    boundary_points = np.concatenate([top, right, bottom, left], axis=0)

    # Create a polygon from the boundary points.
    polygon = Path(boundary_points)

    # Compute the mask for the reference grid
    ref_points = np.column_stack((ref_lat.ravel(), ref_lon.ravel()))
    mask = polygon.contains_points(ref_points).reshape(ref_lat.shape)


    def interpolate_data(values, default=0):

        interpolator = CloughTocher2DInterpolator(points, values.ravel())
        interp_vals = interpolator(ref_lat, ref_lon)

        interp_vals = np.where(np.isnan(interp_vals), default, interp_vals)

        # Apply the polygon mask
        interp_vals[~mask] = default

        # Reverse vertical alignment because of the way data collected
        return interp_vals[::-1, :]


    output_lat = interpolate_data(lat, default=np.nan)  # Set missing latitudes to NaN
    output_lon = interpolate_data(lon, default=np.nan)  # Set missing longitudes to NaN

    #Interpolate Heading
    output_heading = interpolate_data(angle_data, default=0)  # Set missing heading values to 0

    #Interpolate the RGB Image
    output_image = np.zeros((ref_lat.shape[0], ref_lat.shape[1], 3), dtype=np.uint8)
    for channel in range(3):
        output_image[..., channel] = interpolate_data(image_rgb[..., channel], default=0).astype(np.uint8)

    return output_image, output_heading, output_lat, output_lon


