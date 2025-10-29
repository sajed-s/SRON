import numpy as np
from RGB_tools import makergb

def split_data(lat, lon, radiance, split_points, heading, dolp):
    """
    Split latitude, longitude, and radiance matrices based on split points.

    Parameters:
        lat (np.ndarray): Latitude matrix.
        lon (np.ndarray): Longitude matrix.
        radiance (np.ndarray): Radiance matrix.
        split_points (list): List of indices defining splits.
        heading (float or np.ndarray): Heading value(s).
        dolp (np.ndarray): Additional data required for generating RGB images.

    Returns:
        tuple: Containing lists of split latitudes, longitudes, radiance images,
               RGB images, and headings.
    """
    heading_matrics = np.tile(heading, (lon.shape[1], 1)).T

    splited_heading = []
    for i in range(len(split_points) - 1):
        start, end = split_points[i], split_points[i + 1]
        splited_heading.append(heading_matrics[:, start:end])
    splited_heading.append(heading_matrics[:, split_points[-1]:])

    # Split radiance into images
    images = []
    for i in range(len(split_points) - 1):
        start, end = split_points[i], split_points[i + 1]
        images.append(radiance[:, start:end, :])
    images.append(radiance[:, split_points[-1]:, :])

    # Generate RGB images from radiance images
    rgb_images = []
    for img in images:
        rgb_img = makergb(dolp, img, normalize=True)
        rgb_images.append(rgb_img)

    # Split latitudes and longitudes
    splited_lon = []
    splited_lat = []
    for i in range(len(split_points) - 1):
        start, end = split_points[i], split_points[i + 1]
        splited_lon.append(lon[:, start:end])
        splited_lat.append(lat[:, start:end])
    splited_lon.append(lon[:, split_points[-1]:])
    splited_lat.append(lat[:, split_points[-1]:])

    return splited_lat, splited_lon, images, rgb_images, splited_heading

