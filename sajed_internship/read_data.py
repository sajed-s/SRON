# data_reader.py
# This module contains functions to read and parse data, extracting attributes
import h5py
from get_sentinel_image_ref import start_session, get_sentinel_data, write_sentinel_data, read_sentinel_data
from mapping_functions import map_all_to_reference_grid, create_grid_map
from spliting_tools import split_data


###################################################################################################################

def read_data(file_path):
    """
    Read data from an HDF file and extract attributes.

    :param file_path: Path to the input HDF file
    :return: Dictionary containing extracted attributes and their values
    """
    with h5py.File(file_path, 'r') as hdf:
        attributes = {
            "ifov_start_vp": hdf['FIELD_OF_VIEW']['ifov_start_vp'][:],
            "nfov_vp": hdf['FIELD_OF_VIEW']['nfov_vp'][:],
            "altitude": hdf['GEOLOCATION']['altitude'][:],
            "radiance": hdf['L1B']['radiance_hires'][:],
            "latitude": hdf['GEOLOCATION']['latitude'][:],
            "longitude": hdf['GEOLOCATION']['longitude'][:],
            "split_points": hdf['FIELD_OF_VIEW']['ifov_start_vp'][:],
            "dolp" : hdf['L1B']['wave_hires'][:],
            "heading" : hdf['NASDAT']['heading'][:]
        }

    return attributes


###################################################################################################################


class DataProcessor:
    
    def __init__(self, client_id, client_secret):
        self.client_id = client_id
        self.client_secret = client_secret

    def split_data(self, data, resolution):
        """
        Splits the input data based on angles and creates grid maps using the provided resolution.

        Parameters:
            data (dict): Dictionary containing data (keys include 'longitude', 'latitude', 'radiance',
                         'split_points', 'heading', and 'dolp').
            resolution (float): Resolution to use when creating the grid maps.

        Returns:
            dict: Contains bounding box, grid maps, and the split data.
        """
        lon = data['longitude']
        lat = data['latitude']
        bbox = [lon.min(), lat.min(), lon.max(), lat.max()]
        lon_grid, lat_grid = create_grid_map(bbox, resolution)
        split_lat, split_lon, split_images, split_rgb_images, split_heading = split_data(
            lat, lon, data['radiance'], data['split_points'], data['heading'], data['dolp']
        )

        return {
            'bbox': bbox,
            'lon_grid': lon_grid,
            'lat_grid': lat_grid,
            'split_lat': split_lat,
            'split_lon': split_lon,
            'split_images': split_images,
            'split_rgb_images': split_rgb_images,
            'split_heading': split_heading
        }

    def get_sentinel_image(self, bbox, resolution):
        """
        Retrieves the Sentinel image for the given bounding box and resolution.
        
        Parameters:
            bbox (list): Bounding box [min_lon, min_lat, max_lon, max_lat].
            resolution (float): Resolution to use when requesting Sentinel data.
        
        Returns:
            The retrieved Sentinel image.
        """
        oauth = start_session(self.client_id, self.client_secret)
        sentinel_data = get_sentinel_data(oauth, bbox, resolution)
        sentinel_image_filename = write_sentinel_data(sentinel_data)
        print(f"Sentinel image saved as: {sentinel_image_filename}")  # Consider using logging.
        sentinel_image = read_sentinel_data(sentinel_image_filename)
        return sentinel_image

    def map_data(self, split_data_results):

        lon_grid = split_data_results['lon_grid']
        lat_grid = split_data_results['lat_grid']
        split_rgb_images = split_data_results['split_rgb_images']
        split_heading = split_data_results['split_heading']
        split_lon = split_data_results['split_lon']
        split_lat = split_data_results['split_lat']

        mapped_lons, mapped_lats = [], []
        mapped_images, mapped_headings = [], []
        for vpi in range(9):
            # Use the unified mapping function that maps the image, heading, latitude, and longitude onto the reference grid.
            output_image, output_heading, output_lat, output_lon = map_all_to_reference_grid(
                split_rgb_images[vpi],  # image_rgb: (H, W, 3)
                split_heading[vpi],     # angle_data: (H, W)
                split_lat[vpi],         # lat: (H, W)
                split_lon[vpi],         # lon: (H, W)
                lat_grid,               # ref_lat: (H_ref, W_ref)
                lon_grid                # ref_lon: (H_ref, W_ref)
            )
            mapped_images.append(output_image)
            mapped_headings.append(output_heading)
            mapped_lats.append(output_lat)
            mapped_lons.append(output_lon)

        return {
            'mapped_lons': mapped_lons,
            'mapped_lats': mapped_lats,
            'mapped_images': mapped_images,
            'mapped_headings': mapped_headings
        }


    def process(self, data, resolution):

        # 1. Split the data and create grid maps
        split_results = self.split_data(data, resolution)

        # 2. Get the Sentinel image using the bounding box from the split step
        sentinel_image = self.get_sentinel_image(split_results['bbox'], resolution)

        # 3. Map the split data onto the grid
        mapped_results = self.map_data(split_results)

        # Return the collected results
        return {
            'lon_grid': split_results['lon_grid'],
            'lat_grid': split_results['lat_grid'],
            'split_data': split_results,
            'sentinel_image': sentinel_image,
            'mapped_data': mapped_results
        }




