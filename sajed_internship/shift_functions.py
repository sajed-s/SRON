import numpy as np
from math import radians, cos, sin, degrees, atan2
from scipy.ndimage import map_coordinates, distance_transform_edt
import cv2
import matplotlib.pyplot as plt

class calculate_shift_in_alt:


    def fill_missing_headings(self, heading_matrix):
        if heading_matrix.ndim != 2:
            raise ValueError("Heading matrix must be 2D")

        valid_mask = (heading_matrix != 0)
        filled_heading = heading_matrix.copy()
        invalid_pixels = ~valid_mask

        _, indices = distance_transform_edt(invalid_pixels, return_indices=True)
        nearest_valid = np.stack(indices, axis=-1)

        for y, x in zip(*np.where(invalid_pixels)):
            ny, nx = nearest_valid[y, x]
            ny = np.clip(ny, 0, heading_matrix.shape[0] - 1)
            nx = np.clip(nx, 0, heading_matrix.shape[1] - 1)
            filled_heading[y, x] = heading_matrix[ny, nx]

        return filled_heading


    def check_heading(self, heading_matrix, y, x):
        """
        Checks if the heading at pixel (y, x) is valid.
        Returns the heading (in degrees) if valid, otherwise None.
        """
        local_heading_deg = heading_matrix[y, x]
        if local_heading_deg == 0:
            return None
        return local_heading_deg


    def transform_coordinate(self, x, y, M, shape):
        """
        Applies the transformation matrix M to the pixel coordinate (x, y).
        Returns (new_x, new_y) if within bounds; otherwise, returns None.
        """
        P = np.array([x, y, 1])
        P_trans = np.dot(M, P)
        new_x, new_y = P_trans[0], P_trans[1]
        h, w = shape
        if not (0 <= new_x < w - 1 and 0 <= new_y < h - 1):
            return None
        return new_x, new_y


    def get_new_lat_lon(self, new_x, new_y, ref_lat, ref_lon):
        """
        Interpolates and returns the new latitude and longitude at (new_x, new_y).
        """
        new_lat = map_coordinates(ref_lat, [[new_y], [new_x]], order=1)[0]
        new_lon = map_coordinates(ref_lon, [[new_y], [new_x]], order=1)[0]
        return new_lat, new_lon


    def transform_pixel_coordinate_shift(self, x, y, M, ref_lat, ref_lon, heading_matrix):
        # Check if the heading is valid at (y, x)
        local_heading_deg = self.check_heading(heading_matrix, y, x)
        if local_heading_deg is None:
            return None

        # Get the original lat/lon values
        orig_lat = ref_lat[y, x]
        orig_lon = ref_lon[y, x]

        # Apply the transformation to the pixel coordinate
        coord = self.transform_coordinate(x, y, M, ref_lat.shape)
        if coord is None:
            return None
        new_x, new_y = coord

        # Get new latitude and longitude using interpolation
        new_lat, new_lon = self.get_new_lat_lon(new_x, new_y, ref_lat, ref_lon)

        # Calculate displacement in meters
        avg_lat_rad = radians((orig_lat + new_lat) / 2)
        meters_per_deg_lat = 111320
        meters_per_deg_lon = 111320 * cos(avg_lat_rad)
        delta_lat = new_lat - orig_lat
        delta_lon = new_lon - orig_lon
        delta_north = delta_lat * meters_per_deg_lat
        delta_east = delta_lon * meters_per_deg_lon

        # return the displacement into the local coordinate system
        H = radians(local_heading_deg)
        along_track = delta_east * sin(H) + delta_north * cos(H)
        across_track = delta_east * cos(H) - delta_north * sin(H)
        return along_track, across_track


    def get_avarage_shift(self, along_tracks, across_tracks):

        along_tracks = np.array(along_tracks)
        across_tracks = np.array(across_tracks)
        # Compute 25th and 75th percentiles
        q25_along, q75_along = np.percentile(along_tracks, [25, 75])
        q25_across, q75_across = np.percentile(across_tracks, [25, 75])


        filtered_along_tracks = along_tracks[(along_tracks >= q25_along) & (along_tracks <= q75_along)]
        filtered_across_tracks = across_tracks[(across_tracks >= q25_across) & (across_tracks <= q75_across)]

        # Compute mean efficiently, handling empty cases
        avg_along = np.mean(filtered_along_tracks) if filtered_along_tracks.size > 0 else np.nan
        avg_across = np.mean(filtered_across_tracks) if filtered_across_tracks.size > 0 else np.nan

        return avg_along, avg_across


    def calculate_shift(self, registered_dict, mapped_dict):

        avarage_shift_angel = []
        number_vpi = len(registered_dict['list_transformation_matrices'])

        for vpi in range(number_vpi):
            M = registered_dict['list_transformation_matrices'][vpi]

            lat_grid = mapped_dict['lat_grid']
            lon_grid = mapped_dict['lon_grid']

            heading_grid = self.fill_missing_headings(mapped_dict['heading'][vpi])

            mask_registered = registered_dict['list_registered_masks'][vpi]
            valid_pixels = np.argwhere((mask_registered > 0) & (heading_grid != 0))

            along_tracks = []
            across_tracks = []

            for (y, x) in valid_pixels:
                result = self.transform_pixel_coordinate_shift(x, y, M, lat_grid, lon_grid, heading_grid)
                if result is not None:
                    along, across = result
                    along_tracks.append(along)
                    across_tracks.append(across)

            if along_tracks:
                avg_along, avg_across = self.get_avarage_shift(along_tracks, across_tracks)

                avg_angle = (degrees(atan2(avg_across, avg_along)) + 360) % 360


            else:
                avg_angle = np.nan
            avarage_shift_angel.append(avg_angle)

        return avarage_shift_angel


