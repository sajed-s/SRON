class SelectScene:
    def select_target_region(self, list_input_data, split_x,split_y):
        output_list = []
        if len(list_input_data) == 9:

            for vpi in range(len(list_input_data)):
                if len (list_input_data[vpi].shape) == 3:
                    output_list.append(list_input_data[vpi][split_x,split_y,:])
                else:
                    output_list.append(list_input_data[vpi][split_x,split_y])

            return   output_list



        else:
            if len (list_input_data.shape) == 3:

                return list_input_data[split_x,split_y,:]

            else:
                return list_input_data[split_x,split_y]

    def make_split(self, mapped_data, mask_rgb_data, slice_indices):
        """
        Apply slicing to various datasets using the provided slice_indices.

        Parameters:
            mapped_data (dict): A dictionary containing mapping-related arrays.
            mask_rgb_data (dict): A dictionary containing mask and RGB data arrays.
            slice_indices (tuple): A tuple or list where slice_indices[0] is the x-index and
                                   slice_indices[1] is the y-index.

        Returns:
            dict: A dictionary with the sliced data.
        """
        slice_list_colored_adjusted_mapped_imgs = []
        slice_list_masks = []
        slice_list_extracted_sentinel_images = []
        slice_list_rotated_sentinel_images = []
        slice_list_lon_grids = []
        slice_list_lat_grids = []
        slice_list_heading = []

        slice_list_colored_adjusted_mapped_imgs = self.select_target_region(mask_rgb_data['colored_adjusted_mapped_imgs'], slice_indices[0], slice_indices[1])

        slice_list_masks = self.select_target_region(mask_rgb_data['masks'], slice_indices[0], slice_indices[1])

        slice_list_extracted_sentinel_images = self.select_target_region(mask_rgb_data['extracted_sentinel_images'], slice_indices[0], slice_indices[1])

        slice_list_rotated_sentinel_images = self.select_target_region(mask_rgb_data['sentinel_image'], slice_indices[0], slice_indices[1])

        # Use mapped_data for these keys
        slice_list_heading = self.select_target_region(mapped_data['mapped_data']['mapped_headings'], slice_indices[0], slice_indices[1])
        slice_list_lon_grids = self.select_target_region(mapped_data['lon_grid'], slice_indices[0], slice_indices[1])

        slice_list_lat_grids = self.select_target_region(mapped_data['lat_grid'], slice_indices[0], slice_indices[1])


        # Return the results as a dictionary
        return {
            "colored_adjusted_mapped_imgs": slice_list_colored_adjusted_mapped_imgs,
            "masks": slice_list_masks,
            "extracted_sentinel_images": slice_list_extracted_sentinel_images,
            "rotated_sentinel_images": slice_list_rotated_sentinel_images,
            "heading": slice_list_heading,
            "lon_grid": slice_list_lon_grids,
            "lat_grid": slice_list_lat_grids
        }
