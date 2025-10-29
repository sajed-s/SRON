
import cv2
import numpy as np

class Getting_Adjusted_RGB_And_Mask:
    @staticmethod
    def resize_sentinel_to_grid(image, ref_lat):
        m, n = ref_lat.shape
        resized_image = cv2.resize(image, (n, m))
        return resized_image

    @staticmethod
    def advance_match_histogram(target, reference):
        matched = np.zeros_like(target, dtype=np.float32)  # Use float to avoid overflow

        for i in range(3):
            target_channel = target[:, :, i]
            ref_channel = reference[:, :, i]

            # Create mask for valid pixels (nonzero in target)
            valid_mask = target_channel > 0
            target_valid_pixels = target_channel[valid_mask]

            if target_valid_pixels.size > 0:
                # Compute histograms and cumulative distribution functions (CDFs)
                target_hist, bins = np.histogram(
                    target_valid_pixels, bins=256, range=(0, 255), density=True
                )
                ref_hist, _ = np.histogram(
                    ref_channel, bins=256, range=(0, 255), density=True
                )

                target_cdf = np.cumsum(target_hist)
                ref_cdf = np.cumsum(ref_hist)

                # Normalize CDFs
                target_cdf = (target_cdf - target_cdf.min()) / (target_cdf.max() - target_cdf.min())
                ref_cdf = (ref_cdf - ref_cdf.min()) / (ref_cdf.max() - ref_cdf.min())

                # Create lookup table to match histograms
                lookup_table = np.interp(target_cdf, ref_cdf, bins[:-1])

                # Apply histogram matching
                matched_channel = np.interp(target_valid_pixels, bins[:-1], lookup_table)
                matched_channel = np.clip(matched_channel, 0, 255)

                # Assign back to output image
                matched_channel_full = target_channel.astype(np.float32)
                matched_channel_full[valid_mask] = matched_channel
                matched[:, :, i] = matched_channel_full

        # Convert back to uint8 and apply morphological closing to fill gaps
        matched = np.clip(matched, 0, 255).astype(np.uint8)
        kernel = np.ones((5, 5), np.uint8)
        matched_filled = cv2.morphologyEx(matched, cv2.MORPH_CLOSE, kernel)
        return matched_filled

    @staticmethod
    def create_mask(mapped_image):
        if mapped_image.shape[2] == 4:
            mapped_image = mapped_image[:, :, :3]

        # Ensure the image is uint8 for OpenCV functions
        if mapped_image.dtype != np.uint8:
            mapped_image = (mapped_image * 255).astype(np.uint8)

        gray = cv2.cvtColor(mapped_image, cv2.COLOR_BGR2GRAY)
        _, object_mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        filled_object_mask = cv2.morphologyEx(object_mask, cv2.MORPH_CLOSE, kernel)
        return filled_object_mask

    @staticmethod
    def get_region_of_interest_from_sentinel(mask, sentinel):
        """
        Extract the region of interest from the Sentinel image using the provided mask.
        """
        binary_mask = (mask > 0).astype(np.uint8)
        # Convert binary mask to 3 channels to match the RGB image
        mask_3channel = cv2.merge([binary_mask, binary_mask, binary_mask])
        masked_image = cv2.bitwise_and(sentinel, sentinel, mask=mask_3channel[:, :, 0])
        return masked_image

    def process(self, mapped_result):


        # Rotate the Sentinel image
        rotated_sentinel_image = np.rot90(mapped_result['sentinel_image'], k=1)
        # Resize to match grid defined by lat_grid
        sentinel_image_resized = self.resize_sentinel_to_grid(rotated_sentinel_image, mapped_result['lat_grid'])

        colored_adjusted_mapped_imgs = []
        masks = []
        extracted_sentinel_images = []

        for vpi in range(9):
            target_img = mapped_result['mapped_data']['mapped_images'][vpi]
            # Adjust histogram of mapped image to match the resized Sentinel image
            adjusted_image = self.advance_match_histogram(target_img, sentinel_image_resized)
            colored_adjusted_mapped_imgs.append(adjusted_image)
            # Create mask from the mapped image
            mask = self.create_mask(target_img)
            masks.append(mask)
            # Extract region of interest from the Sentinel image using the mask
            extracted_image = self.get_region_of_interest_from_sentinel(mask, sentinel_image_resized)
            extracted_sentinel_images.append(extracted_image)

        return {
            'sentinel_image': sentinel_image_resized,
            'colored_adjusted_mapped_imgs': colored_adjusted_mapped_imgs,
            'masks': masks,
            'extracted_sentinel_images': extracted_sentinel_images
        }

