import cv2
import numpy as np
from scipy.optimize import minimize
from superglue_tools import register_images_superglue
from superglue_tools import register_images_superglue_only_translation


#####################################################################################################################

class similarity_registration:

    def compute_ssd(self, affine_params, image1, image2):
        '''
        Calculate the similarity between the sentinel image and the transformed image using the provided parameters.
        '''

        tx, ty, a, b, c, d = affine_params
        M = np.float32([[a, b, tx], [c, d, ty]])

        #create the transformed image
        image2_shifted = cv2.warpAffine(image2, M, (image2.shape[1], image2.shape[0]))

        #calculate the similarity
        ssd = np.sum((image1 - image2_shifted) ** 2)
        return ssd

    def compute_transformation_matrix(self, sentinel_image, mapped_img):
        '''
        optimize the parameters
        '''

        initial_guess = [0, 0, 1, 0, 0, 1]
        # get the best parameters
        result = minimize(self.compute_ssd, initial_guess, args=(sentinel_image, mapped_img), method='Powell')

        optimal_params = result.x
        tx, ty, a, b, c, d = optimal_params
        transformation_matrix = np.float32([[a, b, tx], [c, d, ty]])
        return transformation_matrix

    def registration(self, sentinel_images, mapped_imgs):

        list_registered_images = []
        list_transformation_matrices = []
        list_registered_masks = []

        for vpi in range(9):
            #apply the gasussion filter for better performance

            blurred_image = cv2.GaussianBlur(sentinel_images, (3, 3), 0)
            transformation_matrix = self.compute_transformation_matrix(blurred_image, mapped_imgs[vpi])
            list_transformation_matrices.append(transformation_matrix)

            registered_image = cv2.warpAffine(
                mapped_imgs[vpi],
                transformation_matrix,
                (mapped_imgs[vpi].shape[1], mapped_imgs[vpi].shape[0])
            )
            list_registered_images.append(registered_image)

            gray_image = cv2.cvtColor(registered_image, cv2.COLOR_BGR2GRAY)
            registered_mask = (gray_image > 0).astype(np.uint8)
            list_registered_masks.append(registered_mask)

        return {
            'list_registered_images': list_registered_images,
            'list_transformation_matrices': list_transformation_matrices,
            'list_registered_masks': list_registered_masks
        }

#####################################################################################################################
class similarity_registration_only_translation:

    def compute_ssd(self, affine_params, image1, image2):
        '''
        Calculate the similarity between the sentinel image and the transformed image using the provided parameters.
        '''
        tx, ty = affine_params
        M = np.float32([[1, 0, tx],
                        [0, 1, ty]])
        #create the transformed image
        image2_shifted = cv2.warpAffine(image2, M, (image2.shape[1], image2.shape[0]))
        #calculate the similarity
        ssd = np.sum((image1 - image2_shifted) ** 2)
        return ssd


    def compute_transformation_matrix(self, sentinel_image, mapped_img):

        initial_guess = [0, 0]

        # get the best parameters only for translation
        result = minimize(self.compute_ssd, initial_guess, args=(sentinel_image, mapped_img), method='Powell')
        optimal_params = result.x
        tx, ty = optimal_params
        transformation_matrix = np.float32([[1, 0, tx],
                                            [0, 1, ty]])
        return transformation_matrix

    def registration(self, sentinel_images, mapped_imgs):

        list_registered_images = []
        list_transformation_matrices = []
        list_registered_masks = []

        for vpi in range(9):
            blurred_image = cv2.GaussianBlur(sentinel_images, (3, 3), 0)
            transformation_matrix = self.compute_transformation_matrix(blurred_image, mapped_imgs[vpi])
            list_transformation_matrices.append(transformation_matrix)

            registered_image = cv2.warpAffine(
                mapped_imgs[vpi],
                transformation_matrix,
                (mapped_imgs[vpi].shape[1], mapped_imgs[vpi].shape[0])
            )
            list_registered_images.append(registered_image)

            gray_image = cv2.cvtColor(registered_image, cv2.COLOR_BGR2GRAY)
            registered_mask = (gray_image > 0).astype(np.uint8)
            list_registered_masks.append(registered_mask)

        return {
            'list_registered_images': list_registered_images,
            'list_transformation_matrices': list_transformation_matrices,
            'list_registered_masks': list_registered_masks
        }

#####################################################################################################################

class key_point_registeration:

    def superglue(self, sentinel_images, mapped_images, slice_list_masks):
        
        list_transformation_matrices = []
        list_registered_masks = []
        list_registered_images = []
            
        for vpi in range(9):
            

            registered_image, transformation_matrix, registered_mask= register_images_superglue(
                sentinel_images, mapped_images[vpi], slice_list_masks[vpi]
            )
            
            if registered_image is None or transformation_matrix is None:
                print(f"Skipping VPI {vpi} due to insufficient data or failed transformation.")
                continue  # Skip this VPI


            list_registered_images.append(registered_image)
            list_transformation_matrices.append(transformation_matrix)
            list_registered_masks.append(registered_mask)

        return {
            'list_registered_images': list_registered_images,
            'list_transformation_matrices': list_transformation_matrices,
            'list_registered_masks': list_registered_masks
        }

    def superglue_only_translation(self, sentinel_images, mapped_images, slice_list_masks):

        list_transformation_matrices = []
        list_registered_masks = []
        list_registered_images = []

        for vpi in range(9):


            registered_image, transformation_matrix, registered_mask= register_images_superglue_only_translation(
                sentinel_images, mapped_images[vpi], slice_list_masks[vpi]
            )

            if registered_image is None or transformation_matrix is None:
                print(f"Skipping VPI {vpi} due to insufficient data or failed transformation.")
                continue  # Skip this VPI


            list_registered_images.append(registered_image)
            list_transformation_matrices.append(transformation_matrix)
            list_registered_masks.append(registered_mask)

        return {
            'list_registered_images': list_registered_images,
            'list_transformation_matrices': list_transformation_matrices,
            'list_registered_masks': list_registered_masks
        }


    def register_images_based_sift(self, sentinel_images, mapped_images, slice_list_masks):

        # Convert images to grayscale
        ref_gray = cv2.cvtColor(sentinel_images, cv2.COLOR_RGB2GRAY) if len(sentinel_images.shape) == 3 else sentinel_images
        if len(mapped_images.shape) == 3:
            if mapped_images.shape[2] == 4:
                mapped_images = mapped_images[:, :, :3]
            vpi_image_gray = cv2.cvtColor(mapped_images, cv2.COLOR_RGB2GRAY)
        else:
            vpi_image_gray = mapped_images

        # Apply mask
        ref_gray_masked = cv2.bitwise_and(ref_gray, ref_gray, mask=slice_list_masks)

        # Detect keypoints
        sift = cv2.SIFT_create()
        keypoints_ref, descriptors_ref = sift.detectAndCompute(ref_gray_masked, slice_list_masks)
        keypoints_vpi, descriptors_vpi = sift.detectAndCompute(vpi_image_gray, None)

        # Match features
        index_params = dict(algorithm=1, trees=5)
        search_params = dict(checks=50)
        flann = cv2.FlannBasedMatcher(index_params, search_params)
        matches = flann.knnMatch(descriptors_ref, descriptors_vpi, k=2)
        good_matches = [m for m, n in matches if m.distance < 0.55 * n.distance]

        # Ensure there are enough matches
        if len(good_matches) < 4:
            print(f"Insufficient matches for VPI image. Only {len(good_matches)} good matches found.")
            return None, None, None

        # Compute homography
        ref_pts = np.float32([keypoints_ref[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        vpi_pts = np.float32([keypoints_vpi[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        transformation_matrix, mask_inliers = cv2.findHomography(vpi_pts, ref_pts, cv2.RANSAC, 5.0)

        # Check if the homography was successful
        if transformation_matrix is None:
            print("Homography computation failed.")
            return None, None, None

        # Warp the VPI images
        h, w = sentinel_images.shape[:2]
        registered_image = cv2.warpPerspective(mapped_images, transformation_matrix, (w, h))

        gray_image = cv2.cvtColor(registered_image, cv2.COLOR_RGB2GRAY)


        registered_mask = (gray_image > 0).astype(np.uint8)

        return registered_image, transformation_matrix, registered_mask
    
    def sift(self, sentinel_images, mapped_images, slice_list_masks):

        list_transformation_matrices = []
        list_registered_masks = []
        list_registered_images = []
            
        for vpi in range(9):
            

            registered_image, transformation_matrix, registered_mask= self.register_images_based_sift(
                sentinel_images, mapped_images[vpi], slice_list_masks[vpi]
            )
            
            if registered_image is None or transformation_matrix is None:
                print(f"Skipping VPI {vpi} due to insufficient data or failed transformation.")
                continue  # Skip this VPI


            list_registered_images.append(registered_image)
            list_transformation_matrices.append(transformation_matrix)
            list_registered_masks.append(registered_mask)

        return {
            'list_registered_images': list_registered_images,
            'list_transformation_matrices': list_transformation_matrices,
            'list_registered_masks': list_registered_masks
        }
