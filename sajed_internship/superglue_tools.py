import cv2
import numpy as np
import torch

from SuperGluePretrainedNetwork.models.matching import Matching
from SuperGluePretrainedNetwork.models.utils import frame2tensor

def register_images_superglue(ref_image, vpi_image, mask):

    device = 'cpu'
    config = {
        'superpoint': {
            'nms_radius': 3,
            'keypoint_threshold': 0.001,
            'max_keypoints': 2048
        },
        'superglue': {
            'weights': 'outdoor',
            'sinkhorn_iterations': 500,
            'match_threshold': 0.5
        }
    }
    matching = Matching(config).eval().to(device)

    # Convert images to grayscale
    ref_gray = cv2.cvtColor(ref_image, cv2.COLOR_BGR2GRAY) if len(ref_image.shape) == 3 else ref_image
    vpi_gray = cv2.cvtColor(vpi_image, cv2.COLOR_BGR2GRAY) if len(vpi_image.shape) == 3 else vpi_image

    # Apply mask to reference image
    ref_gray_masked = cv2.bitwise_and(ref_gray, ref_gray, mask=mask)

    # Convert images to tensors for SuperGlue
    ref_tensor = frame2tensor(ref_gray_masked, device)
    vpi_tensor = frame2tensor(vpi_gray, device)

    # Run SuperGlue to find matches
    pred = matching({'image0': ref_tensor, 'image1': vpi_tensor})
    keypoints_ref = pred['keypoints0'][0].cpu().numpy()
    keypoints_vpi = pred['keypoints1'][0].cpu().numpy()
    matches = pred['matches0'][0].cpu().numpy()

    # Filter out unmatched keypoints
    valid = matches > 1
    matched_keypoints_ref = keypoints_ref[valid]
    matched_keypoints_vpi = keypoints_vpi[matches[valid]]

    # Check if we have enough matches for transformation
    if len(matched_keypoints_ref) < 3:
        print(f"Insufficient matches. Only {len(matched_keypoints_ref)} matches found.")
        return None, None, None

    # Compute Affine transformation (preserves shape better)
    transformation_matrix, inliers = cv2.estimateAffinePartial2D(
        matched_keypoints_vpi, matched_keypoints_ref, method=cv2.RANSAC, ransacReprojThreshold=5.0
    )

    if transformation_matrix is None:
        print("Affine transformation computation failed.")
        return None, None, None

    # Warp the VPI image using the affine transformation
    h, w = ref_image.shape[:2]
    registered_image = cv2.warpAffine(vpi_image, transformation_matrix, (w, h), borderMode=cv2.BORDER_REFLECT)

    gray_image = cv2.cvtColor(registered_image, cv2.COLOR_RGB2GRAY)

# Create a binary mask where pixel values > 1 become 1
    registered_mask = (gray_image > 0).astype(np.uint8)

    return registered_image, transformation_matrix, registered_mask


################################################################################################################################3

def register_images_superglue_only_translation(ref_image, vpi_image, mask):
    device = 'cpu'
    config = {
        'superpoint': {
            'nms_radius': 3,
            'keypoint_threshold': 0.001,
            'max_keypoints': 2048
        },
        'superglue': {
            'weights': 'outdoor',
            'sinkhorn_iterations': 500,
            'match_threshold': 0.5
        }
    }
    matching = Matching(config).eval().to(device)

    # Convert images to grayscale if necessary.
    ref_gray = cv2.cvtColor(ref_image, cv2.COLOR_BGR2GRAY) if len(ref_image.shape) == 3 else ref_image
    vpi_gray = cv2.cvtColor(vpi_image, cv2.COLOR_BGR2GRAY) if len(vpi_image.shape) == 3 else vpi_image

    # Apply mask to reference image.
    ref_gray_masked = cv2.bitwise_and(ref_gray, ref_gray, mask=mask)

    # Convert images to tensors.
    ref_tensor = frame2tensor(ref_gray_masked, device)
    vpi_tensor = frame2tensor(vpi_gray, device)

    # Run SuperGlue to find matches.
    pred = matching({'image0': ref_tensor, 'image1': vpi_tensor})
    keypoints_ref = pred['keypoints0'][0].cpu().numpy()
    keypoints_vpi = pred['keypoints1'][0].cpu().numpy()
    matches = pred['matches0'][0].cpu().numpy()

    # Filter out unmatched keypoints.
    valid = matches > 1
    matched_keypoints_ref = keypoints_ref[valid]
    matched_keypoints_vpi = keypoints_vpi[matches[valid]]

    # Check if we have enough matches.
    if len(matched_keypoints_ref) < 1:
        print(f"Insufficient matches. Only {len(matched_keypoints_ref)} matches found.")
        return None, None, None

    # Compute translation (tx, ty) as the average difference between the matched keypoints.
    tx = np.mean(matched_keypoints_ref[:, 0] - matched_keypoints_vpi[:, 0])
    ty = np.mean(matched_keypoints_ref[:, 1] - matched_keypoints_vpi[:, 1])

    # Build the translation-only transformation matrix.
    transformation_matrix = np.float32([[1, 0, tx],
                                          [0, 1, ty]])

    # Warp the VPI image using the translation.
    h, w = ref_image.shape[:2]
    registered_image = cv2.warpAffine(vpi_image, transformation_matrix, (w, h), borderMode=cv2.BORDER_REFLECT)

    # Create a binary mask from the registered image.
    gray_registered = cv2.cvtColor(registered_image, cv2.COLOR_RGB2GRAY)
    registered_mask = (gray_registered > 0).astype(np.uint8)

    return registered_image, transformation_matrix, registered_mask

