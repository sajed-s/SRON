from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt
import numpy as np

def visualize_registration(ref_image, collector_image, registered_image_superglue, registered_image_similarity):
    """
    Visualize the reference image with separate scatter plots for non-registered
    and registered points in a 2-row layout.
    """
    # Ensure all images are in RGB format
    if len(ref_image.shape) == 2:
        ref_image = cv2.cvtColor(ref_image, cv2.COLOR_GRAY2RGB)

    # Create subplots (2 rows, 1 column)
    fig, axes = plt.subplots(3, 1, figsize=(20, 20))
    ref_image = gaussian_filter(ref_image, sigma=0.5)

    # Plot non-registered keypoints
    axes[0].imshow(ref_image)
    axes[0].set_title("sentinel")
    collector_points = np.argwhere(collector_image > 0)
    collector_colors = collector_image[collector_points[:, 0], collector_points[:, 1], :]
    axes[0].scatter(collector_points[:, 1], collector_points[:, 0], c=collector_colors / 255.0, s=0.7, alpha=1)
    axes[0].axis("off")

    # Plot registered keypoints
    axes[1].imshow(ref_image)
    axes[1].set_title("super_glue")
    registered_points = np.argwhere(registered_image_superglue > 5)
    registered_colors = registered_image_superglue[registered_points[:, 0], registered_points[:, 1], :]
    axes[1].scatter(registered_points[:, 1], registered_points[:, 0], c=registered_colors / 255.0, s=0.7, alpha=1)
    axes[1].axis("off")

    # Plot registered ksimilarity
    axes[2].imshow(ref_image)
    axes[2].set_title("super_glue")
    registered_points = np.argwhere(registered_image_similarity > 5)
    registered_colors = registered_image_similarity[registered_points[:, 0], registered_points[:, 1], :]
    axes[2].scatter(registered_points[:, 1], registered_points[:, 0], c=registered_colors / 255.0, s=0.7, alpha=1)
    axes[2].axis("off")

    plt.tight_layout()
    plt.show()

############################################################################################################################


def plot_shift(similarity_shift_results, key_points_shift_results, num_images=5):

    # reporting base on te view_port
    view_port_angle = ['-0.977384', '0.253073', '-0.481711', '0.734784', '0',
                   '-0.734784', '0.489914', '-0.242601', '0.977384']

    view_port_angle_float = np.array(view_port_angle, dtype=float)
    sorted_indices = np.argsort(view_port_angle_float)
    sorted_view_port_angle = [view_port_angle[i] for i in sorted_indices]
    similarity_shift_results = np.array(similarity_shift_results)
    key_points_shift_results = np.array(key_points_shift_results)

    # Reorder both result sets using sorted indices
    sorted_similarity_shift_results = similarity_shift_results[:, sorted_indices]
    sorted_key_points_shift_results = key_points_shift_results[:, sorted_indices]

    # Plot
    plt.figure(figsize=(8, 6))
    colors = plt.cm.tab10(np.linspace(0, 1, num_images))

    for idx in range(num_images):
        x_vals = np.arange(len(sorted_view_port_angle))

        # Plot similarity shift results using circular markers ('o')
        y_vals_sim = sorted_similarity_shift_results[idx]
        plt.scatter(x_vals, y_vals_sim, color=colors[idx], s=60, marker='o', edgecolors='k', label=f'Similarity Img {idx+1}')

        # Plot key points shift results using triangular markers ('^')
        y_vals_key = sorted_key_points_shift_results[idx]
        plt.scatter(x_vals, y_vals_key, color=colors[idx], s=60, marker='^', edgecolors='k', label=f'Keypoints Img {idx+1}')

    plt.xlabel("Viewport")
    plt.ylabel("Absolute Average Angle with ALT(°)")
    plt.title("Similarity vs Keypoint Method Absolute Average Angle (Across-Track)")
    plt.xticks(np.arange(len(sorted_view_port_angle)), sorted_view_port_angle, rotation=45)

    # Move legend outside the plot
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

    plt.tight_layout()
    plt.show()






