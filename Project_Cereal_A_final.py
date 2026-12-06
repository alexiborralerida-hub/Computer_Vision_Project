import numpy as np
import cv2
import os

# Retrieve the directory where the script is located to work on different PCs
script_dir = os.path.dirname(os.path.abspath(__file__))
scenes_dir = os.path.join(script_dir, 'scenes')
models_dir = os.path.join(script_dir, 'models')

# Brand names vector
model_name_vector = [
    'Regular Nesquick',    # 0.jpg  (Product 1)
    'Blue Krave',          # 1.jpg  (Product 2)
    'Orange Krave',        # 11.jpg (Product 3)
    'Jordans',             # 19.jpg (Product 4)
    'Fitness',             # 24.jpg (Product 5)
    'Nesquick Pink',       # 26.jpg (Product 6)
    'Red Coco Pops'        # 25.jpg (Product 7)
]

# Per-model Mahalanobis distance threshold, one value per entry in img_model_vector.
# Index: 0     1     2      3      4      5      6
#        0.jpg 1.jpg 11.jpg 19.jpg 24.jpg 26.jpg 25.jpg
# Look at the printed distances when running and tune each value to sit just
# above the true-positive distances and below the false-positive distances.
COLOR_THRESH_VECTOR = [0.45, 0.92, 1.0, 1.0, 1.0, 0.28, 1.0]


# Mahalanobis color similarity
# The color of a scene crop is compared against a query model using Mahalanobis
# distance on mean BGR pixel values.
# Both images are brightness-normalized (divided by their own global mean)
# before comparison. This prevents lighting variations from generating
# false matches, while preserving hue and saturation ratios between BGR channels.
# The lower the distance, the better.
def mahalanobis_color_distance(img_color_model, img_color_scene_crop):

    # Flatten (H, W, 3) image into a (N, 3) list of BGR pixels.
    # Cast from integer to float to allow divisions and matrix inversion.
    pixels_model = img_color_model.reshape(-1, 3).astype(np.float64)
    pixels_scene_crop = img_color_scene_crop.reshape(-1, 3).astype(np.float64)

    # Brightness normalization
    # Divide each image by its mean pixel value so that their brightness
    # becomes approximately 1. This reduces the effect of local scene lighting
    # without losing hue and saturation ratios.
    # A small value (1e-6) can be added to the mean to avoid division by zero.
    # pixels_model /= (pixels_model.mean() + 1e-6)
    # pixels_scene_crop /= (pixels_scene_crop.mean() + 1e-6)
    # REVISE IF IT WORKS LIKE THIS (WITHOUT THE LAST ADDED 1e-6)
    pixels_model /= pixels_model.mean()
    pixels_scene_crop /= pixels_scene_crop.mean()

    # Mean and covariance of model image
    # axis=0 averages vertically (mean B, mean G, mean R)
    # rowvar=False indicates that columns (B, G, R) are the variables
    mu_model = pixels_model.mean(axis=0)             # shape (1, 3)
    sigma_model = np.cov(pixels_model, rowvar=False) # shape (3, 3)

    # Add a tiny epsilon (1e-6) to the diagonal if needed to avoid a singular
    # covariance matrix (det == 0) when inverting flat/monochrome crops.
    # sigma_model += np.eye(3) * 1e-6
    # REVISE IF IT WORKS LIKE THIS (WITHOUT THE PREVIOUS LINE)
    sigma_inv_model = np.linalg.inv(sigma_model)

    # Mean color of the scene crop
    mu_scene_crop = pixels_scene_crop.mean(axis=0)   # shape (1, 3)

    delta_mu = mu_scene_crop - mu_model

    weighted_delta = np.dot(delta_mu, sigma_inv_model)
    mahalanobis_distance_squared = np.dot(weighted_delta, delta_mu)
    mahalanobis_distance = np.sqrt(mahalanobis_distance_squared)

    return mahalanobis_distance


# Filter out SIFT keypoints that fall inside a rejected bounding box.
# Used during color-rejection retries so FLANN is forced to search the
# rest of the scene instead of matching the exact same object again.
def filter_keypoints_outside_poly(keypoints, descriptors, polygon):
    # OpenCV's pointPolygonTest expects integer coordinates
    poly = np.int32(polygon)  # (4, 1, 2)
    kept_keypoints = []
    kept_descriptors = []

    for keypoint, descriptor in zip(keypoints, descriptors):
        pt = (int(keypoint.pt[0]), int(keypoint.pt[1]))
        # pointPolygonTest returns > 0 if inside, 0 on edge, < 0 if outside.
        # Keep only keypoints strictly outside the rejected box.
        if cv2.pointPolygonTest(poly, pt, False) < 0:
            kept_keypoints.append(keypoint)
            kept_descriptors.append(descriptor)

    # FLANN requires descriptors as a float32 NumPy array
    if kept_descriptors:
        return kept_keypoints, np.array(kept_descriptors, dtype=np.float32)
    return [], None


# Convert a skewed perspective bounding box into an axis-aligned rectangle.
# Corner order from perspectiveTransform:
#   0: top-left, 1: bottom-left, 2: bottom-right, 3: top-right
# Taking the outermost coordinate on each side ensures the full object
# stays inside the crop for the Mahalanobis color check.
def straighten_bb(dst):
    # Left edge (align x of top-left and bottom-left to the leftmost value)
    if dst[0, 0, 0] < dst[1, 0, 0]:
        dst[1, 0, 0] = dst[0, 0, 0]
    else:
        dst[0, 0, 0] = dst[1, 0, 0]

    # Right edge (align x of bottom-right and top-right to the rightmost value)
    if dst[2, 0, 0] > dst[3, 0, 0]:
        dst[3, 0, 0] = dst[2, 0, 0]
    else:
        dst[2, 0, 0] = dst[3, 0, 0]

    # Top edge (align y of top-left and top-right to the highest point / lowest y)
    if dst[0, 0, 1] < dst[3, 0, 1]:
        dst[3, 0, 1] = dst[0, 0, 1]
    else:
        dst[0, 0, 1] = dst[3, 0, 1]

    # Bottom edge (align y of bottom-right and bottom-left to the lowest point / highest y)
    if dst[2, 0, 1] > dst[1, 0, 1]:
        dst[1, 0, 1] = dst[2, 0, 1]
    else:
        dst[2, 0, 1] = dst[1, 0, 1]

    return dst


# Main pipeline: loops through each scene image, extracts SIFT features once,
# searches for every query model, and saves the annotated result.
def produce_output_images(img_scene_vector, img_model_vector,
                          MIN_MATCH_COUNT=73, COLOR_THRESH_VECTOR=COLOR_THRESH_VECTOR,
                          model_name_vector=model_name_vector):

    # Make a folder to save the output images, if not already made
    output_dir = os.path.join(script_dir, 'output_scenes')
    os.makedirs(output_dir, exist_ok=True)

    for i, path in enumerate(img_scene_vector):
        # Load scene in color; keep a grayscale copy for SIFT
        scene_path = os.path.join(scenes_dir, path)
        img_scene_color = cv2.imread(scene_path)

        if img_scene_color is None:
            print('Error: Could not load scene image from {}'.format(scene_path))
            continue

        img_scene_gray = cv2.cvtColor(img_scene_color, cv2.COLOR_BGR2GRAY)

        # Compute scene SIFT keypoints and descriptors once and reuse across all models
        sift = cv2.SIFT_create()
        keypoints_scene = sift.detect(img_scene_gray)
        keypoints_scene, descriptors_scene = sift.compute(img_scene_gray, keypoints_scene)

        # Output image for drawing bounding boxes, leaving img_scene_color clean for crops
        img_output = img_scene_color.copy()

        print('\nScene image {}: {}'.format(i + 1, path))
        produce_model(img_model_vector, sift,
                      keypoints_scene, descriptors_scene,
                      img_scene_gray, img_scene_color, img_output,
                      MIN_MATCH_COUNT, COLOR_THRESH_VECTOR,
                      model_name_vector=model_name_vector)

        # Save annotated scene image
        output_filename = os.path.splitext(path)[0] + '_detected.png'
        output_path = os.path.join(output_dir, output_filename)
        cv2.imwrite(output_path, img_output)
        print('Saved annotated scene to: {}'.format(output_path))


# For each query model:
#   1. Run SIFT matching against the full scene keypoint pool.
#   2. If a geometric match is found but Mahalanobis rejects it (wrong color),
#      remove the scene keypoints inside that bounding box and retry (up to
#      MAX_RETRIES times) so the correct color variant can be found.
def produce_model(img_model_vector, sift,
                  keypoints_scene, descriptors_scene,
                  img_scene_gray, img_scene_color, img_output,
                  MIN_MATCH_COUNT, COLOR_THRESH_VECTOR,
                  MAX_RETRIES=3,
                  model_name_vector=model_name_vector):

    # FLANN KD-Tree parameters (5 trees, 100 leaf checks per query)
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=100)

    for i, path in enumerate(img_model_vector):
        model_color_thresh = COLOR_THRESH_VECTOR[i]
        brand_name = model_name_vector[i]

        # Load model in color; keep a grayscale copy for SIFT
        model_path = os.path.join(models_dir, path)
        img_model_color = cv2.imread(model_path)

        if img_model_color is None:
            print('Error: Could not load model image at {}'.format(model_path))
            continue

        img_model = cv2.cvtColor(img_model_color, cv2.COLOR_BGR2GRAY)
        keypoints_model = sift.detect(img_model)
        keypoints_model, descriptors_model = sift.compute(img_model, keypoints_model)

        # Define the 4 corners of the model image to project onto the scene later
        h, w = img_model.shape
        model_corners = np.float32([[0, 0], [0, h - 1], [w - 1, h - 1], [w - 1, 0]]).reshape(-1, 1, 2)

        # Working copies of the scene keypoint pool, shrunk on each color rejection
        keypoints_scene_copy = list(keypoints_scene)
        descriptors_scene_copy = descriptors_scene.copy()

        found = False
        attempt = 0

        while attempt <= MAX_RETRIES and not found:
            attempt += 1
            if descriptors_scene_copy is None or len(keypoints_scene_copy) < MIN_MATCH_COUNT:
                break  # not enough scene keypoints left to match

            # Find the 2 nearest neighbors in the scene for each model descriptor
            flann = cv2.FlannBasedMatcher(index_params, search_params)
            matches = flann.knnMatch(descriptors_model, descriptors_scene_copy, k=2)

            # Lowe's ratio test to filter out ambiguous matches
            good = []
            for m, n in matches:
                if m.distance < 0.7 * n.distance:
                    good.append(m)

            if len(good) <= MIN_MATCH_COUNT:
                break  # not enough matches even before homography/color check

            # Estimate 2D perspective transformation (homography) using RANSAC
            src_pts = np.float32([keypoints_model[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst_pts = np.float32([keypoints_scene_copy[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

            if M is None:
                break

            # Project model corners into scene coordinates and square off the box
            dst = cv2.perspectiveTransform(model_corners, M)
            dst = straighten_bb(dst)

            # Compute bounding box dimensions and center coordinates
            height_bb = round(np.linalg.norm(dst[0] - dst[1]))
            width_bb = round(np.linalg.norm(dst[0] - dst[3]))
            x_center = round(dst[0, 0, 0] + width_bb / 2)
            y_center = round(dst[0, 0, 1] + height_bb / 2)

            # Reject degenerate bounding boxes smaller than 50x50 px (false homography)
            MIN_BB_SIZE = 50
            if width_bb < MIN_BB_SIZE or height_bb < MIN_BB_SIZE:
                print('  Degenerate bbox ({}x{} px), discarding match'.format(width_bb, height_bb))
                break

            # Clamp box coordinates to image boundaries before slicing the color crop
            x1 = max(0, int(dst[0, 0, 0]))
            y1 = max(0, int(dst[0, 0, 1]))
            x2 = min(img_scene_color.shape[1], int(dst[3, 0, 0]))
            y2 = min(img_scene_color.shape[0], int(dst[1, 0, 1]))

            # Mahalanobis color verification
            if x2 > x1 and y2 > y1:
                scene_crop = img_scene_color[y1:y2, x1:x2]
                dist = mahalanobis_color_distance(img_model_color, scene_crop)
                color_ok = dist <= model_color_thresh
                color_info = 'Mahalanobis dist = {:.4f} (thresh={})'.format(dist, model_color_thresh)
            else:
                # Crop region is outside image bounds; treat as a rejection to retry elsewhere
                color_ok = False
                color_info = 'crop out of bounds, treated as rejection'

            if color_ok:
                found = True
                # Draw red bounding box and brand label onto img_output
                img_output = cv2.polylines(
                    img_output, [np.int32(dst)], True, (0, 0, 255), 3, cv2.LINE_AA)

                label = 'P{}: {}'.format(i + 1, brand_name)
                cv2.putText(
                    img_output, label,
                    (int(dst[0, 0, 0]), max(20, int(dst[0, 0, 1]) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)

                print('Product {} ({}, {}): 1 instance found [{}]: \n'
                      '  Instance 1 position: ({},{}), width: {} px, height: {} px'.format(
                          i + 1, brand_name, path, color_info, x_center, y_center, width_bb, height_bb))
            else:
                # Color rejected: remove matched region from the scene pool and retry
                print('  Attempt {}: Color rejected at ({},{}) [{}], removing region and retrying...'.format(
                    attempt, x_center, y_center, color_info))

                keypoints_scene_copy, descriptors_scene_copy = filter_keypoints_outside_poly(
                    keypoints_scene_copy, descriptors_scene_copy, dst)

        if not found:
            print('Product {} ({}, {}): 0 instance found'.format(i + 1, brand_name, path))
        print('------------------------------------------------')


# Entry point
MIN_MATCH_COUNT = 73

img_scene_vector = ['e1.png', 'e2.png', 'e3.png', 'e4.png', 'e5.png']
img_model_vector = ['0.jpg', '1.jpg', '11.jpg', '19.jpg', '24.jpg', '26.jpg', '25.jpg']

produce_output_images(img_scene_vector, img_model_vector, MIN_MATCH_COUNT, COLOR_THRESH_VECTOR, model_name_vector)