# 1. Only add your code inside the function (including newly improted packages). 
#  You can design a new function and call the new function in the given functions. 
# 2. For bonus: Give your own picturs. If you have N pictures, name your pictures such as ["t3_1.png", "t3_2.png", ..., "t3_N.png"], and put them inside the folder "images".
# 3. Not following the project guidelines will result in a 10% reduction in grades


import cv2
import numpy as np
import matplotlib.pyplot as plt
import json

# function to find matches
def find_matches(des1, des2, ratio_threshold=0.7):
    matches = []
    
    if des1 is None or des2 is None:
        return matches
        
    for i, descriptor in enumerate(des1):
        distances = np.linalg.norm(des2 - descriptor, axis=1)
        indices = np.argsort(distances)[:2]
        
        # Apply ratio test
        if distances[indices[0]] < ratio_threshold * distances[indices[1]]:
            class Match:
                def __init__(self, query_idx, train_idx, distance):
                    self.queryIdx = query_idx
                    self.trainIdx = train_idx
                    self.distance = distance
            
            match = Match(i, indices[0], distances[indices[0]])
            matches.append(match)
            
    return matches

def stitch(imgmark, N=4, savepath=''):
    "The output image should be saved in the savepath."
    "The intermediate overlap relation should be returned as NxN a one-hot(only contains 0 or 1) array."
    "Do NOT modify the code provided."
    imgpath = [f'./images/{imgmark}_{n}.png' for n in range(1, N+1)]
    imgs = []
    for ipath in imgpath:
        img = cv2.imread(ipath)
        imgs.append(img)

    # Feature Detection and custom matching to determine overlaps
    overlap_matrix = np.zeros((N, N), dtype=np.int32)
    for i in range(N):
        overlap_matrix[i, i] = 1
    gray_imgs = [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in imgs]
    
    sift = cv2.SIFT_create()

    keypoints = []
    descriptors = []
    for gray in gray_imgs:
        kp, des = sift.detectAndCompute(gray, None)
        keypoints.append(kp)
        descriptors.append(des)
    
    
    # Match features 
    for i in range(N):
        for j in range(i+1, N):
            if descriptors[i] is None or descriptors[j] is None:
                continue
            
            good_matches = find_matches(descriptors[i], descriptors[j])
            
            min_matches_threshold = max(10, min(len(keypoints[i]), len(keypoints[j])) * 0.05)
            
            if len(good_matches) >= min_matches_threshold:
                overlap_matrix[i, j] = 1
                overlap_matrix[j, i] = 1
    
    #  Determine the order of stitching
    overlap_count = np.sum(overlap_matrix, axis=1)
    base_idx = np.argmax(overlap_count)
    
    # Compute homographies for each image relative to the base image
    homographies = [None] * N
    homographies[base_idx] = np.eye(3)  
    
    for i in range(N):
        if i == base_idx:
            continue
        
        if overlap_matrix[base_idx, i] == 1:
            matches = find_matches(descriptors[base_idx], descriptors[i])
            
            if len(matches) >= 4:  
                src_pts = np.float32([keypoints[base_idx][m.queryIdx].pt for m in matches])
                dst_pts = np.float32([keypoints[i][m.trainIdx].pt for m in matches])
                
                H, mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)
                homographies[i] = H
    
    # For images not directly connected to the base image, find transitive homographies through intermediate images
    for i in range(N):
        if homographies[i] is None and i != base_idx:
            for j in range(N):
                if j != i and j != base_idx and overlap_matrix[i, j] == 1 and homographies[j] is not None:
                    matches = find_matches(descriptors[j], descriptors[i])
                    
                    if len(matches) >= 4:
                        src_pts = np.float32([keypoints[j][m.queryIdx].pt for m in matches])
                        dst_pts = np.float32([keypoints[i][m.trainIdx].pt for m in matches])

                        H_i_to_j, mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)
                        
                        # Combine homographies
                        homographies[i] = np.matmul(homographies[j], H_i_to_j)
                        break
    
    #  Stitch images together
    corners = []
    for i in range(N):
        if homographies[i] is None:
            continue
            
        h, w = imgs[i].shape[:2]
        corners_i = np.float32([[0, 0], [0, h-1], [w-1, h-1], [w-1, 0]]).reshape(-1, 1, 2)
        corners_i_transformed = cv2.perspectiveTransform(corners_i, homographies[i])
        corners.append(corners_i_transformed)
    
    all_corners = np.concatenate(corners, axis=0)
    [x_min, y_min] = np.int32(np.min(all_corners, axis=0).ravel())
    [x_max, y_max] = np.int32(np.max(all_corners, axis=0).ravel())
    
    translation = np.array([[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]])
    
    # Combine translation with homographies
    for i in range(N):
        if homographies[i] is not None:
            homographies[i] = np.matmul(translation, homographies[i])
    
    #  final panorama
    h_panorama = y_max - y_min
    w_panorama = x_max - x_min
    panorama = np.zeros((h_panorama, w_panorama, 3), dtype=np.uint8)
    
    # Warp and blend all images
    for i in range(N):
        if homographies[i] is None:
            continue
            
        h, w = imgs[i].shape[:2]
        mask = np.ones((h, w), dtype=np.uint8) * 255
        
        warped_img = cv2.warpPerspective(imgs[i], homographies[i], (w_panorama, h_panorama))
        warped_mask = cv2.warpPerspective(mask, homographies[i], (w_panorama, h_panorama))
        
        panorama_mask = np.zeros((h_panorama, w_panorama), dtype=np.uint8)
        gray_panorama = cv2.cvtColor(panorama, cv2.COLOR_BGR2GRAY)
        panorama_mask[gray_panorama > 0] = 255
        inverse_panorama_mask = cv2.bitwise_not(panorama_mask)
        
        # Blend only in the region where the new image contributes
        for c in range(3):  
            panorama[:, :, c] = np.where(
                inverse_panorama_mask == 255,
                warped_img[:, :, c],
                panorama[:, :, c]
            )
            
            # For overlapping regions, take average
            overlap_mask = cv2.bitwise_and(panorama_mask, warped_mask)
            if np.sum(overlap_mask) > 0:  # If there is overlap
                overlap_region = np.where(overlap_mask == 255)
                panorama[overlap_region[0], overlap_region[1], c] = (
                    (panorama[overlap_region[0], overlap_region[1], c].astype(np.float32) + 
                     warped_img[overlap_region[0], overlap_region[1], c].astype(np.float32)) / 2
                ).astype(np.uint8)
    
    if savepath:
        cv2.imwrite(savepath, panorama)
    
    return overlap_matrix

if __name__ == "__main__":
    # Task 2
    overlap_arr = stitch('t2', N=4, savepath='task2.png')
    with open('t2_overlap.txt', 'w') as outfile:
        json.dump(overlap_arr.tolist(), outfile)
    
    # Bonus
    overlap_arr2 = stitch('t3', N=4, savepath='task3.png')
    with open('t3_overlap.txt', 'w') as outfile:
        json.dump(overlap_arr2.tolist(), outfile)